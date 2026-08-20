"""The Prover's training operator R(W_{i-1}, Pi_i, c; M) and the honest transcript builder.

Differences from nanoGPT's train.py that the protocol forces:

  * data is consumed in the *committed order* S = G_p(s), never sampled at random
    (cf. train.py:116-131), and each optimizer step consumes an exact, recorded slice of S,
    so segment membership Pi_i is a fact about the transcript rather than a statistical claim;
  * W_0 = G_r(s) rather than global-RNG initialization;
  * every segment boundary is checkpointed and kept (cf. the single overwritten ckpt.pt at
    train.py:286), including W_0;
  * a segment can be re-executed on its own from W_{i-1} -- this is exactly what the Verifier
    does in Appendix A step 6, and what the data-addition/subtraction attacks reuse;
  * `determinism="strict"` makes an honest re-execution bitwise identical (Eq. 1 error = 0),
    while `determinism="realistic"` leaves the paper's irreducible hardware noise c ~ C in
    place so that epsilon has to be calibrated.

Gradient accumulation, clipping and the DDP micro-step sync toggle follow train.py:292-314.
"""

from __future__ import annotations

import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import constants, paths, registry, schedule, seeds
from . import datapoints as datapoints_mod
from .spec import ExperimentSpec
from .metrics import losses as loss_metrics
from .transcript import Transcript

PTDTYPE = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


# ---------------------------------------------------------------------------------------
# process / determinism setup
# ---------------------------------------------------------------------------------------

@dataclass
class DistInfo:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    ddp: bool = False

    @property
    def is_master(self) -> bool:
        return self.rank == 0


def init_distributed(backend: str = "nccl") -> DistInfo:
    if int(os.environ.get("RANK", -1)) == -1:
        return DistInfo()
    from torch.distributed import init_process_group

    init_process_group(backend=backend)
    info = DistInfo(
        rank=int(os.environ["RANK"]),
        local_rank=int(os.environ["LOCAL_RANK"]),
        world_size=int(os.environ["WORLD_SIZE"]),
        ddp=True,
    )
    torch.cuda.set_device(f"cuda:{info.local_rank}")
    return info


def setup_determinism(spec: ExperimentSpec, seed: bytes) -> None:
    """Configure global torch state for the requested determinism mode."""
    if spec.train.determinism == "strict":
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    # The hardware-noise draw c is the only thing distinguishing honest re-executions.
    g = seeds.noise_generator(seed, spec.train.hw_noise_replicate)
    torch.manual_seed(int(torch.randint(0, 2 ** 62, (1,), generator=g).item()))


# ---------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------

@dataclass
class Prepared:
    """Everything derived from (D, M, s) before the first gradient step."""

    spec: ExperimentSpec
    index: datapoints_mod.ConcatDatapointIndex
    base_index: datapoints_mod.DatapointIndex
    hashes: np.ndarray
    seed: bytes
    partition: datapoints_mod.Partition
    dist: DistInfo

    @property
    def seed_info(self) -> dict:
        return {
            "hash": seeds.HASH_NAME,
            "s_rand": self.spec.protocol.s_rand,
            "s": seeds.hex_seed(self.seed),
            "n_hashed_datapoints": int(self.hashes.shape[0]),
        }


def prepare(spec: ExperimentSpec, *, dist: DistInfo | None = None,
            hashes_cache: str | Path | None = None,
            with_pools: bool = False,
            order_seed: bytes | None = None) -> Prepared:
    """Commit to D, derive s, and partition S = G_p(s) into segments plus D_v.

    `with_pools` additionally maps the undisclosed reserve pools declared in `data.pools` into
    the index space. The commitment and the ordering are always computed on D alone, so turning
    pools on cannot change s, W_0, or any segment's honest contents.

    `order_seed` replaces the seed fed to G_p while leaving the dataset commitment s intact. No
    honest Prover can do this -- the protocol derives both from the same s -- so it exists only to
    let an attacker build a differently-ordered run as splicing material.
    """
    dist = dist or DistInfo()
    base = datapoints_mod.DatapointIndex(spec.data.tokens_path(), spec.model.block_size)
    cache = hashes_cache
    if cache is None:
        cache = spec.data.tokens_path().with_suffix(f".dp{spec.model.block_size}.hashes.npy")
    hashes = base.hashes(cache_path=cache)
    seed = seeds.seed_from_dataset(hashes, spec.protocol.s_rand)
    part = datapoints_mod.partition(
        base.n,
        order_seed if order_seed is not None else seed,
        num_segments=spec.protocol.num_segments,
        datapoints_per_segment=spec.datapoints_per_segment,
        n_val=spec.n_val,
    )
    pools: dict[str, datapoints_mod.DatapointIndex] = {}
    if with_pools:
        for label, rel in spec.data.pools.items():
            path = Path(rel)
            if not path.is_absolute():
                path = paths.REPO_ROOT / path
            pools[label] = datapoints_mod.DatapointIndex(path, spec.model.block_size)
    index = datapoints_mod.ConcatDatapointIndex(base, pools)
    return Prepared(spec=spec, index=index, base_index=base, hashes=hashes, seed=seed,
                    partition=part, dist=dist)


def build_model(spec: ExperimentSpec, seed: bytes, *, device: str):
    """W_0 = G_r(s): built on CPU so the initialization is device-independent."""
    adapter = registry.build_model(spec.model, device="cpu")
    adapter.init_parameters(seeds.init_generator(seed))
    adapter.to(device)
    return adapter


def _micro_slices(step_indices: np.ndarray, grad_accum_local: int, world_size: int,
                  rank: int, micro_bs: int) -> list[np.ndarray]:
    """Split one step's datapoints across (micro-step, rank) deterministically.

    The global consumption order is independent of world size: micro-step `m` of rank `r`
    always takes slot `m * world_size + r`, so a 1-GPU and a 4-GPU run of the same spec
    consume exactly the same datapoints in the same step.
    """
    expected = grad_accum_local * world_size * micro_bs
    if step_indices.size != expected:
        raise ValueError(f"step slice has {step_indices.size} datapoints, expected {expected}")
    slots = step_indices.reshape(grad_accum_local * world_size, micro_bs)
    return [slots[m * world_size + rank] for m in range(grad_accum_local)]


class Trainer:
    def __init__(self, prepared: Prepared):
        self.p = prepared
        self.spec = prepared.spec
        self.dist = prepared.dist
        self.device = self.spec.train.device
        self.device_type = (
            "cuda" if self.device.startswith("cuda")
            else "mps" if self.device.startswith("mps") else "cpu"
        )
        t = self.spec.train
        if t.grad_accum_steps % self.dist.world_size:
            raise ValueError(
                f"grad_accum_steps ({t.grad_accum_steps}) must be divisible by world size "
                f"({self.dist.world_size}) so tokens-per-step is world-size invariant"
            )
        self.grad_accum_local = t.grad_accum_steps // self.dist.world_size
        self.ctx = loss_metrics.autocast_context(self.device, t.dtype)
        self.adapter = None
        self.optimizer = None

    # -- lifecycle ---------------------------------------------------------------------
    def build(self, *, model_state: dict | None = None, optim_state: dict | None = None):
        spec = self.spec
        setup_determinism(spec, self.p.seed)
        self.adapter = build_model(spec, self.p.seed, device=self.device)
        if model_state is not None:
            self.adapter.load_state_dict(model_state)
            self.adapter.to(self.device)
        if self.dist.is_master:
            print(f"model: {spec.model.name} {self.adapter.num_params() / constants.BYTES_PER_MB:.2f}M params "
                  f"(non-embedding) on {self.device}", flush=True)
        self.optimizer = self.adapter.configure_optimizers(
            spec.train.weight_decay, spec.train.learning_rate,
            (spec.train.beta1, spec.train.beta2), self.device_type,
            verbose=self.dist.is_master,
        )
        if optim_state is not None:
            self.optimizer.load_state_dict(optim_state)
        self.scaler = torch.amp.GradScaler(self.device_type, enabled=(spec.train.dtype == "float16"))
        if spec.train.compile:
            self.adapter.module = torch.compile(self.adapter.module)
        if self.dist.ddp:
            self.adapter.wrap_ddp(self.dist.local_rank)
        return self

    # -- evaluation --------------------------------------------------------------------
    def val_loss(self) -> float:
        spec = self.spec
        n = min(spec.train.eval_datapoints, self.p.partition.val.size)
        if n == 0:
            return float("nan")
        subset = self.p.partition.val[:n]
        return loss_metrics.mean_loss(
            self.adapter, self.p.index, subset,
            micro_batch_size=spec.train.eval_micro_batch_size,
            device=self.device, dtype=spec.train.dtype,
        )

    def rng_state(self) -> dict:
        state = {"cpu": torch.get_rng_state()}
        if self.device_type == "cuda" and torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    # -- the segment loop ---------------------------------------------------------------
    def run_segments(
        self,
        transcript: Transcript,
        *,
        first_segment: int = 1,
        last_segment: int | None = None,
        segment_indices: dict[int, np.ndarray] | None = None,
        segment_steps: dict[int, int] | None = None,
        record_checkpoints: bool = True,
        keep_optim: bool = True,
        source_label: str = "trained",
    ) -> Transcript:
        """Train segments [first_segment, last_segment] and append them to `transcript`.

        `segment_indices` overrides the datapoints of specific segments -- the hook the
        data-addition and data-subtraction attacks use, without duplicating the training loop.
        `segment_steps` forces a segment's optimizer-step count, which is what distinguishes the
        two conventions a Prover could use when it secretly trains on extra data: keep the batch
        size and take more steps (the default, derived from the datapoint count), or keep the
        step count and use proportionally larger batches.
        """
        spec = self.spec
        part = self.p.partition
        last_segment = last_segment or spec.protocol.num_segments
        overrides = segment_indices or {}
        step_overrides = segment_steps or {}
        master = self.dist.is_master

        for seg in range(first_segment, last_segment + 1):
            seg_points = overrides.get(seg, part.segments[seg - 1])
            n_steps = step_overrides.get(seg) or (seg_points.size // spec.datapoints_per_step)
            if n_steps <= 0:
                raise ValueError(f"segment {seg} would take {n_steps} steps")
            dps, remainder = divmod(seg_points.size, n_steps)
            if remainder:
                raise ValueError(
                    f"segment {seg} has {seg_points.size} datapoints, not divisible into "
                    f"{n_steps} steps"
                )
            lane = spec.train.micro_batch_size * self.dist.world_size
            grad_accum_local, lane_remainder = divmod(dps, lane)
            if lane_remainder or grad_accum_local == 0:
                raise ValueError(
                    f"segment {seg}: {dps} datapoints/step is not a multiple of "
                    f"micro_batch_size x world_size ({lane})"
                )
            t_seg = time.time()
            step_base = (seg - 1) * spec.train.steps_per_segment
            last_lr, last_loss = float("nan"), float("nan")

            for local_step in range(n_steps):
                # The LR schedule is indexed by the *claimed* global step, so an attacked
                # segment with extra steps still follows the declared schedule M.
                global_step = step_base + min(local_step, spec.train.steps_per_segment - 1)
                lr = schedule.lr_for_spec(global_step, spec)
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                step_points = seg_points[local_step * dps:(local_step + 1) * dps]
                micro = _micro_slices(step_points, grad_accum_local,
                                      self.dist.world_size, self.dist.rank,
                                      spec.train.micro_batch_size)
                t_step = time.time()
                for m, idx in enumerate(micro):
                    if self.dist.ddp:
                        self.adapter.set_grad_sync(m == grad_accum_local - 1)
                    x, y = self.p.index.batch(idx, device=self.device)
                    with self.ctx:
                        loss = self.adapter.batch_loss(x, y) / grad_accum_local
                    self.scaler.scale(loss).backward()
                if spec.train.grad_clip != 0.0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), spec.train.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                last_lr = lr
                last_loss = float(loss.item()) * grad_accum_local
                if master and spec.train.log_every and (local_step % spec.train.log_every == 0):
                    mfu = self.adapter.estimate_mfu(
                        spec.datapoints_per_step, max(time.time() - t_step, 1e-9)
                    )
                    print(f"  seg {seg} step {local_step}/{n_steps} lr {lr:.3e} "
                          f"loss {last_loss:.4f} mfu {mfu * 100:.2f}%", flush=True)

            if record_checkpoints and master:
                vl = self.val_loss()
                transcript.add_checkpoint(
                    seg,
                    step=step_base + n_steps,
                    segment=seg,
                    model_state=self.adapter.state_dict(),
                    optim_state=self.optimizer.state_dict() if keep_optim else None,
                    rng_state=self.rng_state(),
                    metrics={
                        "train_loss_last": last_loss,
                        "val_loss": vl,
                        "lr_last": last_lr,
                        "steps": n_steps,
                        "datapoints_per_step": dps,
                        "datapoints": int(seg_points.size),
                        "tokens": int(seg_points.size * spec.model.block_size),
                        "wall_clock_s": round(time.time() - t_seg, 3),
                    },
                    source=source_label,
                )
                print(f"[segment {seg}/{last_segment}] val_loss {vl:.4f} "
                      f"({time.time() - t_seg:.1f}s)", flush=True)
        return transcript


def train_honest(
    spec: ExperimentSpec,
    root: str | Path,
    *,
    overwrite: bool = False,
    provenance_note: str = "",
) -> Transcript:
    """Produce an honest transcript: W_0 = G_r(s) then every segment in the committed order."""
    return train_run(spec, root, overwrite=overwrite,
                     provenance={"kind": "honest", "parents": [], "note": provenance_note})


def train_run(
    spec: ExperimentSpec,
    root: str | Path,
    *,
    provenance: dict,
    overwrite: bool = False,
    order_seed: bytes | None = None,
    init_model_state: dict | None = None,
) -> Transcript:
    """Train a full transcript, optionally deviating from what the protocol would mandate.

    `order_seed` and `init_model_state` exist for the *attacker*, not the protocol: an honest
    Prover has no choice, since both W_0 and the data order are derived from s. An attacker
    building material to splice in (a "shadow" run) is free to start from another run's W_0 and
    consume a different order -- and for the interpolation attack it matters a great deal, because
    two networks that share an initialization can be linearly interpolated without crossing a loss
    barrier, while two independently initialized ones cannot.
    """
    dist = init_distributed()
    p = prepare(spec, dist=dist, order_seed=order_seed)
    trainer = Trainer(p).build(model_state=init_model_state)

    transcript = Transcript.create(
        root,
        spec_dict=spec.to_dict(),
        summary=spec.summary(),
        seed_info=p.seed_info,
        data_info=datapoints_mod.describe(p.base_index, p.partition),
        param_order=trainer.adapter.param_order(),
        provenance=provenance,
        exist_ok=overwrite,
    )
    if dist.is_master:
        transcript.save_array("order.npy", p.partition.order)
        transcript.add_checkpoint(
            0, step=0, segment=None,
            model_state=trainer.adapter.state_dict(),
            optim_state=trainer.optimizer.state_dict(),
            rng_state=trainer.rng_state(),
            metrics={"val_loss": trainer.val_loss(),
                     "note": "W_0 = G_r(s)" if init_model_state is None else "W_0 copied"},
            source="G_r(s)" if init_model_state is None else "inherited",
        )
    trainer.run_segments(transcript)
    return transcript


def reexecute_segment(
    spec: ExperimentSpec,
    source: Transcript,
    segment: int,
    *,
    segment_indices: np.ndarray | None = None,
    segment_steps: int | None = None,
    hw_noise_replicate: int | None = None,
    with_pools: bool = False,
) -> torch.Tensor:
    """W_hat_i = R(W_{i-1}, Pi_i, c; M): re-run one segment and return its flat weights.

    This is Appendix A step 6 (the Verifier's retraining check) and also the machinery the
    data-addition / data-subtraction attacks use to produce a dishonest W_i.

    `with_pools` must be True only when `segment_indices` addresses an undisclosed pool, i.e.
    when the *Prover* is cheating. A Verifier re-executes the claimed Pi_i and therefore never
    needs the pools -- indeed it does not know they exist.
    """
    import dataclasses

    if hw_noise_replicate is not None:
        spec = dataclasses.replace(
            spec, train=dataclasses.replace(spec.train, hw_noise_replicate=hw_noise_replicate)
        )
    p = prepare(spec, with_pools=with_pools)
    trainer = Trainer(p).build(
        model_state=source.load_model_state(segment - 1),
        optim_state=source.load_optim_state(segment - 1),
    )
    overrides = {segment: segment_indices} if segment_indices is not None else None
    step_overrides = {segment: segment_steps} if segment_steps is not None else None
    trainer.run_segments(
        source, first_segment=segment, last_segment=segment,
        segment_indices=overrides, segment_steps=step_overrides,
        record_checkpoints=False,
    )
    return trainer.adapter.flat_param_vector()
