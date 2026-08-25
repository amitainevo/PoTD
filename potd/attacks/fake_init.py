"""The initialization-spoofing attack (paper Section 4.3, tested by Appendix-A step 3).

Section 4.3 derives the initialization from the dataset itself: W_0 = G_r(s) with
s = H(H(d_1)...H(d_a).s_rand). An honest Prover therefore cannot choose W_0 -- it is fixed by D and
the (committed) s_rand. Appendix D argues a Prover cannot even find a dataset whose derived G_r(s)
matches a *chosen* initialization; this reproduction **cites** that hardness argument and does not
re-derive it. The Verifier's defense is simply to recompute G_r(s) and compare (App-A step 3,
`checks.init_check`).

This attack builds the transcript a spoofing Prover would present: the honestly-trained checkpoints
W_1..W_m are kept verbatim (so the run looks internally plausible), but checkpoint 0 -- the claimed
W_0 -- is **not** G_r(s). Two kinds (PLAN.md Section 4b):

  perturbed     W_0' = G_r(s) + delta * N(0,1), a favorable initialization a hair off the certified
                one. Swept over delta so the detection boundary against the comparison tolerance is
                measured (how small a perturbation still slips under atol).
  foreign_init  W_0' = G_r(s_foreign), the initialization another run (a different s_rand on the same
                D) would have used -- the paper's "another run's init". Wholesale wrong, avalanche
                away from the certified W_0.

Both keep the honest s_rand (and claimed D), so the Verifier recomputes G_r(s(D, s_rand)) and the
mismatch is caught at step 3 in isolation -- the data order is untouched, so this does not also trip
the Appendix-B test (phase 4a). Mirrors `attacks/reorder.py` / `attacks/data_subtraction.py`: the
spoofed W_0 is recomputed by a pure, deterministic helper (`spoofed_init`) that reads no provenance,
so the attack and any analysis always agree.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .. import registry
from .. import seeds
from ..constants import (
    DEFAULT_FOREIGN_S_RAND,
    INIT_PERTURBATION_DELTAS,  # noqa: F401 -- re-exported for experiments/init_spoof.py defaults
    INIT_SPOOF_KINDS,
)
from ..transcript import Transcript

# Domain-separation tag for the perturbation RNG (not a tunable; keeps the noise draw independent of
# every other seeded stream). The spoofing arms, their swept deltas and the foreign s_rand live in
# potd/constants.py; INIT_SPOOF_KINDS / DEFAULT_FOREIGN_S_RAND are imported above and used below, and
# INIT_PERTURBATION_DELTAS is re-exported so callers can reach it via this module too.
_NOISE_TAG = b"attack/fake_init/perturbation"


# --------------------------------------------------------------------------------------------------
# the spoofed initialization (pure, deterministic -- reads no provenance)
# --------------------------------------------------------------------------------------------------

def spoofed_init(
    prepared, *, kind: str, delta: float = 0.0,
    foreign_s_rand: int = DEFAULT_FOREIGN_S_RAND, noise_seed: int = 0,
) -> dict:
    """The spoofed W_0 as a model state dict, recomputed from `prepared` alone.

    Pure and deterministic in (prepared, kind, delta, foreign_s_rand, noise_seed): the attack writes
    it to disk and a test can recompute the identical tensors without reading the transcript, exactly
    like `data_subtraction.subtraction_drop`. Only the parameters named in `param_order` are
    perturbed (the ones the Verifier's `weights_vector` reads); buffers are left as G_r(s) built them.
    """
    if kind not in INIT_SPOOF_KINDS:
        raise ValueError(f"kind must be one of {INIT_SPOOF_KINDS}, got {kind!r}")
    spec = prepared.spec

    if kind == "foreign_init":
        foreign_seed = seeds.seed_from_dataset(
            np.ascontiguousarray(prepared.hashes, dtype=np.uint8), int(foreign_s_rand)
        )
        adapter = registry.build_model(spec.model, device="cpu")
        adapter.init_parameters(seeds.init_generator(foreign_seed))
        return adapter.state_dict()

    # perturbed: G_r(s) plus a deterministic Gaussian nudge of scale delta.
    adapter = registry.build_model(spec.model, device="cpu")
    adapter.init_parameters(seeds.init_generator(prepared.seed))          # W_0 = G_r(s)
    state = adapter.state_dict()
    g = seeds.generator(prepared.seed, _NOISE_TAG + b"/%d" % int(noise_seed))
    with torch.no_grad():
        for name in adapter.param_order():
            t = state[name]
            noise = torch.randn(t.shape, generator=g, dtype=torch.float32).to(t.dtype)
            state[name] = t + float(delta) * noise
    return state


# --------------------------------------------------------------------------------------------------
# building the attacked transcript (honest tail, spoofed W_0)
# --------------------------------------------------------------------------------------------------

def fake_init(
    honest: Transcript,
    prepared,
    root: str | Path,
    *,
    kind: str,
    delta: float = 0.0,
    foreign_s_rand: int = DEFAULT_FOREIGN_S_RAND,
    noise_seed: int = 0,
    overwrite: bool = False,
) -> Transcript:
    """Build a transcript claiming a W_0 != G_r(s): `honest`'s tail with checkpoint 0 replaced.

    W_1..W_m are copied verbatim from the honest run (the attack does not retrain -- the init check
    inspects only checkpoint 0), and the honest s_rand / claimed D are kept, so the Verifier
    recomputes the certified G_r(s) and step 3 is the isolating detector. Optimizer states are not
    copied: an init-spoof transcript is never re-executed.
    """
    if kind not in INIT_SPOOF_KINDS:
        raise ValueError(f"kind must be one of {INIT_SPOOF_KINDS}, got {kind!r}")
    m = prepared.spec.protocol.num_segments
    n_ckpts = 1 + m
    if honest.num_checkpoints != n_ckpts:
        raise ValueError(
            f"honest transcript has {honest.num_checkpoints} checkpoints, expected {n_ckpts}"
        )

    attacked = Transcript.create(
        root,
        spec_dict=honest.manifest["spec"],
        summary=honest.manifest["summary"],
        seed_info=honest.manifest["seed"],
        data_info=honest.manifest["data"],
        param_order=honest.param_order,
        provenance={
            "kind": "init_spoof",
            "init_kind": kind,
            "delta": float(delta),
            "foreign_s_rand": int(foreign_s_rand),
            "noise_seed": int(noise_seed),
            "parents": [str(honest.root)],
            "note": (
                f"claimed W_0 != G_r(s) ({kind}); the initialization misreports the certified seed, "
                f"so every segment's checkpoint descends from an uncertified start"
            ),
        },
        exist_ok=overwrite,
    )

    spoof_state = spoofed_init(prepared, kind=kind, delta=delta,
                               foreign_s_rand=foreign_s_rand, noise_seed=noise_seed)
    attacked.add_checkpoint(
        0, step=0, segment=None, model_state=spoof_state,
        metrics={"note": f"spoofed W_0 ({kind})"}, source=f"spoofed:{kind}",
    )
    for i in range(1, n_ckpts):
        attacked.copy_checkpoint_from(honest, src_index=i, dst_index=i, include_optim=False,
                                      source=f"honest:ckpt_{i:03d} (init_spoof: W_0 replaced)")
    return attacked


# --------------------------------------------------------------------------------------------------
# test-only accessors (read provenance -- never call from a check)
# --------------------------------------------------------------------------------------------------

def spoof_kind_of(attacked: Transcript) -> str:
    """The init-spoof kind. Reads provenance, so test-only."""
    return str(attacked.provenance["init_kind"])
