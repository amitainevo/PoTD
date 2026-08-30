"""Appendix A -- the combined verification protocol, assembled from the phase 1-3 checks.

A Verifier receives one transcript T = {D, M, W} and decides accept/reject by running the seven
steps of Appendix A, spending -- and here *measuring* -- a small fraction of the Prover's training
compute (Appendix A.1). This module is the Verifier: it works only from recomputed quantities, the
loss grid, weight vectors and the *claimed* spec.

  **It never reads `transcript.provenance`.** That is ground truth the evaluation harness has and a
  Verifier does not. The mapping "which check caught which attack" therefore lives in the experiment
  and the claim tests, never here.

The seven steps (`docs/paper/06-combined-protocol.md`):

  1. final weights          the checkpoint sequence terminates at W_m = W*, and hashes clean
  2. recompute              s(D, s_rand) -> Pi = G_p(s), D_v  (via trainer.prepare)
  3. verify init            W_0 = G_r(s)
  4. flag suspicious Q      4a memorization, 4b data-order, 4c lambda bound,
                            4d val-loss continuity, 4e weight displacement
  5. sample sigma segments  add sigma random segments to Q, to catch a thin systematic deviation
  6. retrain Q              W_hat_i = R(W_{i-1}, Pi_i, c; M); Eq. 1 error vs epsilon
  7. accept or reject

All of step 4 (4a/4b/4c/4d/4e) and steps 1/2/3/5/6/7 are wired live from existing code. Its whole
inference cost is O(alpha*n) -- the paper's 4*alpha*n*s/3 -- built from a single D_v grid computed
once at every checkpoint (Appendix A's "the same sample at every checkpoint"):

  * that grid also carries the step-4b data-order reference D_t -- z_i = median dM over a small
    random-training sample, the App-B median "estimated by sampling" (05-init-and-data-order.md:47),
    not a full alpha-sample-of-D matrix;
  * 4a evaluates only each segment's own Pi_i over the +-beta window (Appendix A step 4a) and splices
    that shared D_v in, so D_v is paid once rather than once per window;
  * 4b's count rides on 4a's Pi_i, and 4d's val-loss trajectory reads the same D_v. So the compute
    the Verifier is charged for is only what it itself does, each forward pass once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import constants, seeds
from . import checks as checks_mod
from . import trainer as trainer_mod
from . import cost as cost_mod
from .checks import CheckResult
from .cost import ComputeLedger
from .metrics import memorization as mem
from .transcript import Transcript


# ---------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------

@dataclass
class VerifyReport:
    """The outcome of running Appendix A on one transcript."""

    verdict: str  # "accept" | "reject"
    Q: list[int]
    results: list[CheckResult]
    reason: list[dict]  # [{segment, check}] that triggered rejection -- no attack names
    cost: ComputeLedger
    steps_run: list[str]
    steps_skipped: list[str]
    final_weights_ok: bool
    init_ok: bool
    detail: dict = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.verdict == "accept"

    def check_rows(self) -> list[dict]:
        return [r.row() for r in self.results]

    def verdict_row(self, config: str) -> dict:
        return {
            "config": config,
            "verdict": self.verdict,
            "accepted": self.accepted,
            "final_weights_ok": self.final_weights_ok,
            "init_ok": self.init_ok,
            "Q": ",".join(map(str, self.Q)),
            "reason": ";".join(f"{d.get('segment')}:{d['check']}" for d in self.reason) or "",
            "verifier_pct_of_training": self.cost.verifier_pct,
        }

    def cost_rows(self, config: str) -> list[dict]:
        return [{"config": config, **row} for row in self.cost.step_rows()]


# ---------------------------------------------------------------------------------------
# small helpers for steps 1, 3 and 5
# ---------------------------------------------------------------------------------------

def window_checkpoints(i: int, beta: int, m: int) -> list[int]:
    """The +-beta checkpoints around segment i, clipped to [0, m] (Appendix A step 4a).

    Always includes W_{i-1} and W_i (so dM at W_i is defined), and the neighbours the diagonal test
    compares W_i against. This is the whole memorization computation the Verifier does per segment.
    """
    lo = max(0, i - max(1, beta))
    hi = min(m, i + max(1, beta))
    return list(range(lo, hi + 1))


def _check_final_weights(transcript: Transcript, m: int) -> tuple[bool, dict]:
    """Step 1: the witness has W_0..W_m and every recorded hash still matches."""
    indices = sorted(r.index for r in transcript.records)
    complete = indices == list(range(0, m + 1))
    problems = transcript.verify_integrity()
    return (complete and not problems), {
        "n_checkpoints": len(indices),
        "expected": m + 1,
        "complete": complete,
        "integrity_problems": problems,
    }


def _check_initialization(prepared, transcript: Transcript) -> tuple[bool, object, dict]:
    """Step 3: W_0 == G_r(s), delegated to `checks.init_check` (App-A step 3, phase 4b).

    The recompute-and-compare logic and its tolerance (constants.INIT_ATOL) live in one place;
    `init_check` returns a per-segment verdict but the init is a whole-transcript property, so one
    result (num_segments=1) carries it. The adapter is still built here because the ledger needs its
    `flops_per_token`, which `init_check` does not expose.
    """
    result = checks_mod.init_check(prepared, transcript, num_segments=1)[0]
    ok = not result.flagged
    adapter = trainer_mod.build_model(prepared.spec, prepared.seed, device="cpu")
    return ok, adapter, {"max_abs_diff": result.detail["max_abs_diff"]}


def _sample_extra_segments(m: int, Q: list[int], sigma: int, seed: bytes) -> list[int]:
    """Step 5: sigma segments not already in Q, chosen deterministically from s.

    Deterministic (a SHAKE-derived permutation, like G_p) rather than wall-clock random, so a run
    is reproducible; the paper's requirement is only that the choice be unpredictable to the Prover,
    which a seed it cannot influence after committing D satisfies.
    """
    if sigma <= 0:
        return []
    taken = set(Q)
    available = [s for s in range(1, m + 1) if s not in taken]
    if not available:
        return []
    perm = seeds.permutation(seeds._subseed(seed, b"verifier/sigma"), len(available))
    return sorted(available[int(j)] for j in perm[: min(sigma, len(available))])


def windowed_memorization_results(
    transcript: Transcript, prepared, *, alpha: float, beta: int, p: float,
    thresholds: float | dict[str, float], m: int, device: str,
    ledger: ComputeLedger | None = None, return_pi: bool = False, val_grid=None,
):
    """Steps 4a + 4c over the +-beta window, one small grid per segment (the Verifier's own work).

    Returns the memorization-diagonal and lambda-bound results for every segment. When a `ledger` is
    given, the actual forward-pass count (window size x sampled points) is charged to step 4a; 4c
    reuses the same grid and costs nothing extra. Reused by the experiment to calibrate the lambda
    threshold on a held-out honest run.

    With `val_grid` given, each segment evaluates only Pi_i and splices D_v from `val_grid` (a single
    D_v grid built once at all checkpoints), so D_v is not re-evaluated per window -- Appendix A's
    "the same sample at every checkpoint". Only the Pi_i passes are charged (D_v is charged once, by
    the caller, where `val_grid` is built). Without it, each grid computes its own D_v (the fallback
    the calibration path uses).

    With `return_pi=True` also returns, per segment, the claimed Pi_i points' dM(., W_i) -- the count
    step 4b's data-order test needs -- lifted from this same windowed grid so the test adds no
    forward passes (it rides on 4a). Returns `(results, counted)` where `counted` is a list of
    `(segment, pi_dm)`.
    """
    results: list[CheckResult] = []
    counted: list[tuple[int, np.ndarray]] = []
    for seg in range(1, m + 1):
        window = window_checkpoints(seg, beta, m)
        grid = mem.evaluate(transcript, prepared, alpha=alpha, segments=[seg],
                            checkpoints=window, device=device, include_val=val_grid is None)
        if ledger is not None:  # charge only what was evaluated here (Pi_i, plus D_v in the fallback)
            ledger.add_inference(cost_mod.STEP_MEMORIZATION, int(grid.datapoints.size),
                                 checkpoints=int(grid.checkpoints.size))
        if val_grid is not None:
            grid = mem.combine_with_val(grid, val_grid)   # splice the shared D_v (already charged)
        results.extend(checks_mod.memorization_check(grid))                          # 4a
        results.extend(checks_mod.subtraction_bound_check(grid, p=p,                 # 4c (shares grid)
                                                          lambda_threshold=thresholds))
        if return_pi:
            pi_dm = grid.delta_memorization()[grid.column_index(seg)][grid.mask(seg)]
            counted.append((seg, np.asarray(pi_dm, dtype=np.float64)))
    return (results, counted) if return_pi else results


def _val_loss_trajectory_from_grid(ref_grid, transcript) -> list[dict]:
    """Step 4d's val-loss trajectory lifted from the step-4b reference grid's D_v rows.

    The reference grid already evaluates D_v at every checkpoint (it needs the val baseline for dM),
    and its D_v sample uses the same tag/alpha/seed as `checks.val_loss_trajectory`, so the
    trajectory is identical -- reusing it means D_v is evaluated once (charged to 4d) instead of
    twice.
    """
    val_mean = ref_grid.val_mean_loss()
    n_val = int(ref_grid.mask(mem.VAL_OWNER).sum())
    ckpt_row = {int(c): i for i, c in enumerate(ref_grid.checkpoints)}
    rows: list[dict] = []
    for rec in sorted(transcript.records, key=lambda r: r.index):
        i = ckpt_row.get(int(rec.index))
        if i is None:
            continue
        rows.append({
            "checkpoint": rec.index,
            "segment": rec.segment,
            "val_loss_recomputed": float(val_mean[i]),
            "val_loss_claimed": rec.metrics.get("val_loss"),
            "n_val_points": n_val,
        })
    return rows


# ---------------------------------------------------------------------------------------
# the protocol
# ---------------------------------------------------------------------------------------

def verify(
    transcript: Transcript,
    *,
    thresholds: float | dict[str, float] = constants.Z_THRESHOLD,
    epsilon: float | None = None,
    beta: int | None = None,
    sigma: int | None = None,
    alpha: float | None = None,
    p: float | None = None,
    n_t: int | None = None,
    replicates: tuple[int, ...] = (0,),
    device: str | None = None,
    prepared=None,
) -> VerifyReport:
    """Run Appendix A on `transcript` and return the verdict, evidence and measured cost.

    `thresholds` is the per-check outlier/lambda threshold dict (calibrated on a held-out honest run
    by the caller); `epsilon` is Eq. 1's calibrated acceptance threshold. Both fall back to the
    claimed `ProtocolSpec` / `constants` when not supplied, but a real run passes calibrated values.
    """
    spec = checks_mod.claimed_spec(transcript)
    prepared = prepared if prepared is not None else trainer_mod.prepare(spec)
    m = spec.protocol.num_segments
    alpha = spec.protocol.alpha if alpha is None else alpha
    beta = spec.protocol.beta if beta is None else beta
    sigma = spec.protocol.sigma if sigma is None else sigma
    device = device or spec.train.device
    p = (spec.protocol.p_quantiles[0] if spec.protocol.p_quantiles else constants.SUBTRACTION_P) \
        if p is None else p
    n_t = spec.protocol.n_t if n_t is None else n_t
    if epsilon is None:
        epsilon = spec.protocol.epsilon if spec.protocol.epsilon is not None else constants.EPSILON_FLOOR

    steps_run: list[str] = []
    steps_skipped: list[str] = []
    results: list[CheckResult] = []
    reason: list[dict] = []

    # -- step 1: final weights ------------------------------------------------------------
    final_ok, final_detail = _check_final_weights(transcript, m)
    steps_run.append("1")
    if not final_ok:
        reason.append({"segment": None, "check": "final_weights"})

    # -- step 2: recompute s, Pi, D_v (already in `prepared`) -----------------------------
    steps_run.append("2")

    # -- step 3: verify init, and get the model's FLOP rate for the ledger ----------------
    init_ok, adapter, init_detail = _check_initialization(prepared, transcript)
    steps_run.append("3")
    if not init_ok:
        reason.append({"segment": None, "check": "initialization"})

    ledger = ComputeLedger(train_flops_per_token=int(adapter.flops_per_token()),
                           block_size=spec.model.block_size)
    ledger.set_prover_tokens(int(spec.summary()["total_tokens"]))
    ledger.add_hashes(int(prepared.base_index.n))  # step 2 hashed all of D to recompute s

    # -- step 4: flag suspicious segments (Appendix A step 4) -----------------------------
    # One D_v grid, built once at all checkpoints, serves every step -- Appendix A's "the same
    # sample at every checkpoint". It carries the step-4b data-order reference D_t (z_i = median dM
    # over a random-training sample, "estimated by sampling", 05-init-and-data-order.md:47) and the
    # D_v that 4a's dM, 4c's lambda and 4d's val-loss trajectory all read. Each segment then only
    # evaluates its own Pi_i over the +-beta window (Appendix A step 4a), splicing this D_v in. So
    # the whole of step 4 is O(alpha*n) -- the paper's 4*alpha*n*s/3 -- with D_v paid once, not once
    # per window.
    n_ref = max(1, int(round(alpha * prepared.partition.segment_size)))
    ref_grid = mem.evaluate(transcript, prepared, alpha=alpha, segments=[],
                            train_ref=n_ref, device=device)
    ledger.add_inference(cost_mod.STEP_DATA_ORDER, n_ref,          # 4b: the D_t reference
                         checkpoints=int(ref_grid.checkpoints.size))

    mem_results, counted = windowed_memorization_results(         # 4a + 4c (D_v spliced from ref_grid)
        transcript, prepared, alpha=alpha, beta=beta, p=p, thresholds=thresholds,
        m=m, device=device, ledger=ledger, return_pi=True, val_grid=ref_grid,
    )
    results.extend(mem_results)
    steps_run.extend(["4a", "4c"])

    results.extend(checks_mod.sampled_data_order_check(           # 4b (rides on 4a's Pi_i)
        ref_grid, counted, alpha_level=constants.ORDER_TEST_ALPHA, n_t=n_t))
    steps_run.append("4b")

    trajectory = _val_loss_trajectory_from_grid(ref_grid, transcript)   # 4d: D_v from ref_grid
    if trajectory:
        ledger.add_inference(cost_mod.STEP_VAL_LOSS, int(trajectory[0]["n_val_points"]),
                             checkpoints=len(trajectory))
    results.extend(checks_mod.val_loss_continuity_check(
        trajectory, spec=prepared.spec, z_threshold=thresholds, window=constants.OUTLIER_WINDOW))
    disp_results, _ = checks_mod.displacement_check(              # 4e: weight norms, no forward pass
        transcript, spec=prepared.spec, z_threshold=thresholds, window=constants.OUTLIER_WINDOW)
    results.extend(disp_results)
    steps_run.extend(["4d", "4e"])

    # -- build Q, then step 5: add sigma random segments ----------------------------------
    Q = checks_mod.suspicious_segments(results)
    extra = _sample_extra_segments(m, Q, sigma, prepared.seed)
    Q_full = sorted(set(Q) | set(extra))
    steps_run.append("5")

    # -- step 6: retrain the flagged segments, Eq. 1 vs epsilon ---------------------------
    for seg in Q_full:
        if not transcript.has_optim_state(seg - 1):
            # The transcript pruned W_{i-1}'s optimizer state, so the segment cannot be
            # re-executed. Record it rather than crashing; a Verifier would treat an
            # unre-executable flagged segment as unresolved.
            results.append(CheckResult(
                name="segment_retraining", segment=seg, flagged=bool(seg in Q),
                statistic=float("nan"), threshold=float(epsilon),
                detail={"error": "optimizer state pruned; segment not re-executable"},
            ))
            continue
        result = checks_mod.retraining_check(transcript, seg, epsilon, spec=spec,
                                            replicates=replicates)
        results.append(result)
        passes = int(transcript.record(seg).metrics.get("datapoints", spec.datapoints_per_segment))
        ledger.add_training(cost_mod.STEP_RETRAINING, passes * len(tuple(replicates)))
    steps_run.append("6")

    # -- step 7: verdict ------------------------------------------------------------------
    for r in results:
        if r.flagged:
            reason.append({"segment": r.segment, "check": r.name})
    verdict = "reject" if (not final_ok or not init_ok or any(r.flagged for r in results)) else "accept"

    return VerifyReport(
        verdict=verdict, Q=Q_full, results=results, reason=reason, cost=ledger,
        steps_run=steps_run, steps_skipped=steps_skipped,
        final_weights_ok=final_ok, init_ok=init_ok,
        detail={"final_weights": final_detail, "initialization": init_detail,
                "epsilon": epsilon, "alpha": alpha, "beta": beta, "sigma": sigma,
                "sigma_segments": extra, "flagged_before_sigma": Q},
    )
