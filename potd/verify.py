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

What is and is not built:

  * 4a/4b/4c/4d/4e and steps 1/2/3/5/6/7 are wired live from existing code.
  * 4a is computed *independently* over the +-beta window Appendix A step 4a prescribes (one small
    per-segment grid), not the standalone memorization experiment's full (m+1)-checkpoint matrix.
    So the compute the Verifier is charged for is only what it itself does.
  * 4b (the Appendix-B data-order binomial test) delegates to the phase-4a machinery
    (`checks.data_order_check` on a grid regrouped by the *claimed* order). It needs the median of
    dM over the whole claimed D at each closing checkpoint, which the minimal +-beta 4a grids do not
    cover, so it computes its own honest LossGrid over an alpha-sample of D at every checkpoint and
    charges those forward passes to step 4b. It is enabled by `run_4b` (the phase-5 experiment turns
    it on; a narrow re-verification aimed at another step can leave it off, when it is listed in
    `steps_skipped` and adds nothing to Q or the ledger).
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
from .metrics import data_order
from .metrics import memorization as mem
from .transcript import Transcript

DATA_ORDER_CHECK = "data_order"  # step 4b (Appendix B), wired to the phase-4a test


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
# small helpers for steps 1, 3, 5 and the 4b skeleton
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
    ledger: ComputeLedger | None = None,
) -> list[CheckResult]:
    """Steps 4a + 4c over the +-beta window, one small grid per segment (the Verifier's own work).

    Returns the memorization-diagonal and lambda-bound results for every segment. When a `ledger` is
    given, the actual forward-pass count (window size x sampled points) is charged to step 4a; 4c
    reuses the same grid and costs nothing extra. Reused by the experiment to calibrate the lambda
    threshold on a held-out honest run.
    """
    results: list[CheckResult] = []
    for seg in range(1, m + 1):
        window = window_checkpoints(seg, beta, m)
        grid = mem.evaluate(transcript, prepared, alpha=alpha, segments=[seg],
                            checkpoints=window, device=device)
        if ledger is not None:
            ledger.add_inference(cost_mod.STEP_MEMORIZATION, int(grid.datapoints.size),
                                 checkpoints=int(grid.checkpoints.size))
        results.extend(checks_mod.memorization_check(grid))                          # 4a
        results.extend(checks_mod.subtraction_bound_check(grid, p=p,                 # 4c (shares grid)
                                                          lambda_threshold=thresholds))
    return results


def data_order_results(
    transcript: Transcript, prepared, *, alpha: float, device: str,
    n_t: int | None = None, alpha_level: float = constants.ORDER_TEST_ALPHA,
    ledger: ComputeLedger | None = None, run: bool = False,
) -> list[CheckResult]:
    """Step 4b -- the Appendix-B data-order test (Section 4.3), via the phase-4a machinery.

    For each claimed segment i at its closing checkpoint W_i,

        z      = median_{d in D} dM(d, W_i)
        t(Pi?) = #{ d_j in Pi?_i : dM(d_j, W_i) > z }            ~ Binom(n_t, c) under H0

    and a segment is flagged when a one-sided binomial test *fails* to beat that null (its claimed
    points did not memorise -- p >= `alpha_level`, deviation D10). The reference `assignment` is the
    *claimed* order (`prepared.partition`, derived from the claimed D and s_rand), never
    `transcript.provenance`.

    `run=False` returns a single not-run sentinel (flagged=False, segment=None), so a re-verification
    aimed at a different step can list 4b in `steps_skipped` and leave Q untouched. `run=True`
    computes one honest LossGrid over an alpha-sample of D at every checkpoint (dM is
    ordering-independent, so no retraining and no per-order grid -- `metrics/data_order.py`), regroups
    it by the claim, and charges the grid's forward passes to step 4b. The minimal +-beta 4a grids
    cover only Pi_i and D_v, not all of D, so 4b cannot reuse them and pays for its own grid.
    """
    if not run:
        return [CheckResult(
            name=DATA_ORDER_CHECK, segment=None, flagged=False,
            statistic=float("nan"), threshold=float("nan"),
            detail={"status": "skipped", "step": "4b"},
        )]
    grid = mem.evaluate(transcript, prepared, alpha=alpha, device=device)
    if ledger is not None:
        ledger.add_inference(cost_mod.STEP_DATA_ORDER, int(grid.datapoints.size),
                             checkpoints=int(grid.checkpoints.size))
    assignment = data_order.assignment_from_partition(prepared.partition)
    return checks_mod.data_order_check(grid, assignment, alpha_level=alpha_level, n_t=n_t)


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
    run_4b: bool = False,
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

    # -- step 4a + 4c: memorization and the lambda bound, over the +-beta window ----------
    # One small grid per segment: Pi_i's alpha-sample and D_v's alpha-sample, at the window's
    # checkpoints. This is the Verifier's own minimal computation, independent of any full matrix.
    results.extend(windowed_memorization_results(
        transcript, prepared, alpha=alpha, beta=beta, p=p, thresholds=thresholds,
        m=m, device=device, ledger=ledger,
    ))
    steps_run.extend(["4a", "4c"])

    # -- step 4b: data-order test (Appendix B / Section 4.3, phase-4a machinery) -----------
    results.extend(data_order_results(
        transcript, prepared, alpha=alpha, device=device, n_t=n_t,
        ledger=ledger, run=run_4b,
    ))
    (steps_run if run_4b else steps_skipped).append("4b")

    # -- step 4d + 4e: validation-loss continuity and weight displacement -----------------
    cheap_results, cheap_raw = checks_mod.cheap_checks(
        transcript, prepared, z_threshold=thresholds,
        window=constants.OUTLIER_WINDOW, alpha=alpha,
    )
    results.extend(cheap_results)
    steps_run.extend(["4d", "4e"])
    traj = cheap_raw["val_loss"]
    if traj:  # 4d evaluated the D_v alpha-sample at every checkpoint
        ledger.add_inference(cost_mod.STEP_VAL_LOSS, int(traj[0]["n_val_points"]),
                             checkpoints=len(traj))
    # 4e is weight norms only -- no forward pass, nothing to charge.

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
