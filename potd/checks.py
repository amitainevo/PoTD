"""Section 4.1 -- the existing Proof-of-Learning tools, as Verifier checks.

Three checks, cheapest first. They become Appendix A steps 4d, 4e and 6 in phase 5:

  4d  validation-loss continuity   the Verifier recomputes L(D_v, W_j) at every checkpoint
                                   and looks for a discontinuity at W_i
  4e  weight-space displacement    ||W_i - W_{i-1}||_2 as a local outlier
  6   segment re-execution         W_hat_i = R(W_{i-1}, Pi_i, c; M), then Eq. 1 against epsilon

Two rules these obey, and which the phase-5 verifier inherits:

  * **A check never reads `transcript.provenance`.** Provenance records the ground truth for our
    bookkeeping (which run a checkpoint really came from); a Verifier does not have it. Only
    tests may read it, to know the right answer.
  * **A check never trusts a claimed metric.** The Prover's reported val_loss is just a claim, so
    4d recomputes losses from the weights, on the *claimed* D_v derived from the *claimed* D.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import torch

from . import constants
from . import spec as spec_mod
from . import datapoints as datapoints_mod
from . import registry
from . import seeds
from .metrics import losses as loss_metrics
from .metrics import weights as weight_metrics
from .transcript import Transcript

@dataclass
class CheckResult:
    """One check applied to one segment (or to the transcript as a whole)."""

    name: str
    segment: int | None
    flagged: bool  # True == suspicious, i.e. this segment goes on the Verifier's list Q
    statistic: float
    threshold: float
    detail: dict = field(default_factory=dict)

    def row(self) -> dict:
        return {
            "check": self.name,
            "segment": self.segment,
            "flagged": self.flagged,
            "statistic": self.statistic,
            "threshold": self.threshold,
            **self.detail,
        }


def claimed_spec(transcript: Transcript) -> spec_mod.ExperimentSpec:
    """The hyperparameters M the Prover claims. All a Verifier has to work with."""
    return spec_mod.from_dict(transcript.manifest["spec"])


# ---------------------------------------------------------------------------------------
# 4d: validation-loss trajectory
# ---------------------------------------------------------------------------------------

def val_loss_trajectory(
    transcript: Transcript,
    prepared,
    *,
    alpha: float | None = None,
    device: str | None = None,
    n_max: int | None = None,
) -> list[dict]:
    """Recompute L(D_v, W_j) at every checkpoint, on the claimed D_v.

    Note the checkpoints are evaluated on the D_v derived from the *claimed* dataset and seed,
    not on whatever validation set each checkpoint's true origin used -- that is the whole point
    when checkpoints have been spliced in from another run.
    """
    spec = prepared.spec
    device = device or spec.train.device
    alpha = spec.protocol.alpha if alpha is None else alpha
    subset = datapoints_mod.sample_subset(
        prepared.partition.val, alpha, prepared.seed, tag=b"verifier/D_v"
    )
    if n_max is not None:
        subset = subset[:n_max]

    adapter = registry.build_model(spec.model, device="cpu")
    rows: list[dict] = []
    for rec in sorted(transcript.records, key=lambda r: r.index):
        adapter.load_state_dict(transcript.load_model_state(rec.index))
        adapter.to(device)
        vl = loss_metrics.mean_loss(
            adapter, prepared.index, subset,
            micro_batch_size=spec.train.eval_micro_batch_size,
            device=device, dtype=spec.train.dtype,
        )
        rows.append({
            "checkpoint": rec.index,
            "segment": rec.segment,
            "val_loss_recomputed": vl,
            "val_loss_claimed": rec.metrics.get("val_loss"),
            "n_val_points": int(subset.size),
        })
    return rows


def val_loss_continuity_check(
    trajectory: list[dict], *, spec: spec_mod.ExperimentSpec | None = None,
    z_threshold: float | dict[str, float] = constants.Z_THRESHOLD,
    window: int = constants.OUTLIER_WINDOW,
) -> list[CheckResult]:
    """Flag segments whose validation-loss increment is a local outlier.

    The statistic is the increment val_i - val_{i-1} rather than the level, because the level
    trends downward throughout training; an honest segment's increment sits in a narrow band
    while a discontinuity stands out from its neighbours.

    As with the displacement check, the increment is divided by the segment's mean learning rate
    when `spec` is available: how much an honest segment reduces the loss scales with its LR, so
    without normalizing, the early high-LR segments look anomalous next to the late ones.

    DEVIATION D1 (approved 2026-08-18 as primary; docs/PROGRESS.md §5b): Section 4.1 does not describe this
    normalization. Pass `spec=None` for the paper's plain increment.
    """
    from . import schedule

    vals = np.array([r["val_loss_recomputed"] for r in trajectory], dtype=np.float64)
    increments = np.full(vals.shape, np.nan)
    increments[1:] = np.diff(vals)

    mean_lrs = np.full(vals.shape, np.nan)
    if spec is not None:
        for i, row in enumerate(trajectory):
            if row["segment"] is not None:
                mean_lrs[i] = schedule.mean_lr_for_segment(spec, row["segment"])
    statistic_input = increments if spec is None else increments / mean_lrs
    scores = weight_metrics.local_outlier_scores(statistic_input, window=window)
    limit = resolve_threshold(z_threshold, "val_loss_continuity", constants.Z_THRESHOLD)

    out: list[CheckResult] = []
    for row, inc, lr, z in zip(trajectory, increments, mean_lrs, scores):
        if row["segment"] is None:
            continue
        out.append(CheckResult(
            name="val_loss_continuity",
            segment=row["segment"],
            flagged=weight_metrics.is_outlier(z, limit),
            statistic=float(abs(z)),
            threshold=limit,
            detail={"val_loss": row["val_loss_recomputed"], "val_loss_increment": float(inc),
                    "mean_lr": float(lr),
                    "increment_per_lr": float(inc / lr) if np.isfinite(lr) and lr else float("nan")},
        ))
    return out


def _increments_per_lr(trajectory: list[dict],
                       spec: spec_mod.ExperimentSpec) -> list[tuple[int, float, float]]:
    """(segment, increment, increment / mean_lr) for each segment of a trajectory."""
    from . import schedule

    vals = [r["val_loss_recomputed"] for r in trajectory]
    out: list[tuple[int, float, float]] = []
    for i, row in enumerate(trajectory):
        if row["segment"] is None or i == 0:
            continue
        inc = float(vals[i] - vals[i - 1])
        lr = schedule.mean_lr_for_segment(spec, row["segment"])
        out.append((int(row["segment"]), inc, inc / lr if lr else float("nan")))
    return out


def calibrate_monotonicity_tolerance(
    trajectory: list[dict], spec: spec_mod.ExperimentSpec, *,
    margin: float = constants.EPSILON_MARGIN,
) -> float:
    """How much an honest run's validation loss is ever seen to *rise* over one segment.

    One-sided by construction: training reduces validation loss, so a segment where it rises is
    suspicious on its face -- and unlike the continuity check, this needs no baseline transcript
    to compare against, only the declared schedule. Calibrated from a held-out honest run so the
    tolerance reflects real evaluation noise rather than a guess.
    """
    per_lr = [x[2] for x in _increments_per_lr(trajectory, spec) if np.isfinite(x[2])]
    if not per_lr:
        return float("inf")
    med = float(np.median(per_lr))
    mad = float(np.median(np.abs(np.array(per_lr) - med)))
    return max(per_lr) + margin * constants.MAD_TO_SIGMA * mad


def val_loss_monotonicity_check(
    trajectory: list[dict], *, spec: spec_mod.ExperimentSpec, tolerance: float
) -> list[CheckResult]:
    """Flag segments whose validation loss rises more than an honest run ever does.

    Complements the continuity check rather than duplicating it. Continuity is a *local* outlier
    test, so it is blind to a sustained shift affecting many consecutive checkpoints; this one has
    an absolute reference (loss should go down) and catches exactly that case.

    DEVIATION D2 (approved 2026-08-18 as primary; docs/PROGRESS.md §5b): this check has no counterpart in the
    paper. It runs only when the caller passes a `tolerance`, so omitting it restores §4.1 as
    written.
    """
    out: list[CheckResult] = []
    for segment, inc, per_lr in _increments_per_lr(trajectory, spec):
        out.append(CheckResult(
            name="val_loss_monotonicity",
            segment=segment,
            flagged=bool(np.isfinite(per_lr) and per_lr > tolerance),
            statistic=float(per_lr),
            threshold=float(tolerance),
            detail={"val_loss_increment": inc},
        ))
    return out


# ---------------------------------------------------------------------------------------
# 4a: memorization (Section 4.2)
# ---------------------------------------------------------------------------------------

def memorization_check(
    grid, *, kind: str = "delta_M", margin_threshold: float = 0.0
) -> list[CheckResult]:
    """Flag segments whose memorization does not peak at the checkpoint that closes them.

    The statistic is the margin

        dM(Pi_i, W_i) - max_{j != i} dM(Pi_i, W_j)

    which is positive exactly when the peak is where an honest transcript would put it -- the
    paper's red box -- and negative when the peak is elsewhere -- its magenta box. Using the margin
    rather than the bare hit/miss keeps a continuous confidence measure, so `margin_threshold` can
    demand clear separation rather than a coin-flip win.
    """
    from .metrics import memorization as mem

    out: list[CheckResult] = []
    for row in mem.diagonal_rows(grid, kind=kind):
        margin = row["margin"]
        flagged = bool(np.isfinite(margin) and margin < margin_threshold)
        if row["argmax_checkpoint"] is None:
            flagged = False
        out.append(CheckResult(
            name="memorization_diagonal",
            segment=row["segment"],
            flagged=flagged,
            statistic=float(margin),
            threshold=margin_threshold,
            detail={
                "argmax_checkpoint": row["argmax_checkpoint"],
                "hit": row["hit"],
                "at_expected": row["at_expected"],
                "runner_up": row["runner_up"],
                "expected_rank": row["expected_rank"],
                "kind": kind,
            },
        ))
    return out


# ---------------------------------------------------------------------------------------
# 4c: the lambda subtraction bound (Section 4.2, phase 3)
# ---------------------------------------------------------------------------------------

def subtraction_bound_check(
    grid, *, p: float = constants.SUBTRACTION_P,
    lambda_threshold: float | dict[str, float] = constants.LAMBDA_THRESHOLD,
) -> list[CheckResult]:
    """Flag segments whose lambda upper bound exceeds an honest-calibrated threshold.

    lambda(Pi_i, p, W_i) = FBQ(Pi_i, p, W_i) / FBQ(D_v, p, W_i) is an estimated upper bound on the
    fraction of segment i secretly dropped (Section 4.2, Figure 7). It is ~0 for an honestly trained
    segment and rises with the subtraction rate, so a segment whose lambda clears the honest spread
    is evidence of data subtraction. The threshold is calibrated on a held-out honest run exactly
    like the z-thresholds -- `calibrate_thresholds` groups by check name -- but with a lambda-scaled
    floor (constants.LAMBDA_FLOOR, not Z_FLOOR); `lambda_threshold` is therefore usually a per-check
    dict, and the scalar constant is only the uncalibrated fallback. Reads only the grid, never
    `transcript.provenance`.
    """
    from .metrics import memorization as mem

    limit = resolve_threshold(lambda_threshold, "subtraction_bound", constants.LAMBDA_THRESHOLD)
    out: list[CheckResult] = []
    for row in mem.lambda_bound(grid, p):
        lam = row["lambda"]
        out.append(CheckResult(
            name="subtraction_bound",
            segment=row["segment"],
            flagged=bool(np.isfinite(lam) and lam > limit),
            statistic=float(lam),
            threshold=float(limit),
            detail={"p": row["p"], "fbq_segment": row["fbq_segment"], "fbq_val": row["fbq_val"]},
        ))
    return out


# ---------------------------------------------------------------------------------------
# 4.3 / Appendix B: the data-order test (phase 4a)
# ---------------------------------------------------------------------------------------

def data_order_check(
    grid, assignment, *, alpha_level: float, n_t: int | None = None,
) -> list[CheckResult]:
    """Flag segments whose *claimed* data order does not match the weights (Appendix B).

    For each claimed segment i, the App-B statistic counts how many of the datapoints the claimed
    order puts in segment i memorize at W_i (dM above the dataset-wide median), and a one-sided
    binomial test asks whether that beats chance. The *true* order beats it decisively (small
    p-value); a fabricated order does not. So a segment is flagged when its claim **fails** to beat
    random -- p_value >= alpha_level -- i.e. the checkpoint does not look like it was produced by
    the claimed data.

    `assignment` is the claimed order (datapoint id -> claimed segment), supplied by the harness
    exactly as `prepared.partition` is for the other checks -- it is the Prover's *claim*, derived
    from the claimed D and s_rand, not `transcript.provenance` (which this check never reads). The
    grid is computed once on the transcript's weights and regrouped by the claim; no retraining.
    """
    from .metrics import data_order

    out: list[CheckResult] = []
    for row in data_order.order_statistic_rows(grid, assignment, n_t=n_t):
        if row["pooled"]:
            continue
        p = row["p_value"]
        out.append(CheckResult(
            name="data_order",
            segment=row["segment"],
            flagged=bool(np.isfinite(p) and p >= alpha_level),
            statistic=float(p),
            threshold=float(alpha_level),
            detail={"t": row["t"], "n_t": row["n_t"], "t_over_nt": row["t_over_nt"],
                    "median_over_D": row["median_over_D"]},
        ))
    return out


def sampled_data_order_check(
    ref_grid, counted, *, alpha_level: float, n_t: int | None = None,
) -> list[CheckResult]:
    """Step 4b with `z_i` **estimated by sampling** -- the Appendix-A.1 verification form.

    Identical flag semantics to `data_order_check` (deviation D10: a claim is flagged when its
    one-sided binomial p-value >= `alpha_level`), but the reference `z_i` is the median over a small
    random-training sample D_t (`ref_grid`, owner TRAIN_REF_OWNER) and the count is lifted from step
    4a's windowed grids (`counted` = per-segment claimed Pi_i dM(., W_i)), so no full all-of-D grid
    is built. See `metrics/data_order.sampled_order_statistic_rows`.
    """
    from .metrics import data_order

    out: list[CheckResult] = []
    for row in data_order.sampled_order_statistic_rows(ref_grid, counted, n_t=n_t):
        if row["pooled"]:
            continue
        p = row["p_value"]
        out.append(CheckResult(
            name="data_order",
            segment=row["segment"],
            flagged=bool(np.isfinite(p) and p >= alpha_level),
            statistic=float(p),
            threshold=float(alpha_level),
            detail={"t": row["t"], "n_t": row["n_t"], "t_over_nt": row["t_over_nt"],
                    "median_over_D": row["median_over_D"]},
        ))
    return out


# ---------------------------------------------------------------------------------------
# 4.3 / Appendix A step 3: the initialization matches the certified seed (phase 4b)
# ---------------------------------------------------------------------------------------

def init_check(
    prepared, transcript: Transcript, *,
    num_segments: int | None = None, atol: float = constants.INIT_ATOL,
) -> list[CheckResult]:
    """Appendix A step 3: the claimed W_0 must equal the certified G_r(s).

    Section 4.3 pins W_0 = G_r(s(D, s_rand)); a Prover cannot choose it (Appendix D's hardness
    argument, cited not re-derived). The Verifier recomputes G_r(s) from the *claimed* dataset seed
    -- `prepared.seed`, never the manifest's claimed `s` and never `transcript.provenance` -- and
    compares it to checkpoint 0. An honest init is bit-exact (it is built on CPU then moved to the
    device), so `atol` is a float-dust guard, not a tuned threshold.

    The init is a whole-transcript property, but the evaluation harness scores per segment, so the
    same verdict is emitted for every segment 1..m: a spoofed W_0 taints the entire run (there is no
    honest prefix -- see `evaluation.ground_truth`'s `init_spoof` branch). `max_abs_diff` is the
    statistic (comparable to `atol`); the L2 distance is recorded alongside for the figure.
    """
    adapter = registry.build_model(prepared.spec.model, device="cpu")
    adapter.init_parameters(seeds.init_generator(prepared.seed))          # W_0 = G_r(s)
    w0_derived = adapter.flat_param_vector()
    w0_claimed = transcript.weights_vector(0)
    max_abs = float((w0_derived - w0_claimed).abs().max()) if w0_derived.numel() else 0.0
    l2 = weight_metrics.l2_distance(w0_derived, w0_claimed)
    matches = bool(torch.allclose(w0_derived, w0_claimed, atol=float(atol), rtol=0.0))

    m = num_segments if num_segments is not None else transcript.num_segments
    detail = {"max_abs_diff": max_abs, "l2_distance": l2, "atol": float(atol)}
    return [
        CheckResult(
            name="init_match", segment=i, flagged=not matches,
            statistic=max_abs, threshold=float(atol), detail=dict(detail),
        )
        for i in range(1, m + 1)
    ]


# ---------------------------------------------------------------------------------------
# 4e: weight-space displacement
# ---------------------------------------------------------------------------------------

def displacement_check(
    transcript: Transcript, *, spec: spec_mod.ExperimentSpec | None = None,
    z_threshold: float | dict[str, float] = constants.Z_THRESHOLD,
    window: int = constants.OUTLIER_WINDOW,
) -> tuple[list[CheckResult], list[dict]]:
    """Flag segments whose ||W_i - W_{i-1}||_2 is a local outlier (paper Figures 4, 6).

    When `spec` is supplied the displacement is first divided by the segment's mean learning
    rate, which removes the systematic dip during LR warmup; see `schedule.mean_lr_for_segment`.

    DEVIATION D1 (approved 2026-08-18 as primary; docs/PROGRESS.md §5b): Section 4.1 describes the check on
    ||W_i - W_{i-1}|| itself. Pass `spec=None` for the paper's raw statistic.
    """
    from . import schedule

    rows = weight_metrics.segment_displacements(transcript)
    for row in rows:
        seg = row["segment"]
        if spec is None or seg is None:
            row["mean_lr"] = float("nan")
            row["displacement_per_lr"] = float("nan")
        else:
            lr = schedule.mean_lr_for_segment(spec, seg)
            row["mean_lr"] = lr
            row["displacement_per_lr"] = row["displacement"] / lr if lr else float("nan")

    key = "displacement" if spec is None else "displacement_per_lr"
    scores = weight_metrics.local_outlier_scores(
        np.array([r[key] for r in rows], dtype=np.float64), window=window
    )
    for row, z in zip(rows, scores):
        row["local_outlier_z"] = float(z)

    limit = resolve_threshold(z_threshold, "weight_displacement", constants.Z_THRESHOLD)
    out: list[CheckResult] = []
    for row in rows:
        if row["segment"] is None:
            continue
        z = row["local_outlier_z"]
        out.append(CheckResult(
            name="weight_displacement",
            segment=row["segment"],
            flagged=weight_metrics.is_outlier(z, limit),
            statistic=float(abs(z)),
            threshold=limit,
            detail={"displacement": row["displacement"], "weight_norm": row["weight_norm"],
                    "mean_lr": row["mean_lr"],
                    "displacement_per_lr": row["displacement_per_lr"]},
        ))
    return out, rows


# ---------------------------------------------------------------------------------------
# 6: segment re-execution and the epsilon threshold of Equation 1
# ---------------------------------------------------------------------------------------

def calibrate_thresholds(
    results: Iterable[CheckResult], *, margin: float = constants.THRESHOLD_MARGIN,
    floor: float = constants.Z_FLOOR,
) -> dict[str, float]:
    """Per-check outlier thresholds calibrated from an honest transcript.

    The same logic epsilon already uses: measure how large the statistic gets when nothing is
    wrong, then demand more than that. A fixed z of `constants.Z_THRESHOLD` is a guess, and the paper gives no value;
    an honest run's own spread is the only defensible reference.

    **Calibrate on a run you are not about to judge.** Fitting the threshold to the transcript
    under test would drive its false-positive count to zero by construction and measure nothing.
    The experiments calibrate on an independent honest run and then evaluate out of sample.
    """
    from collections import defaultdict

    seen: dict[str, list[float]] = defaultdict(list)
    for r in results:
        if r.segment is not None and np.isfinite(r.statistic):
            seen[r.name].append(abs(float(r.statistic)))
    return {name: max(max(vals) * margin, floor) for name, vals in seen.items() if vals}


def resolve_threshold(thresholds: float | dict[str, float], check: str, default: float) -> float:
    if isinstance(thresholds, dict):
        return float(thresholds.get(check, default))
    return float(thresholds)


def calibrate_epsilon(errors: Iterable[float], *, margin: float = constants.EPSILON_MARGIN,
                      floor: float = constants.EPSILON_FLOOR) -> float:
    """epsilon from the spread of honest re-executions ("calibrated against natural variance").

    `floor` matters in strict-determinism mode, where honest re-executions are bitwise
    identical and every honest error is exactly 0: without a floor epsilon would be 0 and the
    check would flag on floating-point dust. With a bitwise-reproducible environment, a floor
    just above zero is the correct threshold -- *any* real deviation is evidence.
    """
    vals = [e for e in errors if np.isfinite(e)]
    if not vals:
        return floor
    return max(max(vals) * margin, floor)


def reexecution_errors(
    transcript: Transcript,
    segment: int,
    *,
    spec: spec_mod.ExperimentSpec | None = None,
    segment_indices: np.ndarray | None = None,
    replicates: Iterable[int] = (0,),
) -> list[float]:
    """Eq. 1 error for one segment, once per hardware-noise replicate c ~ C."""
    from . import trainer as trainer_mod  # local import: keeps checks importable without torch init

    spec = spec or claimed_spec(transcript)
    w_reported = transcript.weights_vector(segment)
    w_prev = transcript.weights_vector(segment - 1)
    errors: list[float] = []
    for rep in replicates:
        w_hat = trainer_mod.reexecute_segment(
            spec, transcript, segment,
            segment_indices=segment_indices, hw_noise_replicate=rep,
        )
        errors.append(weight_metrics.reproduction_error(w_hat, w_reported, w_prev))
    return errors


def retraining_check(
    transcript: Transcript,
    segment: int,
    epsilon: float,
    *,
    spec: spec_mod.ExperimentSpec | None = None,
    replicates: Iterable[int] = (0,),
) -> CheckResult:
    """Appendix A step 6: re-execute segment i and compare Eq. 1's error against epsilon."""
    errors = reexecution_errors(transcript, segment, spec=spec, replicates=replicates)
    stat = float(np.median(errors))
    return CheckResult(
        name="segment_retraining",
        segment=segment,
        flagged=bool(stat > epsilon),
        statistic=stat,
        threshold=epsilon,
        detail={
            "errors": errors,
            "error_min": float(np.min(errors)),
            "error_max": float(np.max(errors)),
            "replicates": len(errors),
        },
    )


# ---------------------------------------------------------------------------------------
# assembling the cheap checks
# ---------------------------------------------------------------------------------------

def cheap_checks(
    transcript: Transcript,
    prepared,
    *,
    z_threshold: float | dict[str, float] = constants.Z_THRESHOLD,
    window: int = constants.OUTLIER_WINDOW,
    alpha: float | None = None,
    n_max: int | None = None,
    monotonicity_tolerance: float | None = None,
) -> tuple[list[CheckResult], dict[str, list[dict]]]:
    """Every inference-only Section 4.1 check, plus the raw tables behind them.

    "Cheap" in the paper's accounting: no gradient steps, only forward passes and weight norms.
    Returns (results, {"val_loss": [...], "displacement": [...]}).
    """
    trajectory = val_loss_trajectory(transcript, prepared, alpha=alpha, n_max=n_max)
    val_results = val_loss_continuity_check(
        trajectory, spec=prepared.spec, z_threshold=z_threshold, window=window
    )
    disp_results, disp_rows = displacement_check(
        transcript, spec=prepared.spec, z_threshold=z_threshold, window=window
    )
    mono_results: list[CheckResult] = []
    if monotonicity_tolerance is not None:
        mono_results = val_loss_monotonicity_check(
            trajectory, spec=prepared.spec, tolerance=monotonicity_tolerance
        )
    return (val_results + mono_results + disp_results,
            {"val_loss": trajectory, "displacement": disp_rows})


def suspicious_segments(results: Iterable[CheckResult]) -> list[int]:
    """The list Q: every segment any check flagged, in order."""
    flagged = {r.segment for r in results if r.flagged and r.segment is not None}
    return sorted(flagged)


def summarize(results: Iterable[CheckResult]) -> list[dict]:
    return [r.row() for r in results]
