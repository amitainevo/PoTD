"""Analysis: detection probability vs the Verifier's sampling fraction alpha (protocol.alpha).

This is NOT a phase and NOT a new detection method -- it is a *measurement* of our own runs (the
same category as the confusion tables / union verdicts, deviation D7), sweeping the paper's own cost
knob alpha (App G.3) to read how each Section-4.x defense's probability of catching an attack grows
with it. Every number comes from our CSVs; nothing is taken from the article.

alpha is the fraction of each segment (and of D_v) the Verifier computes losses on. The cheap,
inference-only checks -- the memorization diagonal (4a), the lambda subtraction bound (4c), the
Appendix-B data-order test (4b) and the val-loss checks (4d) -- all read an alpha-sample of the
`LossGrid`, so their statistical power grows with alpha. The weight-displacement check (4e), the
step-3 init check and segment retraining (step 6) read *full weights*, so they are alpha-independent
(flat reference lines; retraining is the recall~1 backstop for the two attacks that re-execution can
catch).

The design crux (see metrics/memorization.py and metrics/data_order.py): every alpha-dependent
statistic is a pure function of the grid's rows, so we compute ONE full grid (alpha=1) per transcript
and *sub-sample its rows* for each alpha -- no per-alpha model forward pass. Detection probability at
(scenario, check, alpha) is a mean of Bernoulli detections over S training seeds x R random
alpha-subsamples; thresholds are recalibrated at each alpha from a held-out run B subsampled at the
SAME alpha. Both false negatives (recall on the attacked segments) and false positives (the honest
run's flag rate) are reported -- the non-negotiable.

Three scenarios, each a defense family against the attack it catches:
  subtraction    lambda bound + memorization + val-loss, vs a kappa-subtraction on the middle segment
  reorder        the App-B data-order test, vs a random-permutation claim (regroups the honest grid)
  interpolation  the memorization diagonal, vs a shared-init interpolation (the Figure-5 regime)

Memory hygiene (the run is sequential, local CPU): every seed's transcripts are written to *fixed
reused paths* and overwritten by the next seed (disk peaks at one seed's footprint); heavy objects
are freed with gc.collect() each iteration; detection is accumulated as running (success, total)
counts (never a growing list of raw trials, so RAM is O(scenarios x checks x alphas)); and the
aggregate CSVs are re-checkpointed to disk after every seed. A per-step `resources` ledger records
timing, peak RSS, FLOPs and a nominal cost for each run/step.

Tables produced:
  detection_power   long form: (scenario, arm, check, alpha, n_t, detection_prob, ci_lo, ci_hi,
                    fpr, n_trials, alpha_independent) -- the per-defense curves + FPR
  detection_joint   per (scenario, alpha): joint_prob (union of the scenario's cheap checks),
                    joint_fpr, and backstop_recall (segment retraining, alpha-independent)
  resources         per (seed, scenario, step): seconds, peak_rss_mb, rss_now_mb, flops, tokens,
                    cost_usd -- the documented timing/memory/compute/cost breakdown
"""

from __future__ import annotations

import dataclasses
import gc
import math
import resource
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .. import checks as checks_mod
from .. import constants
from .. import datapoints as datapoints_mod
from .. import evaluation
from .. import registry
from .. import report
from .. import seeds
from .. import trainer as trainer_mod
from ..attacks import data_subtraction as sub_attack
from ..attacks import interpolate as interp_attack
from ..attacks import reorder as reorder_attack
from ..metrics import data_order
from ..metrics import memorization as mem
from ..transcript import Transcript

from ..constants import HOLDOUT_RUN as HOLDOUT
from ..constants import HONEST_RUN as HONEST
from ..constants import INFERENCE_FLOP_FRACTION
from ..experiments.data_addition import paper_positions

WINDOW = constants.OUTLIER_WINDOW
MARGIN = constants.THRESHOLD_MARGIN

# Which cheap, alpha-dependent checks are shown (and unioned into the joint) per scenario. The
# blind ones are kept deliberately so the figure shows the whole defense comparison: for reorder
# only `data_order` fires, and memorization/val-loss (correctly) sit near zero -- finding F13.
PRESENT_CHECKS = {
    "subtraction": ("subtraction_bound", "memorization_diagonal",
                    "val_loss_continuity", "val_loss_monotonicity"),
    "interpolation": ("memorization_diagonal", "val_loss_continuity", "val_loss_monotonicity"),
    "reorder": ("data_order", "memorization_diagonal",
                "val_loss_continuity", "val_loss_monotonicity"),
}
# Reference checks read full weights, so they are alpha-independent -- drawn as flat dashed lines.
# `segment_retraining` is the step-6 backstop, meaningful only where re-execution of the CLAIMED
# segment diverges (subtraction, interpolation); for reorder the claim is not encoded in the
# manifest, so re-execution is n/a (App-B is the inference-only detector, phase 4a).
BACKSTOP_SCENARIOS = ("subtraction", "interpolation")


# ---------------------------------------------------------------------------------------
# resource ledger: timing, memory, compute, cost -- one row per run/step
# ---------------------------------------------------------------------------------------

def _peak_rss_mb() -> float:
    """Process high-water RSS in MiB (ru_maxrss is bytes on macOS, KiB on Linux)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024


try:  # optional: current (not just peak) RSS, so a successful free shows up as a drop
    import psutil as _psutil

    _PROC = _psutil.Process()

    def _rss_now_mb() -> float:
        return _PROC.memory_info().rss / (1024 * 1024)
except Exception:  # pragma: no cover - psutil is not a hard dependency
    def _rss_now_mb() -> float:
        return float("nan")


@dataclass
class _ResourceLedger:
    """Appends one row per timed step; the whole ledger becomes `resources.csv`."""

    cost_per_hour: float = constants.DETECTION_COST_USD_PER_HOUR
    rows: list[dict] = field(default_factory=list)

    def record(self, *, seed: int, scenario: str, step: str, seconds: float,
               flops: float = 0.0, tokens: int = 0, note: str = "") -> None:
        self.rows.append({
            "seed": int(seed), "scenario": scenario, "step": step,
            "seconds": round(float(seconds), 4),
            "peak_rss_mb": round(_peak_rss_mb(), 1),
            "rss_now_mb": round(_rss_now_mb(), 1),
            "flops": float(flops), "tokens": int(tokens),
            "cost_usd": round(seconds * self.cost_per_hour / 3600.0, 8),
            "note": note,
        })


class _Timer:
    """`with _Timer() as t: ...` then read `t.seconds`."""

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._t0
        return False


# ---------------------------------------------------------------------------------------
# statistics helpers
# ---------------------------------------------------------------------------------------

def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """(point estimate, lower, upper) Wilson score interval for k successes in n Bernoulli trials."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def _val_trajectory_from_grid(grid: mem.LossGrid) -> list[dict]:
    """Rebuild `checks.val_loss_trajectory`'s output from the grid's D_v rows -- no forward pass.

    Checkpoint i closes segment i (i >= 1); checkpoint 0 is the init (segment None). The mean over
    the sampled D_v rows at each checkpoint is exactly the recomputed validation loss the continuity
    / monotonicity checks consume.
    """
    val_mask = grid.mask(mem.VAL_OWNER)
    n_val = int(val_mask.sum())
    rows: list[dict] = []
    for c, ckpt in enumerate(grid.checkpoints):
        ckpt = int(ckpt)
        rows.append({
            "checkpoint": ckpt,
            "segment": (ckpt if ckpt >= 1 else None),
            "val_loss_recomputed": float(grid.losses[c, val_mask].mean()) if n_val else float("nan"),
            "n_val_points": n_val,
        })
    return rows


def _subsample_grid(grid: mem.LossGrid, alpha: float, seed: bytes, replicate: int) -> mem.LossGrid:
    """A reduced LossGrid keeping a deterministic round(alpha*count) rows of each owner.

    Rows (datapoints) are sampled with `datapoints.sample_subset` under a per-(alpha, replicate,
    owner) tag, so the draw is a pure function of the seed (no wall-clock RNG). Checkpoints are never
    sub-sampled, so `delta_memorization`'s contiguity is preserved. This is the same economy the
    Appendix-B n_t sweep uses (metrics/data_order.py): one full grid, many sub-samples, no re-eval.
    """
    if alpha >= 1.0:
        return grid
    alpha_token = int(round(alpha * 1_000_000))
    keep = np.zeros(grid.datapoints.size, dtype=bool)
    for owner in np.unique(grid.owner):
        pos = np.flatnonzero(grid.owner == owner)
        ids = grid.datapoints[pos]
        tag = b"analysis/detect/a%d/r%d/o%d" % (alpha_token, int(replicate), int(owner))
        chosen = datapoints_mod.sample_subset(ids, alpha, seed, tag=tag)
        keep[pos[np.isin(ids, chosen)]] = True
    return mem.LossGrid(
        checkpoints=grid.checkpoints, datapoints=grid.datapoints[keep],
        owner=grid.owner[keep], losses=grid.losses[:, keep], alpha=alpha,
    )


def _calibrate_from_grid(reduced_b: mem.LossGrid, spec_b) -> tuple[dict, float | None]:
    """Held-out thresholds at this alpha: z for val-loss continuity (Z_FLOOR), the monotonicity
    tolerance, and the lambda cut-off (LAMBDA_FLOOR) -- the exact rule in experiments/subtraction.py.
    """
    traj = _val_trajectory_from_grid(reduced_b)
    val_ref = checks_mod.val_loss_continuity_check(
        traj, spec=spec_b, z_threshold=float("inf"), window=WINDOW)
    thresholds = checks_mod.calibrate_thresholds(val_ref, margin=MARGIN, floor=constants.Z_FLOOR)
    mono_tol = checks_mod.calibrate_monotonicity_tolerance(traj, spec_b, margin=MARGIN)
    lam_ref = checks_mod.subtraction_bound_check(
        reduced_b, p=constants.SUBTRACTION_P, lambda_threshold=float("inf"))
    thresholds.update(checks_mod.calibrate_thresholds(
        lam_ref, margin=MARGIN, floor=constants.LAMBDA_FLOOR))
    return thresholds, mono_tol


def _swept_flags(grid: mem.LossGrid, spec, thresholds: dict, mono_tol: float | None, *,
                 assignment=None, run_data_order: bool = False) -> dict[str, dict[int, bool]]:
    """Run the cheap alpha-dependent checks on one reduced grid -> {check_name: {segment: flagged}}."""
    out: dict[str, dict[int, bool]] = {}

    def _collect(results):
        for r in results:
            if r.segment is not None:
                out.setdefault(r.name, {})[int(r.segment)] = bool(r.flagged)

    _collect(checks_mod.memorization_check(grid))
    _collect(checks_mod.subtraction_bound_check(
        grid, p=constants.SUBTRACTION_P, lambda_threshold=thresholds))
    traj = _val_trajectory_from_grid(grid)
    _collect(checks_mod.val_loss_continuity_check(
        traj, spec=spec, z_threshold=thresholds, window=WINDOW))
    if mono_tol is not None:
        _collect(checks_mod.val_loss_monotonicity_check(traj, spec=spec, tolerance=mono_tol))
    if run_data_order and assignment is not None:
        _collect(checks_mod.data_order_check(
            grid, assignment, alpha_level=constants.ORDER_TEST_ALPHA, n_t=None))
    return out


# ---------------------------------------------------------------------------------------
# FLOP accounting (reuses the cost.py rate: PaLM per-token FLOPs, inference = 1/3 of training)
# ---------------------------------------------------------------------------------------

def _train_cost(spec, fpt: float, block: int) -> tuple[float, int]:
    passes = spec.max_steps * spec.datapoints_per_step
    return passes * block * fpt, passes * block


def _segment_cost(spec, fpt: float, block: int) -> float:
    passes = spec.train.steps_per_segment * spec.datapoints_per_step
    return passes * block * fpt


def _grid_cost(grid: mem.LossGrid, fpt: float, block: int) -> float:
    passes = int(grid.datapoints.size) * int(grid.checkpoints.size)
    return passes * block * fpt * INFERENCE_FLOP_FRACTION


def _attacked_grid_from(grid_a: mem.LossGrid, attacked: Transcript, prepared,
                        differing: list[int], fpt: float, block: int) -> tuple[mem.LossGrid, float]:
    """Reuse grid_A for the checkpoints the attack left untouched; recompute only the columns it
    changed. The attacked transcripts differ from A at only a few checkpoints (subtraction: the one
    attacked segment under retrain_forward=False; interpolation: branch_after+1..m), so a full grid
    would recompute up to 18 identical columns. Both grids sample the same datapoints in the same
    order (same `prepared`, alpha=1), so a column splice is exact; falls back to a full grid if not.
    """
    if not differing:                                        # reorder keeps honest weights entirely
        return grid_a, 0.0
    partial = mem.evaluate(attacked, prepared, alpha=1.0, checkpoints=sorted(differing))
    if not np.array_equal(grid_a.datapoints, partial.datapoints):   # ordering guard
        full = mem.evaluate(attacked, prepared, alpha=1.0)
        return full, _grid_cost(full, fpt, block)
    losses = grid_a.losses.copy()
    for ckpt in differing:
        losses[grid_a.column_index(ckpt)] = partial.losses[partial.column_index(ckpt)]
    grid = mem.LossGrid(checkpoints=grid_a.checkpoints, datapoints=grid_a.datapoints,
                        owner=grid_a.owner, losses=losses, alpha=1.0)
    return grid, _grid_cost(partial, fpt, block)


# ---------------------------------------------------------------------------------------
# table assembly
# ---------------------------------------------------------------------------------------

def _build_tables(rec, fpr, jrec, jfpr, indep_rec, indep_fpr, *, alphas, k, scenarios,
                  arm_of: dict[str, str], ledger: _ResourceLedger) -> dict[str, list[dict]]:
    power_rows: list[dict] = []
    for scenario in scenarios:
        arm = arm_of[scenario]
        for check in PRESENT_CHECKS[scenario]:
            for ai, alpha in enumerate(alphas):
                rk, rn = rec[(scenario, check, ai)]
                fk, fn = fpr[(scenario, check, ai)]
                prob, lo, hi = _wilson(rk, rn)
                power_rows.append({
                    "scenario": scenario, "arm": arm, "check": check,
                    "alpha": float(alpha), "n_t": int(round(alpha * k)),
                    "detection_prob": prob, "ci_lo": lo, "ci_hi": hi,
                    "fpr": (fk / fn if fn else float("nan")),
                    "n_trials": rn, "alpha_independent": False,
                })
        # alpha-independent reference checks: one value, replicated across every alpha as a flat line
        for check in ("weight_displacement", "segment_retraining"):
            rk, rn = indep_rec[(scenario, check)]
            fk, fn = indep_fpr[(scenario, check)]
            if rn == 0:
                continue
            prob, lo, hi = _wilson(rk, rn)
            fprate = (fk / fn if fn else float("nan"))
            for alpha in alphas:
                power_rows.append({
                    "scenario": scenario, "arm": arm, "check": check,
                    "alpha": float(alpha), "n_t": int(round(alpha * k)),
                    "detection_prob": prob, "ci_lo": lo, "ci_hi": hi,
                    "fpr": fprate, "n_trials": rn, "alpha_independent": True,
                })

    joint_rows: list[dict] = []
    for scenario in scenarios:
        bk, bn = indep_rec[(scenario, "segment_retraining")]
        backstop = (bk / bn if bn else float("nan"))
        for ai, alpha in enumerate(alphas):
            jk, jn = jrec[(scenario, ai)]
            fk, fn = jfpr[(scenario, ai)]
            prob, lo, hi = _wilson(jk, jn)
            joint_rows.append({
                "scenario": scenario, "arm": arm_of[scenario], "alpha": float(alpha),
                "n_t": int(round(alpha * k)), "joint_prob": prob, "ci_lo": lo, "ci_hi": hi,
                "joint_fpr": (fk / fn if fn else float("nan")),
                "backstop_recall": backstop, "n_trials": jn,
            })

    return {"detection_power": power_rows, "detection_joint": joint_rows,
            "resources": list(ledger.rows)}


# ---------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------

def run(
    spec,
    workdir: str | Path,
    *,
    seeds_count: int = constants.DETECTION_SEEDS,
    subsamples: int = constants.DETECTION_SUBSAMPLES,
    alphas: tuple[float, ...] = constants.DETECTION_ALPHAS,
    scenarios: tuple[str, ...] = constants.DETECTION_SCENARIOS,
    kappa: float = constants.DETECTION_KAPPA,
    reorder_kind: str = constants.DETECTION_REORDER_KIND,
    interp_variant: str = constants.DETECTION_INTERP_VARIANT,
    backstop: bool = True,
    keep_transcripts: bool = False,
    result_dir: str | Path | None = None,
    reuse: bool = False,   # accepted for CLI uniformity; each seed overwrites its own paths
) -> dict:
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    m = spec.protocol.num_segments
    k = spec.datapoints_per_segment
    positions = paper_positions(m)
    mid = positions[len(positions) // 2]
    branch = max(1, round(m * 5 / 18))
    honest_segs = list(range(1, m + 1))                 # run A is fully honest -> the FP control
    arm_of = {"subtraction": f"kappa{int(round(kappa * 100))}",
              "reorder": reorder_kind, "interpolation": interp_variant}

    if interp_variant != "shared_init" and "interpolation" in scenarios:
        raise ValueError("only the shared_init interpolation variant is supported here")

    # the model's per-token FLOP rate, for the compute column (built once, then freed)
    _adapter = registry.build_model(spec.model, device="cpu")
    fpt = float(_adapter.flops_per_token())
    block = int(spec.model.block_size)
    del _adapter

    ledger = _ResourceLedger()
    rec = defaultdict(lambda: [0, 0])
    fpr = defaultdict(lambda: [0, 0])
    jrec = defaultdict(lambda: [0, 0])
    jfpr = defaultdict(lambda: [0, 0])
    indep_rec = defaultdict(lambda: [0, 0])
    indep_fpr = defaultdict(lambda: [0, 0])
    # Strict determinism at test tier makes honest re-execution bit-exact, so epsilon collapses to
    # the floor (caveat C3); we take that directly rather than paying for a calibration re-execution.
    epsilon = checks_mod.calibrate_epsilon([])

    train_flops, train_tokens = _train_cost(spec, fpt, block)
    seg_flops = _segment_cost(spec, fpt, block)

    for seed in range(seeds_count):
        spec_a = dataclasses.replace(
            spec, run_id=HONEST,
            protocol=dataclasses.replace(spec.protocol, s_rand=seed)).validate()
        spec_b = dataclasses.replace(
            spec, run_id=HOLDOUT,
            protocol=dataclasses.replace(spec.protocol, s_rand=seed + seeds_count)).validate()

        # -- train A, held-out B, and (if interpolation is asked for) the shared-init shadow --
        with _Timer() as t:
            A = trainer_mod.train_honest(spec_a, workdir / "A", overwrite=True,
                                         provenance_note="detection-power honest A")
        ledger.record(seed=seed, scenario="-", step="train_A", seconds=t.seconds,
                      flops=train_flops, tokens=train_tokens)
        prepared_a = trainer_mod.prepare(spec_a)

        with _Timer() as t:
            B = trainer_mod.train_honest(spec_b, workdir / "B", overwrite=True,
                                         provenance_note="detection-power held-out B")
        ledger.record(seed=seed, scenario="-", step="train_B", seconds=t.seconds,
                      flops=train_flops, tokens=train_tokens)
        prepared_b = trainer_mod.prepare(spec_b)

        shadow = None
        if "interpolation" in scenarios:
            with _Timer() as t:
                shadow = trainer_mod.train_run(
                    spec_a, workdir / "shadow", overwrite=True,
                    provenance={"kind": "shadow", "parents": [str(A.root)],
                                "note": "shared-init shadow (A's W_0, a different order)"},
                    order_seed=seeds._subseed(prepared_a.seed, b"attack/shadow-order"),
                    init_model_state=A.load_model_state(0))
            ledger.record(seed=seed, scenario="-", step="train_shadow", seconds=t.seconds,
                          flops=train_flops, tokens=train_tokens)

        # -- the two shared full grids (alpha = 1) --
        with _Timer() as t:
            grid_A = mem.evaluate(A, prepared_a, alpha=1.0)
        ledger.record(seed=seed, scenario="-", step="grid_A", seconds=t.seconds,
                      flops=_grid_cost(grid_A, fpt, block))
        with _Timer() as t:
            grid_B = mem.evaluate(B, prepared_b, alpha=1.0)
        ledger.record(seed=seed, scenario="-", step="grid_B", seconds=t.seconds,
                      flops=_grid_cost(grid_B, fpt, block))

        # displacement threshold is alpha-independent: calibrate once from the full held-out B
        disp_ref, _ = checks_mod.displacement_check(
            B, spec=spec_b, z_threshold=float("inf"), window=WINDOW)
        disp_thr = checks_mod.calibrate_thresholds(disp_ref, margin=MARGIN, floor=constants.Z_FLOOR)
        disp_A, _ = checks_mod.displacement_check(A, spec=spec_a, z_threshold=disp_thr, window=WINDOW)
        disp_A_map = {int(r.segment): bool(r.flagged) for r in disp_A if r.segment is not None}

        true_assign = data_order.assignment_from_partition(prepared_a.partition)

        for scenario in scenarios:
            att = None
            if scenario == "subtraction":
                with _Timer() as t:
                    att = sub_attack.data_subtraction(
                        A, prepared_a, workdir / "attack-subtraction", segment=mid,
                        fraction=kappa, mode="resample_retained", draw_seed=0,
                        retrain_forward=False, overwrite=True)
                ledger.record(seed=seed, scenario=scenario, step="build_attack",
                              seconds=t.seconds, flops=seg_flops)
                with _Timer() as t:
                    grid_att, gflops = _attacked_grid_from(
                        grid_A, att, prepared_a, [mid], fpt, block)   # only W_mid changed
                ledger.record(seed=seed, scenario=scenario, step="grid_attacked",
                              seconds=t.seconds, flops=gflops)
                tampered = sorted(evaluation.ground_truth(att, m).tampered)
                fab_assign, run_do, primary = None, False, mid
            elif scenario == "interpolation":
                with _Timer() as t:
                    att = interp_attack.interpolate(
                        A, shadow, workdir / "attack-interpolation",
                        branch_after=branch, overwrite=True)
                ledger.record(seed=seed, scenario=scenario, step="build_attack", seconds=t.seconds)
                with _Timer() as t:
                    grid_att, gflops = _attacked_grid_from(
                        grid_A, att, prepared_a, list(range(branch + 1, m + 1)), fpt, block)
                ledger.record(seed=seed, scenario=scenario, step="grid_attacked",
                              seconds=t.seconds, flops=gflops)
                tampered = sorted(evaluation.ground_truth(att, m).tampered)
                fab_assign, run_do, primary = None, False, branch + 1
            elif scenario == "reorder":
                grid_att = grid_A                      # honest weights, regrouped by the claim
                fab_assign = reorder_attack.candidate_assignment(prepared_a, kind=reorder_kind)
                tampered, run_do, primary = list(range(1, m + 1)), True, None
            else:  # pragma: no cover
                raise ValueError(f"unknown scenario {scenario!r}")

            # -- the alpha x replicate sweep (pure NumPy after the grids; timed as one step) --
            with _Timer() as t:
                for ai, alpha in enumerate(alphas):
                    for r in range(subsamples):
                        red_b = _subsample_grid(grid_B, alpha, prepared_b.seed, r)
                        thr, mono = _calibrate_from_grid(red_b, spec_b)
                        red_att = _subsample_grid(grid_att, alpha, prepared_a.seed, r)
                        red_a = _subsample_grid(grid_A, alpha, prepared_a.seed, r)
                        aflags = _swept_flags(red_att, spec_a, thr, mono,
                                              assignment=fab_assign, run_data_order=run_do)
                        hflags = _swept_flags(red_a, spec_a, thr, mono,
                                              assignment=true_assign, run_data_order=run_do)
                        present = PRESENT_CHECKS[scenario]
                        for check in present:
                            amap, hmap = aflags.get(check, {}), hflags.get(check, {})
                            for seg in tampered:
                                cell = rec[(scenario, check, ai)]
                                cell[1] += 1
                                cell[0] += int(bool(amap.get(seg)))
                            for seg in honest_segs:
                                cell = fpr[(scenario, check, ai)]
                                cell[1] += 1
                                cell[0] += int(bool(hmap.get(seg)))
                        for seg in tampered:
                            cell = jrec[(scenario, ai)]
                            cell[1] += 1
                            cell[0] += int(any(aflags.get(c, {}).get(seg) for c in present))
                        for seg in honest_segs:
                            cell = jfpr[(scenario, ai)]
                            cell[1] += 1
                            cell[0] += int(any(hflags.get(c, {}).get(seg) for c in present))
                        del red_b, red_att, red_a
            ledger.record(seed=seed, scenario=scenario, step="alpha_sweep", seconds=t.seconds)

            # -- alpha-independent reference lines --
            disp_src = att if att is not None else A       # reorder keeps honest weights (use A)
            disp_res, _ = checks_mod.displacement_check(
                disp_src, spec=spec_a, z_threshold=disp_thr, window=WINDOW)
            disp_map = {int(r.segment): bool(r.flagged) for r in disp_res if r.segment is not None}
            for seg in tampered:
                cell = indep_rec[(scenario, "weight_displacement")]
                cell[1] += 1
                cell[0] += int(bool(disp_map.get(seg)))
            for seg in honest_segs:
                cell = indep_fpr[(scenario, "weight_displacement")]
                cell[1] += 1
                cell[0] += int(bool(disp_A_map.get(seg)))

            if backstop and scenario in BACKSTOP_SCENARIOS and att is not None:
                with _Timer() as t:
                    res = checks_mod.retraining_check(att, primary, epsilon, spec=spec_a,
                                                      replicates=(0,))
                ledger.record(seed=seed, scenario=scenario, step="backstop_retraining",
                              seconds=t.seconds, flops=seg_flops)
                cell = indep_rec[(scenario, "segment_retraining")]
                cell[1] += 1
                cell[0] += int(bool(res.flagged))
                # honest re-execution is bit-exact under strict determinism, so FPR = 0 by
                # construction (caveat C3); recorded without paying for another re-execution.
                cell = indep_fpr[(scenario, "segment_retraining")]
                cell[1] += 1

            del grid_att
            if att is not None:
                del att
            gc.collect()

        # -- free this seed's heavy allocators before the next seed overwrites its transcripts --
        del grid_A, grid_B, A, B, prepared_a, prepared_b, disp_A, disp_ref
        if shadow is not None:
            del shadow
        gc.collect()
        ledger.record(seed=seed, scenario="-", step="free", seconds=0.0)

        # -- checkpoint the aggregate CSVs after every seed (killed run still yields partial data) --
        if result_dir is not None:
            partial = _build_tables(rec, fpr, jrec, jfpr, indep_rec, indep_fpr,
                                    alphas=alphas, k=k, scenarios=scenarios,
                                    arm_of=arm_of, ledger=ledger)
            for table, rows in partial.items():
                report.write_rows(Path(result_dir) / f"{table}.csv", rows)

    tables = _build_tables(rec, fpr, jrec, jfpr, indep_rec, indep_fpr,
                           alphas=alphas, k=k, scenarios=scenarios, arm_of=arm_of, ledger=ledger)

    if not keep_transcripts:
        shutil.rmtree(workdir, ignore_errors=True)

    total_seconds = sum(r["seconds"] for r in ledger.rows)
    summary = {
        "spec": spec.summary(),
        "seeds": seeds_count,
        "subsamples": subsamples,
        "alphas": [float(a) for a in alphas],
        "scenarios": list(scenarios),
        "kappa": kappa,
        "reorder_kind": reorder_kind,
        "interp_variant": interp_variant,
        "num_segments": m,
        "datapoints_per_segment": k,
        "attacked_positions": {"subtraction": mid, "interpolation_branch_after": branch},
        "backstop": backstop,
        "epsilon": epsilon,
        # epsilon is the floor under strict determinism (caveat C3), not calibrated from
        # re-executions -- so the calibration list is empty (the CLI reports "from 0").
        "epsilon_calibration_errors": [],
        "flops_per_token": fpt,
        "total_seconds": round(total_seconds, 2),
        "total_cost_usd": round(sum(r["cost_usd"] for r in ledger.rows), 6),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "note": ("measurement of our own runs (D7 category), not a method change; alpha is the "
                 "paper's App-G.3 knob. Test tier -> curves are qualitative (real curve = GPU G8)."),
    }
    return {"tables": tables, "summary": summary}


# -- accessors used by the tests ---------------------------------------------------------

def curve(tables: dict, scenario: str, check: str) -> list[tuple[float, float]]:
    """[(alpha, detection_prob)] for one (scenario, check), ascending in alpha."""
    rows = [r for r in tables["detection_power"]
            if r["scenario"] == scenario and r["check"] == check]
    rows.sort(key=lambda r: float(r["alpha"]))
    return [(float(r["alpha"]), float(r["detection_prob"])) for r in rows]


def joint_curve(tables: dict, scenario: str) -> list[tuple[float, float]]:
    rows = [r for r in tables["detection_joint"] if r["scenario"] == scenario]
    rows.sort(key=lambda r: float(r["alpha"]))
    return [(float(r["alpha"]), float(r["joint_prob"])) for r in rows]
