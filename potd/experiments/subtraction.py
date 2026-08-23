"""Phase 3: the Section 4.2 lambda bound against the data-subtraction attack (paper Figure 7).

A Prover claims a segment Pi_i of k datapoints but secretly trains on only a (1-kappa) fraction,
claiming all k. Every touched point is inside the declared D, so the Verifier can measure the
memorization of the *claimed* points and see the split: the dropped points were never trained, so
their dM stays at the held-out (D_v) level while the retained ones memorize. The claimed segment's
dM distribution goes bimodal, and

    lambda(Pi_i, p, W_i) = FBQ(Pi_i, p, W_i) / FBQ(D_v, p, W_i)

is an inference-only upper-bound estimate on kappa: ~0 when nothing was dropped, rising with kappa.

Tables produced:

  lambda.csv               lambda(p, kappa, mode, seed) per arm -- the headline, Figure 7
  delta_distribution.csv   per-datapoint dM at W_i, split retained / dropped / D_v (App F.4)
  memorization_matrix.csv  mean dM (and M) per (segment, checkpoint) for the honest reference
  diagonal.csv             per segment: where memorization peaks, hit/miss, margin (honest ref)
  frac_above_p50.csv       App F.2: fraction of Pi_i above the D_v median (honest ref)
  frac_below_p10.csv       App F.3: fraction of Pi_i below the D_v 10th percentile (honest ref)
  checks.csv               every check result: Section 4.1 cheap checks, retraining, lambda
  confusion*.csv           false negatives *and* false positives per check
  union_detection.csv      the protocol-level verdict per transcript

The paper subtracts from a chosen segment and sweeps kappa; here the same sweep runs at the three
positions (first, middle, last) the addition attack uses, rescaled to the tier's m. App G.3 fixes
20 random seeds -- the full 20-seed sweep is a GPU task (G8 in docs/FULL-SCALE.md); at test tier
`replicates` draw seeds suffice for the qualitative lambda-vs-kappa direction.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import constants, paths
from .. import checks as checks_mod
from .. import evaluation
from .. import trainer as trainer_mod
from ..attacks import data_subtraction as attack_mod
from ..experiments.data_addition import paper_positions
from ..metrics import memorization as mem
from ..transcript import Transcript

from ..constants import HOLDOUT_RUN as HOLDOUT
from ..constants import HONEST_RUN as HONEST


@dataclass(frozen=True)
class SubtractionConfig:
    """One arm of the experiment: a subtraction rate on a segment, under one convention."""

    segment: int
    fraction: float
    mode: str
    draw_seed: int = 0

    @property
    def label(self) -> str:
        return f"seg{self.segment}-kappa{int(round(self.fraction * 100))}-{self.mode}-d{self.draw_seed}"


def default_configs(m: int, *, kappas, modes, draws: int = 1,
                    positions=None) -> list[SubtractionConfig]:
    positions = positions or paper_positions(m)
    return [
        SubtractionConfig(segment=seg, fraction=frac, mode=mode, draw_seed=d)
        for seg in positions
        for mode in modes
        for frac in kappas
        for d in range(draws)
    ]


def infeasible_reason(spec, cfg: SubtractionConfig) -> str | None:
    """Why this arm cannot be built at this scale, or None if it can.

    Purely arithmetic. `resample_retained` refills the segment to k, so it always divides; only
    `fewer_steps` (retained datapoints -> whole steps of one micro-batch) can be infeasible.
    """
    k = spec.datapoints_per_segment
    dps = spec.datapoints_per_step
    n_drop = int(round(cfg.fraction * k))
    retained = k - n_drop
    if retained <= 0:
        return f"kappa={cfg.fraction:.0%} of k={k} drops the whole segment"
    if cfg.mode == "fewer_steps" and retained % dps:
        return (f"retained {retained} of k={k} does not divide into steps of {dps} "
                f"((1-kappa) x steps_per_segment must be a positive integer)")
    return None


def _honest(spec, root, *, reuse: bool, note: str) -> Transcript:
    if reuse and (Path(root) / paths.MANIFEST_FILE).exists():
        return Transcript.load(root)
    return trainer_mod.train_honest(spec, root, overwrite=True, provenance_note=note)


def run(
    spec,
    workdir: str | Path,
    *,
    kappas: tuple[float, ...] = constants.SUBTRACTION_FRACTIONS,
    modes: tuple[str, ...] = constants.SUBTRACTION_MODES,
    p_values: tuple[float, ...] = (0.1, 0.2),
    p_flag: float = constants.SUBTRACTION_P,
    positions: list[int] | None = None,
    alpha: float | None = None,
    kind: str = "delta_M",
    z_threshold: float = constants.Z_THRESHOLD,
    calibrate_on_holdout: bool = True,
    threshold_margin: float = constants.THRESHOLD_MARGIN,
    threshold_floor: float = constants.Z_FLOOR,
    lambda_floor: float = constants.LAMBDA_FLOOR,
    s_rand_holdout: int = 1,
    window: int = 4,
    margin_threshold: float = 0.0,
    replicates: int = 1,
    epsilon_replicates: int = 2,
    epsilon_margin: float = constants.EPSILON_MARGIN,
    retrain_forward: bool = False,
    reuse: bool = False,
) -> dict:
    workdir = Path(workdir)
    m = spec.protocol.num_segments
    alpha = spec.protocol.alpha if alpha is None else alpha
    positions = positions or paper_positions(m)

    configs = default_configs(m, kappas=kappas, modes=modes, draws=replicates, positions=positions)
    skipped: list[dict] = []
    feasible: list[SubtractionConfig] = []
    for cfg in configs:
        reason = infeasible_reason(spec, cfg)
        if reason:
            skipped.append({"config": cfg.label, "reason": reason})
        else:
            feasible.append(cfg)
    for s in skipped:
        print(f"[skipped] {s['config']}: {s['reason']}", flush=True)
    configs = feasible

    honest = _honest(spec, workdir / HONEST, reuse=reuse, note="phase-3 honest baseline")
    prepared = trainer_mod.prepare(spec)

    # -- held-out honest run B: threshold reference only, never scored ---------------------
    thresholds: float | dict[str, float] = z_threshold
    monotonicity_tolerance = None
    holdout = None
    holdout_lambda_stats: list[dict] = []
    if calibrate_on_holdout:
        spec_b = dataclasses.replace(
            spec, run_id=HOLDOUT,
            protocol=dataclasses.replace(spec.protocol, s_rand=s_rand_holdout),
        ).validate()
        holdout = _honest(spec_b, workdir / HOLDOUT, reuse=reuse,
                          note="phase-3 held-out honest run (threshold calibration only)")
        prepared_b = trainer_mod.prepare(spec_b)
        reference, reference_raw = checks_mod.cheap_checks(
            holdout, prepared_b, z_threshold=float("inf"), window=window
        )
        thresholds = checks_mod.calibrate_thresholds(
            reference, margin=threshold_margin, floor=threshold_floor
        )
        monotonicity_tolerance = checks_mod.calibrate_monotonicity_tolerance(
            reference_raw["val_loss"], spec_b, margin=threshold_margin
        )
        # lambda lives on a different scale from the z-statistics, so it is calibrated in its own
        # call with LAMBDA_FLOOR (calibrate_thresholds still groups by check name); the result is
        # merged into the same per-check dict so resolve_threshold picks it up by name.
        # The full grid over B is used: the threshold must clear the *whole* honest lambda spread
        # (a few honest segments sit well above 0), so calibrating on a handful of segments would
        # under-cover it and produce false positives on the honest run under test.
        holdout_grid = mem.evaluate(holdout, prepared_b, alpha=alpha)
        holdout_lambda = checks_mod.subtraction_bound_check(
            holdout_grid, p=p_flag, lambda_threshold=float("inf")
        )
        holdout_lambda_stats = [r.row() for r in holdout_lambda]
        thresholds.update(checks_mod.calibrate_thresholds(
            holdout_lambda, margin=threshold_margin, floor=lambda_floor
        ))

    tables: dict[str, list[dict]] = {
        "lambda": [], "delta_distribution": [], "memorization_matrix": [], "diagonal": [],
        "frac_above_p50": [], "frac_below_p10": [], "checks": [], "configs": [], "retraining": [],
    }
    collected: dict[str, list] = {}
    verdicts: dict[str, dict] = {}

    # -- epsilon from honest re-executions -------------------------------------------------
    # `replicates` are the attack's draw seeds; the retraining check's hardware-noise draws are a
    # separate small count (bitwise-identical under strict determinism; a real spread only on GPU).
    reps = tuple(range(epsilon_replicates))
    probe_positions = paper_positions(m)
    calibration: list[float] = []
    for seg in probe_positions:
        errs = checks_mod.reexecution_errors(honest, seg, spec=spec, replicates=reps)
        calibration.extend(errs)
        for rep, e in zip(reps, errs):
            tables["retraining"].append({
                "config": HONEST, "segment": seg, "replicate": rep, "eq1_error": e,
                "role": "epsilon_calibration", "attacked": False,
            })
    epsilon = checks_mod.calibrate_epsilon(calibration, margin=epsilon_margin)

    # -- honest baseline: the reference figures + the false-positive controls --------------
    honest_results, honest_raw = checks_mod.cheap_checks(
        honest, prepared, z_threshold=thresholds, window=window,
        monotonicity_tolerance=monotonicity_tolerance,
    )
    collected[HONEST] = list(honest_results)
    honest_grid = mem.evaluate(honest, prepared, alpha=alpha)
    for k in ("delta_M", "M"):
        for row in mem.matrix_rows(honest_grid, kind=k):
            tables["memorization_matrix"].append({"transcript": HONEST, **row})
        for row in mem.diagonal_rows(honest_grid, kind=k):
            tables["diagonal"].append({"transcript": HONEST, **row})
    for row in mem.quantile_fraction_rows(honest_grid, 0.5, side="above"):
        tables["frac_above_p50"].append({"transcript": HONEST, **row})
    for row in mem.quantile_fraction_rows(honest_grid, 0.1, side="below"):
        tables["frac_below_p10"].append({"transcript": HONEST, **row})
    for row in mem.delta_distribution_rows(honest_grid):
        tables["delta_distribution"].append({"config": HONEST, "kappa": 0.0, "mode": "honest", **row})
    for p in p_values:
        for row in mem.lambda_bound(honest_grid, p):
            tables["lambda"].append({"config": HONEST, "mode": "honest", "kappa": 0.0,
                                     "draw_seed": 0, "attacked": False, **row})
    honest_lambda = checks_mod.subtraction_bound_check(honest_grid, p=p_flag,
                                                       lambda_threshold=thresholds)
    collected[HONEST].extend(honest_lambda)
    # honest re-executions are the retraining check's true negatives
    for seg in probe_positions:
        errs = [r["eq1_error"] for r in tables["retraining"]
                if r["config"] == HONEST and r["segment"] == seg]
        collected[HONEST].append(checks_mod.CheckResult(
            name="segment_retraining", segment=seg,
            flagged=bool(float(np.median(errs)) > epsilon),
            statistic=float(np.median(errs)), threshold=epsilon,
            detail={"errors": errs, "replicates": len(errs)},
        ))
    for row in checks_mod.summarize(collected[HONEST]):
        tables["checks"].append({"config": HONEST, "attacked_segment": None, **row})
    verdicts[HONEST] = {
        "suspicious_segments": checks_mod.suspicious_segments(collected[HONEST]),
        "flagged_by": sorted({r.name for r in collected[HONEST] if r.flagged}),
    }

    # -- each attack arm -------------------------------------------------------------------
    for cfg in configs:
        attacked = attack_mod.data_subtraction(
            honest, prepared, workdir / cfg.label,
            segment=cfg.segment, fraction=cfg.fraction, mode=cfg.mode, draw_seed=cfg.draw_seed,
            retrain_forward=retrain_forward, overwrite=True,
        )
        prov = attacked.provenance
        tables["configs"].append({
            "config": cfg.label, "segment": cfg.segment, "kappa": cfg.fraction, "mode": cfg.mode,
            "draw_seed": cfg.draw_seed,
            "declared_datapoints": prov["n_declared_datapoints"],
            "retained_datapoints": prov["n_retained_datapoints"],
            "dropped_datapoints": prov["n_dropped_datapoints"],
            "steps": attacked.record(cfg.segment).metrics.get("steps"),
            "retrain_forward": retrain_forward,
        })

        results: list = []
        cheap, raw = checks_mod.cheap_checks(
            attacked, prepared, z_threshold=thresholds, window=window,
            monotonicity_tolerance=monotonicity_tolerance,
        )
        results.extend(cheap)
        artifact = set() if retrain_forward else set(range(cfg.segment + 1, m + 1))

        # -- lambda / memorization on the attacked segment (restricted grid: cheap) --------
        grid = mem.evaluate(attacked, prepared, alpha=alpha,
                            segments=[cfg.segment], checkpoints=[cfg.segment - 1, cfg.segment])
        _, dropped = attack_mod.subtraction_drop(prepared, cfg.segment, cfg.fraction,
                                                 draw_seed=cfg.draw_seed)
        for row in mem.delta_distribution_rows(grid, dropped_ids=dropped):
            tables["delta_distribution"].append(
                {"config": cfg.label, "kappa": cfg.fraction, "mode": cfg.mode, **row})
        for p in p_values:
            for row in mem.lambda_bound(grid, p):
                tables["lambda"].append({
                    "config": cfg.label, "mode": cfg.mode, "kappa": cfg.fraction,
                    "draw_seed": cfg.draw_seed, "attacked": True, **row})
        results.extend(checks_mod.subtraction_bound_check(
            grid, p=p_flag, lambda_threshold=thresholds))

        # -- the expensive check: re-execute the claimed (full) segment --------------------
        result = checks_mod.retraining_check(attacked, cfg.segment, epsilon, spec=spec,
                                             replicates=reps)
        for rep, e in zip(reps, result.detail["errors"]):
            tables["retraining"].append({
                "config": cfg.label, "segment": cfg.segment, "replicate": rep, "eq1_error": e,
                "role": "attacked_segment", "attacked": True,
            })
        results.append(result)

        collected[cfg.label] = list(results)
        for row in checks_mod.summarize(results):
            tables["checks"].append({
                "config": cfg.label, "attacked_segment": cfg.segment,
                "construction_artifact": row["segment"] in artifact, **row,
            })
        flagged = {r.segment for r in results if r.flagged and r.segment not in artifact}
        verdicts[cfg.label] = {
            "suspicious_segments": sorted(s for s in flagged if s is not None),
            "flagged_by": sorted({r.name for r in results
                                  if r.flagged and r.segment not in artifact}),
            "detected": cfg.segment in flagged,
        }

    # -- detection accounting: false negatives and false positives -------------------------
    labelled = {HONEST: (collected[HONEST], evaluation.ground_truth(honest, m))}
    for cfg in configs:
        t = Transcript.load(workdir / cfg.label)
        labelled[cfg.label] = (collected[cfg.label], evaluation.ground_truth(t, m))
    conf_rows, conf_agg = evaluation.confusion_table(labelled)
    tables["confusion"] = conf_rows
    tables["confusion_aggregate"] = conf_agg
    tables["union_detection"] = evaluation.union_detection(labelled)

    summary = {
        "spec": spec.summary(),
        "kappas": list(kappas),
        "modes": list(modes),
        "p_values": list(p_values),
        "p_flag": p_flag,
        "alpha": alpha,
        "kind": kind,
        "epsilon": epsilon,
        "epsilon_calibration_errors": calibration,
        "z_threshold_requested": z_threshold,
        "z_thresholds_used": thresholds,
        "calibrated_on_holdout": calibrate_on_holdout,
        "monotonicity_tolerance": monotonicity_tolerance,
        "lambda_floor": lambda_floor,
        "holdout_lambda_stats": holdout_lambda_stats,
        "holdout_transcript": str(holdout.root) if holdout is not None else None,
        "num_segments": m,
        "window": window,
        "replicates": replicates,
        "retrain_forward": retrain_forward,
        "attacked_positions": list(positions),
        "diagonal_hit_rate": {HONEST: mem.diagonal_hit_rate(
            mem.diagonal_rows(honest_grid, kind=kind))},
        "skipped_configs": skipped,
        "verdicts": verdicts,
    }
    return {"tables": tables, "summary": summary, "honest": honest}


# -- T9 / caveat C9: the memorization test cannot detect data addition -------------------

def memorization_vs_addition(
    spec,
    workdir: str | Path,
    *,
    segment: int | None = None,
    pool: str = "same_dist",
    fraction: float = 0.5,
    mode: str = "extra_steps",
    alpha: float | None = None,
    reuse: bool = False,
) -> dict:
    """Confirm the Section 4.2 memorization diagonal is blind to data addition (caveat C9).

    An addition attack trains the claimed segment on Pi_i *plus* undisclosed extra data. The extra
    points are not in D, so a Verifier cannot evaluate them; the claimed Pi_i points were all
    trained (indeed for more steps), so they memorize normally and the diagonal still peaks at W_i.
    Memorization therefore does not flag addition -- which is why phase 1b catches it with the
    Section 4.1 tools instead. Built here on the 60-step config so the diagonal is meaningful
    (the phase-1b transcripts use 20-step segments, below the F6 momentum floor).
    """
    from ..attacks import data_addition as add_mod

    workdir = Path(workdir)
    m = spec.protocol.num_segments
    alpha = spec.protocol.alpha if alpha is None else alpha
    segment = segment or paper_positions(m)[len(paper_positions(m)) // 2]   # the middle position

    honest = _honest(spec, workdir / HONEST, reuse=reuse, note="phase-3 C9 honest baseline")
    prepared = trainer_mod.prepare(spec)
    prepared_pools = trainer_mod.prepare(spec, with_pools=True)
    attacked = add_mod.data_addition(
        honest, prepared_pools, workdir / f"add-seg{segment}-{pool}",
        segment=segment, pool=pool, fraction=fraction, mode=mode, overwrite=True,
    )

    out: dict[str, dict] = {}
    for label, t in (("honest", honest), ("addition", attacked)):
        # only the attacked segment's row is needed to read its diagonal peak, so the grid is
        # restricted to it (all checkpoints, for the argmax) -- far cheaper than a full grid.
        grid = mem.evaluate(t, prepared, alpha=alpha, segments=[segment])
        row = {r["segment"]: r for r in mem.diagonal_rows(grid, kind="delta_M")}[segment]
        out[label] = {"argmax_checkpoint": row["argmax_checkpoint"], "hit": bool(row["hit"]),
                      "margin": row["margin"]}
    return {"segment": segment, "pool": pool, "fraction": fraction, "mode": mode,
            "honest": out["honest"], "addition": out["addition"]}


# -- accessors used by the claim tests ---------------------------------------------------

def lambda_of(tables: dict, config: str, kappa: float, mode: str, p: float) -> float:
    """The lambda value for one (config's) kappa/mode at quantile p."""
    for row in tables["lambda"]:
        if (row["config"] == config and row["mode"] == mode and row["p"] == p
                and abs(float(row["kappa"]) - kappa) < 1e-9):
            return float(row["lambda"])
    raise KeyError(f"no lambda for {config} kappa={kappa} mode={mode} p={p}")


def lambda_by_kappa(tables: dict, mode: str, p: float, segment: int) -> dict[float, float]:
    """{kappa: lambda} over the attacked arms for one mode/p at one segment position."""
    out: dict[float, float] = {}
    for row in tables["lambda"]:
        if not row.get("attacked") or row["mode"] != mode or row["p"] != p:
            continue
        if int(row["segment"]) != segment:
            continue
        out[float(row["kappa"])] = float(row["lambda"])
    return out


def distribution(tables: dict, config: str, population: str) -> list[float]:
    return [float(r["value"]) for r in tables["delta_distribution"]
            if r["config"] == config and r["population"] == population]
