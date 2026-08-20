"""Phase 1b: the Section 4.1 defenses against the data-addition attack (paper Figure 6).

For each (attacked segment, pool, fraction, mode) configuration, produces:

  displacement.csv  ||W_i - W_{i-1}||_2 per segment, LR-normalized, honest vs attacked
  checks.csv        every Section 4.1 check result
  retraining.csv    Eq. 1 errors over `replicates` hardware-noise draws (the paper's "error bars
                    across 4 random seeds"), plus the honest replicates epsilon comes from

The paper attacks segments 1, 10 and 18 of 18 -- first, middle and last -- so the segments probed
here are the same three positions rescaled to whatever m the tier uses.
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
from ..attacks import data_addition as attack_mod
from ..transcript import Transcript

from ..constants import HOLDOUT_RUN as HOLDOUT
from ..constants import HONEST_RUN as HONEST


@dataclass(frozen=True)
class AdditionConfig:
    """One arm of the experiment."""

    segment: int
    pool: str
    fraction: float
    mode: str = "extra_steps"

    @property
    def label(self) -> str:
        return f"seg{self.segment}-{self.pool}-{self.fraction:+.0%}-{self.mode}"


def paper_positions(m: int) -> list[int]:
    """Segments 1, 10, 18 of 18 rescaled to m: first, middle, last."""
    return sorted({1, max(1, round(m * 10 / 18)), m})


def default_configs(m: int, *, pools: dict[str, float], modes=("extra_steps",)) -> list[AdditionConfig]:
    return [
        AdditionConfig(segment=seg, pool=pool, fraction=frac, mode=mode)
        for seg in paper_positions(m)
        for pool, frac in pools.items()
        for mode in modes
    ]


def infeasible_reason(spec, cfg: AdditionConfig) -> str | None:
    """Why this arm cannot be built at this scale, or None if it can.

    Purely arithmetic: a segment of k datapoints grown by a fraction f has to divide into whole
    optimizer steps of whole micro-batches. At the paper's scale (k = 480,000 datapoints in 1,000
    steps of 480, micro-batch 12) every arm the paper reports is feasible; at test scale the
    granularity is coarse, so some arms are skipped -- and reported as skipped, never dropped
    silently.
    """
    k = spec.datapoints_per_segment
    dps = spec.datapoints_per_step
    steps = spec.train.steps_per_segment
    lane = spec.train.micro_batch_size
    n_extra = int(round(cfg.fraction * k))
    if n_extra == 0:
        return f"+{cfg.fraction:.0%} of k={k} rounds to 0 extra datapoints"
    total = k + n_extra
    if cfg.mode == "extra_steps":
        if total % dps:
            return (f"{total} datapoints do not divide into steps of {dps} "
                    f"(needs fraction x steps_per_segment to be an integer)")
    else:
        if total % steps:
            return f"{total} datapoints do not divide into the declared {steps} steps"
        if (total // steps) % lane:
            return (f"{total // steps} datapoints/step is not a multiple of "
                    f"micro_batch_size={lane}")
    return None


def run(
    spec,
    workdir: str | Path,
    *,
    configs: list[AdditionConfig] | None = None,
    pools: dict[str, float] | None = None,
    modes: tuple[str, ...] = ("extra_steps",),
    z_threshold: float = constants.Z_THRESHOLD,
    calibrate_on_holdout: bool = True,
    threshold_margin: float = constants.THRESHOLD_MARGIN,
    threshold_floor: float = 3.0,
    s_rand_holdout: int = 1,
    window: int = 4,
    replicates: int = 4,
    epsilon_margin: float = constants.EPSILON_MARGIN,
    retrain_forward: bool = False,
    reuse: bool = False,
) -> dict:
    workdir = Path(workdir)
    m = spec.protocol.num_segments
    # Paper: "50% additional data from the same distribution" and "5% additional data from
    # different distribution (Github)".
    pools = pools if pools is not None else dict(constants.ADDITION_FRACTIONS)
    configs = configs or default_configs(m, pools=pools, modes=modes)

    skipped: list[dict] = []
    feasible: list[AdditionConfig] = []
    for cfg in configs:
        reason = infeasible_reason(spec, cfg)
        if reason:
            skipped.append({"config": cfg.label, "reason": reason})
        else:
            feasible.append(cfg)
    for s in skipped:
        print(f"[skipped] {s['config']}: {s['reason']}", flush=True)
    configs = feasible

    honest_root = workdir / HONEST
    if reuse and (honest_root / paths.MANIFEST_FILE).exists():
        honest = Transcript.load(honest_root)
    else:
        honest = trainer_mod.train_honest(spec, honest_root, overwrite=True,
                                          provenance_note="phase-1b honest baseline")
    prepared_claim = trainer_mod.prepare(spec)                    # what a Verifier derives
    prepared_attack = trainer_mod.prepare(spec, with_pools=True)  # what the Prover can reach

    # -- a held-out honest run, purely as the threshold reference --------------------------
    # Unlike phase 1a there is no run B in the attack itself, so one is trained here for the sole
    # purpose of calibrating the outlier thresholds -- the same methodology epsilon already uses,
    # and the same one phase 2 uses. It differs from A only in s_rand, so it is an independent
    # honest run, and it is never scored, so every false positive counted below is out of sample.
    thresholds: float | dict[str, float] = z_threshold
    monotonicity_tolerance = None
    holdout = None
    if calibrate_on_holdout:
        spec_b = dataclasses.replace(
            spec, run_id=HOLDOUT,
            protocol=dataclasses.replace(spec.protocol, s_rand=s_rand_holdout),
        ).validate()
        holdout_root = workdir / HOLDOUT
        if reuse and (holdout_root / paths.MANIFEST_FILE).exists():
            holdout = Transcript.load(holdout_root)
        else:
            holdout = trainer_mod.train_honest(
                spec_b, holdout_root, overwrite=True,
                provenance_note="phase-1b held-out honest run (threshold calibration only)")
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

    tables: dict[str, list[dict]] = {"displacement": [], "checks": [], "retraining": [],
                                     "configs": []}
    collected: dict[str, list] = {}

    # -- epsilon from honest re-executions -------------------------------------------------
    reps = tuple(range(replicates))
    calibration: list[float] = []
    honest_retrain: dict[int, list[float]] = {}
    for seg in paper_positions(m):
        errs = checks_mod.reexecution_errors(honest, seg, spec=spec, replicates=reps)
        calibration.extend(errs)
        honest_retrain[seg] = errs
        for rep, e in zip(reps, errs):
            tables["retraining"].append({
                "config": HONEST, "segment": seg, "replicate": rep, "eq1_error": e,
                "role": "epsilon_calibration", "attacked": False,
            })
    epsilon = checks_mod.calibrate_epsilon(calibration, margin=epsilon_margin)

    # -- honest baseline for the cheap checks ---------------------------------------------
    honest_results, honest_raw = checks_mod.cheap_checks(
        honest, prepared_claim, z_threshold=thresholds, window=window,
        monotonicity_tolerance=monotonicity_tolerance,
    )
    collected[HONEST] = list(honest_results)
    # The honest re-executions are also the retraining check's true negatives.
    for seg, errs in honest_retrain.items():
        collected[HONEST].append(checks_mod.CheckResult(
            name="segment_retraining", segment=seg,
            flagged=bool(float(np.median(errs)) > epsilon),
            statistic=float(np.median(errs)), threshold=epsilon,
            detail={"errors": errs, "replicates": len(errs)},
        ))
    for row in honest_raw["displacement"]:
        tables["displacement"].append({"config": HONEST, "attacked_segment": None, **row})
    for row in checks_mod.summarize(honest_results):
        tables["checks"].append({"config": HONEST, "attacked_segment": None, **row})
    verdicts = {HONEST: {"suspicious_segments": checks_mod.suspicious_segments(honest_results),
                         "flagged_by": sorted({r.name for r in honest_results if r.flagged})}}

    # -- each attack arm -------------------------------------------------------------------
    for cfg in configs:
        attacked = attack_mod.data_addition(
            honest, prepared_attack, workdir / cfg.label,
            segment=cfg.segment, pool=cfg.pool, fraction=cfg.fraction, mode=cfg.mode,
            retrain_forward=retrain_forward, overwrite=True,
        )
        prov = attacked.provenance
        tables["configs"].append({
            "config": cfg.label, "segment": cfg.segment, "pool": cfg.pool,
            "fraction": cfg.fraction, "mode": cfg.mode,
            "declared_datapoints": prov["n_declared_datapoints"],
            "extra_datapoints": prov["n_extra_datapoints"],
            "declared_steps": attacked.record(cfg.segment).metrics.get("steps"),
            "datapoints_per_step": attacked.record(cfg.segment).metrics.get("datapoints_per_step"),
            "retrain_forward": retrain_forward,
        })

        # cheap checks: only the displacement one is meaningful here, but run both
        results, raw = checks_mod.cheap_checks(
            attacked, prepared_claim, z_threshold=thresholds, window=window,
            monotonicity_tolerance=monotonicity_tolerance,
        )
        collected[cfg.label] = list(results)
        artifact = set() if retrain_forward else set(range(cfg.segment + 1, m + 1))
        for row in raw["displacement"]:
            tables["displacement"].append({
                "config": cfg.label, "attacked_segment": cfg.segment,
                "construction_artifact": row["segment"] in artifact, **row,
            })
        for row in checks_mod.summarize(results):
            tables["checks"].append({
                "config": cfg.label, "attacked_segment": cfg.segment,
                "construction_artifact": row["segment"] in artifact, **row,
            })

        # The expensive check, on the attacked segment -- plus one genuinely honest segment of
        # the same transcript, so the retraining check contributes a true negative and not only
        # a true positive. (Segments after the attacked one are construction artifacts unless
        # retrain_forward built a consistent tail, so the honest probe goes *before* it.)
        probes = [(cfg.segment, True)]
        honest_probe = cfg.segment - 1 if cfg.segment > 1 else (
            cfg.segment + 1 if retrain_forward and cfg.segment < m else None
        )
        if honest_probe is not None:
            probes.append((honest_probe, False))
        for seg, is_attacked in probes:
            result = checks_mod.retraining_check(attacked, seg, epsilon, spec=spec,
                                                 replicates=reps)
            for rep, e in zip(reps, result.detail["errors"]):
                tables["retraining"].append({
                    "config": cfg.label, "segment": seg, "replicate": rep,
                    "eq1_error": e,
                    "role": "attacked_segment" if is_attacked else "honest_segment",
                    "attacked": is_attacked,
                })
            tables["checks"].append({
                "config": cfg.label, "attacked_segment": cfg.segment,
                "construction_artifact": False, **result.row(),
            })
            collected[cfg.label].append(result)
            if seg == cfg.segment:
                attacked_result = result
        result = attacked_result
        flagged = {r.segment for r in results if r.flagged and r.segment not in artifact}
        if result.flagged:
            flagged.add(cfg.segment)
        verdicts[cfg.label] = {
            "suspicious_segments": sorted(flagged),
            "flagged_by": sorted(
                {r.name for r in results if r.flagged and r.segment not in artifact}
                | ({result.name} if result.flagged else set())
            ),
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
        "epsilon": epsilon,
        "epsilon_margin": epsilon_margin,
        "epsilon_calibration_errors": calibration,
        "z_threshold_requested": z_threshold,
        "z_thresholds_used": thresholds,
        "calibrated_on_holdout": calibrate_on_holdout,
        "monotonicity_tolerance": monotonicity_tolerance,
        "holdout_transcript": str(holdout.root) if holdout is not None else None,
        "num_segments": m,
        "window": window,
        "replicates": replicates,
        "retrain_forward": retrain_forward,
        "attacked_positions": paper_positions(m),
        "pools": pools,
        "skipped_configs": skipped,
        "verdicts": verdicts,
        "note": (
            "memorization is deliberately absent: it is a Section 4.2 tool, built in phase 2, "
            "where the paper's claim that it cannot detect this attack is tested directly"
        ),
    }
    return {"tables": tables, "summary": summary, "honest": honest}


# -- accessors used by the claim tests ---------------------------------------------------

def displacement_z(tables: dict, config: str, segment: int) -> float:
    for row in tables["checks"]:
        if (row["config"] == config and row["check"] == "weight_displacement"
                and row["segment"] == segment):
            return float(row["statistic"])
    raise KeyError(f"no displacement z for {config} segment {segment}")


def eq1_errors(tables: dict, config: str, *, role: str = "attacked_segment") -> list[float]:
    """Eq. 1 errors for one arm. Defaults to the attacked segment.

    Each arm also re-executes one genuinely honest segment (to supply a true negative), so the
    role filter matters: without it, an honest 0.0 would be mixed in with the attacked errors.
    """
    return [
        float(r["eq1_error"]) for r in tables["retraining"]
        if r["config"] == config and (role is None or r["role"] == role)
    ]


def honest_displacement_z_max(tables: dict) -> float:
    vals = [
        abs(float(r["statistic"])) for r in tables["checks"]
        if r["config"] == HONEST and r["check"] == "weight_displacement"
        and np.isfinite(float(r["statistic"]))
    ]
    return max(vals) if vals else float("nan")
