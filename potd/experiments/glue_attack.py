"""Phase 1a: the Section 4.1 defenses against the glue-ing attack (paper Figure 4, left).

Produces, for an honest transcript and a glued one built from two independent runs:

  displacement.csv  ||W_i - W_{i-1}||_2 per segment, with local outlier z-scores
  val_loss.csv      L(D_v, W_j) recomputed on the *claimed* D_v, with increments and z-scores
  checks.csv        every Section 4.1 check result on both transcripts
  retraining.csv    Eq. 1 errors, including the honest replicates epsilon is calibrated from

An expectation worth stating up front, because it is a result rather than a bug: gluing two runs
at the *same* stage of training should leave the validation-loss trajectory smooth, since two
independent runs of one architecture on one corpus reach similar validation loss at the same step.
The paper's Figure 4 attributes glue detection to the weight-change spike and to memorization, not
to the loss curve. So the val-loss check here is a negative control.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from .. import constants, paths
from .. import checks as checks_mod
from .. import evaluation
from .. import trainer as trainer_mod
from ..attacks import glue as glue_mod
from ..transcript import Transcript

from ..constants import GLUED_RUN as GLUED
from ..constants import HOLDOUT_RUN as HONEST_B
from ..constants import HONEST_RUN as HONEST_A


def shadow_spec(spec, s_rand_b: int = 1):
    """Run B's spec: identical to A's except for the Prover's s_rand.

    Changing s_rand changes the seed s and therefore both W_0 = G_r(s) and the data order
    S = G_p(s) -- an independent honest run, which is what the attack needs as splice material
    and what the outlier thresholds are calibrated on.
    """
    return dataclasses.replace(
        spec,
        run_id=HONEST_B,
        protocol=dataclasses.replace(spec.protocol, s_rand=s_rand_b),
    ).validate()


def build_transcripts(
    spec,
    workdir: Path,
    *,
    glue_after: int,
    b_start: int | None = None,
    s_rand_b: int = 1,
    reuse: bool = False,
) -> tuple[Transcript, Transcript, Transcript, object]:
    """Honest run A, an independent honest run B, the glued transcript, and B's spec."""
    workdir = Path(workdir)
    spec_b = shadow_spec(spec, s_rand_b)

    def _honest(s, name):
        root = workdir / name
        if reuse and (root / paths.MANIFEST_FILE).exists():
            return Transcript.load(root)
        return trainer_mod.train_honest(s, root, overwrite=True,
                                       provenance_note=f"phase-1a honest run {name}")

    a = _honest(spec, HONEST_A)
    b = _honest(spec_b, HONEST_B)
    glued = glue_mod.glue(a, b, workdir / GLUED, glue_after=glue_after,
                          b_start=b_start, overwrite=True)
    return a, b, glued, spec_b


def run(
    spec,
    workdir: str | Path,
    *,
    glue_after: int | None = None,
    b_start: int | None = None,
    z_threshold: float = constants.Z_THRESHOLD,
    calibrate_on_holdout: bool = True,
    threshold_margin: float = constants.THRESHOLD_MARGIN,
    threshold_floor: float = 3.0,
    window: int = 4,
    epsilon_replicates: int = 4,
    epsilon_margin: float = constants.EPSILON_MARGIN,
    calibration_segments: int = 2,
    reuse: bool = False,
) -> dict:
    """Run the whole phase-1a experiment and return raw tables."""
    workdir = Path(workdir)
    m = spec.protocol.num_segments
    # The paper glues after checkpoint 9 of 18, i.e. halfway.
    glue_after = m // 2 if glue_after is None else glue_after

    a, b, glued, spec_b = build_transcripts(spec, workdir, glue_after=glue_after,
                                            b_start=b_start, reuse=reuse)
    prepared = trainer_mod.prepare(spec)

    # -- calibrate the outlier thresholds on a held-out honest run -------------------------
    # Same methodology as epsilon, and the same as phase 2: measure how large each statistic gets
    # on an honest transcript nobody is judging, then demand more than that. A fixed z of 4.0 is a
    # guess the paper does not supply; `calibrate_on_holdout=False` restores it for comparison.
    #
    # Run B is honest and is never scored here -- only A and the glued transcript are -- so it is
    # a legitimate reference. It does contribute its own later checkpoints to the glued transcript,
    # which can only make the glued segments harder to flag, never easier: the threshold is raised
    # to cover B's own spread. The false-positive measurement, which is what C1 is about, is made
    # on run A and is fully out of sample.
    thresholds: float | dict[str, float] = z_threshold
    monotonicity_tolerance = None
    if calibrate_on_holdout:
        prepared_b = trainer_mod.prepare(spec_b)
        reference, reference_raw = checks_mod.cheap_checks(
            b, prepared_b, z_threshold=float("inf"), window=window
        )
        thresholds = checks_mod.calibrate_thresholds(
            reference, margin=threshold_margin, floor=threshold_floor
        )
        monotonicity_tolerance = checks_mod.calibrate_monotonicity_tolerance(
            reference_raw["val_loss"], spec_b, margin=threshold_margin
        )

    # -- cheap checks on both transcripts -------------------------------------------------
    tables: dict[str, list[dict]] = {"displacement": [], "val_loss": [], "checks": []}
    verdicts: dict[str, dict] = {}
    collected: dict[str, list] = {}
    for label, t in ((HONEST_A, a), (GLUED, glued)):
        results, raw = checks_mod.cheap_checks(
            t, prepared, z_threshold=thresholds, window=window,
            monotonicity_tolerance=monotonicity_tolerance,
        )
        collected[label] = list(results)
        for row in raw["displacement"]:
            tables["displacement"].append({"transcript": label, **row})
        for row in raw["val_loss"]:
            tables["val_loss"].append({"transcript": label, **row})
        for row in checks_mod.summarize(results):
            tables["checks"].append({"transcript": label, **row})
        verdicts[label] = {
            "suspicious_segments": checks_mod.suspicious_segments(results),
            "flagged_by": sorted({r.name for r in results if r.flagged}),
        }

    # -- epsilon calibration on honest re-executions --------------------------------------
    replicates = tuple(range(epsilon_replicates))
    cal_segments = sorted(
        {min(m, max(1, glue_after)), min(m, max(1, glue_after + 1))}
    )[:calibration_segments] or [1]
    calibration: list[float] = []
    retraining_rows: list[dict] = []
    for seg in cal_segments:
        errs = checks_mod.reexecution_errors(a, seg, spec=spec, replicates=replicates)
        calibration.extend(errs)
        for rep, e in zip(replicates, errs):
            retraining_rows.append({
                "transcript": HONEST_A, "segment": seg, "replicate": rep,
                "eq1_error": e, "role": "epsilon_calibration",
            })
    epsilon = checks_mod.calibrate_epsilon(calibration, margin=epsilon_margin)

    # The same honest re-executions double as the retraining check's true negatives: they were
    # run on genuinely honest segments and must not exceed epsilon.
    for seg in cal_segments:
        errs = [r["eq1_error"] for r in retraining_rows
                if r["transcript"] == HONEST_A and r["segment"] == seg]
        collected[HONEST_A].append(checks_mod.CheckResult(
            name="segment_retraining", segment=seg,
            flagged=bool(float(np.median(errs)) > epsilon),
            statistic=float(np.median(errs)), threshold=epsilon,
            detail={"errors": errs, "replicates": len(errs)},
        ))

    # -- the expensive check, on the segments that matter ---------------------------------
    glue_segment = glue_after + 1
    probe = sorted({s for s in (glue_after, glue_segment, min(m, glue_segment + 1)) if s >= 1})
    for seg in probe:
        result = checks_mod.retraining_check(glued, seg, epsilon, spec=spec,
                                             replicates=replicates)
        for rep, e in zip(replicates, result.detail["errors"]):
            retraining_rows.append({
                "transcript": GLUED, "segment": seg, "replicate": rep,
                "eq1_error": e,
                "role": ("glue_point" if seg == glue_segment
                         else "pre_glue" if seg < glue_segment else "post_glue"),
            })
        tables["checks"].append({"transcript": GLUED, **result.row()})
        collected[GLUED].append(result)
        if result.flagged:
            verdicts[GLUED]["suspicious_segments"] = sorted(
                set(verdicts[GLUED]["suspicious_segments"]) | {seg}
            )
            verdicts[GLUED]["flagged_by"] = sorted(
                set(verdicts[GLUED]["flagged_by"]) | {result.name}
            )

    tables["retraining"] = retraining_rows

    # -- detection accounting: false negatives and false positives -------------------------
    per_config = {
        label: (collected[label], evaluation.ground_truth(t, m))
        for label, t in ((HONEST_A, a), (GLUED, glued))
    }
    conf_rows, conf_agg = evaluation.confusion_table(per_config)
    tables["confusion"] = conf_rows
    tables["confusion_aggregate"] = conf_agg
    tables["union_detection"] = evaluation.union_detection(per_config)

    summary = {
        "spec": spec.summary(),
        "glue_after": glue_after,
        "glue_segment": glue_segment,
        "b_start": glued.provenance["b_start"],
        "epsilon": epsilon,
        "epsilon_margin": epsilon_margin,
        "epsilon_calibration_errors": calibration,
        "z_threshold_requested": z_threshold,
        "z_thresholds_used": thresholds,
        "calibrated_on_holdout": calibrate_on_holdout,
        "monotonicity_tolerance": monotonicity_tolerance,
        "num_segments": m,
        "window": window,
        "verdicts": verdicts,
        "transcripts": {HONEST_A: str(a.root), HONEST_B: str(b.root), GLUED: str(glued.root)},
    }
    return {"tables": tables, "summary": summary,
            "transcripts": {HONEST_A: a, HONEST_B: b, GLUED: glued}}


def displacement_at(tables: dict, transcript: str, segment: int) -> float:
    for row in tables["displacement"]:
        if row["transcript"] == transcript and row.get("segment") == segment:
            return float(row["displacement"])
    raise KeyError(f"no displacement for {transcript} segment {segment}")


def z_at(tables: dict, transcript: str, check: str, segment: int) -> float:
    for row in tables["checks"]:
        if (row["transcript"] == transcript and row["check"] == check
                and row["segment"] == segment):
            return float(row["statistic"])
    raise KeyError(f"no {check} result for {transcript} segment {segment}")


def eq1_errors(tables: dict, transcript: str, segment: int) -> list[float]:
    return [
        float(r["eq1_error"]) for r in tables["retraining"]
        if r["transcript"] == transcript and r["segment"] == segment
    ]


def max_abs_z(tables: dict, transcript: str, check: str, exclude: set[int] | None = None) -> float:
    exclude = exclude or set()
    vals = [
        abs(float(row["statistic"])) for row in tables["checks"]
        if row["transcript"] == transcript and row["check"] == check
        and row["segment"] not in exclude and np.isfinite(float(row["statistic"]))
    ]
    return max(vals) if vals else float("nan")
