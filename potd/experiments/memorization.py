"""Phase 2: the Section 4.2 memorization tests, against interpolation (2a) and glue-ing (2b).

Tables produced:

  memorization_matrix.csv  mean dM (and M) per (segment, checkpoint) -- the paper's heatmap
  diagonal.csv             per segment: where memorization peaks, hit/miss, margin, rank
  decay.csv                dM of Pi_i at W_i and after -- the "forgetting" curve
  val_loss.csv             recomputed L(D_v, W_j): the check interpolation is built to satisfy
  displacement.csv         ||W_i - W_{i-1}||: likewise
  checks.csv               every check result, Section 4.1 and 4.2 together
  confusion*.csv           false negatives *and* false positives per check
  union_detection.csv      the protocol-level verdict per transcript

Two interpolation variants, because it changes whether the attack works at all:

  independent  run B is a fully independent honest run (its own W_0 = G_r(s') for a different
               s_rand). Linearly interpolating between two independently initialized networks
               crosses a loss barrier, so the fabricated checkpoints should have *worse* loss than
               either endpoint -- which the validation-loss check can see.
  shared_init  run B starts from run A's W_0 and consumes a different data order. Same basin, so
               interpolation is smooth and the loss curve stays flat -- the regime the paper's
               Figure 5 shows ("perfectly overlaps with the blue line").

An honest Prover cannot build `shared_init`, since the protocol ties both W_0 and the order to s.
An attacker can, and it is the stronger attack, so both are measured.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from .. import constants, paths
from .. import checks as checks_mod
from .. import evaluation
from .. import seeds
from .. import trainer as trainer_mod
from ..attacks import glue as glue_mod
from ..attacks import interpolate as interp_mod
from ..metrics import memorization as mem
from ..transcript import Transcript

from ..constants import HONEST_RUN as HONEST
from ..constants import SHADOW_INDEPENDENT, SHADOW_SHARED
VARIANTS = ("independent", "shared_init")


def _honest(spec, root, *, reuse: bool, note: str) -> Transcript:
    if reuse and (Path(root) / paths.MANIFEST_FILE).exists():
        return Transcript.load(root)
    return trainer_mod.train_honest(spec, root, overwrite=True, provenance_note=note)


def build_shadow_runs(spec, workdir: Path, honest: Transcript, *, reuse: bool = False,
                      s_rand_b: int = 1) -> tuple[dict[str, Transcript], object]:
    """The two kinds of run B an attacker could prepare as splicing material.

    Also returns the independent run's spec, because that run doubles as the *held-out honest
    reference* the outlier thresholds are calibrated from (see `checks.calibrate_thresholds`) --
    a triple duty measured and found harmless at test tier, caveat C12.
    """
    workdir = Path(workdir)
    out: dict[str, Transcript] = {}

    # Independent: a different s_rand, hence a different seed, W_0 and data order.
    spec_b = dataclasses.replace(
        spec, run_id=constants.HOLDOUT_RUN, protocol=dataclasses.replace(spec.protocol, s_rand=s_rand_b)
    ).validate()
    out["independent"] = _honest(spec_b, workdir / SHADOW_INDEPENDENT, reuse=reuse,
                                 note="phase-2 independent run B")

    # Shared init: run A's W_0, a different data order. Only an attacker can do this.
    root = workdir / SHADOW_SHARED
    if reuse and (root / paths.MANIFEST_FILE).exists():
        out["shared_init"] = Transcript.load(root)
    else:
        prepared = trainer_mod.prepare(spec)
        out["shared_init"] = trainer_mod.train_run(
            spec, root, overwrite=True,
            provenance={"kind": "shadow", "parents": [str(honest.root)],
                        "note": "run A's W_0, a different data order (attacker-only capability)"},
            order_seed=seeds._subseed(prepared.seed, b"attack/shadow-order"),
            init_model_state=honest.load_model_state(0),
        )
    return out, spec_b


def run(
    spec,
    workdir: str | Path,
    *,
    branch_after: int | None = None,
    glue_after: int | None = None,
    variants: tuple[str, ...] = VARIANTS,
    alpha: float | None = None,
    kind: str = "delta_M",
    z_threshold: float = constants.Z_THRESHOLD,
    calibrate_on_holdout: bool = True,
    threshold_margin: float = constants.THRESHOLD_MARGIN,
    threshold_floor: float = 3.0,
    window: int = 4,
    margin_threshold: float = 0.0,
    replicates: int = 2,
    epsilon_margin: float = constants.EPSILON_MARGIN,
    reuse: bool = False,
) -> dict:
    workdir = Path(workdir)
    m = spec.protocol.num_segments
    alpha = spec.protocol.alpha if alpha is None else alpha
    # Paper: interpolation branches after checkpoint 5 of 18; glue-ing after 9 of 18.
    branch_after = max(1, round(m * 5 / 18)) if branch_after is None else branch_after
    glue_after = m // 2 if glue_after is None else glue_after

    honest = _honest(spec, workdir / HONEST, reuse=reuse, note="phase-2 honest baseline")
    shadows, spec_b = build_shadow_runs(spec, workdir, honest, reuse=reuse)
    prepared = trainer_mod.prepare(spec)

    # -- calibrate the outlier thresholds on a held-out honest run -------------------------
    # Run B is honest and run A is not the reference, so the false positives counted on A are out
    # of sample -- calibrating on A would drive them to zero by construction and measure nothing.
    # A fixed z of 4.0 is available via `z_threshold`.
    #
    # B is not fully held out, though, and the honest thing to say is that it does triple duty:
    # threshold reference, glue source for `glued`, and interpolation target for both `interp-*`.
    # B's own checkpoints are therefore inside the transcripts being judged. Measured at test tier
    # (m=8) against five genuinely uninvolved honest runs, the coupling costs nothing: B's
    # thresholds land at the uninvolved median, no transcript-level verdict moves, and the one
    # segment-level verdict that moves is decided by calibration-run noise rather than by the
    # coupling. See caveat C12; the arrangement itself is settled at reduced tier, task G7.
    thresholds: float | dict[str, float] = z_threshold
    monotonicity_tolerance = None
    if calibrate_on_holdout:
        prepared_b = trainer_mod.prepare(spec_b)
        reference, reference_raw = checks_mod.cheap_checks(
            shadows["independent"], prepared_b, z_threshold=float("inf"), window=window
        )
        thresholds = checks_mod.calibrate_thresholds(
            reference, margin=threshold_margin, floor=threshold_floor
        )
        monotonicity_tolerance = checks_mod.calibrate_monotonicity_tolerance(
            reference_raw["val_loss"], spec_b, margin=threshold_margin
        )

    transcripts: dict[str, Transcript] = {HONEST: honest}
    for variant in variants:
        transcripts[f"interp-{variant}"] = interp_mod.interpolate(
            honest, shadows[variant], workdir / f"interp-{variant}",
            branch_after=branch_after, overwrite=True,
        )
    # 2b: the phase-1a attack re-tested under memorization, at this scale.
    transcripts[constants.GLUED_RUN] = glue_mod.glue(
        honest, shadows["independent"], workdir / constants.GLUED_RUN,
        glue_after=glue_after, overwrite=True,
    )

    tables: dict[str, list[dict]] = {
        "memorization_matrix": [], "diagonal": [], "decay": [], "val_loss": [],
        "displacement": [], "checks": [], "retraining": [],
    }
    collected: dict[str, list] = {}
    grids: dict[str, mem.LossGrid] = {}

    for label, t in transcripts.items():
        results: list = []

        # -- Section 4.1 cheap checks (interpolation is built to pass these) ---------------
        cheap, raw = checks_mod.cheap_checks(
            t, prepared, z_threshold=thresholds, window=window,
            monotonicity_tolerance=monotonicity_tolerance,
        )
        results.extend(cheap)
        for row in raw["val_loss"]:
            tables["val_loss"].append({"transcript": label, **row})
        for row in raw["displacement"]:
            tables["displacement"].append({"transcript": label, **row})

        # -- Section 4.2 memorization ------------------------------------------------------
        grid = mem.evaluate(t, prepared, alpha=alpha)
        grids[label] = grid
        for k in ("delta_M", "M"):
            for row in mem.matrix_rows(grid, kind=k):
                tables["memorization_matrix"].append({"transcript": label, **row})
            for row in mem.diagonal_rows(grid, kind=k):
                tables["diagonal"].append({"transcript": label, **row})
        for row in mem.decay_after_peak(grid, kind=kind):
            tables["decay"].append({"transcript": label, **row})
        results.extend(checks_mod.memorization_check(
            grid, kind=kind, margin_threshold=margin_threshold
        ))

        collected[label] = results
        for row in checks_mod.summarize(results):
            tables["checks"].append({"transcript": label, **row})

    # -- epsilon and the retraining check on a few segments per transcript ----------------
    reps = tuple(range(replicates))
    calibration: list[float] = []
    for seg in sorted({1, branch_after, min(m, branch_after + 1)}):
        errs = checks_mod.reexecution_errors(honest, seg, spec=spec, replicates=reps)
        calibration.extend(errs)
        for rep, e in zip(reps, errs):
            tables["retraining"].append({"transcript": HONEST, "segment": seg, "replicate": rep,
                                         "eq1_error": e, "role": "epsilon_calibration"})
    epsilon = checks_mod.calibrate_epsilon(calibration, margin=epsilon_margin)
    for seg in sorted({1, branch_after, min(m, branch_after + 1)}):
        errs = [r["eq1_error"] for r in tables["retraining"]
                if r["transcript"] == HONEST and r["segment"] == seg]
        collected[HONEST].append(checks_mod.CheckResult(
            name="segment_retraining", segment=seg,
            flagged=bool(float(np.median(errs)) > epsilon),
            statistic=float(np.median(errs)), threshold=epsilon,
            detail={"errors": errs, "replicates": len(errs)},
        ))

    for label, t in transcripts.items():
        if label == HONEST:
            continue
        prov = t.provenance
        first_bad = (int(prov["branch_after"]) + 1 if prov["kind"] == "interpolation"
                     else int(prov["glue_after"]) + 1)
        probe = sorted({s for s in (first_bad - 1, first_bad, min(m, first_bad + 1)) if s >= 1})
        for seg in probe:
            result = checks_mod.retraining_check(t, seg, epsilon, spec=spec, replicates=reps)
            for rep, e in zip(reps, result.detail["errors"]):
                tables["retraining"].append({
                    "transcript": label, "segment": seg, "replicate": rep, "eq1_error": e,
                    "role": "fabricated" if seg >= first_bad else "honest_prefix",
                })
            collected[label].append(result)
            tables["checks"].append({"transcript": label, **result.row()})

    # -- accounting ------------------------------------------------------------------------
    labelled = {
        label: (collected[label], evaluation.ground_truth(t, m))
        for label, t in transcripts.items()
    }
    conf_rows, conf_agg = evaluation.confusion_table(labelled)
    tables["confusion"] = conf_rows
    tables["confusion_aggregate"] = conf_agg
    tables["union_detection"] = evaluation.union_detection(labelled)

    hit_rates = {
        label: mem.diagonal_hit_rate(mem.diagonal_rows(grid, kind=kind))
        for label, grid in grids.items()
    }
    summary = {
        "spec": spec.summary(),
        "branch_after": branch_after,
        "glue_after": glue_after,
        "alpha": alpha,
        "kind": kind,
        "margin_threshold": margin_threshold,
        "z_threshold_requested": z_threshold,
        "z_thresholds_used": thresholds,
        "calibrated_on_holdout": calibrate_on_holdout,
        "monotonicity_tolerance": monotonicity_tolerance,
        "epsilon": epsilon,
        "epsilon_calibration_errors": calibration,
        "diagonal_hit_rate": hit_rates,
        "momentum_horizon_over_segment": (1.0 / (1.0 - spec.train.beta1)) / spec.train.steps_per_segment,
        "transcripts": {k: str(v.root) for k, v in transcripts.items()},
    }
    return {"tables": tables, "summary": summary, "transcripts": transcripts, "grids": grids}


# -- accessors used by the claim tests ---------------------------------------------------

def diagonal(tables: dict, transcript: str, kind: str = "delta_M") -> dict[int, dict]:
    return {
        int(r["segment"]): r for r in tables["diagonal"]
        if r["transcript"] == transcript and r["kind"] == kind
    }


def check_rows(tables: dict, transcript: str, check: str) -> dict[int, dict]:
    return {
        int(r["segment"]): r for r in tables["checks"]
        if r["transcript"] == transcript and r["check"] == check and r["segment"] is not None
    }


def val_losses(tables: dict, transcript: str) -> dict[int, float]:
    return {
        int(r["checkpoint"]): float(r["val_loss_recomputed"])
        for r in tables["val_loss"] if r["transcript"] == transcript
    }


def confusion(tables: dict, transcript: str, check: str) -> dict:
    for row in tables["confusion"]:
        if row["config"] == transcript and row["check"] == check:
            return row
    raise KeyError(f"no confusion row for {transcript}/{check}")
