"""Phase 5: the Appendix A combined protocol, run on its own transcripts.

Independent of phases 1-3. This runner trains its *own* honest run A and held-out run B, builds one
attack (glue-ing) itself, and runs the full Verifier on each -- it never invokes or re-runs another
phase's experiment, test or figure. One honest transcript and one glued transcript are enough to
exercise accept and reject end to end and to report the Verifier's compute as a percentage of
training (Appendix A.1). The per-attack rejection matrix lives in tests/claims/test_verify_claims.py,
where each test builds its own attack.

Tables written:

    verify_checks.csv     every per-segment CheckResult, both transcripts, all seven steps
    verify_verdict.csv    per-transcript verdict, Q, triggering reason, and measured cost %
    verify_cost.csv       per-step FLOP breakdown and % of training, per transcript
    union_detection.csv   the accept/reject vs ground truth (evaluation harness reads provenance)
    confusion.csv         false negatives and false positives, per check
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from .. import constants, paths
from .. import checks as checks_mod
from .. import evaluation
from .. import trainer as trainer_mod
from .. import verify as verify_mod
from ..attacks import glue as glue_mod
from ..transcript import Transcript

from ..constants import GLUED_RUN as GLUED
from ..constants import HOLDOUT_RUN as HONEST_B
from ..constants import HONEST_RUN as HONEST_A


def _shadow_spec(spec, s_rand_b: int = 1):
    """Run B's spec: identical to A's but for the Prover's s_rand (an independent honest run)."""
    return dataclasses.replace(
        spec, run_id=HONEST_B,
        protocol=dataclasses.replace(spec.protocol, s_rand=s_rand_b),
    ).validate()


def _calibrate_thresholds(spec_b, prepared_b, b, *, alpha, beta, p, margin, window):
    """Per-check outlier/lambda thresholds from the held-out honest run B, out of sample.

    Two calibrations with different floors, merged: the z-thresholds for 4d/4e (`Z_FLOOR`), and the
    lambda threshold for 4c (`LAMBDA_FLOOR`, since lambda lives on a different scale). Same rule the
    phase experiments use (`calibrate_thresholds` groups by check name), applied to the same
    windowed memorization the Verifier itself computes.
    """
    cheap_ref, _ = checks_mod.cheap_checks(b, prepared_b, z_threshold=float("inf"),
                                           window=window, alpha=alpha)
    z_thresholds = checks_mod.calibrate_thresholds(cheap_ref, margin=margin, floor=constants.Z_FLOOR)

    sub_ref = [r for r in verify_mod.windowed_memorization_results(
        b, prepared_b, alpha=alpha, beta=beta, p=p, thresholds=float("inf"),
        m=spec_b.protocol.num_segments, device=spec_b.train.device)
        if r.name == "subtraction_bound"]
    lambda_thresholds = checks_mod.calibrate_thresholds(
        sub_ref, margin=margin, floor=constants.LAMBDA_FLOOR
    )
    return {**z_thresholds, **lambda_thresholds}


def run(
    spec,
    workdir: str | Path,
    *,
    reuse: bool = False,
    glue_after: int | None = None,
    epsilon_replicates: int = 2,
    calibrate_on_holdout: bool = True,
    threshold_margin: float = constants.THRESHOLD_MARGIN,
    window: int = constants.OUTLIER_WINDOW,
) -> dict:
    """Train A + held-out B, build one glued attack, and verify each with the Appendix A protocol."""
    workdir = Path(workdir)
    m = spec.protocol.num_segments
    glue_after = m // 2 if glue_after is None else glue_after
    alpha = spec.protocol.alpha
    beta = spec.protocol.beta
    sigma = spec.protocol.sigma
    p = spec.protocol.p_quantiles[0] if spec.protocol.p_quantiles else constants.SUBTRACTION_P
    reps = tuple(range(epsilon_replicates)) or (0,)
    spec_b = _shadow_spec(spec)

    def _honest(s, name, note):
        root = workdir / name
        if reuse and (root / paths.MANIFEST_FILE).exists():
            return Transcript.load(root)
        return trainer_mod.train_honest(s, root, overwrite=True, provenance_note=note)

    a = _honest(spec, HONEST_A, "phase-5 verify honest run A")
    b = _honest(spec_b, HONEST_B, "phase-5 verify held-out run B")
    glued = glue_mod.glue(a, b, workdir / GLUED, glue_after=glue_after, overwrite=True)

    prepared = trainer_mod.prepare(spec)          # A's partition; the glued transcript claims it too
    prepared_b = trainer_mod.prepare(spec_b)

    if calibrate_on_holdout:
        thresholds = _calibrate_thresholds(spec_b, prepared_b, b, alpha=alpha, beta=beta, p=p,
                                           margin=threshold_margin, window=window)
    else:
        thresholds = constants.Z_THRESHOLD

    # epsilon from honest re-executions of A (bitwise-identical under strict determinism -> floor).
    cal_segments = sorted({max(1, glue_after), min(m, glue_after + 1)}) or [1]
    calibration: list[float] = []
    for seg in cal_segments:
        calibration.extend(checks_mod.reexecution_errors(a, seg, spec=spec, replicates=reps))
    epsilon = checks_mod.calibrate_epsilon(calibration, margin=constants.EPSILON_MARGIN)

    # -- run the Verifier on each transcript: its own compute, its own verdict ------------
    reports = {}
    for label, t in ((HONEST_A, a), (GLUED, glued)):
        reports[label] = verify_mod.verify(
            t, thresholds=thresholds, epsilon=epsilon, replicates=reps, prepared=prepared,
            alpha=alpha, beta=beta, sigma=sigma, p=p, run_4b=True,
        )

    # -- tables ---------------------------------------------------------------------------
    tables: dict[str, list[dict]] = {"verify_checks": [], "verify_verdict": [], "verify_cost": []}
    per_config: dict[str, tuple] = {}
    for label, t in ((HONEST_A, a), (GLUED, glued)):
        rep = reports[label]
        for row in rep.check_rows():
            tables["verify_checks"].append({"config": label, **row})
        tables["verify_verdict"].append(rep.verdict_row(label))
        tables["verify_cost"].extend(rep.cost_rows(label))
        per_config[label] = (rep.results, evaluation.ground_truth(t, m))
    tables["union_detection"] = evaluation.union_detection(per_config)
    conf_rows, conf_agg = evaluation.confusion_table(per_config)
    tables["confusion"] = conf_rows
    tables["confusion_aggregate"] = conf_agg

    summary = {
        "spec": spec.summary(),
        "glue_after": glue_after,
        "epsilon": epsilon,
        "epsilon_margin": constants.EPSILON_MARGIN,
        "epsilon_calibration_errors": calibration,
        "thresholds_used": thresholds,
        "calibrated_on_holdout": calibrate_on_holdout,
        "alpha": alpha, "beta": beta, "sigma": sigma, "p": p, "num_segments": m,
        "steps_skipped": reports[HONEST_A].steps_skipped,
        "verdicts": {label: reports[label].verdict_row(label) for label in (HONEST_A, GLUED)},
        "cost": {label: reports[label].cost.summary() for label in (HONEST_A, GLUED)},
        "transcripts": {HONEST_A: str(a.root), HONEST_B: str(b.root), GLUED: str(glued.root)},
    }
    return {"tables": tables, "summary": summary,
            "reports": reports, "transcripts": {HONEST_A: a, HONEST_B: b, GLUED: glued}}


# -- accessors for the claim tests ------------------------------------------------------

def verdict_of(out: dict, config: str) -> str:
    return out["reports"][config].verdict


def cost_pct(out: dict, config: str) -> float:
    return out["reports"][config].cost.verifier_pct
