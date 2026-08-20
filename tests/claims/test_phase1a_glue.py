"""Paper claims for phase 1a: Section 4.1 checks vs the glue-ing attack (Figure 4).

Each test asserts the *direction* the paper claims, never a figure-derived magnitude. Raw numbers
live in results/<tier>/phase1a-glue/. These run at test scale in CI and are re-run at larger
scale by pointing the fixture's config elsewhere.
"""

from __future__ import annotations

import numpy as np
import pytest

from potd import paths
from potd import spec as spec_mod
from potd.experiments import glue_attack as ga

pytestmark = pytest.mark.slow

CONFIG = paths.experiment_config("glue-test")


@pytest.fixture(scope="module")
def experiment(tmp_path_factory, corpus_available):
    if not corpus_available:
        pytest.skip("shakespeare corpus missing -- run data/shakespeare/prepare.py")
    spec = spec_mod.load(CONFIG)
    workdir = tmp_path_factory.mktemp("phase1a")
    return ga.run(spec, workdir, epsilon_replicates=2)


@pytest.fixture(scope="module")
def tables(experiment):
    return experiment["tables"]


@pytest.fixture(scope="module")
def zt(experiment):
    """The outlier thresholds actually in force, calibrated on the held-out honest run B.

    Not a constant: the paper gives no numeric threshold, so a fixed z of 4.0 would be a guess
    the tests then enshrine. Asserting against the calibrated value tests the check as it is
    actually run (caveats C1/C2).
    """
    used = experiment["summary"]["z_thresholds_used"]
    assert experiment["summary"]["calibrated_on_holdout"]
    assert isinstance(used, dict), "expected per-check calibrated thresholds"
    return used


@pytest.fixture(scope="module")
def glue_segment(experiment):
    return experiment["summary"]["glue_segment"]


# -- C1 ---------------------------------------------------------------------------------

def test_c1_glue_point_is_a_weight_displacement_outlier(tables, glue_segment, zt):
    """Figure 4 (left): "an abrupt jump/spike at the gluing point versus normal smooth
    progression". ||W_j^B - W_i^A|| between two independent runs is far larger than any honest
    segment's step.
    """
    limit = zt["weight_displacement"]
    z_glue = ga.z_at(tables, ga.GLUED, "weight_displacement", glue_segment)
    z_others = ga.max_abs_z(tables, ga.GLUED, "weight_displacement", exclude={glue_segment})
    assert z_glue > limit, f"glue point z={z_glue:.2f} did not exceed the threshold {limit:.2f}"
    assert z_glue > 5 * z_others, (
        f"glue point z={z_glue:.2f} is not clearly separated from the rest (max {z_others:.2f})"
    )


def test_c1_glue_displacement_dwarfs_honest_displacements(tables, glue_segment):
    glued = ga.displacement_at(tables, ga.GLUED, glue_segment)
    honest = [
        float(r["displacement"]) for r in tables["displacement"]
        if r["transcript"] == ga.HONEST_A and np.isfinite(r["displacement"])
    ]
    assert glued > 5 * max(honest), (
        f"glue step {glued:.3f} vs largest honest step {max(honest):.3f}"
    )


def test_c1_the_glue_point_is_the_top_scoring_segment(tables, glue_segment):
    scored = [
        (float(r["statistic"]), r["segment"]) for r in tables["checks"]
        if r["transcript"] == ga.GLUED and r["check"] == "weight_displacement"
    ]
    assert max(scored)[1] == glue_segment


# -- C2: negative control ---------------------------------------------------------------

def test_c2_val_loss_trajectory_does_not_catch_a_same_stage_glue(tables, glue_segment, zt):
    """The loss curve alone is *not* a defense against glue-ing.

    Two independent runs of the same architecture on the same corpus reach similar validation
    loss at the same step, so splicing B's checkpoint i+1 onto A's checkpoint i leaves the
    trajectory smooth. This is why the paper attributes Figure 4's detection to the weight-change
    spike and to memorization rather than to the validation loss.
    """
    z_glue = ga.z_at(tables, ga.GLUED, "val_loss_continuity", glue_segment)
    assert z_glue < zt["val_loss_continuity"], (
        f"val-loss continuity flagged the glue point (z={z_glue:.2f}); the expectation is that "
        "it does not, which is what motivates the memorization tests"
    )


def test_c2_val_loss_is_continuous_across_the_splice(tables, glue_segment):
    """The recomputed loss at the spliced checkpoint is close to its predecessor's."""
    traj = {r["checkpoint"]: r["val_loss_recomputed"] for r in tables["val_loss"]
            if r["transcript"] == ga.GLUED}
    before, after = traj[glue_segment - 1], traj[glue_segment]
    honest_steps = [
        abs(b - a) for a, b in zip(
            [traj[i] for i in sorted(traj)][:-1], [traj[i] for i in sorted(traj)][1:]
        )
    ]
    assert abs(after - before) <= 3 * float(np.median(honest_steps))


# -- C3 ---------------------------------------------------------------------------------

def test_c3_honest_transcript_is_not_flagged_by_the_cheap_checks(experiment):
    verdict = experiment["summary"]["verdicts"][ga.HONEST_A]
    assert verdict["suspicious_segments"] == [], (
        f"honest run was flagged: {verdict}"
    )


def test_c3_honest_reexecution_error_is_below_epsilon(experiment, tables):
    """Every honest re-execution used for calibration is, by construction, within epsilon."""
    epsilon = experiment["summary"]["epsilon"]
    honest = [
        float(r["eq1_error"]) for r in tables["retraining"] if r["transcript"] == ga.HONEST_A
    ]
    assert honest, "no honest re-executions were recorded"
    assert max(honest) <= epsilon


def test_c3_strict_determinism_makes_honest_reexecution_exact(experiment, tables):
    """In strict mode an honest re-execution is bitwise identical, so Eq. 1's error is 0."""
    assert experiment["summary"]["spec"]["determinism"] == "strict"
    honest = [
        float(r["eq1_error"]) for r in tables["retraining"] if r["transcript"] == ga.HONEST_A
    ]
    assert all(e == 0.0 for e in honest), f"honest errors were not exactly zero: {honest}"


# -- C4 ---------------------------------------------------------------------------------

def test_c4_retraining_catches_the_glue_point(experiment, tables, glue_segment):
    """Appendix A step 6: re-executing the spliced segment from W_i^A cannot reach W_j^B."""
    epsilon = experiment["summary"]["epsilon"]
    errors = ga.eq1_errors(tables, ga.GLUED, glue_segment)
    assert errors, "the glue-point segment was not re-executed"
    assert min(errors) > epsilon
    assert min(errors) > 0.1, (
        f"Eq. 1 error at the glue point was only {min(errors):.3g}; expected order 1, since "
        "the re-executed weights land nowhere near another run's checkpoint"
    )


def test_c4_pre_glue_segment_still_verifies(tables, glue_segment):
    """Everything before the splice is genuinely run A, so it must still reproduce."""
    errors = ga.eq1_errors(tables, ga.GLUED, glue_segment - 1)
    assert errors and max(errors) == 0.0


def test_c4_post_glue_segments_also_fail(experiment, tables, glue_segment):
    """B's later segments were trained on B's data, not on the claimed Pi_i."""
    epsilon = experiment["summary"]["epsilon"]
    post = [
        float(r["eq1_error"]) for r in tables["retraining"]
        if r["transcript"] == ga.GLUED and r["role"] == "post_glue"
    ]
    if not post:
        pytest.skip("no post-glue segment was probed at this scale")
    assert min(post) > epsilon


def test_c4_glue_point_error_exceeds_post_glue_error(tables, glue_segment):
    """The splice itself is the worst offender: two unrelated weight vectors, not just wrong data."""
    at_glue = min(ga.eq1_errors(tables, ga.GLUED, glue_segment))
    post = [
        float(r["eq1_error"]) for r in tables["retraining"]
        if r["transcript"] == ga.GLUED and r["role"] == "post_glue"
    ]
    if not post:
        pytest.skip("no post-glue segment was probed at this scale")
    assert at_glue > min(post)


# -- integrity is not a defense ---------------------------------------------------------

def test_hash_integrity_alone_does_not_detect_the_attack(experiment):
    """A Prover hashes whatever it publishes, so self-consistent hashes prove nothing.

    Worth stating because it is the one check that costs nothing: it establishes that the
    transcript was not corrupted in transit, not that it is honest.
    """
    glued = experiment["transcripts"][ga.GLUED]
    assert glued.verify_integrity() == []


# -- detection accounting: both error directions -----------------------------------------

def _conf(tables, config, check):
    for row in tables["confusion"]:
        if row["config"] == config and row["check"] == check:
            return row
    raise KeyError(f"no confusion row for {config}/{check}")


def test_no_check_raises_a_false_positive_on_the_honest_transcript(tables):
    """The other half of "detected": a check that fires on honest segments costs real compute."""
    rows = [r for r in tables["confusion"] if r["config"] == ga.HONEST_A]
    assert rows, "the honest transcript was not scored"
    for row in rows:
        assert row["fp"] == 0, f"{row['check']} false-positived on {row['false_positives']}"
        assert row["examined_honest"] > 0


def test_no_check_raises_a_false_positive_on_the_glued_transcripts_honest_prefix(tables):
    for row in tables["confusion"]:
        if row["config"] != ga.GLUED:
            continue
        assert row["fp"] == 0, f"{row['check']} false-positived on {row['false_positives']}"


def test_retraining_never_misses_a_tampered_segment_it_examined(tables):
    row = _conf(tables, ga.GLUED, "segment_retraining")
    assert row["fn"] == 0, f"retraining missed segments {row['false_negatives']}"
    assert row["recall"] == 1.0
    # ... but it is deliberately not run everywhere, and the report must say so
    assert row["tampered_coverage"] < 1.0


def test_the_cheap_checks_have_substantial_false_negative_rates(tables):
    """Glue-ing taints every post-splice segment, and the cheap checks see only the splice.

    Weight displacement flags the discontinuity itself; segments after it were trained normally
    (on run B's data) so their step sizes look ordinary. This is the quantitative form of why the
    paper needs memorization and retraining on top of the Proof-of-Learning tools.
    """
    disp = _conf(tables, ga.GLUED, "weight_displacement")
    val = _conf(tables, ga.GLUED, "val_loss_continuity")
    assert disp["fn"] > 0 and disp["recall"] < 1.0
    assert val["fn"] == val["examined_tampered"] and val["recall"] == 0.0


def test_the_transcript_is_rejected_overall_with_no_false_positives(tables):
    rows = {r["config"]: r for r in tables["union_detection"]}
    assert rows[ga.GLUED]["rejected"] is True
    assert rows[ga.GLUED]["n_false_positives"] == 0
    assert rows[ga.HONEST_A]["rejected"] is False
    assert rows[ga.HONEST_A]["n_false_positives"] == 0


def test_the_glued_transcript_claims_run_as_dataset_and_seed(experiment):
    """The attack's lie: run A's commitment with run B's weights."""
    a = experiment["transcripts"][ga.HONEST_A]
    b = experiment["transcripts"][ga.HONEST_B]
    glued = experiment["transcripts"][ga.GLUED]
    assert glued.manifest["seed"] == a.manifest["seed"]
    assert glued.manifest["seed"] != b.manifest["seed"], "run B must be an independent run"
    # and the spliced weights really are B's, not A's
    seg = experiment["summary"]["glue_segment"]
    import torch

    assert torch.equal(glued.weights_vector(seg), b.weights_vector(seg))
    assert not torch.equal(glued.weights_vector(seg), a.weights_vector(seg))
