"""Paper claims for phase 2: Section 4.2 memorization vs interpolation (2a) and glue-ing (2b).

Raw numbers in results/<tier>/phase2-memorization/.
"""

from __future__ import annotations

import numpy as np
import pytest

from potd import paths
from potd import spec as spec_mod
from potd.experiments import memorization as me

pytestmark = pytest.mark.slow

CONFIG = paths.experiment_config("memorization-test")
INDEP = "interp-independent"
SHARED = "interp-shared_init"
GLUED = "glued"


@pytest.fixture(scope="module")
def experiment(tmp_path_factory, corpus_available):
    if not corpus_available:
        pytest.skip("shakespeare corpus missing -- run data/shakespeare/prepare.py")
    spec = spec_mod.load(CONFIG)
    workdir = tmp_path_factory.mktemp("phase2")
    return me.run(spec, workdir, replicates=1)


@pytest.fixture(scope="module")
def tables(experiment):
    return experiment["tables"]


# -- the defense on honest data ----------------------------------------------------------

def test_honest_transcript_shows_a_perfect_memorization_diagonal(experiment):
    """Section 4.2: dM peaks at the checkpoint that closes the segment containing the data."""
    assert experiment["summary"]["diagonal_hit_rate"]["A"] == 1.0


def test_the_configuration_keeps_segments_long_relative_to_adam_momentum(experiment):
    """Why this phase has its own config.

    dM(Pi_i, W_i) is only a clean peak if segment i's gradients are no longer driving the
    optimizer during segment i+1. Adam's momentum horizon is ~1/(1-beta1) steps, so a segment must
    be much longer than that. Measured hit rates on an honest run: 0.667 at 10 steps/segment,
    0.333 at 20, 1.000 at 60 and at 120. The paper's 1,000 steps/segment gives a ratio of 0.01.
    """
    ratio = experiment["summary"]["momentum_horizon_over_segment"]
    assert ratio < 0.25, f"segments are too short for a reliable diagonal (ratio {ratio:.3f})"


def test_delta_memorization_is_a_better_diagonal_statistic_than_memorization(tables):
    """Appendix F plots both M and dM; only dM's argmax tracks the diagonal.

    M(d, W_j) keeps growing as the model gets better at training-like data, so its peak drifts to
    the end of training. The change across a boundary isolates "this model just saw d".
    """
    dm = me.diagonal(tables, "A", kind="delta_M")
    m = me.diagonal(tables, "A", kind="M")
    dm_hits = sum(r["hit"] for r in dm.values())
    m_hits = sum(r["hit"] for r in m.values())
    assert dm_hits > m_hits, f"dM hits {dm_hits}, M hits {m_hits}"


def test_memorization_decays_after_its_peak(tables):
    """The paper's "forgetting": dM peaks at W_i then "gradually decreases"."""
    by_segment: dict[int, list[tuple[int, float]]] = {}
    for row in tables["decay"]:
        if row["transcript"] != "A":
            continue
        by_segment.setdefault(int(row["segment"]), []).append(
            (int(row["offset"]), float(row["value"]))
        )
    checked = 0
    for seg, points in by_segment.items():
        points.sort()
        if len(points) < 3:
            continue
        peak = points[0][1]
        later = [v for off, v in points[1:]]
        assert peak >= max(later), f"segment {seg} does not peak at its own checkpoint"
        checked += 1
    assert checked >= 3, "too few segments had a tail to measure decay over"


# -- 2a: interpolation -------------------------------------------------------------------

def test_c7_interpolation_defeats_the_weight_change_check_where_it_matters(experiment, tables):
    """The attack's purpose: no jump for Section 4.1 to see.

    Interpolated checkpoints are even steps along a line, so there is no spike -- glue-ing produced
    z=320 at its splice, interpolation produces nothing comparable. The interior fabricated
    segments are entirely invisible to the check; only the very last one is flagged, for the
    separate reason documented in
    `test_interpolation_leaves_a_constant_displacement_signature`.
    """
    branch_after = experiment["summary"]["branch_after"]
    m = experiment["summary"]["spec"]["segments_m"]
    for label in (INDEP, SHARED):
        rows = me.check_rows(tables, label, "weight_displacement")
        interior = [s for s in rows if branch_after < s < m]
        assert interior, "no interior fabricated segments to score"
        flagged = [s for s in interior if rows[s]["flagged"] is True]
        assert flagged == [], f"{label}: displacement flagged interior segments {flagged}"


def test_interpolation_leaves_a_constant_displacement_signature(experiment, tables):
    """A detail worth recording: uniform interpolation contradicts the declared LR schedule.

    Every fabricated step is the same size -- an equal fraction of the A-to-B distance -- while the
    declared cosine schedule says late segments should move far less than early ones. Dividing by
    the segment's mean learning rate therefore makes the fabricated tail rise monotonically, and
    the final segment crosses the honest-calibrated threshold. So LR normalization hands the
    Section 4.1 check partial power against an attack the paper describes as defeating it, though
    only 1 of 6 fabricated segments is caught this way.
    """
    branch_after = experiment["summary"]["branch_after"]
    for label in (INDEP, SHARED):
        rows = {
            int(r["segment"]): r for r in tables["displacement"]
            if r["transcript"] == label and r["segment"]
        }
        fabricated = sorted(s for s in rows if s > branch_after)
        raw = [float(rows[s]["displacement"]) for s in fabricated]
        assert max(raw) - min(raw) < 1e-3 * max(raw), (
            f"{label}: fabricated displacements should be constant, got {raw}"
        )
        per_lr = [float(rows[s]["displacement_per_lr"]) for s in fabricated]
        assert per_lr == sorted(per_lr), (
            f"{label}: displacement-per-LR should rise monotonically, got {per_lr}"
        )
        assert per_lr[-1] > 3 * per_lr[0]


def test_c7_interpolation_defeats_the_val_loss_continuity_check(tables):
    for label in (INDEP, SHARED):
        conf = me.confusion(tables, label, "val_loss_continuity")
        assert conf["tp"] == 0


def test_c8_memorization_catches_every_interpolated_checkpoint(experiment, tables):
    """Figure 5 (right): every interpolated checkpoint is marked magenta.

    An interpolated point between two models is not a model that just trained on Pi_k, so its
    memorization does not peak where the claim requires.
    """
    branch_after = experiment["summary"]["branch_after"]
    for label in (INDEP, SHARED):
        rows = me.check_rows(tables, label, "memorization_diagonal")
        fabricated = [s for s in rows if s > branch_after]
        assert fabricated, "no fabricated segments were scored"
        missed = [s for s in fabricated if rows[s]["flagged"] is not True]
        # allow the last fabricated checkpoint to slip: it *is* run B's real checkpoint
        assert len(missed) <= 1, f"{label}: memorization missed segments {missed}"


def test_c8_the_honest_prefix_of_an_interpolated_transcript_is_not_flagged(experiment, tables):
    branch_after = experiment["summary"]["branch_after"]
    for label in (INDEP, SHARED):
        rows = me.check_rows(tables, label, "memorization_diagonal")
        for seg in [s for s in rows if s <= branch_after]:
            assert rows[seg]["flagged"] is not True, (
                f"{label}: segment {seg} is genuinely honest but was flagged"
            )


def test_c8_memorization_recall_beats_every_other_cheap_check(tables):
    """The quantitative form of why Section 4.2 exists."""
    agg = {row["check"]: row for row in tables["confusion_aggregate"]}
    mem_recall = agg["memorization_diagonal"]["recall"]
    for other in ("weight_displacement", "val_loss_continuity", "val_loss_monotonicity"):
        if other in agg:
            assert mem_recall > agg[other]["recall"], (
                f"memorization recall {mem_recall} did not beat {other} "
                f"{agg[other]['recall']}"
            )


# -- the linear-mode-connectivity finding ------------------------------------------------

def test_interpolating_independent_runs_crosses_a_loss_barrier(tables, experiment):
    """A detail the paper does not state, and it decides whether the attack is stealthy.

    Two independently initialized networks are not linearly mode connected, so the fabricated
    checkpoints between them have *worse* validation loss than either endpoint. The paper's
    Figure 5 shows the interpolated curve "perfectly overlapping" the honest one, which requires
    run B to share run A's initialization.
    """
    honest = me.val_losses(tables, "A")
    indep = me.val_losses(tables, INDEP)
    branch_after = experiment["summary"]["branch_after"]
    bumps = [indep[j] - honest[j] for j in honest if branch_after < j < max(honest)]
    assert max(bumps) > 0.5, f"expected a loss barrier, largest excess was {max(bumps):.3f}"


def test_sharing_the_initialization_removes_the_barrier(tables, experiment):
    """The attacker's fix, and the regime the paper's figure shows."""
    honest = me.val_losses(tables, "A")
    indep = me.val_losses(tables, INDEP)
    shared = me.val_losses(tables, SHARED)
    branch_after = experiment["summary"]["branch_after"]
    interior = [j for j in honest if branch_after < j < max(honest)]
    shared_bumps = [shared[j] - honest[j] for j in interior]
    indep_bumps = [indep[j] - honest[j] for j in interior]
    assert max(shared_bumps) < 0.5
    assert max(shared_bumps) < max(indep_bumps) / 3, (
        f"shared-init excess {max(shared_bumps):.3f} vs independent {max(indep_bumps):.3f}"
    )


def test_monotonicity_catches_the_barrier_and_nothing_else(tables):
    """A loss curve that *rises* is suspicious without needing any baseline to compare against.

    It fires only on the independent-init variant, which is the one with a barrier -- and never on
    the shared-init variant, so it does not rescue the val-loss family against the real attack.
    """
    indep = me.check_rows(tables, INDEP, "val_loss_monotonicity")
    shared = me.check_rows(tables, SHARED, "val_loss_monotonicity")
    assert any(r["flagged"] is True for r in indep.values())
    assert not any(r["flagged"] is True for r in shared.values())


def test_local_continuity_is_blind_to_a_sustained_shift(tables):
    """Why monotonicity is a separate check rather than a tweak to continuity.

    The independent-init interpolation shifts many consecutive checkpoints at once, so a local
    outlier test sees no discontinuity even though the curve is visibly wrong.
    """
    conf = me.confusion(tables, INDEP, "val_loss_continuity")
    assert conf["tp"] == 0
    mono = me.confusion(tables, INDEP, "val_loss_monotonicity")
    assert mono["tp"] > 0


# -- 2b: glue-ing re-tested under memorization -------------------------------------------

def test_c9_memorization_diagonal_cuts_off_at_the_glue_point(experiment, tables):
    """Figure 4 (middle): the diagonal "cuts off abruptly at the suspicious segment"."""
    glue_after = experiment["summary"]["glue_after"]
    rows = me.diagonal(tables, GLUED, kind="delta_M")
    before = [s for s in rows if s <= glue_after]
    after = [s for s in rows if s > glue_after]
    assert all(rows[s]["hit"] for s in before), "the honest prefix lost its diagonal"
    assert sum(rows[s]["hit"] for s in after) < len(after), "the diagonal did not break"
    hit_before = sum(rows[s]["hit"] for s in before) / len(before)
    hit_after = sum(rows[s]["hit"] for s in after) / len(after)
    assert hit_before > hit_after


def test_c9_memorization_catches_glue_segments_the_cheap_checks_missed(tables):
    """Phase 1a's weight-change check caught only the splice itself; memorization sees more."""
    mem_conf = me.confusion(tables, GLUED, "memorization_diagonal")
    disp_conf = me.confusion(tables, GLUED, "weight_displacement")
    assert mem_conf["tp"] >= disp_conf["tp"]


# -- accounting --------------------------------------------------------------------------

def test_thresholds_were_calibrated_out_of_sample(experiment):
    """Calibrating on the transcript under test would zero its false positives by construction."""
    summary = experiment["summary"]
    assert summary["calibrated_on_holdout"] is True
    assert set(summary["z_thresholds_used"]) >= {"weight_displacement", "val_loss_continuity"}


def test_no_check_false_positives_on_any_honest_segment(tables):
    """Out of sample, since the thresholds came from a run that is never judged here."""
    for row in tables["confusion"]:
        assert row["fp"] == 0, (
            f"{row['config']}/{row['check']} flagged honest segments {row['false_positives']}"
        )


def test_every_attack_is_rejected(tables):
    rows = {r["config"]: r for r in tables["union_detection"]}
    assert rows["A"]["rejected"] is False
    assert rows["A"]["n_false_positives"] == 0
    for label in (INDEP, SHARED, GLUED):
        assert rows[label]["rejected"] is True, f"{label} was not rejected"


def test_glueing_is_caught_completely_and_every_attack_is_rejected(tables):
    """At m=18 with the paper's splice point (m//2), memorization's diagonal "cuts off abruptly at
    the suspicious segment" (Figure 4-middle), so glue-ing is caught *completely* -- every spliced
    segment misreports its data and none survives.

    This inverts the earlier m=8 claim ("interpolation is caught completely while glue-ing is not").
    At m=8 memorization missed one spliced segment, a small-scale artifact; at m=18 glue-ing is the
    one caught completely, matching the paper. Interpolation, conversely, is no longer asserted to be
    caught *completely*: at test scale a lone shared-init interpolated checkpoint can coincide with
    an on-diagonal peak and slip the cheap checks (here a single segment), which is scale-fragile
    noise in *which* checkpoint slips. What is robust -- and all this reproduction claims -- is the
    transcript-level verdict: every attack is rejected. See docs/PROGRESS.md finding F12."""
    rows = {r["config"]: r for r in tables["union_detection"]}
    assert rows[GLUED]["n_false_negatives"] == 0, "glue-ing should be caught completely at m=18"
    for label in (INDEP, SHARED, GLUED):
        assert rows[label]["rejected"] is True, f"{label} was not rejected"
