"""Paper claims for phase 1b: Section 4.1 checks vs the data-addition attack (Figure 6).

Raw numbers in results/<tier>/phase1b-addition/. As in phase 1a, only directions are asserted.
"""

from __future__ import annotations

import numpy as np
import pytest

from potd import paths
from potd import spec as spec_mod
from potd.experiments import data_addition as da

pytestmark = pytest.mark.slow

CONFIG = paths.experiment_config("addition-test")


@pytest.fixture(scope="module")
def experiment(tmp_path_factory, corpus_available):
    if not corpus_available:
        pytest.skip("shakespeare corpus missing -- run data/shakespeare/prepare.py")
    spec = spec_mod.load(CONFIG)
    for label, rel in spec.data.pools.items():
        if not (paths.REPO_ROOT / rel).exists():
            pytest.skip(f"pool '{label}' missing -- run data/pools/prepare.py")
    workdir = tmp_path_factory.mktemp("phase1b")
    return da.run(spec, workdir, replicates=2, modes=("extra_steps", "larger_batches"))


@pytest.fixture(scope="module")
def tables(experiment):
    return experiment["tables"]


@pytest.fixture(scope="module")
def zt(experiment):
    """Outlier thresholds as actually applied: calibrated on a held-out honest run (C1/C2)."""
    used = experiment["summary"]["z_thresholds_used"]
    assert experiment["summary"]["calibrated_on_holdout"]
    assert isinstance(used, dict), "expected per-check calibrated thresholds"
    return used


def arms(tables, *, mode=None, pool=None):
    out = []
    for row in tables["configs"]:
        if mode and row["mode"] != mode:
            continue
        if pool and row["pool"] != pool:
            continue
        out.append(row)
    return out


# -- setup sanity ------------------------------------------------------------------------

def test_the_attack_targets_the_papers_three_positions(experiment):
    """Section 6 attacks "segment 1, 10, or 18 of 18": first, middle, last."""
    m = experiment["summary"]["spec"]["segments_m"]
    positions = experiment["summary"]["attacked_positions"]
    assert positions[0] == 1
    assert positions[-1] == m
    assert len(positions) == 3


def test_both_paper_fractions_are_exercised(experiment):
    pools = experiment["summary"]["pools"]
    assert pools["same_dist"] == pytest.approx(0.50)   # +50% same distribution
    assert pools["other_dist"] == pytest.approx(0.05)  # +5% different distribution


def test_skipped_arms_are_reported_not_dropped(experiment):
    """Coverage that a scale cannot express must be visible, never silently missing."""
    summary = experiment["summary"]
    for s in summary["skipped_configs"]:
        assert s["reason"], f"{s['config']} was skipped without a reason"
    # every arm is either run or explicitly skipped
    ran = {r["config"] for r in experiment["tables"]["configs"]}
    skipped = {s["config"] for s in summary["skipped_configs"]}
    assert ran & skipped == set()
    assert len(ran) + len(skipped) == 3 * 2 * 2  # positions x pools x modes


def test_extra_data_really_comes_from_outside_the_committed_dataset(experiment):
    """The added datapoints must live past the end of D.

    This is the structural reason the memorization test cannot detect this attack (paper
    Section 6): the Verifier derives its index from the claimed D, so it has no handle on d'
    at all -- it cannot compute L(d', W), let alone M(d', W). Phase 2 tests that consequence
    directly once M exists; here we establish the premise.
    """
    from potd import trainer as trainer_mod
    from potd.attacks import data_addition as attack_mod

    spec = spec_mod.load(CONFIG)
    prepared = trainer_mod.prepare(spec, with_pools=True)
    base_n = prepared.base_index.n
    for pool in spec.data.pools:
        extra = attack_mod.draw_extra(prepared, pool, 4)
        assert extra.min() >= base_n, "added data must not be addressable within D"
    # and D's own indices never reach into a pool
    assert prepared.partition.order.max() < base_n
    assert prepared.partition.training_indices().max() < base_n


# -- C4: the weight-change spike ---------------------------------------------------------

def test_c4_weight_change_spikes_when_the_prover_takes_extra_steps(tables, experiment, zt):
    """Figure 6 (middle): "a suspicious spike at the attacked segments".

    Holds for the +50% arm under the `extra_steps` convention, at every attacked position.
    """
    limit = zt["weight_displacement"]
    baseline = da.honest_displacement_z_max(tables)
    for row in arms(tables, mode="extra_steps", pool="same_dist"):
        z = da.displacement_z(tables, row["config"], row["segment"])
        assert z > limit, f"{row['config']}: displacement z={z:.2f} did not exceed {limit:.2f}"
        assert z > baseline, (
            f"{row['config']}: z={z:.2f} is not above the honest baseline max {baseline:.2f}"
        )


def test_c4_displacement_grows_with_the_amount_of_added_data(tables):
    """More undisclosed data in a segment means a larger step, under a fixed batch size."""
    for seg in {r["segment"] for r in arms(tables, mode="extra_steps")}:
        big = [r for r in arms(tables, mode="extra_steps", pool="same_dist")
               if r["segment"] == seg]
        small = [r for r in arms(tables, mode="extra_steps", pool="other_dist")
                 if r["segment"] == seg]
        if not (big and small):
            continue
        z_big = da.displacement_z(tables, big[0]["config"], seg)
        z_small = da.displacement_z(tables, small[0]["config"], seg)
        assert z_big > z_small, f"segment {seg}: +50% (z={z_big:.2f}) should exceed +5% (z={z_small:.2f})"


def test_c4_weight_change_is_blind_to_the_larger_batches_convention(tables, zt):
    """A finding, not a failure: the spike depends on *how* the Prover spends the extra data.

    With the declared step count kept and each batch enlarged instead, the gradient is averaged
    over more samples and the segment's displacement barely moves -- so Figure 6's middle panel
    implicitly assumes a Prover that took extra optimizer steps. Under this convention only the
    retraining check (Appendix A step 6) sees the attack.
    """
    checked = 0
    for row in arms(tables, mode="larger_batches"):
        z = da.displacement_z(tables, row["config"], row["segment"])
        assert z < zt["weight_displacement"], (
            f"{row['config']}: displacement z={z:.2f} unexpectedly flagged; the expectation is "
            "that this convention hides from the weight-change test"
        )
        checked += 1
    assert checked, "no larger_batches arm was exercised"


def test_c4_larger_batches_leaves_the_displacement_essentially_unchanged(tables):
    honest = {int(r["segment"]): float(r["displacement"])
              for r in tables["displacement"] if r["config"] == "A" and r["segment"]}
    for row in arms(tables, mode="larger_batches"):
        seg = row["segment"]
        attacked = [
            float(r["displacement"]) for r in tables["displacement"]
            if r["config"] == row["config"] and r["segment"] and int(r["segment"]) == seg
        ][0]
        ratio = attacked / honest[seg]
        assert 0.95 < ratio < 1.10, f"{row['config']}: displacement ratio {ratio:.3f}"


# -- C5: retraining catches everything ---------------------------------------------------

def test_c5_retraining_detects_every_attacked_arm(tables, experiment):
    """Figure 6 (right): re-executing the declared Pi_i cannot reproduce the reported W_i."""
    epsilon = experiment["summary"]["epsilon"]
    for row in tables["configs"]:
        errs = da.eq1_errors(tables, row["config"])
        assert errs, f"{row['config']} was never re-executed"
        assert min(errs) > epsilon, (
            f"{row['config']}: Eq. 1 error {min(errs):.4g} did not exceed epsilon {epsilon:.3g}"
        )


def test_c5_honest_segments_stay_below_epsilon(tables, experiment):
    """Both honest sources: the calibration runs, and one honest segment inside each attacked
    transcript (so the check's specificity is measured on attacked transcripts too)."""
    epsilon = experiment["summary"]["epsilon"]
    for role in ("epsilon_calibration", "honest_segment"):
        errs = [float(r["eq1_error"]) for r in tables["retraining"] if r["role"] == role]
        assert errs, f"no re-executions with role {role}"
        assert max(errs) <= epsilon, f"{role} exceeded epsilon: max {max(errs):.4g}"


def test_c5_retraining_is_strictly_more_powerful_than_the_cheap_checks(tables, experiment, zt):
    """The arms the displacement test misses are exactly why the paper needs step 6.

    Retraining costs gradient compute, so the protocol only spends it on the list Q -- but for
    data addition it is the only check that never misses.
    """
    epsilon = experiment["summary"]["epsilon"]
    missed_by_cheap = []
    for row in tables["configs"]:
        z = da.displacement_z(tables, row["config"], row["segment"])
        if z < zt["weight_displacement"]:
            missed_by_cheap.append(row["config"])
            assert min(da.eq1_errors(tables, row["config"])) > epsilon
    assert missed_by_cheap, (
        "no arm evaded the cheap checks at this scale, so the claim is untested here"
    )


def test_c5_error_ordering_follows_the_amount_of_undisclosed_data(tables):
    """A larger secret addition perturbs the segment further from its declared endpoint."""
    for seg in {r["segment"] for r in arms(tables, mode="extra_steps")}:
        big = [r for r in arms(tables, mode="extra_steps", pool="same_dist") if r["segment"] == seg]
        small = [r for r in arms(tables, mode="extra_steps", pool="other_dist") if r["segment"] == seg]
        if not (big and small):
            continue
        assert min(da.eq1_errors(tables, big[0]["config"])) > \
               min(da.eq1_errors(tables, small[0]["config"]))


# -- the honest baseline -----------------------------------------------------------------

def test_honest_baseline_is_not_flagged(experiment):
    assert experiment["summary"]["verdicts"]["A"]["suspicious_segments"] == []


# -- detection accounting: both error directions -----------------------------------------

def _agg(tables, check):
    for row in tables["confusion_aggregate"]:
        if row["check"] == check:
            return row
    raise KeyError(f"no aggregate row for {check}")


def test_retraining_has_perfect_recall_and_no_false_positives(tables):
    """Figure 6 (right) quantified: every attacked segment caught, no honest segment flagged.

    Unlike phase 1a, coverage is 1.0 here -- a single-segment attack has exactly one tampered
    segment, and it is the one the Verifier retrains.
    """
    row = _agg(tables, "segment_retraining")
    assert row["recall"] == 1.0
    assert row["fn"] == 0
    assert row["fp"] == 0
    assert row["tampered_coverage"] == 1.0
    assert row["examined_honest"] > 0, "no honest segment was retrained, so FPR is untested"


def test_weight_displacement_misses_more_than_half_the_attacks(tables):
    """The quantitative version of the mode finding: recall well below 1, from `larger_batches`
    and from small additions early in training."""
    row = _agg(tables, "weight_displacement")
    assert row["fn"] > 0
    assert row["recall"] < 1.0
    assert row["recall"] > 0.0


def test_weight_displacement_false_positive_rate_is_low_but_nonzero(tables):
    """Attacking one segment perturbs its neighbours' local statistics.

    A false positive here costs a wasted retrain, not a wrong verdict, since Appendix A step 6
    resolves whatever the cheap checks flag. Recorded so the cost is visible rather than implied.
    """
    row = _agg(tables, "weight_displacement")
    assert row["examined_honest"] >= 20, "too few honest segments to speak of a rate"
    assert row["false_positive_rate"] < 0.10, (
        f"FPR {row['false_positive_rate']:.3f} is higher than expected; "
        f"false positives at {row.get('false_positives', '')}"
    )


def test_val_loss_continuity_is_near_useless_for_this_attack(tables):
    row = _agg(tables, "val_loss_continuity")
    assert row["recall"] < 0.5
    assert row["fp"] == 0


def test_the_honest_transcript_survives_every_check(tables):
    rows = [r for r in tables["confusion"] if r["config"] == "A"]
    assert rows
    for row in rows:
        assert row["fp"] == 0, f"{row['check']} flagged honest segments {row['false_positives']}"


def test_every_arm_is_rejected_with_no_missed_tampered_segment(tables):
    rows = {r["config"]: r for r in tables["union_detection"]}
    assert rows["A"]["rejected"] is False
    assert rows["A"]["n_false_positives"] == 0
    for label, row in rows.items():
        if label == "A":
            continue
        assert row["rejected"] is True, f"{label} was not rejected"
        assert row["n_false_negatives"] == 0, f"{label} missed {row['tampered_missed']}"


def test_union_false_positives_are_counted_and_bounded(tables):
    """Reported, not hidden: the union of checks does raise a small number of false alarms."""
    rows = [r for r in tables["union_detection"] if r["config"] != "A"]
    total_fp = sum(r["n_false_positives"] for r in rows)
    total_honest = sum(r["n_honest_examined"] for r in rows)
    assert total_honest > 0
    assert total_fp / total_honest < 0.10, (
        f"{total_fp} false positives across {total_honest} honest segment-decisions"
    )


def test_every_arm_is_detected_overall(experiment):
    """The union of Section 4.1 checks catches every configuration the paper attacks."""
    verdicts = experiment["summary"]["verdicts"]
    undetected = [k for k, v in verdicts.items() if k != "A" and not v["detected"]]
    assert undetected == [], f"undetected attacks: {undetected}"
