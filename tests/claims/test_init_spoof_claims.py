"""Paper claims for phase 4b: the Appendix-A step-3 init check vs the Section-4.3 init-spoofing attack.

Section 4.3 pins the initialization to the dataset: W_0 = G_r(s) with s = H(H(d_1)...d_a.s_rand). An
honest Prover cannot choose W_0; the Verifier recomputes G_r(s) and rejects any transcript whose
claimed W_0 differs (Appendix A step 3; Appendix D's hardness argument is cited, not re-derived).
Raw numbers land in results/<tier>/phase4b-init_spoof/. The assertions test the *direction* the
paper implies -- an honest init is accepted, a foreign run's init is rejected, and a perturbation of
the certified init is caught exactly when it exceeds the comparison tolerance and only then -- never
a hard-coded value. Both false negatives *and* false positives are reported (the non-negotiable).

C16  step 3 accepts the certified W_0 with zero deviation and zero false positives, rejects a foreign
     init on every segment, and catches a perturbation of the certified init once (and only once) its
     max|Delta| exceeds INIT_ATOL -- a clean detection boundary at the tolerance scale. Being an
     exact comparison, it needs no re-execution and reports no epsilon.
"""

from __future__ import annotations

import pytest

from potd import constants
from potd import paths
from potd import spec as spec_mod
from potd.experiments import init_spoof

pytestmark = pytest.mark.slow

CONFIG = paths.experiment_config("init-spoof-test")


@pytest.fixture(scope="module")
def experiment(tmp_path_factory, corpus_available):
    if not corpus_available:
        pytest.skip("shakespeare corpus missing -- run data/shakespeare/prepare.py")
    spec = spec_mod.load(CONFIG)
    workdir = tmp_path_factory.mktemp("phase4b")
    return init_spoof.run(spec, workdir, reuse=False)


@pytest.fixture(scope="module")
def tables(experiment):
    return experiment["tables"]


@pytest.fixture(scope="module")
def summary(experiment):
    return experiment["summary"]


# -- C16: honest accepted, foreign rejected, perturbation caught above the tolerance -------

def test_honest_init_is_accepted(summary):
    """The certified W_0 is the out-of-sample false-positive control: nothing may flag it, and its
    deviation from the recomputed G_r(s) is exactly zero (bit-exact, built on CPU)."""
    v = summary["verdicts"][constants.HONEST_RUN]
    assert not v["rejected"]
    assert not v["flagged_by"], "honest init was flagged (false positive)"
    assert v["max_abs_diff"] == 0.0


def test_foreign_init_is_rejected_on_every_segment(summary, tables):
    v = summary["verdicts"]["foreign_init"]
    assert v["rejected"] is True
    assert "init_match" in v["flagged_by"]
    assert v["max_abs_diff"] > summary["atol"]
    ud = {row["config"]: row for row in tables["union_detection"]}["foreign_init"]
    assert ud["n_false_negatives"] == 0


def test_perturbation_is_caught_exactly_above_the_tolerance(tables, summary):
    """The delta-sweep brackets INIT_ATOL: every arm with max|Delta| > atol is caught, every arm at
    or below it is (correctly) missed. This is the detection boundary the figure draws, not a fixed
    delta -- and the missed sub-atol arms are the reported, expected false negatives."""
    atol = summary["atol"]
    saw_caught = saw_missed = False
    for row in init_spoof.perturbed_rows(tables):
        if row["max_abs_diff"] > atol:
            assert row["detected"], (
                f"delta={row['delta']:.0e}: max|Delta|={row['max_abs_diff']:.2e} > atol but missed")
            saw_caught = True
        else:
            assert not row["detected"], (
                f"delta={row['delta']:.0e}: max|Delta|={row['max_abs_diff']:.2e} <= atol but caught")
            saw_missed = True
    assert saw_caught and saw_missed, "the sweep must straddle the tolerance (both a hit and a miss)"


def test_the_perturbation_sweep_has_a_clean_crossover_at_the_tolerance_scale(summary):
    """There is a single smallest caught delta, and it sits at the atol scale -- the perturbation
    magnitude and the deviation it produces are the same order, so the crossover is not far off."""
    smallest = summary["smallest_delta_caught"]
    assert smallest is not None
    assert constants.INIT_ATOL / 100 <= smallest <= constants.INIT_ATOL * 100


# -- detection accounting: false positives *and* false negatives -------------------------

def test_no_false_positives_across_any_arm(tables):
    """FP reported and zero: only the honest control has honest-labelled segments, and none is
    flagged; every attack arm labels all segments tampered, so it has nothing to false-positive on."""
    assert sum(row["n_false_positives"] for row in tables["union_detection"]) == 0


def test_detectable_arms_have_no_false_negatives(tables, summary):
    """FN reported: foreign_init and every above-tolerance perturbation are caught on all segments;
    the only misses are the deliberately sub-tolerance perturbations (asserted in the crossover)."""
    by_config = {row["config"]: row for row in tables["union_detection"]}
    atol = summary["atol"]
    assert by_config["foreign_init"]["n_false_negatives"] == 0
    for row in init_spoof.perturbed_rows(tables):
        if row["max_abs_diff"] > atol:
            assert by_config[row["config"]]["n_false_negatives"] == 0


def test_step_three_needs_no_re_execution(summary):
    """An exact W_0 comparison rejects before the expensive retraining step (Appendix A step 6), so
    the summary carries no epsilon."""
    assert summary["epsilon"] is None
