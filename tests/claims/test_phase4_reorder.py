"""Paper claims for phase 4a: the Appendix-B data-order test vs the reorder / substitution attack.

Section 4.3 pins the data order to s = H(H(d_1)...H(d_a).s_rand); Appendix B tests whether the
checkpoints match a *claimed* order better than random. Raw numbers land in
results/<tier>/phase4-reorder/. The assertions test the *direction* the paper claims -- the true
order beats random decisively, any fabricated order sits on the Binomial(n_t, 0.5) null, and a
single-byte edit avalanches into an unrelated (and caught) order -- never a hard-coded value.

C13  the true order gives t/n_t > 0.5 with a tiny p-value (the checkpoints memorize the true data).
C14  fabricated orders (random_perm / cyclic_shift / byte_edit) give p consistent with a fair coin.
C15  a one-byte substitution yields an order unrelated to the weights, and is caught.
"""

from __future__ import annotations

import pytest

from potd import paths
from potd import spec as spec_mod
from potd.experiments import reorder as re

pytestmark = pytest.mark.slow

CONFIG = paths.experiment_config("reorder-test")
KINDS = ("random_perm", "cyclic_shift", "byte_edit")


@pytest.fixture(scope="module")
def experiment(tmp_path_factory, corpus_available):
    if not corpus_available:
        pytest.skip("shakespeare corpus missing -- run data/shakespeare/prepare.py")
    spec = spec_mod.load(CONFIG)
    workdir = tmp_path_factory.mktemp("phase4a")
    return re.run(spec, workdir, reuse=False)


@pytest.fixture(scope="module")
def tables(experiment):
    return experiment["tables"]


@pytest.fixture(scope="module")
def summary(experiment):
    return experiment["summary"]


# -- C13: the true order matches the weights ---------------------------------------------

def test_true_order_scores_above_half(tables):
    """Each honest segment's own points memorize at W_i, so t/n_t sits above the coin-flip 0.5."""
    assert re.mean_t_over_nt(tables, "A") > 0.5


def test_true_order_pooled_p_is_decisively_significant(tables):
    """Pooled across every checkpoint, the true order beats random overwhelmingly."""
    assert re.pooled_p_value(tables, "A") < 1e-6


# -- C14: fabricated orders sit on the Binomial(n_t, 0.5) null ----------------------------

def test_fabricated_orders_do_not_beat_random(tables):
    true_mean = re.mean_t_over_nt(tables, "A")
    for kind in KINDS:
        p = re.pooled_p_value(tables, kind)
        assert p > 0.05, f"{kind}: pooled p={p:.3g} unexpectedly beats random"
        assert re.mean_t_over_nt(tables, kind) < true_mean, f"{kind}: t/n_t not below the true order"


# -- C15: a one-byte edit yields an unrelated, caught order -------------------------------

def test_one_byte_edit_is_an_unrelated_order_and_is_caught(summary):
    v = summary["verdicts"]["byte_edit"]
    assert v["rejected"] is True
    assert "data_order" in v["flagged_by"]


# -- detection accounting: false negatives *and* false positives -------------------------

def test_honest_baseline_is_accepted(summary):
    """The true order is the out-of-sample false-positive control: nothing may flag it."""
    assert not summary["verdicts"]["A"]["flagged_by"], "honest baseline was flagged (false positive)"


def test_every_reorder_arm_is_rejected_by_the_data_order_test(summary):
    for kind in KINDS:
        v = summary["verdicts"][kind]
        assert v["rejected"], f"{kind}: reorder slipped through"
        assert "data_order" in v["flagged_by"], f"{kind}: not caught by the data-order test"


def test_reorder_is_invisible_to_the_section_4_1_weight_check(summary):
    """The reorder attack keeps the true weights, so ||W_i - W_{i-1}|| is genuinely honest and the
    weight-change check catches nothing -- only the data-order test does. (Finding to report.)"""
    for kind in KINDS:
        assert "weight_displacement" not in summary["verdicts"][kind]["flagged_by"]


def test_the_thresholds_were_calibrated_out_of_sample(summary):
    assert summary["calibrated_on_holdout"] is True
    assert isinstance(summary["z_thresholds_used"], dict)
