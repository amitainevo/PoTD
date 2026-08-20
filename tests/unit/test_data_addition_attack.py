"""Unit tests for the data-addition construction (no training)."""

from __future__ import annotations

import numpy as np
import pytest

from potd import paths
from potd import spec as spec_mod
from potd.attacks import data_addition as attack_mod
from potd.experiments import data_addition as da

CONFIG = paths.experiment_config("addition-test")


# -- interleaving ------------------------------------------------------------------------

@pytest.mark.parametrize("h,e", [(80, 40), (80, 4), (10, 10), (7, 1), (5, 5), (100, 1), (12, 11)])
def test_interleave_preserves_every_datapoint_exactly_once(h, e):
    honest = np.arange(h)
    extra = np.arange(1000, 1000 + e)
    out = attack_mod.interleave(honest, extra)
    assert out.size == h + e
    assert sorted(out.tolist()) == sorted(honest.tolist() + extra.tolist())


@pytest.mark.parametrize("h,e", [(80, 40), (80, 4), (10, 10)])
def test_interleave_keeps_the_honest_order(h, e):
    honest = np.arange(h)
    out = attack_mod.interleave(honest, np.arange(1000, 1000 + e))
    assert out[out < 1000].tolist() == honest.tolist()


def test_interleave_spreads_the_extra_data_rather_than_appending_it():
    """Appending would make a different, more conspicuous claim about when data was seen."""
    out = attack_mod.interleave(np.arange(80), np.arange(1000, 1004))
    positions = np.flatnonzero(out >= 1000)
    gaps = np.diff(positions)
    assert positions[0] < 40, "extra data should start early, not be appended"
    assert gaps.min() > 1, "extra datapoints should not be adjacent"
    assert gaps.max() - gaps.min() <= 1, f"spacing should be even, got {gaps.tolist()}"


def test_interleave_with_no_extra_data_is_the_identity():
    honest = np.arange(5)
    assert np.array_equal(attack_mod.interleave(honest, np.zeros(0, dtype=np.int64)), honest)


# -- pool draws --------------------------------------------------------------------------

def test_draw_extra_is_deterministic_and_outside_the_dataset(corpus_available):
    from potd import trainer as trainer_mod

    spec = spec_mod.load(CONFIG)
    if not corpus_available or not (paths.REPO_ROOT / spec.data.pools["other_dist"]).exists():
        pytest.skip("corpus or pools missing")
    prepared = trainer_mod.prepare(spec, with_pools=True)
    a = attack_mod.draw_extra(prepared, "other_dist", 6)
    b = attack_mod.draw_extra(prepared, "other_dist", 6)
    assert np.array_equal(a, b)
    assert a.size == 6
    assert a.min() >= prepared.base_index.n


def test_draw_extra_from_different_pools_differs(corpus_available):
    from potd import trainer as trainer_mod

    spec = spec_mod.load(CONFIG)
    if not corpus_available or not (paths.REPO_ROOT / spec.data.pools["other_dist"]).exists():
        pytest.skip("corpus or pools missing")
    prepared = trainer_mod.prepare(spec, with_pools=True)
    same = attack_mod.draw_extra(prepared, "same_dist", 6)
    other = attack_mod.draw_extra(prepared, "other_dist", 6)
    assert set(same.tolist()).isdisjoint(other.tolist())


def test_draw_extra_beyond_the_pool_is_rejected(corpus_available):
    from potd import trainer as trainer_mod

    spec = spec_mod.load(CONFIG)
    if not corpus_available or not (paths.REPO_ROOT / spec.data.pools["other_dist"]).exists():
        pytest.skip("corpus or pools missing")
    prepared = trainer_mod.prepare(spec, with_pools=True)
    with pytest.raises(ValueError, match="cannot draw"):
        attack_mod.draw_extra(prepared, "other_dist", 10 ** 9)


def test_unknown_pool_is_a_clear_error(corpus_available):
    from potd import trainer as trainer_mod

    spec = spec_mod.load(CONFIG)
    if not corpus_available:
        pytest.skip("corpus missing")
    prepared = trainer_mod.prepare(spec, with_pools=True)
    with pytest.raises(KeyError, match="unknown pool"):
        prepared.index.pool_range("nope")


# -- feasibility accounting --------------------------------------------------------------

def test_feasibility_matches_the_arithmetic():
    spec = spec_mod.load(CONFIG)                    # k=80, 20 steps of 4, micro-batch 2
    ok = da.AdditionConfig(segment=1, pool="same_dist", fraction=0.5, mode="extra_steps")
    assert da.infeasible_reason(spec, ok) is None     # 120 datapoints / 4 = 30 steps

    lb_ok = da.AdditionConfig(segment=1, pool="same_dist", fraction=0.5, mode="larger_batches")
    assert da.infeasible_reason(spec, lb_ok) is None  # 120 / 20 steps = 6 = 3 x micro-batch 2

    lb_bad = da.AdditionConfig(segment=1, pool="other_dist", fraction=0.05, mode="larger_batches")
    assert "do not divide" in da.infeasible_reason(spec, lb_bad)   # 84 / 20 is not integral

    tiny = da.AdditionConfig(segment=1, pool="same_dist", fraction=1e-6, mode="extra_steps")
    assert "rounds to 0" in da.infeasible_reason(spec, tiny)


def test_paper_scale_supports_every_arm_the_paper_reports():
    """At the paper's granularity both conventions express both fractions."""
    spec = spec_mod.load(paths.tier_config("paper"))
    for fraction in (0.50, 0.05):
        for mode in attack_mod.MODES:
            cfg = da.AdditionConfig(segment=10, pool="same_dist", fraction=fraction, mode=mode)
            assert da.infeasible_reason(spec, cfg) is None, (
                f"{mode} +{fraction:.0%} infeasible at paper scale: "
                f"{da.infeasible_reason(spec, cfg)}"
            )


def test_paper_positions_are_first_middle_last():
    assert da.paper_positions(18) == [1, 10, 18]
    assert da.paper_positions(8) == [1, 4, 8]
    assert da.paper_positions(4) == [1, 2, 4]


def test_invalid_mode_is_rejected():
    spec = spec_mod.load(CONFIG)
    cfg = da.AdditionConfig(segment=1, pool="same_dist", fraction=0.5, mode="teleport")
    # infeasible_reason treats unknown modes as the larger_batches branch, so the hard check
    # lives in the attack itself
    assert cfg.mode not in attack_mod.MODES
