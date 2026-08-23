"""Phase 3 unit tests: PBQ/FBQ/lambda math, the drop selection, and the bound check.

Pure logic only -- no training. The synthetic LossGrids fix dM directly so the quantile bound has
a known answer, which is where the sign of "below the p-th quantile" is pinned (App F.3): a
memorized segment gives lambda ~ 0, a segment that looks like D_v gives lambda ~ 1, and a segment
that is half-dropped gives lambda ~ the dropped fraction.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from potd import checks, constants
from potd import spec as spec_mod
from potd.attacks import data_subtraction
from potd.experiments.subtraction import SubtractionConfig, infeasible_reason
from potd.metrics import memorization as mem


# -- synthetic grid: dM(.,W_1) = val_mean(1) - loss(.,1), since losses at W_0 are all zero --------

def _grid(seg_losses, val_losses=None) -> mem.LossGrid:
    val = np.linspace(0.0, 1.0, 40) if val_losses is None else np.asarray(val_losses, float)
    seg = np.asarray(seg_losses, float)
    p = val.size + seg.size
    owner = np.concatenate([np.full(val.size, mem.VAL_OWNER), np.full(seg.size, 1)])
    losses = np.vstack([np.zeros(p), np.concatenate([val, seg])])
    return mem.LossGrid(checkpoints=np.array([0, 1]), datapoints=np.arange(p),
                        owner=owner, losses=losses, alpha=1.0)


def _lambda(grid, p=0.1) -> float:
    return mem.lambda_bound(grid, p)[0]["lambda"]


def test_fbq_of_the_validation_set_is_about_p():
    """FBQ(D_v, p) ~ p by construction -- the normalizer the lambda ratio divides by."""
    grid = _grid(np.zeros(40))
    for p in (0.1, 0.2):
        assert mem.fbq(grid, p, 1, mem.VAL_OWNER) == pytest.approx(p, abs=0.03)


def test_lambda_is_zero_for_a_memorized_segment():
    # every segment point has near-zero loss -> high dM -> none below the low D_v quantile
    assert _lambda(_grid(np.zeros(40)), 0.1) == pytest.approx(0.0, abs=1e-9)


def test_lambda_is_about_one_for_a_dropped_like_segment():
    # the segment looks exactly like D_v (never trained) -> lambda ~ 1, no bound
    assert _lambda(_grid(np.linspace(0.0, 1.0, 40)), 0.1) == pytest.approx(1.0, abs=0.1)


def test_lambda_tracks_the_dropped_fraction_and_rises_with_it():
    """Bimodal claimed segment: a memorized mode and a dropped (D_v-like) mode. lambda tracks the
    dropped mass, so it rises monotonically with the fraction dropped -- the paper's Figure 7."""
    lambdas = []
    for dropped_frac in (0.0, 0.25, 0.5, 1.0):
        n = 40
        n_drop = int(round(dropped_frac * n))
        seg = np.concatenate([np.zeros(n - n_drop), np.linspace(0.0, 1.0, n_drop)]) if n_drop \
            else np.zeros(n)
        lambdas.append(_lambda(_grid(seg), 0.1))
    assert lambdas[0] == pytest.approx(0.0, abs=1e-9)
    assert lambdas == sorted(lambdas)                    # monotone non-decreasing in kappa
    assert lambdas[2] == pytest.approx(0.5, abs=0.15)    # half dropped -> lambda ~ 0.5
    assert lambdas[3] > lambdas[1]                       # 100% dropped clearly above 25%


def test_pbq_flags_points_below_the_quantile_not_above():
    """The sign: PBQ=1 for a LOW-dM point (below the p-th quantile of D_v), 0 for a high-dM one."""
    grid = _grid(np.concatenate([np.zeros(20), np.linspace(0.0, 1.0, 20)]))  # 20 high, 20 low
    mask = mem.pbq(grid, 0.5, 1)                          # p=0.5 -> below the D_v median
    seg_mask = grid.mask(1)
    # memorized (low-loss, high-dM) points are not flagged; dropped-like ones can be
    assert mask[seg_mask].sum() < seg_mask.sum()          # not everything flagged
    assert mask[grid.mask(1)][:20].sum() == 0             # the memorized half is all above


# -- the drop selection ------------------------------------------------------------------

def _fake_prepared(n=240):
    return types.SimpleNamespace(
        seed=b"\x00" * 32,
        partition=types.SimpleNamespace(segments=[np.arange(n)]),
    )


def test_subtraction_drop_counts_and_partitions_the_segment():
    prep = _fake_prepared(240)
    retained, dropped = data_subtraction.subtraction_drop(prep, 1, 0.5)
    assert dropped.size == 120 and retained.size == 120
    assert set(retained.tolist()) | set(dropped.tolist()) == set(range(240))
    assert not (set(retained.tolist()) & set(dropped.tolist()))
    # retained kept in original consumption order
    assert np.array_equal(retained, np.sort(retained))


def test_subtraction_drop_is_deterministic_and_seed_dependent():
    prep = _fake_prepared(240)
    a = data_subtraction.subtraction_drop(prep, 1, 0.5, draw_seed=0)[1]
    b = data_subtraction.subtraction_drop(prep, 1, 0.5, draw_seed=0)[1]
    c = data_subtraction.subtraction_drop(prep, 1, 0.5, draw_seed=1)[1]
    assert np.array_equal(a, b)          # same seed -> same drop
    assert not np.array_equal(a, c)      # different draw seed -> different drop


def test_subtraction_drop_at_kappa_zero_drops_nothing():
    prep = _fake_prepared(240)
    retained, dropped = data_subtraction.subtraction_drop(prep, 1, 0.0)
    assert dropped.size == 0 and retained.size == 240


# -- feasibility / divisibility ----------------------------------------------------------

def test_infeasible_reason_matches_the_mode_divisibility():
    spec = spec_mod.load("configs/tiers/test.yaml")   # k=40, 4 datapoints/step
    # fewer_steps needs (1-kappa)*k to divide into whole 4-datapoint steps
    assert infeasible_reason(spec, SubtractionConfig(1, 0.05, "fewer_steps")) is not None  # 38 left
    assert infeasible_reason(spec, SubtractionConfig(1, 0.5, "fewer_steps")) is None        # 20 left
    # resample_retained refills to k, so it is always feasible
    assert infeasible_reason(spec, SubtractionConfig(1, 0.05, "resample_retained")) is None
    # kappa that drops the whole segment is infeasible in either mode
    assert infeasible_reason(spec, SubtractionConfig(1, 1.0, "resample_retained")) is not None


# -- the check ---------------------------------------------------------------------------

def test_subtraction_bound_check_flags_high_lambda_only():
    memorized = _grid(np.zeros(40))               # lambda ~ 0
    dropped = _grid(np.linspace(0.0, 1.0, 40))    # lambda ~ 1
    assert not checks.subtraction_bound_check(memorized, p=0.1, lambda_threshold=0.5)[0].flagged
    assert checks.subtraction_bound_check(dropped, p=0.1, lambda_threshold=0.5)[0].flagged


def test_subtraction_bound_check_resolves_a_per_check_threshold_dict():
    dropped = _grid(np.linspace(0.0, 1.0, 40))    # lambda ~ 1
    # a per-check dict routes by name; a threshold above lambda suppresses the flag
    high = checks.subtraction_bound_check(dropped, p=0.1, lambda_threshold={"subtraction_bound": 2.0})
    low = checks.subtraction_bound_check(dropped, p=0.1, lambda_threshold={"subtraction_bound": 0.5})
    assert not high[0].flagged and low[0].flagged
    assert high[0].name == "subtraction_bound"
