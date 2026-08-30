"""Unit tests for the Appendix-B data-order statistic, on synthetic loss grids.

Pure logic -- no training. The grid fixes dM directly so the test has a known answer: on a clean
diagonal grid the *true* order puts every segment's own points above the dataset-wide median
(t/n_t = 1, tiny p-value), while a fabricated order regroups points at random and lands on the
Binomial(n_t, 0.5) null. The z reference is the median over the training data D, not D_v.
"""

from __future__ import annotations

import types

import numpy as np
import pytest
from scipy.stats import binomtest

from potd import checks
from potd.metrics import data_order as do
from potd.metrics import memorization as mem


def build_grid(*, m=5, per_segment=12, n_val=12, peak=1.0, decay=0.5, base=5.0) -> mem.LossGrid:
    """Segment i is memorized at checkpoint i and then forgotten -- so dM peaks on the diagonal.

    (The same recipe tests/unit/test_memorization.py uses; kept local so this file stands alone.)
    """
    checkpoints = np.arange(m + 1)
    ids, owner = [], []
    for seg in range(1, m + 1):
        ids.extend(range(seg * 100, seg * 100 + per_segment))
        owner.extend([seg] * per_segment)
    ids.extend(range(9000, 9000 + n_val))
    owner.extend([mem.VAL_OWNER] * n_val)
    ids, owner = np.array(ids), np.array(owner)

    val_curve = base - 0.1 * checkpoints
    losses = np.tile(val_curve[:, None], (1, ids.size)).astype(np.float64)
    for seg in range(1, m + 1):
        cols = np.flatnonzero(owner == seg)
        bonus = 0.0
        for row, ck in enumerate(checkpoints):
            if ck == seg:
                bonus = peak
            elif ck > seg:
                bonus *= decay
            losses[row, cols] -= bonus
    return mem.LossGrid(checkpoints=checkpoints, datapoints=ids, owner=owner, losses=losses)


def honest_assignment(m, per_segment) -> dict[int, int]:
    return {seg * 100 + j: seg for seg in range(1, m + 1) for j in range(per_segment)}


def scrambled_assignment(m, per_segment, *, seed=0) -> dict[int, int]:
    """Every training id assigned to a segment at random -- a fabricated order (the App-B null)."""
    ids = np.array([seg * 100 + j for seg in range(1, m + 1) for j in range(per_segment)])
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    groups = np.array_split(ids, m)
    return {int(d): i + 1 for i, group in enumerate(groups) for d in group}


# -- assignment plumbing -----------------------------------------------------------------

def test_assignment_from_partition_maps_training_points_only():
    part = types.SimpleNamespace(segments=[np.array([10, 11]), np.array([20, 21])])
    assert do.assignment_from_partition(part) == {10: 1, 11: 1, 20: 2, 21: 2}


# -- the true order beats the null -------------------------------------------------------

def test_true_order_scores_above_half_and_is_significant():
    g = build_grid(m=5, per_segment=12)
    rows = [r for r in do.order_statistic_rows(g, honest_assignment(5, 12)) if not r["pooled"]]
    assert [r["segment"] for r in rows] == [1, 2, 3, 4, 5]
    for r in rows:
        assert r["t_over_nt"] > 0.5, r
        assert r["p_value"] < 0.05, r


def test_true_order_pooled_p_is_tiny():
    g = build_grid(m=5, per_segment=12)
    pooled = [r for r in do.order_statistic_rows(g, honest_assignment(5, 12)) if r["pooled"]][0]
    assert pooled["n_t"] == 60 and pooled["t"] == 60
    assert pooled["p_value"] < 1e-9


def test_fabricated_order_sits_on_the_coin_flip_null():
    g = build_grid(m=5, per_segment=12)
    true_rows = do.order_statistic_rows(g, honest_assignment(5, 12))
    fake_rows = do.order_statistic_rows(g, scrambled_assignment(5, 12))
    true_pooled = [r for r in true_rows if r["pooled"]][0]
    fake_pooled = [r for r in fake_rows if r["pooled"]][0]
    assert fake_pooled["p_value"] > 0.05                        # fails to beat random
    assert fake_pooled["t_over_nt"] < true_pooled["t_over_nt"]  # nowhere near the diagonal


# -- z is the median over D, and the p-value is exactly scipy's ---------------------------

def test_z_population_is_the_assigned_training_points_not_dv():
    """z_i is the median over the datapoints the ordering assigns to a segment (the claimed D) --
    and the assignment never covers a D_v point, so the D_v-quantile reference cannot leak in."""
    g = build_grid(m=5, per_segment=12)
    a = honest_assignment(5, 12)
    val_ids = set(g.datapoints[g.mask(mem.VAL_OWNER)].tolist())
    assert not (set(a) & val_ids)                              # D_v is not in the claimed order
    dM = g.delta_memorization()
    for r in do.order_statistic_rows(g, a):
        if r["pooled"]:
            continue
        col = g.column_index(r["checkpoint"])
        assigned = np.array([int(a.get(int(d), 0)) >= 1 for d in g.datapoints])
        assert r["median_over_D"] == pytest.approx(float(np.median(dM[col][assigned])))


def test_p_value_matches_scipy_binomtest():
    g = build_grid(m=5, per_segment=12)
    r = [x for x in do.order_statistic_rows(g, scrambled_assignment(5, 12)) if not x["pooled"]][0]
    expected = binomtest(r["t"], r["n_t"], 0.5, alternative="greater").pvalue
    assert r["p_value"] == pytest.approx(float(expected))


# -- n_t sub-sampling --------------------------------------------------------------------

def test_n_t_subsamples_the_grid():
    g = build_grid(m=5, per_segment=12)
    rows = [r for r in do.order_statistic_rows(g, honest_assignment(5, 12), n_t=4)
            if not r["pooled"]]
    assert all(r["n_t"] == 4 for r in rows)


def test_n_t_larger_than_available_uses_all():
    g = build_grid(m=5, per_segment=12)
    rows = [r for r in do.order_statistic_rows(g, honest_assignment(5, 12), n_t=1000)
            if not r["pooled"]]
    assert all(r["n_t"] == 12 for r in rows)


# -- the check's flag semantics ----------------------------------------------------------

def test_check_flags_fabricated_orders_and_clears_the_true_one():
    g = build_grid(m=5, per_segment=12)
    honest = checks.data_order_check(g, honest_assignment(5, 12), alpha_level=0.05)
    assert not any(r.flagged for r in honest)          # the true order matches -> no flags
    fake = checks.data_order_check(g, scrambled_assignment(5, 12), alpha_level=0.05)
    assert sum(r.flagged for r in fake) >= 4           # a fabricated order is flagged
    assert all(r.name == "data_order" for r in honest + fake)


# -- the sampled-reference (verification / A.1) form -------------------------------------

def ref_grid_from(g):
    """The same grid with every training point relabelled as the D_t reference (owner -1)."""
    owner = g.owner.copy()
    owner[owner >= 1] = mem.TRAIN_REF_OWNER
    return mem.LossGrid(checkpoints=g.checkpoints, datapoints=g.datapoints, owner=owner,
                        losses=g.losses)


def counted_from(g, assignment, m):
    """Per claimed segment i, the dM(., W_i) of the points the ordering assigns to i (from 4a)."""
    dM = g.delta_memorization()
    out = []
    for seg in range(1, m + 1):
        ids_for_seg = [d for d, s in assignment.items() if s == seg]
        cols = np.isin(g.datapoints, ids_for_seg)
        out.append((seg, dM[g.column_index(seg)][cols]))
    return out


def test_sampled_z_equals_full_grid_z_when_reference_is_the_whole_training_set():
    """The sampled machinery must reduce to the exact statistic: with the reference = all training
    points, z_i is identical to `order_statistic_rows`' median-over-D, so no behaviour is invented.
    """
    g = build_grid(m=5, per_segment=12)
    a = honest_assignment(5, 12)
    full = {r["segment"]: r for r in do.order_statistic_rows(g, a) if not r["pooled"]}
    sampled = {r["segment"]: r for r in
               do.sampled_order_statistic_rows(ref_grid_from(g), counted_from(g, a, 5))
               if not r["pooled"]}
    for seg, r in full.items():
        assert sampled[seg]["median_over_D"] == pytest.approx(r["median_over_D"])
        assert sampled[seg]["t"] == r["t"] and sampled[seg]["n_t"] == r["n_t"]
        assert sampled[seg]["p_value"] == pytest.approx(r["p_value"])


def test_sampled_true_order_beats_null_fabricated_does_not():
    g = build_grid(m=5, per_segment=12)
    ref = ref_grid_from(g)
    true_rows = do.sampled_order_statistic_rows(ref, counted_from(g, honest_assignment(5, 12), 5))
    fake_rows = do.sampled_order_statistic_rows(ref, counted_from(g, scrambled_assignment(5, 12), 5))
    true_pooled = [r for r in true_rows if r["pooled"]][0]
    fake_pooled = [r for r in fake_rows if r["pooled"]][0]
    assert true_pooled["p_value"] < 1e-9 and true_pooled["t_over_nt"] == 1.0
    assert fake_pooled["p_value"] > 0.05
    assert fake_pooled["t_over_nt"] < true_pooled["t_over_nt"]


def test_sampled_check_clears_true_order_and_flags_fabricated():
    g = build_grid(m=5, per_segment=12)
    ref = ref_grid_from(g)
    honest = checks.sampled_data_order_check(ref, counted_from(g, honest_assignment(5, 12), 5),
                                             alpha_level=0.05)
    fake = checks.sampled_data_order_check(ref, counted_from(g, scrambled_assignment(5, 12), 5),
                                           alpha_level=0.05)
    assert not any(r.flagged for r in honest)
    assert sum(r.flagged for r in fake) >= 4
    assert all(r.name == "data_order" for r in honest + fake)
