"""Unit tests for the Section 4.2 primitives, on synthetic loss grids."""

from __future__ import annotations

import numpy as np
import pytest

from potd.metrics import memorization as mem


def build_grid(*, m=4, per_segment=3, n_val=3, peak=1.0, decay=0.5, base=5.0):
    """A synthetic grid where segment i is memorized at checkpoint i and then forgotten.

    Validation loss falls smoothly; each segment's loss falls further, by an extra `peak` at its
    own checkpoint, decaying geometrically afterwards. So dM must peak exactly on the diagonal.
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


def test_val_mean_loss_reads_only_validation_points():
    g = build_grid()
    assert g.val_mean_loss().shape == (g.checkpoints.size,)
    assert g.val_mean_loss()[0] == pytest.approx(5.0)
    assert g.val_mean_loss()[-1] < g.val_mean_loss()[0]


def test_memorization_is_zero_for_validation_points():
    """M(d, W) is defined against the validation mean, so val points sit at zero by construction."""
    g = build_grid()
    M = g.memorization()
    assert np.allclose(M[:, g.mask(mem.VAL_OWNER)], 0.0)


def test_memorization_is_positive_for_trained_points_at_their_own_checkpoint():
    g = build_grid()
    M = g.memorization()
    col = np.flatnonzero(g.owner == 2)[0]
    assert M[g.column_index(2), col] == pytest.approx(1.0)


def test_delta_memorization_has_no_value_at_the_first_checkpoint():
    g = build_grid()
    dM = g.delta_memorization()
    assert np.all(np.isnan(dM[0]))
    assert np.isfinite(dM[1:]).all()


def test_delta_is_left_undefined_across_a_gap_in_checkpoints():
    """dM compares consecutive checkpoints; a skipped checkpoint makes the difference meaningless."""
    g = build_grid()
    g.checkpoints = np.array([0, 1, 3, 4, 5])   # 2 is missing
    dM = g.delta_memorization()
    assert np.all(np.isnan(dM[2]))              # the column right after the gap
    assert np.isfinite(dM[3]).all()


def test_matrix_shape_and_orientation():
    g = build_grid(m=4)
    matrix, segs, ckpts = g.matrix("delta_M")
    assert segs == [1, 2, 3, 4]
    assert ckpts == [0, 1, 2, 3, 4]
    assert matrix.shape == (4, 5)


def test_matrix_of_an_honest_grid_is_diagonal():
    g = build_grid(m=5)
    matrix, segs, ckpts = g.matrix("delta_M")
    for r, seg in enumerate(segs):
        row = matrix[r]
        assert np.nanargmax(row) == ckpts.index(seg)


def test_diagonal_rows_report_hits_margins_and_ranks():
    g = build_grid(m=4)
    rows = mem.diagonal_rows(g)
    assert [r["segment"] for r in rows] == [1, 2, 3, 4]
    assert all(r["hit"] for r in rows)
    assert all(r["margin"] > 0 for r in rows)
    assert all(r["expected_rank"] == 1 for r in rows)
    assert mem.diagonal_hit_rate(rows) == 1.0


def test_margin_is_positive_exactly_when_the_peak_is_on_the_diagonal():
    g = build_grid(m=4)
    # break segment 3 by moving its memorization to checkpoint 1
    cols = np.flatnonzero(g.owner == 3)
    g.losses[:, cols] = g.val_mean_loss()[:, None]
    g.losses[1, cols] -= 1.0
    rows = {r["segment"]: r for r in mem.diagonal_rows(g)}
    assert rows[3]["hit"] is False
    assert rows[3]["margin"] < 0
    assert rows[3]["argmax_checkpoint"] == 1
    assert rows[1]["margin"] > 0


def test_a_flat_grid_produces_no_diagonal():
    """Fabricated checkpoints that memorize nothing in particular: no peak anywhere."""
    g = build_grid(m=4, peak=0.0)
    rows = mem.diagonal_rows(g)
    assert mem.diagonal_hit_rate(rows) < 1.0


def test_decay_after_peak_starts_at_the_diagonal():
    g = build_grid(m=4, decay=0.5)
    rows = [r for r in mem.decay_after_peak(g) if r["segment"] == 1]
    offsets = [r["offset"] for r in rows]
    assert offsets == sorted(offsets) and offsets[0] == 0
    values = [r["value"] for r in rows]
    assert values[0] == max(values), "dM should peak at the segment's own checkpoint"


def test_matrix_rows_are_flat_for_csv():
    g = build_grid(m=3)
    rows = mem.matrix_rows(g, kind="delta_M")
    assert len(rows) == 3
    assert set(rows[0]) >= {"segment", "kind", "W0", "W1", "W2", "W3"}


def test_grid_round_trips_through_disk(tmp_path):
    """The grid is the Verifier's whole inference budget, so later phases reuse it from cache."""
    g = build_grid(m=3)
    g.save(tmp_path / "grid.npz")
    back = mem.LossGrid.load(tmp_path / "grid.npz")
    assert np.array_equal(back.losses, g.losses)
    assert np.array_equal(back.owner, g.owner)
    assert back.segments == g.segments


def test_unknown_checkpoint_is_a_clear_error():
    g = build_grid(m=3)
    with pytest.raises(KeyError, match="was not evaluated"):
        g.column_index(99)


def test_a_grid_without_validation_points_is_refused():
    g = build_grid(m=2, n_val=0)
    with pytest.raises(ValueError, match="no D_v datapoints"):
        g.val_mean_loss()


def test_sampling_tags_differ_per_segment():
    """Each segment gets its own alpha-sample, but D_v's sample is shared across checkpoints."""
    assert mem.segment_tag(1) != mem.segment_tag(2)
    assert mem.segment_tag(1) != mem.VAL_TAG


def test_combine_with_val_reuses_dv_and_preserves_memorization():
    """Splicing D_v from a shared grid must reproduce the in-grid D_v exactly (step-4a D_v sharing):
    same points, same val baseline, same dM -- so the diagonal test and lambda are unchanged."""
    g = build_grid(m=4, per_segment=3, n_val=3)
    seg = g.owner >= 1
    pi_only = mem.LossGrid(checkpoints=g.checkpoints, datapoints=g.datapoints[seg],
                           owner=g.owner[seg], losses=g.losses[:, seg], alpha=g.alpha)

    combined = mem.combine_with_val(pi_only, g)                 # splice D_v back from g
    assert np.array_equal(np.sort(combined.datapoints), np.sort(g.datapoints))
    np.testing.assert_array_equal(combined.val_mean_loss(), g.val_mean_loss())
    dm_c, dm_g = combined.delta_memorization(), g.delta_memorization()
    for d in g.datapoints[seg]:                                 # dM per Pi point is bit-identical
        ci = int(np.flatnonzero(combined.datapoints == d)[0])
        gi = int(np.flatnonzero(g.datapoints == d)[0])
        np.testing.assert_array_equal(dm_c[:, ci], dm_g[:, gi])


def test_combine_with_val_at_a_checkpoint_window():
    """The real usage: a Pi_i grid over a +-beta window splices D_v at just those checkpoints."""
    g = build_grid(m=4, per_segment=3, n_val=3)
    seg = g.owner >= 1
    window = [int(c) for c in g.checkpoints[1:3]]
    rows = [g.column_index(c) for c in window]
    pi_win = mem.LossGrid(checkpoints=np.array(window), datapoints=g.datapoints[seg],
                          owner=g.owner[seg],
                          losses=g.losses[np.ix_(rows, np.flatnonzero(seg))], alpha=g.alpha)
    cw = mem.combine_with_val(pi_win, g)
    assert [int(c) for c in cw.checkpoints] == window
    np.testing.assert_array_equal(cw.val_mean_loss(), g.val_mean_loss()[rows])


# -- the check wrapper -------------------------------------------------------------------

def test_memorization_check_flags_only_broken_segments():
    from potd import checks as checks_mod

    g = build_grid(m=4)
    cols = np.flatnonzero(g.owner == 3)
    g.losses[:, cols] = g.val_mean_loss()[:, None]
    g.losses[1, cols] -= 1.0

    results = {r.segment: r for r in checks_mod.memorization_check(g)}
    assert results[3].flagged is True
    assert all(results[s].flagged is False for s in (1, 2, 4))
    assert results[3].detail["argmax_checkpoint"] == 1
    assert results[3].detail["hit"] is False


def test_memorization_check_margin_threshold_can_demand_separation():
    from potd import checks as checks_mod

    g = build_grid(m=4, peak=1.0, decay=0.99)   # peaks, but only just
    lenient = checks_mod.memorization_check(g, margin_threshold=0.0)
    strict = checks_mod.memorization_check(g, margin_threshold=10.0)
    assert not any(r.flagged for r in lenient)
    assert all(r.flagged for r in strict)
