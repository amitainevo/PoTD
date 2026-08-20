"""Section 4.1 weight-space quantities, checked against closed-form cases."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from potd.metrics import weights as wm


def test_reproduction_error_is_zero_for_an_exact_reproduction():
    """Strict-determinism honest re-execution: W_hat_i == W_i, so Eq. 1 gives exactly 0."""
    prev = torch.zeros(4)
    reported = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert wm.reproduction_error(reported.clone(), reported, prev) == 0.0


def test_reproduction_error_matches_equation_one_by_hand():
    prev = torch.zeros(2)
    reported = torch.tensor([3.0, 0.0])      # ||W_i - W_{i-1}|| = 3
    hat = torch.tensor([0.0, 4.0])           # ||W_hat - W_{i-1}|| = 4, ||W_hat - W_i|| = 5
    assert wm.reproduction_error(hat, reported, prev) == pytest.approx(5.0 / 3.5)


def test_reproduction_error_is_scale_free_in_the_segment_displacement():
    """The Eq. 1 denominator normalizes by how far the segment moved."""
    prev = torch.zeros(2)
    reported = torch.tensor([3.0, 0.0])
    hat = torch.tensor([0.0, 4.0])
    base = wm.reproduction_error(hat, reported, prev)
    scaled = wm.reproduction_error(hat * 10, reported * 10, prev)
    assert scaled == pytest.approx(base)


def test_reproduction_error_of_a_segment_that_reported_no_movement():
    """W_i == W_{i-1} reported, but the re-execution moved: error is finite and large.

    The Eq. 1 denominator only vanishes when the re-execution *and* the report both sit on
    W_{i-1}, which forces the numerator to vanish too -- so `inf` is unreachable defensive
    code, not a case to expect here. A reported-frozen segment that actually moves scores
    2.0: the numerator equals ||W_hat - W_{i-1}||, the denominator half of it.
    """
    p = torch.zeros(3)
    assert wm.reproduction_error(p, p, p) == 0.0
    assert wm.reproduction_error(torch.ones(3), p, p) == pytest.approx(2.0)


def test_mismatched_shapes_are_rejected():
    with pytest.raises(ValueError, match="shape"):
        wm.l2_distance(torch.zeros(3), torch.zeros(4))


def test_robust_outlier_scores_flag_a_single_spike():
    values = np.array([1.0, 1.1, 0.9, 1.0, 8.0, 1.05, 0.95])
    scores = wm.robust_outlier_scores(values)
    assert scores[4] > 10
    assert np.all(np.abs(np.delete(scores, 4)) < 5)


def test_local_outlier_scores_tolerate_a_trend_but_catch_a_spike():
    """Displacements decay as the LR decays, so the test must be local, not global."""
    trend = np.linspace(10.0, 1.0, 19)
    baseline = wm.local_outlier_scores(trend, window=4)
    assert np.nanmax(np.abs(baseline)) < 2, "a smooth trend must not look like an attack"

    spiked = trend.copy()
    spiked[9] *= 3
    scores = wm.local_outlier_scores(spiked, window=4)
    others = np.nanmax(np.abs(np.delete(scores, 9)))
    assert int(np.nanargmax(scores)) == 9, "the spiked segment must be the top-scoring one"
    assert scores[9] > 5
    assert scores[9] > 3 * others, f"spike {scores[9]:.2f} vs neighbours {others:.2f}"


def test_a_perfectly_flat_series_scores_zero_not_infinity():
    """Float32 checkpoints make an honest regular run's MAD tiny but nonzero.

    Without a noise floor on the scale, that dust divides into arbitrarily large z-scores and
    every honest transcript gets flagged.
    """
    flat = np.full(12, 0.3, dtype=np.float32).astype(np.float64)
    assert np.nanmax(np.abs(wm.local_outlier_scores(flat))) == 0.0

    quantized = np.linspace(1.0, 0.2, 12).astype(np.float32).astype(np.float64)
    assert np.nanmax(np.abs(wm.local_outlier_scores(quantized))) < 4.0


def test_a_spike_in_a_flat_series_is_still_caught():
    flat = np.full(12, 0.3, dtype=np.float32).astype(np.float64)
    spiked = flat.copy()
    spiked[5] = 15.0
    scores = wm.local_outlier_scores(spiked)
    assert wm.is_outlier(scores[5], 4.0)
    assert int(np.nanargmax(np.abs(scores))) == 5


def test_is_outlier_treats_infinity_as_suspicious_but_nan_as_unknown():
    """An infinite score means "deviates from a zero-spread neighbourhood" -- maximally
    anomalous. A nan means "no neighbourhood to compare against" (e.g. W_0) -- not evidence."""
    assert wm.is_outlier(float("inf"), 4.0)
    assert wm.is_outlier(float("-inf"), 4.0)
    assert not wm.is_outlier(float("nan"), 4.0)
    assert not wm.is_outlier(1.0, 4.0)


def test_local_outlier_scores_handle_nan_padding():
    values = np.array([np.nan, 1.0, 1.0, 1.0, 5.0, 1.0, 1.0])
    scores = wm.local_outlier_scores(values, window=3)
    assert np.isnan(scores[0])
    assert scores[4] > 0


def test_segment_displacements_reads_a_transcript(tmp_path):
    from potd.transcript import Transcript

    t = Transcript.create(
        tmp_path / "run", spec_dict={}, summary={}, seed_info={}, data_info={},
        param_order=["w"], provenance={"kind": "honest"},
    )
    for i, v in enumerate([0.0, 3.0, 7.0]):
        t.add_checkpoint(i, step=i, segment=(None if i == 0 else i),
                         model_state={"w": torch.tensor([v])}, metrics={})
    rows = wm.segment_displacements(t)
    assert np.isnan(rows[0]["displacement"])          # W_0 has no predecessor
    assert rows[1]["displacement"] == pytest.approx(3.0)
    assert rows[2]["displacement"] == pytest.approx(4.0)
    assert rows[2]["weight_norm"] == pytest.approx(7.0)
