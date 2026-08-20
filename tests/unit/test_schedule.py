"""The LR schedule the Verifier re-executes with (Appendix E)."""

from __future__ import annotations

import pytest

from potd.schedule import cosine_lr

KW = dict(learning_rate=6e-4, min_lr=6e-5, warmup_steps=2000, decay_steps=18000)


def test_learning_rate_is_nonzero_at_step_zero():
    """nanoGPT's warmup once returned exactly 0 at it=0 (fixed in commit dc81cb3)."""
    assert cosine_lr(0, **KW) > 0


def test_warmup_is_linear_and_peaks_at_the_declared_rate():
    lrs = [cosine_lr(i, **KW) for i in range(0, 2000)]
    diffs = [b - a for a, b in zip(lrs, lrs[1:])]
    assert all(d > 0 for d in diffs)
    assert max(diffs) - min(diffs) < 1e-12          # constant slope
    assert cosine_lr(1999, **KW) == pytest.approx(6e-4, rel=1e-3)


def test_cosine_decays_monotonically_to_exactly_one_tenth():
    """"decays by a factor of 10x by the end of training" -- min_lr = learning_rate / 10."""
    assert cosine_lr(18000, **KW) == pytest.approx(6e-5)
    assert cosine_lr(18000, **KW) == pytest.approx(KW["learning_rate"] / 10)
    lrs = [cosine_lr(i, **KW) for i in range(2000, 18001, 100)]
    assert all(b <= a for a, b in zip(lrs, lrs[1:]))


def test_schedule_is_flat_after_decay_ends():
    assert cosine_lr(20000, **KW) == pytest.approx(6e-5)


def test_midpoint_is_the_cosine_average():
    mid = cosine_lr((2000 + 18000) // 2, **KW)
    assert mid == pytest.approx(6e-5 + 0.5 * (6e-4 - 6e-5), rel=1e-3)


def test_lr_for_spec_reads_the_spec(test_spec):
    from potd.schedule import lr_for_spec

    assert lr_for_spec(0, test_spec) > 0
    assert lr_for_spec(test_spec.max_steps, test_spec) == pytest.approx(test_spec.train.min_lr)


def test_mean_lr_for_segment_averages_that_segments_steps(test_spec):
    from potd.schedule import lr_for_spec, mean_lr_for_segment

    per_seg = test_spec.train.steps_per_segment
    for seg in (1, 2, test_spec.protocol.num_segments):
        lo = (seg - 1) * per_seg
        expected = sum(lr_for_spec(s, test_spec) for s in range(lo, lo + per_seg)) / per_seg
        assert mean_lr_for_segment(test_spec, seg) == pytest.approx(expected)


def test_mean_lr_is_lowest_in_warmup_and_at_the_end(test_spec):
    """Why displacement needs normalizing: segment 1 is in warmup, so it legitimately moves less."""
    from potd.schedule import mean_lr_for_segment

    lrs = [mean_lr_for_segment(test_spec, i)
           for i in range(1, test_spec.protocol.num_segments + 1)]
    assert lrs[0] < max(lrs)
    assert lrs[-1] == min(lrs)
