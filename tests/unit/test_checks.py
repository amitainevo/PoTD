"""Unit tests for the Section 4.1 check logic, on synthetic inputs."""

from __future__ import annotations

import numpy as np
import pytest

from potd import checks as checks_mod
from potd import paths


def _traj(values):
    return [
        {"checkpoint": i, "segment": (None if i == 0 else i),
         "val_loss_recomputed": v, "val_loss_claimed": v, "n_val_points": 10}
        for i, v in enumerate(values)
    ]


def test_val_loss_continuity_ignores_a_smooth_decay():
    traj = _traj([10.0, 9.5, 9.1, 8.8, 8.6, 8.45, 8.35, 8.3, 8.27])
    results = checks_mod.val_loss_continuity_check(traj, z_threshold=4.0)
    assert len(results) == 8                      # one per segment, W_0 excluded
    assert not any(r.flagged for r in results)


def test_val_loss_continuity_flags_a_discontinuity():
    values = [10.0, 9.5, 9.1, 8.8, 8.6, 8.45, 8.35, 8.3, 8.27]
    values[5] += 3.0                              # a jump at segment 5
    results = checks_mod.val_loss_continuity_check(_traj(values), z_threshold=4.0)
    flagged = [r.segment for r in results if r.flagged]
    assert 5 in flagged


def test_val_loss_continuity_reports_the_increment_not_the_level():
    traj = _traj([10.0, 9.0, 8.5])
    results = checks_mod.val_loss_continuity_check(traj, z_threshold=4.0)
    assert results[0].detail["val_loss_increment"] == pytest.approx(-1.0)
    assert results[1].detail["val_loss_increment"] == pytest.approx(-0.5)


def test_val_loss_increments_are_normalized_by_learning_rate_when_the_spec_is_known():
    """Loss reduction per segment scales with LR, so early high-LR segments must not look odd."""
    from potd import spec as spec_mod

    spec = spec_mod.load(
        paths.experiment_config("glue-test")
    )
    # increments proportional to each segment's mean LR: an honest-looking trajectory
    from potd.schedule import mean_lr_for_segment

    lrs = [mean_lr_for_segment(spec, i) for i in range(1, spec.protocol.num_segments + 1)]
    values = [10.0]
    for lr in lrs:
        values.append(values[-1] - 200.0 * lr)

    raw = checks_mod.val_loss_continuity_check(_traj(values), z_threshold=4.0)
    normalized = checks_mod.val_loss_continuity_check(_traj(values), spec=spec, z_threshold=4.0)
    assert not any(r.flagged for r in normalized)
    # the normalized statistic is uniformly tighter than the unnormalized one
    assert max(r.statistic for r in normalized) < max(r.statistic for r in raw)
    assert all(np.isfinite(r.detail["increment_per_lr"]) for r in normalized)


def test_displacement_check_normalizes_away_the_warmup_dip(tmp_path):
    """An honest first segment sits inside LR warmup and moves less; that is not an attack."""
    import torch

    from potd import spec as spec_mod
    from potd.schedule import mean_lr_for_segment
    from potd.transcript import Transcript

    spec = spec_mod.load(
        paths.experiment_config("glue-test")
    )
    m = spec.protocol.num_segments
    t = Transcript.create(
        tmp_path / "run", spec_dict=spec.to_dict(), summary=spec.summary(),
        seed_info={}, data_info={}, param_order=["w"], provenance={"kind": "honest"},
    )
    # displacement exactly proportional to each segment's mean LR
    pos = 0.0
    t.add_checkpoint(0, step=0, segment=None, model_state={"w": torch.tensor([pos])}, metrics={})
    for i in range(1, m + 1):
        pos += 1000.0 * mean_lr_for_segment(spec, i)
        t.add_checkpoint(i, step=i, segment=i, model_state={"w": torch.tensor([pos])}, metrics={})

    raw, _ = checks_mod.displacement_check(t, z_threshold=4.0)
    norm, rows = checks_mod.displacement_check(t, spec=spec, z_threshold=4.0)
    assert not any(r.flagged for r in norm)
    assert max(r.statistic for r in norm) < max(r.statistic for r in raw)
    assert all(np.isfinite(r["displacement_per_lr"]) for r in rows if r["segment"] is not None)


def test_displacement_check_still_catches_a_spike_after_normalization(tmp_path):
    import torch

    from potd import spec as spec_mod
    from potd.schedule import mean_lr_for_segment
    from potd.transcript import Transcript

    spec = spec_mod.load(
        paths.experiment_config("glue-test")
    )
    m = spec.protocol.num_segments
    t = Transcript.create(
        tmp_path / "run", spec_dict=spec.to_dict(), summary=spec.summary(),
        seed_info={}, data_info={}, param_order=["w"], provenance={"kind": "honest"},
    )
    pos = 0.0
    t.add_checkpoint(0, step=0, segment=None, model_state={"w": torch.tensor([pos])}, metrics={})
    for i in range(1, m + 1):
        step = 1000.0 * mean_lr_for_segment(spec, i) * (50.0 if i == 4 else 1.0)
        pos += step
        t.add_checkpoint(i, step=i, segment=i, model_state={"w": torch.tensor([pos])}, metrics={})
    results, _ = checks_mod.displacement_check(t, spec=spec, z_threshold=4.0)
    assert [r.segment for r in results if r.flagged] == [4]


def test_epsilon_calibration_scales_with_the_honest_spread():
    assert checks_mod.calibrate_epsilon([0.01, 0.02, 0.015], margin=2.0) == pytest.approx(0.04)


def test_epsilon_calibration_falls_back_to_the_floor_under_strict_determinism():
    """Bitwise-reproducible honest runs give error 0; epsilon must not collapse to 0."""
    eps = checks_mod.calibrate_epsilon([0.0, 0.0, 0.0], margin=2.0, floor=1e-6)
    assert eps == 1e-6
    assert checks_mod.calibrate_epsilon([], floor=1e-6) == 1e-6


def test_epsilon_calibration_ignores_non_finite_errors():
    assert checks_mod.calibrate_epsilon([0.01, np.inf, np.nan], margin=1.0) == pytest.approx(0.01)


def test_suspicious_segments_unions_every_check():
    results = [
        checks_mod.CheckResult("a", 3, True, 9.0, 4.0),
        checks_mod.CheckResult("b", 1, True, 9.0, 4.0),
        checks_mod.CheckResult("a", 2, False, 0.1, 4.0),
        checks_mod.CheckResult("c", None, True, 9.0, 4.0),   # transcript-level, not a segment
    ]
    assert checks_mod.suspicious_segments(results) == [1, 3]


def test_check_result_row_is_flat_for_csv():
    row = checks_mod.CheckResult("x", 2, True, 1.5, 4.0, {"extra": 7}).row()
    assert row == {"check": "x", "segment": 2, "flagged": True,
                   "statistic": 1.5, "threshold": 4.0, "extra": 7}


def test_claimed_spec_reads_the_manifest_not_the_truth(tmp_path):
    """A Verifier only ever sees the claim; `claimed_spec` must reflect exactly that."""
    from potd import spec as spec_mod
    from potd.transcript import Transcript

    spec = spec_mod.load(paths.tier_config("test"))
    t = Transcript.create(
        tmp_path / "run", spec_dict=spec.to_dict(), summary=spec.summary(),
        seed_info={}, data_info={}, param_order=["w"],
        provenance={"kind": "glue", "parents": ["A", "B"]},
    )
    assert checks_mod.claimed_spec(t) == spec
