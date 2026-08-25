"""Unit tests for checks.init_check (Appendix-A step 3: W_0 == G_r(s), phase 4b).

init_check recomputes the certified initialization from the *claimed* dataset seed and compares it to
checkpoint 0. These tests drive it against a lightweight stand-in transcript that exposes only
`weights_vector(0)` and a segment count -- no training, no disk, and (deliberately) no provenance, so
they stay fast and isolate the check's contract: the per-segment verdict shape, the atol boundary,
and that an honest W_0 is bit-exact. The full train -> spoof -> verdict path is covered by
tests/claims/test_init_spoof_claims.py.
"""

from __future__ import annotations

import pytest
import torch

from potd import checks
from potd import constants
from potd import paths
from potd import registry
from potd import seeds
from potd import spec as spec_mod
from potd import trainer as trainer_mod
from potd.attacks import fake_init


@pytest.fixture(scope="module")
def prepared():
    spec = spec_mod.load(paths.experiment_config("init-spoof-test"))
    if not spec.data.tokens_path().exists():
        pytest.skip("shakespeare corpus missing -- run data/shakespeare/prepare.py")
    return trainer_mod.prepare(spec)


def _certified_w0(prepared) -> torch.Tensor:
    """The honest W_0 = G_r(s), as a flat vector, exactly as a truthful transcript would store it."""
    adapter = registry.build_model(prepared.spec.model, device="cpu")
    adapter.init_parameters(seeds.init_generator(prepared.seed))
    return adapter.flat_param_vector()


def _flat(prepared, state: dict) -> torch.Tensor:
    adapter = registry.build_model(prepared.spec.model, device="cpu")
    adapter.load_state_dict(state)
    return adapter.flat_param_vector()


class _StubTranscript:
    """The minimum init_check reads: the claimed W_0 and a segment count. Holds no provenance, so a
    passing test is also evidence the check never reaches for it."""

    def __init__(self, w0: torch.Tensor, num_segments: int):
        self._w0 = w0
        self.num_segments = num_segments

    def weights_vector(self, index: int) -> torch.Tensor:
        assert index == 0, "init_check must read only checkpoint 0"
        return self._w0


def test_honest_init_is_accepted_with_zero_deviation(prepared):
    m = 4
    t = _StubTranscript(_certified_w0(prepared), num_segments=m)
    results = checks.init_check(prepared, t, num_segments=m)
    assert len(results) == m
    assert [r.segment for r in results] == list(range(1, m + 1))
    assert all(r.name == "init_match" for r in results)
    assert not any(r.flagged for r in results)
    assert results[0].detail["max_abs_diff"] == 0.0


def test_the_verdict_is_identical_on_every_segment(prepared):
    """The init is a whole-transcript property; the harness scores per segment, so all m rows carry
    the same flag and the same statistic."""
    m = 4
    state = fake_init.spoofed_init(prepared, kind="perturbed", delta=1e-3)
    t = _StubTranscript(_flat(prepared, state), num_segments=m)
    results = checks.init_check(prepared, t, num_segments=m)
    assert len({r.flagged for r in results}) == 1
    assert len({r.statistic for r in results}) == 1


def test_perturbation_above_atol_is_flagged_on_every_segment(prepared):
    m = 3
    state = fake_init.spoofed_init(prepared, kind="perturbed", delta=1e-3)
    t = _StubTranscript(_flat(prepared, state), num_segments=m)
    results = checks.init_check(prepared, t, num_segments=m)
    assert all(r.flagged for r in results)
    assert results[0].statistic > constants.INIT_ATOL


def test_perturbation_far_below_atol_is_not_flagged(prepared):
    m = 3
    state = fake_init.spoofed_init(prepared, kind="perturbed", delta=1e-9)
    t = _StubTranscript(_flat(prepared, state), num_segments=m)
    results = checks.init_check(prepared, t, num_segments=m)
    assert not any(r.flagged for r in results)
    assert results[0].statistic <= constants.INIT_ATOL


def test_foreign_init_is_flagged(prepared):
    m = 2
    state = fake_init.spoofed_init(prepared, kind="foreign_init", foreign_s_rand=1)
    t = _StubTranscript(_flat(prepared, state), num_segments=m)
    results = checks.init_check(prepared, t, num_segments=m)
    assert all(r.flagged for r in results)
    assert results[0].statistic > constants.INIT_ATOL


def test_atol_sets_the_detection_boundary(prepared):
    """The same deviation flips verdict at the tolerance the caller passes: a tolerance above the
    deviation accepts, one below it rejects."""
    m = 1
    state = fake_init.spoofed_init(prepared, kind="perturbed", delta=1e-5)
    t = _StubTranscript(_flat(prepared, state), num_segments=m)
    max_abs = checks.init_check(prepared, t, num_segments=m)[0].statistic
    assert not checks.init_check(prepared, t, num_segments=m, atol=max_abs * 10)[0].flagged
    assert checks.init_check(prepared, t, num_segments=m, atol=max_abs / 10)[0].flagged


def test_num_segments_defaults_to_the_transcript(prepared):
    t = _StubTranscript(_certified_w0(prepared), num_segments=5)
    results = checks.init_check(prepared, t)
    assert [r.segment for r in results] == [1, 2, 3, 4, 5]


def test_detail_carries_the_figure_quantities(prepared):
    t = _StubTranscript(_certified_w0(prepared), num_segments=1)
    d = checks.init_check(prepared, t, num_segments=1)[0].detail
    assert {"max_abs_diff", "l2_distance", "atol"} <= set(d)
    assert d["atol"] == constants.INIT_ATOL
