"""Unit tests for the init-spoofing attack's pure `spoofed_init` helper.

The spoofed W_0 is a pure function of the prepared dataset (no transcript, no training), so these
tests build it directly and compare it to the certified G_r(s). The transcript-builder + init-check
end to end is exercised by tests/claims/test_init_spoof_claims.py, which trains.
"""

from __future__ import annotations

import pytest
import torch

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


def _flat(prepared, state: dict) -> torch.Tensor:
    adapter = registry.build_model(prepared.spec.model, device="cpu")
    adapter.load_state_dict(state)
    return adapter.flat_param_vector()


def _gr_s(prepared) -> torch.Tensor:
    """The certified initialization W_0 = G_r(s), as a flat vector."""
    adapter = registry.build_model(prepared.spec.model, device="cpu")
    adapter.init_parameters(seeds.init_generator(prepared.seed))
    return adapter.flat_param_vector()


def _max_abs(prepared, state: dict) -> float:
    return float((_flat(prepared, state) - _gr_s(prepared)).abs().max())


def test_zero_delta_perturbation_is_exactly_the_certified_init(prepared):
    state = fake_init.spoofed_init(prepared, kind="perturbed", delta=0.0)
    assert _max_abs(prepared, state) == 0.0


def test_perturbation_is_deterministic(prepared):
    a = fake_init.spoofed_init(prepared, kind="perturbed", delta=1e-3, noise_seed=0)
    b = fake_init.spoofed_init(prepared, kind="perturbed", delta=1e-3, noise_seed=0)
    assert torch.equal(_flat(prepared, a), _flat(prepared, b))


def test_perturbation_magnitude_scales_with_delta(prepared):
    small = _max_abs(prepared, fake_init.spoofed_init(prepared, kind="perturbed", delta=1e-6))
    large = _max_abs(prepared, fake_init.spoofed_init(prepared, kind="perturbed", delta=1e-3))
    assert 0.0 < small < large


def test_different_noise_seed_gives_a_different_perturbation(prepared):
    a = fake_init.spoofed_init(prepared, kind="perturbed", delta=1e-3, noise_seed=0)
    b = fake_init.spoofed_init(prepared, kind="perturbed", delta=1e-3, noise_seed=1)
    assert not torch.equal(_flat(prepared, a), _flat(prepared, b))


def test_foreign_init_is_far_from_the_certified_init(prepared):
    """A different s_rand avalanches the seed, so G_r(s_foreign) is unrelated to G_r(s)."""
    state = fake_init.spoofed_init(prepared, kind="foreign_init", foreign_s_rand=1)
    assert _max_abs(prepared, state) > 1e-3           # nowhere near the atol=1e-6 tolerance


def test_foreign_init_is_deterministic_and_seed_dependent(prepared):
    a = fake_init.spoofed_init(prepared, kind="foreign_init", foreign_s_rand=1)
    b = fake_init.spoofed_init(prepared, kind="foreign_init", foreign_s_rand=1)
    c = fake_init.spoofed_init(prepared, kind="foreign_init", foreign_s_rand=2)
    assert torch.equal(_flat(prepared, a), _flat(prepared, b))
    assert not torch.equal(_flat(prepared, a), _flat(prepared, c))


def test_unknown_kind_is_rejected(prepared):
    with pytest.raises(ValueError, match="kind must be one of"):
        fake_init.spoofed_init(prepared, kind="nonsense")
