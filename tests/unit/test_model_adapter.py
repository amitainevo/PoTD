"""The ModelAdapter contract: seeded init, per-datapoint loss, and flattening order."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from potd import registry, seeds
from potd.spec import ModelSpec

SPEC = ModelSpec(name="nanogpt", n_layer=2, n_head=2, n_embd=32, block_size=16,
                 dropout=0.0, bias=False, vocab_size=128)


@pytest.fixture
def seed() -> bytes:
    return seeds.seed_from_dataset(seeds.hash_datapoints([b"d1", b"d2"]), 0)


def _built(seed, spec=SPEC):
    m = registry.build_model(spec, device="cpu")
    m.init_parameters(seeds.init_generator(seed))
    return m


def test_adapter_satisfies_the_protocol():
    m = registry.build_model(SPEC, device="cpu")
    assert isinstance(m, registry.ModelAdapter)
    assert m.kind == "nanogpt"


def test_unknown_model_name_is_a_clear_error():
    with pytest.raises(KeyError, match="unknown model"):
        registry.build_model(dataclasses.replace(SPEC, name="mamba"), device="cpu")


def test_registry_lists_available_models():
    assert "nanogpt" in registry.available_models()


def test_initialization_is_a_deterministic_function_of_the_seed(seed):
    """W_0 = G_r(s): two independent builds from the same s must agree bitwise."""
    a = _built(seed).flat_param_vector()
    b = _built(seed).flat_param_vector()
    assert torch.equal(a, b)


def test_different_seeds_give_different_initializations(seed):
    other = seeds.seed_from_dataset(seeds.hash_datapoints([b"d1", b"d2"]), 1)
    assert not torch.equal(_built(seed).flat_param_vector(), _built(other).flat_param_vector())


def test_initialization_reproduces_nanogpts_distributions(seed):
    """normal(0, 0.02) for weights, and 0.02/sqrt(2*n_layer) for residual projections."""
    m = _built(seed, dataclasses.replace(SPEC, n_layer=4, n_embd=256))
    core = m._core()
    params = dict(core.named_parameters())

    wte = params["transformer.wte.weight"]
    assert wte.std().item() == pytest.approx(0.02, rel=0.15)

    expected = 0.02 / (2 * 4) ** 0.5
    proj = params["transformer.h.0.attn.c_proj.weight"]
    assert proj.std().item() == pytest.approx(expected, rel=0.15)
    # and it is genuinely smaller than the unscaled init
    assert proj.std().item() < wte.std().item()


def test_layernorms_are_ones_and_zeros(seed):
    m = _built(seed, dataclasses.replace(SPEC, bias=True))
    params = dict(m._core().named_parameters())
    assert torch.equal(params["transformer.ln_f.weight"], torch.ones(SPEC.n_embd))
    assert torch.equal(params["transformer.ln_f.bias"], torch.zeros(SPEC.n_embd))


def test_param_order_counts_the_tied_embedding_once(seed):
    """wte.weight and lm_head.weight are the same tensor; double counting would inflate L2."""
    m = _built(seed)
    order = m.param_order()
    assert "transformer.wte.weight" in order
    assert "lm_head.weight" not in order
    assert len(order) == len(set(order))
    expected = sum(p.numel() for _, p in m._core().named_parameters())
    assert m.flat_param_vector().numel() == expected


def test_state_dict_round_trips_through_the_adapter(seed):
    a = _built(seed)
    b = registry.build_model(SPEC, device="cpu")
    b.load_state_dict(a.state_dict())
    assert torch.equal(a.flat_param_vector(), b.flat_param_vector())


def test_load_state_dict_strips_the_compile_prefix(seed):
    a = _built(seed)
    prefixed = {f"_orig_mod.{k}": v for k, v in a.state_dict().items()}
    b = registry.build_model(SPEC, device="cpu")
    b.load_state_dict(prefixed)
    assert torch.equal(a.flat_param_vector(), b.flat_param_vector())


def test_per_datapoint_loss_is_per_row_and_averages_to_the_batch_loss(seed):
    m = _built(seed)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, SPEC.vocab_size, (5, SPEC.block_size), generator=g)
    y = torch.randint(0, SPEC.vocab_size, (5, SPEC.block_size), generator=g)

    per = m.per_datapoint_loss(x, y)
    assert per.shape == (5,)
    assert torch.all(per > 0)
    # equal-length sequences, so the mean of per-datapoint losses is the batch mean
    assert per.mean().item() == pytest.approx(m.batch_loss(x, y).item(), rel=1e-5)


def test_per_datapoint_loss_distinguishes_datapoints(seed):
    m = _built(seed)
    x = torch.zeros(2, SPEC.block_size, dtype=torch.long)
    y = torch.zeros(2, SPEC.block_size, dtype=torch.long)
    y[1] = 7
    per = m.per_datapoint_loss(x, y)
    assert per[0].item() != per[1].item()


def test_num_params_excludes_position_embeddings(seed):
    m = _built(seed)
    total = sum(p.numel() for _, p in m._core().named_parameters())
    wpe = SPEC.block_size * SPEC.n_embd
    assert m.num_params(non_embedding=True) == total - wpe
    assert m.num_params(non_embedding=False) == total


# ---------------------------------------------------------------------------------------
# wrapper transparency: torch.compile and DDP must not leak into what a transcript records
# ---------------------------------------------------------------------------------------

class _FakeDDP(torch.nn.Module):
    """DDP's parameter-renaming shape without a process group.

    Real DDP needs an initialized process group, which a unit test has no business creating.
    What matters here is the only thing DDP does to names -- hold the model at `.module`, so
    `named_parameters()` prefixes everything with `module.` -- plus the fact that it forwards
    no attribute access to the model it wraps. Both are reproduced faithfully.
    """

    def __init__(self, module):
        super().__init__()
        self.module = module


WRAPPERS = {
    "plain": lambda m: m,
    "compile": torch.compile,
    "ddp": _FakeDDP,
    "ddp_of_compile": lambda m: _FakeDDP(torch.compile(m)),  # what Trainer.build nests
}


def _wrapped(seed, how):
    m = _built(seed)
    m.module = WRAPPERS[how](m.module)
    return m


@pytest.mark.parametrize("how", sorted(WRAPPERS))
def test_core_unwraps_every_wrapper(seed, how):
    from potd.models.nanogpt import GPT

    assert isinstance(_wrapped(seed, how)._core(), GPT)


@pytest.mark.parametrize("how", sorted(WRAPPERS))
def test_recorded_parameter_names_are_never_prefixed(seed, how):
    """`param_order` is written into the manifest, so it must not depend on how we trained.

    torch.compile prefixes `_orig_mod.` and DDP prefixes `module.`; a transcript that records
    either is keyed to a wrapper the Verifier does not have, and every weight-space metric
    fails on it.
    """
    m = _wrapped(seed, how)
    assert m.param_order() == _built(seed).param_order()
    assert not any(n.startswith(("_orig_mod.", "module.")) for n in m.state_dict())


@pytest.mark.parametrize("how", sorted(WRAPPERS))
def test_param_order_state_dict_and_flat_vector_agree(seed, how):
    """The three views of the weights must be mutually consistent under any wrapper.

    `param_order` names them, `state_dict` stores them and `flat_param_vector` is the vector
    Eq. 1 compares -- `transcript.weights_vector` reassembles the second in the order of the
    first and must reproduce the third.
    """
    m = _wrapped(seed, how)
    sd = m.state_dict()
    assert all(name in sd for name in m.param_order())
    rebuilt = torch.cat([sd[name].reshape(-1) for name in m.param_order()])
    assert torch.equal(rebuilt, m.flat_param_vector())


@pytest.mark.parametrize("how", sorted(WRAPPERS))
def test_a_fresh_adapter_can_load_what_a_wrapped_one_saved(seed, how):
    """The Verifier builds a plain model and loads the Prover's checkpoints into it."""
    saved = _wrapped(seed, how)
    verifier = registry.build_model(SPEC, device="cpu")
    verifier.load_state_dict(saved.state_dict())
    assert torch.equal(verifier.flat_param_vector(), saved.flat_param_vector())


@pytest.mark.parametrize("how", sorted(WRAPPERS))
def test_introspection_survives_wrapping(seed, how):
    """DDP forwards no attribute access, so these must go through `_core()`.

    `estimate_mfu` is called inside the training loop (trainer.py:320), after the model has
    been wrapped -- reaching for it on the wrapper raises AttributeError mid-run.
    """
    m = _wrapped(seed, how)
    assert m.num_params() == _built(seed).num_params()
    assert m.estimate_mfu(4, 0.1) > 0
    assert m.config.n_layer == SPEC.n_layer
