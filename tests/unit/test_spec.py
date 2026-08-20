"""Config loading: tier inheritance, dotted overrides, and strict validation."""

from __future__ import annotations

import pytest

from potd import paths
from potd import spec as spec_mod

TIERS = paths.TIERS_DIR


def test_test_tier_loads_and_derives_consistent_quantities():
    spec = spec_mod.load(TIERS / "test.yaml")
    assert spec.tier == "test"
    assert spec.protocol.num_segments == 4
    assert spec.datapoints_per_step == 4          # micro 4 x accum 1
    assert spec.datapoints_per_segment == 40      # x 10 steps
    assert spec.max_steps == 40
    assert spec.tokens_per_step == 256            # 4 datapoints x 64 tokens
    assert spec.n_val == 40


def test_paper_tier_matches_the_papers_stated_setup():
    """Section 5 / Appendix E: 491,520 tokens per step, 18,000 steps, ckpt every 1,000."""
    spec = spec_mod.load(TIERS / "paper.yaml")
    assert spec.tokens_per_step == 491_520
    assert spec.max_steps == 18_000
    assert spec.protocol.num_segments == 18
    assert spec.train.steps_per_segment == 1_000
    assert spec.train.learning_rate == pytest.approx(6e-4)
    assert spec.train.min_lr == pytest.approx(6e-5)   # decays 10x
    assert spec.train.warmup_steps == 2_000
    # ~8.8B tokens, "just under 1 epoch"
    assert 8.8e9 < spec.tokens_per_step * spec.max_steps < 8.9e9


def test_reduced_tier_inherits_from_paper_and_keeps_its_structure():
    paper = spec_mod.load(TIERS / "paper.yaml")
    reduced = spec_mod.load(TIERS / "reduced.yaml")
    # inherited unchanged
    assert reduced.model == paper.model
    assert reduced.protocol.num_segments == paper.protocol.num_segments
    assert reduced.train.learning_rate == paper.train.learning_rate
    assert reduced.train.min_lr == paper.train.min_lr
    # overridden
    assert reduced.tier == "reduced"
    assert reduced.max_steps < paper.max_steps
    # warmup keeps the paper's fraction of total steps
    assert (reduced.train.warmup_steps / reduced.max_steps) == pytest.approx(
        paper.train.warmup_steps / paper.max_steps, rel=1e-6
    )


def test_dotted_overrides_apply_at_any_depth():
    spec = spec_mod.load(
        TIERS / "test.yaml",
        ["train.steps_per_segment=3", "--protocol.num_segments=2", "model.n_layer=1"],
    )
    assert spec.train.steps_per_segment == 3
    assert spec.protocol.num_segments == 2
    assert spec.model.n_layer == 1
    assert spec.max_steps == 6


def test_int_is_widened_to_float_unlike_nanogpt_configurator():
    """configurator.py:42 asserts type equality, so `learning_rate=1` was impossible there."""
    spec = spec_mod.load(TIERS / "test.yaml", ["train.grad_clip=2"])
    assert isinstance(spec.train.grad_clip, float)
    assert spec.train.grad_clip == 2.0


def test_unknown_key_is_an_error_that_names_the_alternatives():
    with pytest.raises(ValueError) as exc:
        spec_mod.load(TIERS / "test.yaml", ["train.learnign_rate=1e-4"])
    assert "learnign_rate" in str(exc.value)
    assert "learning_rate" in str(exc.value)


def test_unknown_top_level_section_is_an_error():
    with pytest.raises(ValueError, match="unknown config key"):
        spec_mod.from_dict({"protokol": {"alpha": 0.1}})


def test_wrong_type_is_an_error():
    with pytest.raises(TypeError, match="expected an int"):
        spec_mod.from_dict({"model": {"n_layer": "twelve"}})


@pytest.mark.parametrize("override,match", [
    ("train.determinism=loose", "determinism"),
    ("train.dtype=float8", "dtype"),
    ("protocol.alpha=0.0", "alpha"),
    ("protocol.p_quantiles=[1.5]", "p_quantiles"),
    ("train.warmup_steps=999999", "warmup_steps"),
])
def test_validation_rejects_incoherent_specs(override, match):
    with pytest.raises(ValueError, match=match):
        spec_mod.load(TIERS / "test.yaml", [override])


def test_strict_determinism_on_mps_is_rejected():
    """torch.use_deterministic_algorithms is unreliable on mps, so refuse rather than lie."""
    with pytest.raises(ValueError, match="mps"):
        spec_mod.load(TIERS / "test.yaml", ["train.device=mps"])
    # ... but realistic mode on mps is fine
    spec = spec_mod.load(
        TIERS / "test.yaml", ["train.device=mps", "train.determinism=realistic"]
    )
    assert spec.train.device == "mps"


def test_spec_round_trips_through_dict():
    spec = spec_mod.load(TIERS / "test.yaml")
    assert spec_mod.from_dict(spec.to_dict()) == spec


def test_malformed_override_is_rejected():
    with pytest.raises(ValueError, match="section.key=value"):
        spec_mod.parse_override("train.device")
