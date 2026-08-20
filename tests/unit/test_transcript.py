"""The witness W on disk: round-tripping, integrity, splicing and pruning."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from potd.transcript import MODEL_FILE, OPTIM_FILE, Transcript

PARAM_ORDER = ["a", "b"]


def _state(scale: float) -> dict:
    return {"a": torch.full((3,), scale), "b": torch.full((2, 2), -scale)}


def _make(tmp_path, name="run", n_ckpt=3, optim=True) -> Transcript:
    t = Transcript.create(
        tmp_path / name,
        spec_dict={"tier": "test"},
        summary={"tier": "test"},
        seed_info={"s": "deadbeef"},
        data_info={"n_datapoints": 10},
        param_order=PARAM_ORDER,
        provenance={"kind": "honest", "parents": []},
    )
    for i in range(n_ckpt):
        t.add_checkpoint(
            i, step=i * 10, segment=(None if i == 0 else i),
            model_state=_state(float(i + 1)),
            optim_state={"step": i} if optim else None,
            rng_state={"cpu": torch.get_rng_state()},
            metrics={"val_loss": 1.0 / (i + 1)},
        )
    return t


def test_create_then_load_round_trips(tmp_path):
    t = _make(tmp_path)
    again = Transcript.load(tmp_path / "run")
    assert again.num_checkpoints == 3
    assert again.num_segments == 2
    assert again.param_order == PARAM_ORDER
    assert again.provenance["kind"] == "honest"
    assert again.record(1).metrics["val_loss"] == pytest.approx(0.5)


def test_weights_are_recovered_exactly(tmp_path):
    t = _make(tmp_path)
    sd = t.load_model_state(1)
    assert torch.equal(sd["a"], _state(2.0)["a"])


def test_weights_vector_follows_param_order_and_counts_each_param_once(tmp_path):
    t = _make(tmp_path)
    vec = t.weights_vector(0)
    assert vec.shape == (3 + 4,)
    assert torch.equal(vec[:3], torch.ones(3))
    assert torch.equal(vec[3:], torch.full((4,), -1.0))


def test_weights_vector_reports_a_missing_parameter(tmp_path):
    t = _make(tmp_path)
    t.manifest["param_order"] = ["a", "b", "c"]
    t.save_manifest()
    with pytest.raises(KeyError, match="c"):
        Transcript.load(tmp_path / "run").weights_vector(0)


def test_compile_prefix_is_stripped_when_reading_weights(tmp_path):
    """Backward compatibility: a state dict whose keys are prefixed but whose `param_order`
    is not still reads. Adapters no longer write that combination -- see
    `test_a_transcript_written_by_a_wrapped_model_is_readable` for the shapes they do write.
    """
    t = _make(tmp_path, n_ckpt=1)
    prefixed = {f"_orig_mod.{k}": v for k, v in _state(9.0).items()}
    t.add_checkpoint(1, step=10, segment=1, model_state=prefixed, metrics={})
    vec = Transcript.load(tmp_path / "run").weights_vector(1)
    assert torch.equal(vec[:3], torch.full((3,), 9.0))


@pytest.mark.parametrize("how", ["plain", "compile", "ddp", "ddp_of_compile"])
def test_a_transcript_written_by_a_wrapped_model_is_readable(tmp_path, how):
    """`param_order` and the checkpoints must agree however the Prover trained.

    Both wrappers rename parameters -- torch.compile prefixes `_orig_mod.`, DDP prefixes
    `module.` -- and `weights_vector` strips only the former, and only from the state dict.
    A transcript that records prefixed names in *either* place is unreadable, which would take
    out every weight-space metric on exactly the tiers that set `compile: true` or use more
    than one GPU. `param_order` therefore always names the unwrapped parameters.
    """
    from tests.unit.test_model_adapter import SPEC, WRAPPERS
    from potd import registry, seeds

    model = registry.build_model(SPEC, device="cpu")
    model.init_parameters(seeds.init_generator(b"\x00" * 32))
    model.module = WRAPPERS[how](model.module)

    t = Transcript.create(
        tmp_path / f"run-{how}",
        spec_dict={"tier": "test"}, summary={}, seed_info={}, data_info={},
        param_order=model.param_order(), provenance={"kind": "honest", "parents": []},
    )
    t.add_checkpoint(0, step=0, segment=None, model_state=model.state_dict(), metrics={})

    vec = Transcript.load(tmp_path / f"run-{how}").weights_vector(0)
    assert torch.equal(vec, model.flat_param_vector())


def test_integrity_is_clean_then_detects_tampering(tmp_path):
    t = _make(tmp_path)
    assert t.verify_integrity() == []
    # a Prover who edits a checkpoint after publishing its hash must be caught
    path = t.ckpt_dir(1) / MODEL_FILE
    torch.save(_state(99.0), path)
    problems = Transcript.load(tmp_path / "run").verify_integrity()
    assert any("hash mismatch" in p for p in problems)


def test_integrity_detects_a_deleted_file(tmp_path):
    t = _make(tmp_path)
    (t.ckpt_dir(2) / MODEL_FILE).unlink()
    assert any("missing" in p for p in t.verify_integrity())


def test_pruning_drops_optimizer_state_and_records_the_loss(tmp_path):
    t = _make(tmp_path)
    assert all(t.has_optim_state(i) for i in range(3))
    dropped = t.prune_optim(keep={0})
    assert sorted(dropped) == [1, 2]
    assert t.has_optim_state(0) and not t.has_optim_state(1)
    # the manifest must admit the transcript is no longer fully re-executable
    reloaded = Transcript.load(tmp_path / "run")
    assert reloaded.manifest["pruned_optimizer_states"] == [1, 2]
    assert OPTIM_FILE not in reloaded.record(1).files
    assert reloaded.verify_integrity() == []


def test_reading_a_pruned_optimizer_state_fails_loudly(tmp_path):
    t = _make(tmp_path)
    t.prune_optim(keep={0})
    with pytest.raises(FileNotFoundError, match="cannot be re-executed"):
        t.load_optim_state(1)


def test_copy_checkpoint_records_its_true_source(tmp_path):
    """The glue-ing attack splices run B into run A's witness; provenance must survive."""
    a = _make(tmp_path, name="A", n_ckpt=2)
    b = _make(tmp_path, name="B", n_ckpt=3)
    rec = a.copy_checkpoint_from(b, src_index=2, dst_index=2)
    assert rec.source == "B:ckpt_002"
    assert a.num_checkpoints == 3
    assert torch.equal(a.load_model_state(2)["a"], b.load_model_state(2)["a"])
    assert a.verify_integrity() == []


def test_create_refuses_to_clobber_unless_asked(tmp_path):
    _make(tmp_path)
    with pytest.raises(FileExistsError):
        _make(tmp_path)


def test_arrays_round_trip(tmp_path):
    t = _make(tmp_path, n_ckpt=1)
    order = np.arange(10)[::-1].copy()
    t.save_array("order.npy", order)
    assert np.array_equal(t.load_array("order.npy"), order)


def test_metrics_table_is_ordered_by_checkpoint(tmp_path):
    t = _make(tmp_path)
    rows = t.metrics_table()
    assert [r["checkpoint"] for r in rows] == [0, 1, 2]
    assert rows[0]["segment"] is None
