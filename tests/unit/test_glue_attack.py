"""Structural tests for the glue-ing attack construction (no training required)."""

from __future__ import annotations

import pytest
import torch

from potd.attacks import glue as glue_mod
from potd.transcript import Transcript


def _run(tmp_path, name, m=8, offset=0.0, seed_hex="aa"):
    t = Transcript.create(
        tmp_path / name,
        spec_dict={"tier": "test", "run_id": name},
        summary={"tier": "test"},
        seed_info={"s": seed_hex * 32, "s_rand": 0},
        data_info={"n_datapoints": 100},
        param_order=["w"],
        provenance={"kind": "honest", "parents": []},
    )
    for i in range(m + 1):
        t.add_checkpoint(i, step=i * 10, segment=(None if i == 0 else i),
                         model_state={"w": torch.tensor([float(i) + offset])},
                         optim_state={"step": i}, metrics={"val_loss": 10.0 - i})
    return t


def test_glue_takes_a_prefix_from_a_and_a_suffix_from_b(tmp_path):
    a = _run(tmp_path, "A", offset=0.0)
    b = _run(tmp_path, "B", offset=100.0, seed_hex="bb")
    glued = glue_mod.glue(a, b, tmp_path / "G", glue_after=4)

    assert glued.num_checkpoints == a.num_checkpoints
    assert glued.num_segments == a.num_segments
    for i in range(0, 5):
        assert torch.equal(glued.weights_vector(i), a.weights_vector(i))
    for i in range(5, 9):
        assert torch.equal(glued.weights_vector(i), b.weights_vector(i))


def test_glue_claims_run_as_identity(tmp_path):
    a = _run(tmp_path, "A")
    b = _run(tmp_path, "B", offset=100.0, seed_hex="bb")
    glued = glue_mod.glue(a, b, tmp_path / "G", glue_after=4)
    assert glued.manifest["seed"] == a.manifest["seed"]
    assert glued.manifest["spec"] == a.manifest["spec"]
    assert glued.manifest["data"] == a.manifest["data"]


def test_provenance_records_the_truth_for_bookkeeping_only(tmp_path):
    a = _run(tmp_path, "A")
    b = _run(tmp_path, "B", offset=100.0)
    glued = glue_mod.glue(a, b, tmp_path / "G", glue_after=4)
    prov = glued.provenance
    assert prov["kind"] == "glue"
    assert prov["glue_after"] == 4
    assert prov["b_start"] == 5
    assert prov["checkpoints_from_b"] == [5, 6, 7, 8]
    assert glue_mod.glue_point_segment(glued) == 5
    # per-checkpoint sources make the splice auditable
    assert glued.record(4).source == "A:ckpt_004"
    assert glued.record(5).source == "B:ckpt_005"


def test_glued_transcript_keeps_run_as_step_numbering(tmp_path):
    """A Prover would not publish run B's step counter."""
    a = _run(tmp_path, "A")
    b = _run(tmp_path, "B", offset=100.0)
    glued = glue_mod.glue(a, b, tmp_path / "G", glue_after=4, b_start=5)
    for i in range(glued.num_checkpoints):
        assert glued.record(i).step == a.record(i).step
        assert glued.record(i).segment == a.record(i).segment


def test_glued_transcript_is_self_consistently_hashed(tmp_path):
    """Integrity hashing is not a defense: the attacker hashes what it publishes."""
    a = _run(tmp_path, "A")
    b = _run(tmp_path, "B", offset=100.0)
    glued = glue_mod.glue(a, b, tmp_path / "G", glue_after=4)
    assert glued.verify_integrity() == []


def test_optimizer_state_travels_with_the_spliced_checkpoints(tmp_path):
    """The Verifier must still be able to re-execute post-glue segments."""
    a = _run(tmp_path, "A")
    b = _run(tmp_path, "B", offset=100.0)
    glued = glue_mod.glue(a, b, tmp_path / "G", glue_after=4)
    assert all(glued.has_optim_state(i) for i in range(glued.num_checkpoints))


def test_b_start_can_be_moved_deeper_into_run_b(tmp_path):
    a = _run(tmp_path, "A", m=8)
    b = _run(tmp_path, "B", m=12, offset=100.0)
    glued = glue_mod.glue(a, b, tmp_path / "G", glue_after=4, b_start=9)
    assert glued.num_checkpoints == 9
    assert torch.equal(glued.weights_vector(5), b.weights_vector(9))


@pytest.mark.parametrize("glue_after", [-1, 8, 99])
def test_out_of_range_glue_point_is_rejected(tmp_path, glue_after):
    a = _run(tmp_path, "A", m=8)
    b = _run(tmp_path, "B", m=8, offset=100.0)
    with pytest.raises(ValueError, match="glue_after"):
        glue_mod.glue(a, b, tmp_path / "G", glue_after=glue_after)


def test_run_b_too_short_is_rejected(tmp_path):
    a = _run(tmp_path, "A", m=8)
    b = _run(tmp_path, "B", m=4, offset=100.0)
    with pytest.raises(ValueError, match="cannot take"):
        glue_mod.glue(a, b, tmp_path / "G", glue_after=2, b_start=4)


def test_mismatched_parameter_layouts_are_rejected(tmp_path):
    a = _run(tmp_path, "A")
    b = _run(tmp_path, "B", offset=100.0)
    b.manifest["param_order"] = ["w", "extra"]
    b.save_manifest()
    with pytest.raises(ValueError, match="parameter layouts"):
        glue_mod.glue(a, Transcript.load(b.root), tmp_path / "G", glue_after=4)
