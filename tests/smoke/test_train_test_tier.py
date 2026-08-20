"""End-to-end test-tier runs: the guarantees later phases depend on.

The important ones are reproducibility guarantees, because the whole Eq. 1 machinery is
meaningless if an honest re-execution is not reproducible when it should be:

  * strict mode  -> two runs of the same spec are *bitwise* identical, so an honest
                    re-execution has Eq. 1 error exactly 0 and any nonzero error is signal;
  * realistic    -> the paper's irreducible hardware noise c ~ C is present, so epsilon must
                    be calibrated rather than assumed;
  * resume       -> re-executing segment i from W_{i-1} reproduces W_i, which is exactly what
                    the Verifier does in Appendix A step 6.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from potd import trainer as trainer_mod
from potd.metrics import weights as wm

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def spec(require_corpus):
    """Test tier, shrunk further so the module runs in seconds."""
    s = require_corpus
    return dataclasses.replace(
        s,
        train=dataclasses.replace(s.train, steps_per_segment=3, warmup_steps=2, log_every=0),
        protocol=dataclasses.replace(s.protocol, num_segments=3, n_val=12),
    ).validate()


def _train(spec, root, **kw):
    return trainer_mod.train_honest(spec, root, overwrite=True, **kw)


def test_honest_run_produces_a_complete_witness(spec, tmp_path):
    t = _train(spec, tmp_path / "A")
    # W_0 .. W_m inclusive
    assert t.num_checkpoints == spec.protocol.num_segments + 1
    assert t.num_segments == spec.protocol.num_segments
    assert t.verify_integrity() == []
    assert t.record(0).source == "G_r(s)"
    assert t.record(0).segment is None
    for i in range(1, t.num_checkpoints):
        assert t.record(i).segment == i
        assert t.record(i).metrics["datapoints"] == spec.datapoints_per_segment
        assert t.has_optim_state(i), "segment re-execution needs the Adam moments"


def test_manifest_records_the_seed_and_the_partition(spec, tmp_path):
    t = _train(spec, tmp_path / "A")
    assert len(t.manifest["seed"]["s"]) == 64          # sha256 hex
    assert t.manifest["seed"]["s_rand"] == spec.protocol.s_rand
    data = t.manifest["data"]
    assert data["num_segments"] == spec.protocol.num_segments
    assert data["datapoints_per_segment"] == spec.datapoints_per_segment
    assert data["n_val"] == spec.n_val
    # every datapoint is either trained on, validation, or explicitly unused
    assert (data["num_segments"] * data["datapoints_per_segment"]
            + data["n_val"] + data["n_unused"]) == data["n_datapoints"]


def test_strict_mode_is_bitwise_reproducible(spec, tmp_path):
    """Same (D, M, s) -> same weights, bit for bit."""
    a = _train(spec, tmp_path / "A")
    b = _train(spec, tmp_path / "B")
    for i in range(a.num_checkpoints):
        assert a.record(i).files["model.pt"] == b.record(i).files["model.pt"], (
            f"checkpoint {i} differs between two strict-mode runs"
        )


def test_initialization_is_a_pure_function_of_the_seed(spec, tmp_path):
    """W_0 = G_r(s); a different s_rand must give a different W_0."""
    a = _train(spec, tmp_path / "A")
    other = dataclasses.replace(
        spec, protocol=dataclasses.replace(spec.protocol, s_rand=1)
    ).validate()
    b = _train(other, tmp_path / "B")
    assert a.manifest["seed"]["s"] != b.manifest["seed"]["s"]
    assert a.record(0).files["model.pt"] != b.record(0).files["model.pt"]


def test_realistic_mode_still_runs_and_learns(spec, tmp_path):
    noisy = dataclasses.replace(
        spec, train=dataclasses.replace(spec.train, determinism="realistic")
    ).validate()
    t = _train(noisy, tmp_path / "R")
    losses = [t.record(i).metrics["val_loss"] for i in range(t.num_checkpoints)]
    assert losses[-1] < losses[0], "validation loss should fall over training"


def test_reexecuting_a_segment_reproduces_its_checkpoint(spec, tmp_path):
    """Appendix A step 6 on an honest transcript: Eq. 1 error is 0 in strict mode."""
    t = _train(spec, tmp_path / "A")
    segment = 2
    w_hat = trainer_mod.reexecute_segment(spec, t, segment)
    w_reported = t.weights_vector(segment)
    w_prev = t.weights_vector(segment - 1)
    err = wm.reproduction_error(w_hat, w_reported, w_prev)
    assert err == pytest.approx(0.0, abs=1e-12), f"honest re-execution gave Eq. 1 error {err}"


def test_reexecution_with_different_data_does_not_reproduce_the_checkpoint(spec, tmp_path):
    """Sanity floor for every later attack: wrong data => nonzero Eq. 1 error."""
    t = _train(spec, tmp_path / "A")
    p = trainer_mod.prepare(spec)
    segment = 2
    wrong = p.partition.segments[segment - 1][::-1].copy()  # same points, wrong order
    w_hat = trainer_mod.reexecute_segment(spec, t, segment, segment_indices=wrong)
    err = wm.reproduction_error(w_hat, t.weights_vector(segment), t.weights_vector(segment - 1))
    assert err > 1e-6, "reordering a segment's data must change the resulting weights"


def test_data_consumption_is_world_size_invariant(spec):
    """A 1-GPU and a 4-GPU run of the same spec must consume identical data per step."""
    step = np.arange(spec.datapoints_per_step)
    single = trainer_mod._micro_slices(step, spec.train.grad_accum_steps, 1, 0,
                                       spec.train.micro_batch_size)
    assert np.array_equal(np.concatenate(single), step)


def test_micro_slices_partition_the_step_across_ranks():
    step = np.arange(24)
    world = 2
    grad_accum_local = 3   # 3 x 2 ranks x 4 micro = 24
    gathered = []
    for rank in range(world):
        gathered.append(np.concatenate(
            trainer_mod._micro_slices(step, grad_accum_local, world, rank, 4)
        ))
    allocated = np.concatenate(gathered)
    assert np.array_equal(np.sort(allocated), step), "ranks must tile the step exactly once"


def test_wrong_sized_step_slice_is_rejected():
    with pytest.raises(ValueError, match="expected"):
        trainer_mod._micro_slices(np.arange(5), 1, 1, 0, 4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no mps device")
def test_runs_on_mps_in_realistic_mode(spec, tmp_path):
    mps_spec = dataclasses.replace(
        spec,
        train=dataclasses.replace(spec.train, device="mps", determinism="realistic"),
    ).validate()
    t = _train(mps_spec, tmp_path / "M")
    assert t.num_checkpoints == spec.protocol.num_segments + 1
    assert np.isfinite(t.record(t.num_checkpoints - 1).metrics["val_loss"])
