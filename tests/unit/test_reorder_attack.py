"""Unit tests for the reorder / substitution attack -- the fabricated claimed orders.

The claimed order is a pure function of the prepared dataset (no training, no transcript), so these
tests build it directly. `cyclic_shift` is tested on a tiny hand-made partition; `random_perm` and
`byte_edit` need the real derived seed and partition, so they run against a prepared corpus.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from potd import spec as spec_mod
from potd import trainer as trainer_mod
from potd import paths
from potd.attacks import reorder
from potd.metrics import data_order


# -- cyclic_shift: pure, no corpus -------------------------------------------------------

def _fake_prepared(segments):
    part = types.SimpleNamespace(segments=[np.asarray(s) for s in segments])
    spec = types.SimpleNamespace(protocol=types.SimpleNamespace(num_segments=len(segments)))
    return types.SimpleNamespace(spec=spec, partition=part)


def test_cyclic_shift_rotates_segment_labels():
    prepared = _fake_prepared([[1, 2], [3, 4], [5, 6]])
    a = reorder.candidate_assignment(prepared, kind="cyclic_shift", shift=1)
    assert a == {3: 1, 4: 1, 5: 2, 6: 2, 1: 3, 2: 3}


def test_cyclic_shift_moves_every_datapoint_off_its_true_segment():
    prepared = _fake_prepared([list(range(10 * s, 10 * s + 4)) for s in range(1, 6)])
    honest = data_order.assignment_from_partition(prepared.partition)
    shifted = reorder.candidate_assignment(prepared, kind="cyclic_shift", shift=1)
    assert set(shifted) == set(honest)                     # same datapoints
    assert all(shifted[d] != honest[d] for d in honest)    # none keep their true segment


def test_zero_shift_is_still_a_genuine_rotation():
    prepared = _fake_prepared([[1, 2], [3, 4], [5, 6]])
    honest = data_order.assignment_from_partition(prepared.partition)
    a = reorder.candidate_assignment(prepared, kind="cyclic_shift", shift=3)   # 3 % 3 == 0 -> 1
    assert all(a[d] != honest[d] for d in honest)


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError, match="kind must be one of"):
        reorder.candidate_assignment(_fake_prepared([[1]]), kind="nonsense")


# -- random_perm / byte_edit: need the real derived order --------------------------------

@pytest.fixture(scope="module")
def prepared():
    spec = spec_mod.load(paths.experiment_config("reorder-test"))
    if not spec.data.tokens_path().exists():
        pytest.skip("shakespeare corpus missing -- run data/shakespeare/prepare.py")
    return trainer_mod.prepare(spec)


def test_random_perm_is_a_valid_partition_of_D(prepared):
    m = prepared.spec.protocol.num_segments
    k = prepared.spec.datapoints_per_segment
    a = reorder.candidate_assignment(prepared, kind="random_perm")
    assert len(a) == m * k
    counts = {seg: 0 for seg in range(1, m + 1)}
    for seg in a.values():
        counts[seg] += 1
    assert all(c == k for c in counts.values())            # every segment full


def test_random_perm_is_unrelated_to_the_true_order(prepared):
    honest = data_order.assignment_from_partition(prepared.partition)
    fake = reorder.candidate_assignment(prepared, kind="random_perm")
    shared_ids = set(honest) & set(fake)
    same = sum(honest[d] == fake[d] for d in shared_ids)
    # a random claimed order agrees with the true one on ~1/m of shared points, nowhere near all
    assert same < 0.5 * len(shared_ids)


def test_byte_edit_avalanches_the_order(prepared):
    """One flipped byte changes s, so the whole derived order is unrelated (Section-4.3 uniqueness)."""
    honest = data_order.assignment_from_partition(prepared.partition)
    edited = reorder.candidate_assignment(prepared, kind="byte_edit", edit_datapoint=0, edit_byte=0)
    shared_ids = set(honest) & set(edited)
    same = sum(honest[d] == edited[d] for d in shared_ids)
    assert same < 0.5 * len(shared_ids)


def test_byte_edit_of_a_different_datapoint_gives_a_different_order(prepared):
    a0 = reorder.candidate_assignment(prepared, kind="byte_edit", edit_datapoint=0)
    a1 = reorder.candidate_assignment(prepared, kind="byte_edit", edit_datapoint=1)
    shared = set(a0) & set(a1)
    assert sum(a0[d] == a1[d] for d in shared) < 0.5 * len(shared)


def test_byte_edit_rejects_an_out_of_range_datapoint(prepared):
    with pytest.raises(ValueError, match="edit_datapoint"):
        reorder.candidate_assignment(prepared, kind="byte_edit", edit_datapoint=10 ** 9)
