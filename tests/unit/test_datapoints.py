"""Section 3: D as an ordered sequence of datapoints, and its partition into segments + D_v."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from potd import datapoints as datapoints_mod
from potd import seeds


@pytest.fixture
def tiny_tokens(tmp_path):
    """A token file with 1000 distinct tokens."""
    path = tmp_path / "train.bin"
    np.arange(1000, dtype=np.uint16).tofile(path)
    return path


def test_datapoint_count_and_non_overlap(tiny_tokens):
    idx = datapoints_mod.DatapointIndex(tiny_tokens, block_size=10)
    # n = floor((1000 - 1) / 10) = 99
    assert idx.n == 99
    assert idx.total_tokens == 1000

    x0, y0 = idx.batch(np.array([0]))
    x1, y1 = idx.batch(np.array([1]))
    assert x0.shape == (1, 10)
    # d_0 covers tokens 0..10, d_1 covers 10..20: inputs never overlap
    assert x0[0].tolist() == list(range(0, 10))
    assert y0[0].tolist() == list(range(1, 11))
    assert x1[0].tolist() == list(range(10, 20))


def test_targets_are_inputs_shifted_by_one(tiny_tokens):
    idx = datapoints_mod.DatapointIndex(tiny_tokens, block_size=8)
    x, y = idx.batch(np.arange(5))
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_out_of_range_index_raises(tiny_tokens):
    idx = datapoints_mod.DatapointIndex(tiny_tokens, block_size=10)
    with pytest.raises(IndexError):
        idx.batch(np.array([idx.n]))


def test_raw_bytes_are_what_gets_hashed(tiny_tokens):
    idx = datapoints_mod.DatapointIndex(tiny_tokens, block_size=10)
    h = idx.hashes()
    assert h.shape == (idx.n, seeds.HASH_BYTES)
    for j in (0, 5, idx.n - 1):
        expected = np.frombuffer(seeds.hash_datapoint(idx.raw_bytes(j)), dtype=np.uint8)
        assert np.array_equal(h[j], expected)


def test_hashes_are_cached_and_identical(tiny_tokens, tmp_path):
    idx = datapoints_mod.DatapointIndex(tiny_tokens, block_size=10)
    cache = tmp_path / "h.npy"
    first = idx.hashes(cache_path=cache)
    assert cache.exists()
    second = idx.hashes(cache_path=cache)
    assert np.array_equal(first, second)


def test_distinct_datapoints_have_distinct_hashes(tiny_tokens):
    idx = datapoints_mod.DatapointIndex(tiny_tokens, block_size=10)
    h = idx.hashes()
    assert len({row.tobytes() for row in h}) == idx.n


# -- undisclosed pools -------------------------------------------------------------------

@pytest.fixture
def pool_tokens(tmp_path):
    path = tmp_path / "pool.bin"
    np.arange(5000, 5300, dtype=np.uint16).tofile(path)   # disjoint token values from D
    return path


def test_concat_index_appends_pools_past_the_end_of_D(tiny_tokens, pool_tokens):
    base = datapoints_mod.DatapointIndex(tiny_tokens, block_size=10)
    pool = datapoints_mod.DatapointIndex(pool_tokens, block_size=10)
    concat = datapoints_mod.ConcatDatapointIndex(base, {"extra": pool})
    assert concat.n == base.n + pool.n
    lo, hi = concat.pool_range("extra")
    assert (lo, hi) == (base.n, base.n + pool.n)
    assert np.array_equal(concat.pool_indices("extra"), np.arange(lo, hi))


def test_concat_index_routes_each_index_to_its_owner(tiny_tokens, pool_tokens):
    base = datapoints_mod.DatapointIndex(tiny_tokens, block_size=10)
    pool = datapoints_mod.DatapointIndex(pool_tokens, block_size=10)
    concat = datapoints_mod.ConcatDatapointIndex(base, {"extra": pool})
    lo, _ = concat.pool_range("extra")

    x_base, _ = concat.batch(np.array([0]))
    assert x_base[0, 0].item() == 0                    # D starts at token 0
    x_pool, _ = concat.batch(np.array([lo]))
    assert x_pool[0, 0].item() == 5000                 # the pool starts at token 5000
    assert concat.raw_bytes(lo) == pool.raw_bytes(0)


def test_concat_index_batches_a_mix_in_the_requested_order(tiny_tokens, pool_tokens):
    base = datapoints_mod.DatapointIndex(tiny_tokens, block_size=10)
    pool = datapoints_mod.DatapointIndex(pool_tokens, block_size=10)
    concat = datapoints_mod.ConcatDatapointIndex(base, {"extra": pool})
    lo, _ = concat.pool_range("extra")
    idx = np.array([1, lo, 2, lo + 1])
    x, y = concat.batch(idx)
    assert x.shape == (4, 10)
    assert x[0, 0].item() == 10 and x[2, 0].item() == 20
    assert x[1, 0].item() == 5000 and x[3, 0].item() == 5010
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_concat_index_without_pools_is_transparent(tiny_tokens):
    base = datapoints_mod.DatapointIndex(tiny_tokens, block_size=10)
    concat = datapoints_mod.ConcatDatapointIndex(base)
    assert concat.n == base.n
    x1, y1 = concat.batch(np.arange(3))
    x2, y2 = base.batch(np.arange(3))
    assert torch.equal(x1, x2) and torch.equal(y1, y2)


def test_concat_index_rejects_a_mismatched_block_size(tiny_tokens, pool_tokens):
    base = datapoints_mod.DatapointIndex(tiny_tokens, block_size=10)
    pool = datapoints_mod.DatapointIndex(pool_tokens, block_size=8)
    with pytest.raises(ValueError, match="block_size"):
        datapoints_mod.ConcatDatapointIndex(base, {"extra": pool})


def test_concat_index_rejects_an_out_of_range_index(tiny_tokens, pool_tokens):
    base = datapoints_mod.DatapointIndex(tiny_tokens, block_size=10)
    pool = datapoints_mod.DatapointIndex(pool_tokens, block_size=10)
    concat = datapoints_mod.ConcatDatapointIndex(base, {"extra": pool})
    with pytest.raises(IndexError):
        concat.raw_bytes(concat.n)


# -- partitioning -----------------------------------------------------------------------

def _partition(n=100, m=4, k=10, n_val=10):
    seed = seeds.seed_from_dataset(seeds.hash_datapoints([b"seed"]), 0)
    return datapoints_mod.partition(n, seed, num_segments=m, datapoints_per_segment=k, n_val=n_val)


def test_segments_and_validation_tile_the_order_exactly():
    part = _partition()
    assert part.num_segments == 4
    assert part.segment_size == 10
    assert part.val.size == 10

    covered = np.concatenate([part.training_indices(), part.val, part.unused])
    # every datapoint accounted for exactly once, and nothing invented
    assert np.array_equal(np.sort(covered), np.arange(100))
    assert covered.size == 100


def test_segments_are_disjoint():
    part = _partition()
    seen: set[int] = set()
    for seg in part.segments:
        s = set(seg.tolist())
        assert not (s & seen), "segments overlap"
        seen |= s


def test_validation_set_is_the_tail_of_the_order_and_never_trained_on():
    """Appendix A step 2: D_v is "the last n_v points in Pi"."""
    part = _partition()
    assert np.array_equal(part.val, part.order[-10:])
    assert not (set(part.val.tolist()) & set(part.training_indices().tolist()))


def test_segments_follow_the_committed_order():
    part = _partition()
    assert np.array_equal(part.training_indices(), part.order[:40])


def test_partition_refuses_to_silently_shrink():
    """A corpus too small must be an error, not a quietly truncated experiment."""
    with pytest.raises(ValueError, match="corpus too small"):
        _partition(n=20, m=4, k=10, n_val=10)


def test_segment_of_locates_a_datapoint():
    part = _partition()
    d = int(part.segments[2][0])
    assert part.segment_of(d) == 3
    assert part.segment_of(int(part.val[0])) is None


# -- alpha sampling ---------------------------------------------------------------------

def test_alpha_sampling_is_deterministic_and_sized():
    seed = seeds.seed_from_dataset(seeds.hash_datapoints([b"x"]), 0)
    indices = np.arange(1000)
    a = datapoints_mod.sample_subset(indices, 0.01, seed, tag=b"val")
    b = datapoints_mod.sample_subset(indices, 0.01, seed, tag=b"val")
    assert np.array_equal(a, b), "the same sample must be reused across checkpoints"
    assert a.size == 10
    assert set(a.tolist()) <= set(indices.tolist())


def test_alpha_sampling_is_tag_separated():
    seed = seeds.seed_from_dataset(seeds.hash_datapoints([b"x"]), 0)
    indices = np.arange(1000)
    val = datapoints_mod.sample_subset(indices, 0.05, seed, tag=b"val")
    train = datapoints_mod.sample_subset(indices, 0.05, seed, tag=b"train")
    assert not np.array_equal(val, train)


def test_alpha_one_returns_everything():
    seed = seeds.seed_from_dataset(seeds.hash_datapoints([b"x"]), 0)
    indices = np.arange(37)
    assert np.array_equal(datapoints_mod.sample_subset(indices, 1.0, seed, tag=b"t"), indices)


@pytest.mark.parametrize("alpha", [0.0, -0.1, 1.5])
def test_alpha_out_of_range_raises(alpha):
    seed = seeds.seed_from_dataset(seeds.hash_datapoints([b"x"]), 0)
    with pytest.raises(ValueError):
        datapoints_mod.sample_subset(np.arange(10), alpha, seed, tag=b"t")


def test_count_draws_exactly_that_many_and_overrides_alpha():
    """The Appendix-B D_t reference needs a fixed alpha*k sample of the whole training set, not an
    alpha-fraction of it -- so `count` overrides `alpha` and does not honour the alpha==1 shortcut."""
    seed = seeds.seed_from_dataset(seeds.hash_datapoints([b"x"]), 0)
    indices = np.arange(1000)
    a = datapoints_mod.sample_subset(indices, 1.0, seed, tag=b"D_t", count=25)
    b = datapoints_mod.sample_subset(indices, 1.0, seed, tag=b"D_t", count=25)
    assert a.size == 25 and np.array_equal(a, b)               # exact size, deterministic
    assert set(a.tolist()) <= set(indices.tolist())
    # count above the population size is clamped to it (never raises, never pads)
    assert np.array_equal(
        datapoints_mod.sample_subset(np.arange(10), 0.5, seed, tag=b"D_t", count=1000),
        np.arange(10),
    )
