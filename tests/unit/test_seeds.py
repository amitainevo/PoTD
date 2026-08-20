"""Section 4.3: the seed commits to the dataset, and derives both W_0 and the data order."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from potd import seeds


def _hashes(payloads):
    return seeds.hash_datapoints(payloads)


def test_seed_is_deterministic_and_depends_on_every_datapoint():
    h = _hashes([b"alpha", b"beta", b"gamma"])
    s1 = seeds.seed_from_dataset(h, 0)
    s2 = seeds.seed_from_dataset(h, 0)
    assert s1 == s2
    # a different s_rand gives a different seed
    assert seeds.seed_from_dataset(h, 1) != s1
    # changing any datapoint changes the seed
    for i in range(3):
        mutated = h.copy()
        mutated[i, 0] ^= 1
        assert seeds.seed_from_dataset(mutated, 0) != s1


def test_seed_rejects_out_of_range_s_rand():
    h = _hashes([b"x"])
    with pytest.raises(ValueError):
        seeds.seed_from_dataset(h, -1)
    with pytest.raises(ValueError):
        seeds.seed_from_dataset(h, 2 ** 32)


def test_one_bit_datapoint_change_changes_the_whole_order():
    """The avalanche property the uniqueness argument of Section 4.3 rests on.

    "changing even a single datapoint bit produces completely different derived orderings",
    so a Prover cannot swap data and keep the committed order.
    """
    n = 4096
    original = [f"datapoint-{i}".encode() for i in range(n)]
    mutated = list(original)
    mutated[n // 2] = mutated[n // 2] + b"\x01"  # one datapoint, slightly different

    s_a = seeds.seed_from_dataset(_hashes(original), 0)
    s_b = seeds.seed_from_dataset(_hashes(mutated), 0)
    perm_a = seeds.permutation(s_a, n)
    perm_b = seeds.permutation(s_b, n)

    agree = int(np.sum(perm_a == perm_b))
    # Two independent permutations agree in ~1 position on average; allow a wide margin but
    # far below any structural similarity.
    assert agree <= 10, f"orderings share {agree}/{n} positions -- not avalanching"


def test_permutation_is_a_bijection_and_reproducible():
    s = seeds.seed_from_dataset(_hashes([b"a", b"b"]), 7)
    for n in (0, 1, 2, 17, 1000):
        p = seeds.permutation(s, n)
        assert p.shape == (n,)
        assert np.array_equal(np.sort(p), np.arange(n))
        assert np.array_equal(p, seeds.permutation(s, n))  # deterministic


def test_permutation_is_not_the_identity():
    s = seeds.seed_from_dataset(_hashes([b"a"]), 0)
    p = seeds.permutation(s, 2048)
    assert not np.array_equal(p, np.arange(2048))


def test_generators_are_domain_separated_and_reproducible():
    s = seeds.seed_from_dataset(_hashes([b"a"]), 0)

    def draw(gen):
        return torch.randn(8, generator=gen)

    init_a = draw(seeds.init_generator(s))
    init_b = draw(seeds.init_generator(s))
    noise_0 = draw(seeds.noise_generator(s, 0))
    noise_1 = draw(seeds.noise_generator(s, 1))

    assert torch.equal(init_a, init_b)            # G_r(s) is a function of s alone
    assert not torch.equal(init_a, noise_0)       # init stream != hardware-noise stream
    assert not torch.equal(noise_0, noise_1)      # independent re-executions differ


def test_hash_of_datapoints_matches_individual_hashes():
    payloads = [b"one", b"two", b"three"]
    bulk = seeds.hash_datapoints(payloads)
    for i, p in enumerate(payloads):
        expected = np.frombuffer(seeds.hash_datapoint(p), dtype=np.uint8)
        assert np.array_equal(bulk[i], expected)
