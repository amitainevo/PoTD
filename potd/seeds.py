"""Certified-random initialization and data ordering -- paper Section 4.3.

The Verifier does not let the Prover pick the seed. Instead the seed is a function of
the dataset itself:

    s(D, s_rand) = H( H(d_1) . H(d_2) . ... . H(d_a) . s_rand )                 (Sec 4.3)

with H a publicly-known cryptographic hash and s_rand a Prover-chosen 32-bit number.
The weight initialization and the data order are then *derived* from s:

    W_0 = G_r(s)        S = G_p(s)

Because H is modelled as a random oracle, changing a single bit of a single datapoint
changes s, and therefore changes W_0 and the whole ordering -- which is what makes the
transcript's dataset unique (the "Uniqueness" requirement of Section 3).

This module is deliberately free of any model or dataset dependency: it deals in bytes,
numpy arrays and torch Generators only.  G_r is *realized* by a ModelAdapter, which
consumes the Generator produced here.
"""

from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np
import torch

# H, the publicly-known hash function of Section 4.3.
HASH_NAME = "sha256"
HASH_BYTES = 32

# Domain-separation tags, so that the initialization stream and the ordering stream are
# independent even though both are derived from the same s.
_TAG_INIT = b"potd/G_r/init/v1"
_TAG_ORDER = b"potd/G_p/order/v1"
_TAG_NOISE = b"potd/hardware-noise/v1"

S_RAND_BYTES = 4  # "a Prover-chosen 32-bit random number"


def hash_datapoint(raw: bytes) -> bytes:
    """H(d) for a single datapoint, given its raw byte representation."""
    return hashlib.sha256(raw).digest()


def hash_datapoints(raws: Iterable[bytes]) -> np.ndarray:
    """H(d_j) for many datapoints -> uint8 array of shape (n, 32)."""
    digests = [hashlib.sha256(r).digest() for r in raws]
    if not digests:
        return np.zeros((0, HASH_BYTES), dtype=np.uint8)
    return np.frombuffer(b"".join(digests), dtype=np.uint8).reshape(-1, HASH_BYTES)


def seed_from_dataset(hashes: np.ndarray, s_rand: int) -> bytes:
    """s(D, s_rand) = H(H(d_1) . ... . H(d_a) . s_rand).

    `hashes` is the (n, 32) uint8 array of per-datapoint digests, in dataset order
    (i.e. the order the Prover commits to, before G_p permutes anything).
    Streaming the concatenation through one hash object is identical to hashing the
    fully concatenated string.
    """
    if hashes.ndim != 2 or hashes.shape[1] != HASH_BYTES:
        raise ValueError(f"expected (n, {HASH_BYTES}) uint8 hashes, got {hashes.shape}")
    if not 0 <= s_rand < 2 ** (8 * S_RAND_BYTES):
        raise ValueError(f"s_rand must be a {8 * S_RAND_BYTES}-bit unsigned integer, got {s_rand}")
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(hashes, dtype=np.uint8).tobytes())
    h.update(int(s_rand).to_bytes(S_RAND_BYTES, "big"))
    return h.digest()


def _subseed(seed: bytes, tag: bytes) -> bytes:
    return hashlib.sha256(seed + tag).digest()


def _keystream(seed: bytes, tag: bytes, nbytes: int) -> bytes:
    """Deterministic, arbitrary-length pseudorandom stream (SHAKE-256 as an XOF).

    Used instead of a library PRNG so the derived ordering is reproducible across
    numpy/torch versions and platforms -- a Verifier on different hardware must derive
    exactly the same S.
    """
    return hashlib.shake_256(seed + tag).digest(nbytes)


def generator(seed: bytes, tag: bytes = _TAG_INIT) -> torch.Generator:
    """A CPU torch.Generator deterministically derived from s.

    Always CPU: initialization is generated on the host and then moved to the device, so
    that W_0 does not depend on the accelerator.
    """
    sub = _subseed(seed, tag)
    # torch seeds are int64; take 8 bytes and clamp into the non-negative range.
    value = int.from_bytes(sub[:8], "big") & ((1 << 63) - 1)
    g = torch.Generator(device="cpu")
    g.manual_seed(value)
    return g


def init_generator(seed: bytes) -> torch.Generator:
    """G_r's randomness source: W_0 = G_r(s)."""
    return generator(seed, _TAG_INIT)


def noise_generator(seed: bytes, replicate: int = 0) -> torch.Generator:
    """The `c ~ C` hardware/irreducible-noise draw of Section 4.1.

    Distinct `replicate` values stand for independent re-executions R(W_{i-1}, Pi_i, c; M),
    which is what the epsilon calibration of Section 4.1 averages over.
    """
    return generator(seed, _TAG_NOISE + b"/%d" % replicate)


def permutation(seed: bytes, n: int) -> np.ndarray:
    """S = G_p(s): a deterministic permutation of range(n).

    Implemented as an argsort of 64-bit keys drawn from a SHAKE-256 keystream. This is
    uniform up to key collisions (probability ~ n^2 / 2^65, i.e. ~2e-6 even at n = 9e6)
    and collisions are resolved deterministically by the stable sort, so two independent
    Verifiers always agree.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    raw = _keystream(seed, _TAG_ORDER, 8 * n)
    keys = np.frombuffer(raw, dtype=">u8", count=n)
    return np.argsort(keys, kind="stable").astype(np.int64)


def hex_seed(seed: bytes) -> str:
    return seed.hex()
