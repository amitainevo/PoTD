"""The dataset D as an *ordered sequence of discrete, hashable datapoints*.

nanoGPT's loader (train.py:116 get_batch) samples random offsets into a token stream. The
protocol cannot use that: it needs a countable D so that

  * H(d_1) . ... . H(d_a) is well defined (Sec 4.3 seed commitment),
  * G_p(s) permutes actual datapoints,
  * the segments Pi_i partition D (Sec 3),
  * L(d, W) and hence M(d, W) are per-datapoint quantities (Sec 4.2).

Modelling decision (documented in the plan): a datapoint d_j is the *non-overlapping*
token block tokens[j*B : j*B + B + 1], where B = block_size. The extra token is the final
next-token target, so each datapoint is a self-contained (x, y) training example and
consecutive datapoints never share tokens. Hence n = floor((len(tokens) - 1) / B).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import seeds

from .constants import TOKEN_DTYPE


class DatapointIndex:
    """Read-only view of a packed token file as n non-overlapping datapoints."""

    def __init__(self, tokens_path: str | Path, block_size: int, *, dtype=TOKEN_DTYPE):
        self.tokens_path = Path(tokens_path)
        if not self.tokens_path.exists():
            raise FileNotFoundError(
                f"token file {self.tokens_path} not found -- run the dataset's prepare.py first"
            )
        self.block_size = int(block_size)
        self.dtype = dtype
        self.itemsize = np.dtype(dtype).itemsize
        total_tokens = self.tokens_path.stat().st_size // self.itemsize
        self.total_tokens = int(total_tokens)
        self.n = max(0, (self.total_tokens - 1) // self.block_size)
        self._mm: np.memmap | None = None

    def __len__(self) -> int:
        return self.n

    def __repr__(self) -> str:
        return (
            f"DatapointIndex({self.tokens_path.name}, block_size={self.block_size}, "
            f"n={self.n}, tokens={self.total_tokens})"
        )

    # -- token access ----------------------------------------------------------------
    def _memmap(self, reopen: bool = False) -> np.memmap:
        # nanoGPT recreates the memmap per batch to avoid the leak documented at
        # train.py:117-118; we do the same but let callers amortize it over a batch.
        if self._mm is None or reopen:
            self._mm = np.memmap(self.tokens_path, dtype=self.dtype, mode="r")
        return self._mm

    def raw_bytes(self, j: int) -> bytes:
        """The canonical byte representation of d_j, i.e. what H() is applied to."""
        mm = self._memmap()
        start = j * self.block_size
        return np.ascontiguousarray(mm[start : start + self.block_size + 1]).tobytes()

    def batch(
        self, indices: np.ndarray, *, device: str = "cpu", reopen: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stack datapoints `indices` into (x, y) int64 tensors of shape (len, B)."""
        mm = self._memmap(reopen=reopen)
        B = self.block_size
        idx = np.asarray(indices, dtype=np.int64)
        if idx.size and (idx.min() < 0 or idx.max() >= self.n):
            raise IndexError(f"datapoint index out of range [0, {self.n})")
        starts = idx * B
        # gather (len, B+1) then split into inputs/targets
        rows = np.stack([np.asarray(mm[s : s + B + 1], dtype=np.int64) for s in starts])
        x = torch.from_numpy(np.ascontiguousarray(rows[:, :-1]))
        y = torch.from_numpy(np.ascontiguousarray(rows[:, 1:]))
        if device.startswith("cuda"):
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        elif device != "cpu":
            x, y = x.to(device), y.to(device)
        return x, y

    # -- hashing ---------------------------------------------------------------------
    def hashes(self, cache_path: str | Path | None = None, *, chunk: int = 4096) -> np.ndarray:
        """H(d_j) for every datapoint, shape (n, 32) uint8. Cached to disk when asked."""
        cache = Path(cache_path) if cache_path is not None else None
        if cache is not None and cache.exists():
            cached = np.load(cache)
            if cached.shape == (self.n, seeds.HASH_BYTES):
                return cached
        mm = self._memmap(reopen=True)
        B = self.block_size
        out = np.empty((self.n, seeds.HASH_BYTES), dtype=np.uint8)
        for lo in range(0, self.n, chunk):
            hi = min(lo + chunk, self.n)
            block = np.asarray(mm[lo * B : (hi - 1) * B + B + 1])
            for j in range(lo, hi):
                off = (j - lo) * B
                out[j] = np.frombuffer(
                    seeds.hash_datapoint(
                        np.ascontiguousarray(block[off : off + B + 1]).tobytes()
                    ),
                    dtype=np.uint8,
                )
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, out)
        return out


class ConcatDatapointIndex:
    """The committed dataset D plus one or more *undisclosed* reserve pools.

    The data-addition attack (Section 6) needs extra datapoints that are genuinely not in D --
    a Verifier must have no way to evaluate L(d', W) on them, because it does not know they
    exist. Representing them as indices past the end of D lets the training loop stay exactly
    as it is: a segment's datapoint list is just a list of integers, some of which happen to
    address a pool. Nothing that hashes or permutes D ever sees these indices, since the seed
    commitment and G_p(s) are computed on the base index alone.
    """

    def __init__(self, base: DatapointIndex, pools: dict[str, DatapointIndex] | None = None):
        self.base = base
        self.pools = dict(pools or {})
        self.block_size = base.block_size
        self._ranges: dict[str, tuple[int, int]] = {}
        offset = base.n
        for label, pool in self.pools.items():
            if pool.block_size != base.block_size:
                raise ValueError(
                    f"pool '{label}' has block_size {pool.block_size}, expected {base.block_size}"
                )
            self._ranges[label] = (offset, offset + pool.n)
            offset += pool.n
        self.n = offset

    def __len__(self) -> int:
        return self.n

    def __repr__(self) -> str:
        pools = ", ".join(f"{k}:{v.n}" for k, v in self.pools.items()) or "none"
        return f"ConcatDatapointIndex(D={self.base.n}, pools=[{pools}], total={self.n})"

    def pool_range(self, label: str) -> tuple[int, int]:
        if label not in self._ranges:
            raise KeyError(f"unknown pool '{label}'; have {sorted(self._ranges)}")
        return self._ranges[label]

    def pool_indices(self, label: str) -> np.ndarray:
        lo, hi = self.pool_range(label)
        return np.arange(lo, hi, dtype=np.int64)

    def _route(self, j: int) -> tuple[DatapointIndex, int]:
        if j < self.base.n:
            return self.base, j
        for label, (lo, hi) in self._ranges.items():
            if lo <= j < hi:
                return self.pools[label], j - lo
        raise IndexError(f"datapoint index {j} out of range [0, {self.n})")

    def raw_bytes(self, j: int) -> bytes:
        index, local = self._route(j)
        return index.raw_bytes(local)

    def batch(self, indices: np.ndarray, *, device: str = "cpu", reopen: bool = True):
        idx = np.asarray(indices, dtype=np.int64)
        if not self.pools or (idx.size and idx.max() < self.base.n):
            return self.base.batch(idx, device=device, reopen=reopen)
        # Mixed batch: gather each row from whichever index owns it, preserving order.
        import torch

        xs, ys = [], []
        for j in idx:
            index, local = self._route(int(j))
            x, y = index.batch(np.array([local]), device="cpu", reopen=reopen)
            xs.append(x)
            ys.append(y)
        x = torch.cat(xs)
        y = torch.cat(ys)
        if device.startswith("cuda"):
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        elif device != "cpu":
            x, y = x.to(device), y.to(device)
        return x, y


@dataclass(frozen=True)
class Partition:
    """The protocol's view of D once s is known.

    order       : S = G_p(s), a permutation of range(n)
    segments    : list of m arrays; segments[i] is Pi_{i+1}, in consumption order
    val         : D_v, "the last n_v points in Pi" (Appendix A step 2)
    unused      : datapoints in S that neither a segment nor D_v claims ("just under one
                  epoch" in the paper's setup)
    """

    order: np.ndarray
    segments: list[np.ndarray]
    val: np.ndarray
    unused: np.ndarray

    @property
    def num_segments(self) -> int:
        return len(self.segments)

    @property
    def segment_size(self) -> int:
        return int(len(self.segments[0])) if self.segments else 0

    def training_indices(self) -> np.ndarray:
        return np.concatenate(self.segments) if self.segments else np.zeros(0, dtype=np.int64)

    def segment_of(self, datapoint: int) -> int | None:
        """1-based segment index containing `datapoint`, or None."""
        for i, seg in enumerate(self.segments, start=1):
            if np.any(seg == datapoint):
                return i
        return None


def partition(
    n: int,
    seed: bytes,
    *,
    num_segments: int,
    datapoints_per_segment: int,
    n_val: int,
) -> Partition:
    """Derive S = G_p(s) and split it into segments plus the validation tail D_v."""
    if num_segments <= 0:
        raise ValueError("num_segments must be positive")
    if datapoints_per_segment <= 0:
        raise ValueError("datapoints_per_segment must be positive")
    needed = num_segments * datapoints_per_segment + n_val
    if needed > n:
        raise ValueError(
            f"corpus too small: need {needed} datapoints "
            f"({num_segments} x {datapoints_per_segment} training + {n_val} validation) "
            f"but the index only has {n}. Reduce steps/segments/batch or use a bigger corpus."
        )
    order = seeds.permutation(seed, n)
    val = order[n - n_val :] if n_val else order[n:]
    pool = order[: n - n_val]
    train = pool[: num_segments * datapoints_per_segment]
    unused = pool[num_segments * datapoints_per_segment :]
    segments = [
        np.ascontiguousarray(chunk)
        for chunk in np.split(train, num_segments)
    ]
    return Partition(order=order, segments=segments, val=np.ascontiguousarray(val),
                     unused=np.ascontiguousarray(unused))


def sample_subset(indices: np.ndarray, alpha: float, seed: bytes, *, tag: bytes,
                  count: int | None = None) -> np.ndarray:
    """A deterministic sample of `indices` -- an alpha-fraction, or an exact `count`.

    Appendix A step 4a requires the sampled validation points to be "consistent across
    all checkpoints", so sampling is a pure function of (tag, alpha/count, indices) -- never of
    wall-clock or process state.

    `count` overrides `alpha`: exactly min(count, len(indices)) points are drawn. This is what the
    Appendix-B data-order reference D_t needs -- a fixed alpha*k random-training sample drawn from
    the whole training set, not an alpha-fraction of it (which would be alpha*n, m times larger).
    """
    idx = np.asarray(indices, dtype=np.int64)
    if count is not None:
        k = max(1, min(int(count), idx.size))
    else:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if alpha == 1.0:
            return idx
        k = max(1, int(round(alpha * idx.size)))
    perm = seeds.permutation(seeds._subseed(seed, tag), idx.size)
    return np.ascontiguousarray(np.sort(idx[perm[:k]]))


def load_pool(path: str | Path, block_size: int) -> DatapointIndex:
    """A reserve pool of datapoints that is *not* part of D.

    Used by the data-addition attack (Section 6): the extra data must be genuinely
    undisclosed, so it may never appear in the committed dataset.
    """
    return DatapointIndex(path, block_size)


def describe(index: DatapointIndex, part: Partition) -> dict:
    return {
        "tokens_path": str(index.tokens_path),
        "total_tokens": index.total_tokens,
        "block_size": index.block_size,
        "n_datapoints": index.n,
        "num_segments": part.num_segments,
        "datapoints_per_segment": part.segment_size,
        "n_val": int(part.val.size),
        "n_unused": int(part.unused.size),
    }


def write_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True))
