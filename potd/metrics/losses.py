"""Per-datapoint loss evaluation -- the raw material for M(d, W) (paper Section 4.2).

The Verifier's whole cheap budget is spent here: Appendix A step 4a computes losses on an
alpha-fraction of each segment, on an alpha-fraction of D_v, and on alpha*k random training
points, at each checkpoint of interest. Two properties matter:

  * the *same* sampled points must be reused across all checkpoints (App. A step 4a says the
    validation sample is "consistent across all checkpoints"), otherwise Delta-M compares
    different populations -- so sampling is a pure function of the seed, never of RNG state;
  * inference must be cheap; the paper budgets inference at ~1/3 of a training step, and the
    total verifier cost at ~1.3% of training.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import ContextManager

import numpy as np
import torch


def autocast_context(device: str, dtype: str) -> ContextManager:
    """Match nanoGPT's train.py:112 context choice."""
    if dtype == "float32":
        return nullcontext()
    device_type = "cuda" if device.startswith("cuda") else ("mps" if device.startswith("mps") else "cpu")
    if device_type == "cpu":
        return nullcontext()
    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    return torch.amp.autocast(device_type=device_type, dtype=torch_dtype)


@torch.no_grad()
def datapoint_losses(
    adapter,
    index,
    indices: np.ndarray,
    *,
    micro_batch_size: int = 4,
    device: str = "cpu",
    dtype: str = "float32",
    progress: bool = False,
) -> np.ndarray:
    """L(d, W) for each datapoint in `indices`, in the same order. Shape (len(indices),)."""
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return np.zeros(0, dtype=np.float64)
    adapter.eval_mode()
    out = np.empty(idx.size, dtype=np.float64)
    ctx = autocast_context(device, dtype)
    n_batches = (idx.size + micro_batch_size - 1) // micro_batch_size
    for b in range(n_batches):
        lo = b * micro_batch_size
        hi = min(lo + micro_batch_size, idx.size)
        x, y = index.batch(idx[lo:hi], device=device)
        with ctx:
            losses = adapter.per_datapoint_loss(x, y)
        # Move to host *before* widening: MPS has no float64, so a direct
        # .to("cpu", torch.float64) on an MPS tensor raises.
        out[lo:hi] = losses.detach().to("cpu").to(torch.float64).numpy()
        if progress and (b % 50 == 0):
            print(f"  losses {hi}/{idx.size}", flush=True)
    adapter.train_mode()
    return out


def mean_loss(
    adapter, index, indices: np.ndarray, **kwargs
) -> float:
    """Mean per-datapoint loss, i.e. E_{d in indices}[L(d, W)]."""
    losses = datapoint_losses(adapter, index, indices, **kwargs)
    return float(losses.mean()) if losses.size else float("nan")
