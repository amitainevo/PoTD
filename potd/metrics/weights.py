"""Weight-space checks from the Proof-of-Learning literature (paper Section 4.1).

Two quantities:

  * the per-segment displacement ||W_i - W_{i-1}||_2, whose outliers betray glue-ing and
    undisclosed extra data (Figures 4-left and 6-middle);

  * the (epsilon, delta)-reproducibility error of Equation 1,

        err_i = ||W_hat_i - W_i||_2 / ( (||W_hat_i - W_{i-1}||_2 + ||W_i - W_{i-1}||_2) / 2 )

    with W_hat_i = R(W_{i-1}, Pi_i, c; M) a re-execution of segment i. The denominator
    normalizes by how far the segment moved, so the threshold epsilon is scale-free across
    training; the paper calibrates epsilon against the natural variance of repeated honest
    re-executions.
"""

from __future__ import annotations

import numpy as np
import torch

from .. import constants


def l2_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape:
        raise ValueError(f"weight vectors differ in shape: {tuple(a.shape)} vs {tuple(b.shape)}")
    return float(torch.linalg.vector_norm(a.to(torch.float64) - b.to(torch.float64)).item())


def l2_norm(a: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(a.to(torch.float64)).item())


def reproduction_error(w_hat: torch.Tensor, w_reported: torch.Tensor,
                       w_prev: torch.Tensor) -> float:
    """Equation 1's normalized reproduction error for one segment."""
    num = l2_distance(w_hat, w_reported)
    denom = 0.5 * (l2_distance(w_hat, w_prev) + l2_distance(w_reported, w_prev))
    if denom == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return num / denom


def segment_displacements(transcript) -> list[dict]:
    """||W_i - W_{i-1}||_2 for every segment of a transcript, plus ||W_i|| for context."""
    rows: list[dict] = []
    indices = sorted(r.index for r in transcript.records)
    prev_vec = None
    for i in indices:
        vec = transcript.weights_vector(i)
        row = {"checkpoint": i, "weight_norm": l2_norm(vec)}
        if prev_vec is not None:
            row["displacement"] = l2_distance(vec, prev_vec)
            row["segment"] = i
        else:
            row["displacement"] = float("nan")
            row["segment"] = None
        rows.append(row)
        prev_vec = vec
    return rows



def _score_against(value: float, neighbours: np.ndarray) -> float:
    """Median/MAD z-score of `value` within `neighbours`, floored against numerical noise."""
    med = float(np.median(neighbours))
    mad = float(np.median(np.abs(neighbours - med)))
    scale = max(constants.MAD_TO_SIGMA * mad, constants.NOISE_RTOL * abs(med))
    deviation = value - med
    if scale == 0.0:  # a neighbourhood of exact zeros
        return 0.0 if deviation == 0.0 else float(np.sign(deviation)) * np.inf
    return deviation / scale


def robust_outlier_scores(values: np.ndarray) -> np.ndarray:
    """Median/MAD z-scores against the whole series.

    Median-based rather than mean-based because the thing we are looking for -- a single
    spiked segment -- would drag a mean/std estimate toward itself and hide.
    """
    v = np.asarray(values, dtype=np.float64)
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return np.full(v.shape, np.nan)
    return np.array([
        _score_against(x, finite) if np.isfinite(x) else np.nan for x in v
    ])


def local_outlier_scores(values: np.ndarray, window: int = 4) -> np.ndarray:
    """Outlier score of each point against its `window` nearest neighbours in time.

    The displacement curve trends downward over training (the LR decays), so a global
    z-score is the wrong test; the paper's Figure 4/6 reading is local ("versus normal
    smooth progression" / "a suspicious spike at the attacked segments").

    A point is never scored against itself, so a lone spike is measured against the honest
    baseline around it rather than against a baseline it has already contaminated.
    """
    v = np.asarray(values, dtype=np.float64)
    out = np.full(v.shape, np.nan)
    for i in range(v.size):
        lo, hi = max(0, i - window), min(v.size, i + window + 1)
        neighbours = np.concatenate([v[lo:i], v[i + 1:hi]])
        neighbours = neighbours[np.isfinite(neighbours)]
        if neighbours.size < 2 or not np.isfinite(v[i]):
            continue
        out[i] = _score_against(float(v[i]), neighbours)
    return out


def is_outlier(z: float, threshold: float) -> bool:
    """Whether a z-score counts as suspicious.

    `inf` (a deviation from a zero-spread neighbourhood) counts; `nan` (no neighbourhood to
    compare against, e.g. W_0) does not. Getting this wrong would let a Prover hide inside a
    perfectly regular transcript.
    """
    return bool(not np.isnan(z) and abs(z) > threshold)
