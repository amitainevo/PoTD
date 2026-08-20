"""Memorization-based tests -- paper Section 4.2.

The observation the paper builds on: a model overfits its recent training data relative to held-out
data, and that advantage peaks right after the data is used and then decays ("forgetting"). So the
degree of memorization of a datapoint, measured against the validation set,

    M(d, W) = E_{d' in D_v}[L(d', W)] - L(d, W)                                       (Sec 4.2)

and its change across a segment boundary,

    dM(d, i) = M(d, W_i) - M(d, W_{i-1})

should be largest at exactly the checkpoint that closes the segment containing d. Laid out as a
matrix of segments against checkpoints, an honest transcript therefore shows a bright diagonal --
and a transcript whose checkpoints did not come from the claimed data does not.

Everything here is computed from one `LossGrid`: per-datapoint losses for an alpha-sample of every
segment plus an alpha-sample of D_v, at every checkpoint of interest. That grid is the Verifier's
whole inference budget (Appendix A step 4a), so it is computed once, cached, and reused by the
quantile tests (Section 4.2 / phase 3) and the data-order test (Appendix B / phase 4).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import datapoints as datapoints_mod
from .. import registry
from . import losses as loss_metrics

VAL_OWNER = 0  # `owner` value marking a datapoint as belonging to D_v rather than a segment
VAL_TAG = b"verifier/D_v"


def segment_tag(segment: int) -> bytes:
    return b"verifier/segment/%d" % segment


@dataclass
class LossGrid:
    """L(d, W_j) for the sampled datapoints, at every evaluated checkpoint.

    checkpoints : (C,) checkpoint indices, ascending, always including the ones needed for dM
    datapoints  : (P,) datapoint ids
    owner       : (P,) segment number that datapoint belongs to, or VAL_OWNER for D_v
    losses      : (C, P) float64
    """

    checkpoints: np.ndarray
    datapoints: np.ndarray
    owner: np.ndarray
    losses: np.ndarray
    alpha: float = 1.0

    # -- structure --------------------------------------------------------------------
    @property
    def segments(self) -> list[int]:
        return sorted({int(o) for o in self.owner if o != VAL_OWNER})

    def column_index(self, checkpoint: int) -> int:
        hits = np.flatnonzero(self.checkpoints == checkpoint)
        if not hits.size:
            raise KeyError(f"checkpoint {checkpoint} was not evaluated "
                           f"(have {self.checkpoints.tolist()})")
        return int(hits[0])

    def mask(self, owner: int) -> np.ndarray:
        return self.owner == owner

    # -- the two quantities of Section 4.2 --------------------------------------------
    def val_mean_loss(self) -> np.ndarray:
        """E_{d' in D_v}[L(d', W_j)] per checkpoint, shape (C,)."""
        m = self.mask(VAL_OWNER)
        if not m.any():
            raise ValueError("the grid holds no D_v datapoints, so M(d, W) is undefined")
        return self.losses[:, m].mean(axis=1)

    def memorization(self) -> np.ndarray:
        """M(d, W_j) for every sampled datapoint, shape (C, P)."""
        return self.val_mean_loss()[:, None] - self.losses

    def delta_memorization(self) -> np.ndarray:
        """dM(d, W_j) = M(d, W_j) - M(d, W_{j-1}), shape (C, P); column 0 is nan.

        Only meaningful where consecutive columns are consecutive checkpoints; `evaluate` always
        produces a contiguous checkpoint range for this reason.
        """
        M = self.memorization()
        out = np.full_like(M, np.nan)
        contiguous = np.diff(self.checkpoints) == 1
        for col in range(1, M.shape[0]):
            if contiguous[col - 1]:
                out[col] = M[col] - M[col - 1]
        return out

    # -- the paper's matrices ----------------------------------------------------------
    def matrix(self, kind: str = "delta_M") -> tuple[np.ndarray, list[int], list[int]]:
        """Mean memorization per (segment, checkpoint). Returns (matrix, segments, checkpoints).

        `kind` is "M" for Appendix F's memorization plots or "delta_M" for the change across a
        boundary, which is the sharper signal and the one the statistical tests use.
        """
        values = {"M": self.memorization, "delta_M": self.delta_memorization}[kind]()
        segs = self.segments
        out = np.full((len(segs), len(self.checkpoints)), np.nan)
        # dM has no value at the first checkpoint of a contiguous run, so some columns are
        # entirely nan by construction; average only the columns that hold data.
        usable = np.flatnonzero(np.isfinite(values).any(axis=1))
        for r, seg in enumerate(segs):
            m = self.mask(seg)
            if m.any() and usable.size:
                out[r, usable] = np.nanmean(values[np.ix_(usable, np.flatnonzero(m))], axis=1)
        return out, segs, [int(c) for c in self.checkpoints]

    # -- persistence -------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, checkpoints=self.checkpoints, datapoints=self.datapoints,
                            owner=self.owner, losses=self.losses, alpha=np.array(self.alpha))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "LossGrid":
        z = np.load(path)
        return cls(checkpoints=z["checkpoints"], datapoints=z["datapoints"], owner=z["owner"],
                   losses=z["losses"], alpha=float(z["alpha"]))


# ---------------------------------------------------------------------------------------
# building the grid
# ---------------------------------------------------------------------------------------

def evaluate(
    transcript,
    prepared,
    *,
    alpha: float | None = None,
    segments: list[int] | None = None,
    checkpoints: list[int] | None = None,
    device: str | None = None,
    progress: bool = False,
) -> LossGrid:
    """Compute the Verifier's loss grid: one forward pass per checkpoint over all sampled points.

    The samples are pure functions of the seed (Appendix A step 4a: the validation sample must be
    "consistent across all checkpoints"), so the same datapoints are compared at every checkpoint
    and dM measures a change in the model rather than a change in the sample.
    """
    spec = prepared.spec
    device = device or spec.train.device
    alpha = spec.protocol.alpha if alpha is None else alpha
    part = prepared.partition
    segments = segments or list(range(1, part.num_segments + 1))
    if checkpoints is None:
        checkpoints = sorted(r.index for r in transcript.records)
    checkpoints = sorted(checkpoints)

    ids: list[np.ndarray] = []
    owners: list[np.ndarray] = []
    for seg in segments:
        sample = datapoints_mod.sample_subset(part.segments[seg - 1], alpha, prepared.seed,
                                        tag=segment_tag(seg))
        ids.append(sample)
        owners.append(np.full(sample.size, seg, dtype=np.int64))
    val_sample = datapoints_mod.sample_subset(part.val, alpha, prepared.seed, tag=VAL_TAG)
    ids.append(val_sample)
    owners.append(np.full(val_sample.size, VAL_OWNER, dtype=np.int64))

    datapoints = np.concatenate(ids)
    owner = np.concatenate(owners)
    grid = np.empty((len(checkpoints), datapoints.size), dtype=np.float64)

    adapter = registry.build_model(spec.model, device="cpu")
    for row, ckpt in enumerate(checkpoints):
        adapter.load_state_dict(transcript.load_model_state(ckpt))
        adapter.to(device)
        grid[row] = loss_metrics.datapoint_losses(
            adapter, prepared.index, datapoints,
            micro_batch_size=spec.train.eval_micro_batch_size,
            device=device, dtype=spec.train.dtype,
        )
        if progress:
            print(f"  memorization: checkpoint {ckpt} "
                  f"({row + 1}/{len(checkpoints)})", flush=True)
    return LossGrid(checkpoints=np.array(checkpoints, dtype=np.int64), datapoints=datapoints,
                    owner=owner, losses=grid, alpha=alpha)


# ---------------------------------------------------------------------------------------
# the diagonal test (paper Figures 4-middle, 5-right)
# ---------------------------------------------------------------------------------------

def diagonal_rows(grid: LossGrid, kind: str = "delta_M") -> list[dict]:
    """Per segment: where memorization peaks, and whether that is the expected checkpoint.

    The paper marks each segment's maximum on the memorization plot: a "red box" when the peak is
    at W_i (the checkpoint that closes segment i) and "magenta" when it is anywhere else. A miss
    means the checkpoint pair around segment i does not behave like the model that just trained on
    Pi_i -- which is what interpolated or spliced checkpoints look like.
    """
    matrix, segs, ckpts = grid.matrix(kind)
    rows: list[dict] = []
    for r, seg in enumerate(segs):
        values = matrix[r]
        finite = np.isfinite(values)
        if not finite.any():
            rows.append({"segment": seg, "kind": kind, "argmax_checkpoint": None,
                         "hit": False, "peak": float("nan"), "at_expected": float("nan"),
                         "margin": float("nan"), "expected_rank": None})
            continue
        order = np.argsort(np.where(finite, values, -np.inf))[::-1]
        best = int(ckpts[order[0]])
        try:
            expected_col = ckpts.index(seg)
            at_expected = float(values[expected_col])
            rank = int(np.flatnonzero(order == expected_col)[0]) + 1
        except ValueError:
            at_expected, rank = float("nan"), None
        others = [values[c] for c in range(len(ckpts)) if finite[c] and ckpts[c] != seg]
        rows.append({
            "segment": seg,
            "kind": kind,
            "argmax_checkpoint": best,
            "hit": best == seg,
            "peak": float(values[order[0]]),
            "at_expected": at_expected,
            "runner_up": float(max(others)) if others else float("nan"),
            "margin": (at_expected - float(max(others))) if others else float("nan"),
            "expected_rank": rank,
            "n_checkpoints_scored": int(finite.sum()),
        })
    return rows


def diagonal_hit_rate(rows: list[dict]) -> float:
    scored = [r for r in rows if r["argmax_checkpoint"] is not None]
    return sum(r["hit"] for r in scored) / len(scored) if scored else float("nan")


def matrix_rows(grid: LossGrid, kind: str = "delta_M") -> list[dict]:
    """The memorization matrix flattened for CSV: one row per segment, one column per checkpoint."""
    matrix, segs, ckpts = grid.matrix(kind)
    out: list[dict] = []
    for r, seg in enumerate(segs):
        row = {"segment": seg, "kind": kind}
        for c, ck in enumerate(ckpts):
            row[f"W{ck}"] = float(matrix[r, c])
        out.append(row)
    return out


def decay_after_peak(grid: LossGrid, kind: str = "delta_M") -> list[dict]:
    """How memorization of Pi_i evolves after W_i -- the paper's "forgetting" observation.

    Reported rather than asserted as a threshold: the claim is that dM peaks at W_i and then
    "gradually decreases over subsequent checkpoints".
    """
    matrix, segs, ckpts = grid.matrix(kind)
    out: list[dict] = []
    for r, seg in enumerate(segs):
        if seg not in ckpts:
            continue
        col = ckpts.index(seg)
        for c in range(col, len(ckpts)):
            out.append({"segment": seg, "checkpoint": ckpts[c], "offset": ckpts[c] - seg,
                        "value": float(matrix[r, c])})
    return out
