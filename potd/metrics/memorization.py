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

# The Appendix-B data-order reference D_t: a random-training sample (drawn from the whole training
# set) whose median dM(., W_i) is the paper's `z = median_{d in D} dM(d, W_i)`, "estimated by
# sampling" (05-init-and-data-order.md:47; A.1's "losses on random training points: alpha*k" row).
# Owner -1 keeps it out of both the segments (>= 1) and D_v (0).
TRAIN_REF_OWNER = -1
TRAIN_REF_TAG = b"verifier/D_t"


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
        return sorted({int(o) for o in self.owner if o >= 1})  # excludes D_v (0) and D_t (-1)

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
    train_ref: int | None = None,
    include_val: bool = True,
    progress: bool = False,
) -> LossGrid:
    """Compute the Verifier's loss grid: one forward pass per checkpoint over all sampled points.

    The samples are pure functions of the seed (Appendix A step 4a: the validation sample must be
    "consistent across all checkpoints"), so the same datapoints are compared at every checkpoint
    and dM measures a change in the model rather than a change in the sample.

    `train_ref`, when set, adds a random-training reference D_t of that many points (owner
    TRAIN_REF_OWNER), drawn from the whole training set -- the Appendix-B data-order reference. Pass
    `segments=[]` to build a D_t (+ D_v) reference grid without any per-segment Pi samples.

    `include_val=False` omits the D_v sample -- for a Pi_i-only windowed grid whose val baseline is
    spliced from a shared D_v grid via `combine_with_val`, so D_v is evaluated once (Appendix A: "the
    same sample at every checkpoint") rather than re-evaluated inside every segment's window.
    """
    spec = prepared.spec
    device = device or spec.train.device
    alpha = spec.protocol.alpha if alpha is None else alpha
    part = prepared.partition
    segments = list(range(1, part.num_segments + 1)) if segments is None else segments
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
    if include_val:
        val_sample = datapoints_mod.sample_subset(part.val, alpha, prepared.seed, tag=VAL_TAG)
        ids.append(val_sample)
        owners.append(np.full(val_sample.size, VAL_OWNER, dtype=np.int64))
    if train_ref is not None:
        ref_sample = datapoints_mod.sample_subset(
            part.training_indices(), alpha, prepared.seed, tag=TRAIN_REF_TAG, count=int(train_ref))
        ids.append(ref_sample)
        owners.append(np.full(ref_sample.size, TRAIN_REF_OWNER, dtype=np.int64))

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


def combine_with_val(pi_grid: LossGrid, val_grid: LossGrid) -> LossGrid:
    """A per-segment Pi_i-only grid plus `val_grid`'s D_v columns at the same checkpoints.

    Lets step 4a reuse a single D_v grid (evaluated once at all checkpoints) instead of re-evaluating
    D_v inside every segment's window -- Appendix A's "the same sample at every checkpoint". The
    spliced D_v is bit-identical to an in-grid D_v (same tag/alpha/seed), so `memorization`, the
    diagonal test and the lambda bound are unchanged. `val_grid` must cover `pi_grid`'s checkpoints.
    """
    dv = val_grid.mask(VAL_OWNER)
    rows = [val_grid.column_index(int(c)) for c in pi_grid.checkpoints]
    dv_losses = val_grid.losses[np.ix_(rows, np.flatnonzero(dv))]
    return LossGrid(
        checkpoints=pi_grid.checkpoints,
        datapoints=np.concatenate([pi_grid.datapoints, val_grid.datapoints[dv]]),
        owner=np.concatenate([pi_grid.owner, val_grid.owner[dv]]),
        losses=np.concatenate([pi_grid.losses, dv_losses], axis=1),
        alpha=pi_grid.alpha,
    )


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


# ---------------------------------------------------------------------------------------
# Section 4.2 -- PBQ / FBQ / lambda, the data-subtraction upper bound (phase 3)
# ---------------------------------------------------------------------------------------
# PBQ(d, p, W_i) indicates that d's dM falls below the p-th quantile of the D_v dM
# distribution at W_i; FBQ averages PBQ over a set of points; lambda = FBQ(Pi_i)/FBQ(D_v)
# estimates an upper bound on the fraction of Pi_i secretly dropped (App-F.3, Figure 7). The
# "below the p-th quantile" reading matches App-F.3 ("fraction below the 10th percentile") and
# is the same rule the F.2/F.3 fraction plots use, so the two never diverge.

def _quantile_threshold(values: np.ndarray, val_mask: np.ndarray, p: float) -> float | None:
    """The p-th quantile of D_v's dM at one checkpoint, or None if D_v has no finite dM there."""
    val_vals = values[val_mask]
    val_vals = val_vals[np.isfinite(val_vals)]
    if val_vals.size == 0:
        return None                                       # nan column (e.g. W_0)
    return float(np.percentile(val_vals, 100.0 * p))


def _pbq_at(values: np.ndarray, val_mask: np.ndarray, p: float, side: str) -> tuple[np.ndarray, bool]:
    """PBQ over every point at one checkpoint column. Returns (bool mask (P,), valid).

    A point is 1 iff its dM is below (side='below', the Section-4.2 rule) or above ('above')
    the p-th quantile of D_v's dM. Non-finite dM (before a segment boundary) is 0.
    """
    out = np.zeros(values.shape, dtype=bool)
    threshold = _quantile_threshold(values, val_mask, p)
    if threshold is None:
        return out, False
    finite = np.isfinite(values)
    out[finite] = (values[finite] < threshold) if side == "below" else (values[finite] > threshold)
    return out, True


def pbq(grid: LossGrid, p: float, checkpoint: int, *, side: str = "below") -> np.ndarray:
    """PBQ(d, p, W_checkpoint) for every sampled datapoint, shape (P,) bool."""
    dM = grid.delta_memorization()
    mask, _ = _pbq_at(dM[grid.column_index(checkpoint)], grid.mask(VAL_OWNER), p, side)
    return mask


def fbq(grid: LossGrid, p: float, checkpoint: int, owner: int, *, side: str = "below") -> float:
    """FBQ = mean PBQ over the datapoints of `owner` (a segment number, or VAL_OWNER for D_v)."""
    values = grid.delta_memorization()[grid.column_index(checkpoint)]
    own = grid.mask(owner) & np.isfinite(values)
    if not own.any():
        return float("nan")
    mask, ok = _pbq_at(values, grid.mask(VAL_OWNER), p, side)
    return float(mask[own].mean()) if ok else float("nan")


def lambda_bound(grid: LossGrid, p: float) -> list[dict]:
    """lambda(Pi_i, p, W_i) = FBQ(Pi_i, p, W_i) / FBQ(D_v, p, W_i) per claimed segment i.

    Evaluated at each segment's diagonal checkpoint W_i (the one that closes it). FBQ(D_v, p, .)
    is ~p by construction and is used as the actual denominator (the paper's normalizer) rather
    than the nominal p. Segments with no W_i in the grid are skipped. Returns one row per
    segment: {segment, p, fbq_segment, fbq_val, lambda}.
    """
    ckpts = [int(c) for c in grid.checkpoints]
    out: list[dict] = []
    for seg in grid.segments:
        if seg not in ckpts:
            continue
        fbq_seg = fbq(grid, p, seg, seg, side="below")
        fbq_val = fbq(grid, p, seg, VAL_OWNER, side="below")
        lam = (float(fbq_seg / fbq_val)
               if np.isfinite(fbq_seg) and np.isfinite(fbq_val) and fbq_val > 0 else float("nan"))
        out.append({"segment": seg, "p": float(p), "fbq_segment": float(fbq_seg),
                    "fbq_val": float(fbq_val), "lambda": lam})
    return out


# ---------------------------------------------------------------------------------------
# Appendix F.2/F.3 -- quantile-fraction plots (share the PBQ rule above)
# ---------------------------------------------------------------------------------------

def _fraction_kind(p: float, side: str) -> str:
    """CSV tag for a (quantile, side) fraction plot, e.g. (0.5, "above") -> "frac_above_p50"."""
    return f"frac_{side}_p{int(round(p * 100))}"


def fraction_label(p: float, side: str) -> str:
    """Human label for the colourbar: what fraction of Pi_i the cell counts."""
    where = "above" if side == "above" else "below"
    pct = f"{int(round(p * 100))}th pct"
    ref = "median" if abs(p - 0.5) < 1e-9 else pct
    return f"fraction of $\\Pi_i$ with $\\Delta M$ {where} the $D_v$ {ref}"


def quantile_fraction_matrix(
    grid: LossGrid, p: float, side: str = "above"
) -> tuple[np.ndarray, list[int], list[int]]:
    """Appendix F.2/F.3: per (segment, checkpoint), the fraction of Pi_i's sampled datapoints
    whose dM lies above (F.2, p=0.5) or below (F.3, p=0.1) the p-quantile of the *D_v* dM
    distribution at that checkpoint.

    The reference is D_v's dM, which is what Section 4.2's PBQ/FBQ anchor on. Appendix F says only
    "the dM distribution"; the whole-sample alternative is a branch left to phase 3 (task T10),
    where the FBQ machinery decides it. See docs/PROGRESS.md.

    F.2 "highlights the diagonal" (segment i is bright at W_i, where its points beat the held-out
    median); F.3 "demonstrates the uniqueness of the matching diagonal segment" (only the matching
    segment keeps its points out of the low tail, so its diagonal cell is dark).
    """
    if side not in ("above", "below"):
        raise ValueError(f"side must be 'above' or 'below', got {side!r}")
    dM = grid.delta_memorization()                       # (C, P); nan before a segment boundary
    segs = grid.segments
    val_mask = grid.mask(VAL_OWNER)
    out = np.full((len(segs), len(grid.checkpoints)), np.nan)
    for c in range(len(grid.checkpoints)):
        pbq_mask, ok = _pbq_at(dM[c], val_mask, p, side)  # same PBQ rule as fbq/lambda_bound
        if not ok:
            continue                                      # nan column (e.g. W_0): leave blank
        finite_c = np.isfinite(dM[c])
        for r, seg in enumerate(segs):
            seg_mask = grid.mask(seg) & finite_c
            if not seg_mask.any():
                continue
            out[r, c] = float(pbq_mask[seg_mask].mean())
    return out, segs, [int(c) for c in grid.checkpoints]


def quantile_fraction_rows(grid: LossGrid, p: float, side: str = "above") -> list[dict]:
    """The F.2/F.3 matrix flattened for CSV, mirroring `matrix_rows`: one row per segment."""
    matrix, segs, ckpts = quantile_fraction_matrix(grid, p, side)
    kind = _fraction_kind(p, side)
    out: list[dict] = []
    for r, seg in enumerate(segs):
        row = {"segment": seg, "kind": kind}
        for c, ck in enumerate(ckpts):
            row[f"W{ck}"] = float(matrix[r, c])
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------
# Appendix F.4 -- dM histograms (matching segment vs D_v)
# ---------------------------------------------------------------------------------------

SEGMENT_POPULATION = "segment"     # Pi_i's own points, measured at W_i (the "matching" / learned set)
VAL_POPULATION = "val"             # D_v, measured at the same W_i (the "unseen" reference)
RETAINED_POPULATION = "retained"   # the points a subtraction attack actually trained on
DROPPED_POPULATION = "dropped"     # the points it claimed but secretly dropped (never learned)


def delta_distribution_rows(grid: LossGrid, dropped_ids=None) -> list[dict]:
    """Per-datapoint dM at each segment's diagonal checkpoint W_i -- the raw data for Appendix F.4.

    For every segment i that has a checkpoint W_i in the grid, emit dM(d, W_i) for d in Pi_i and
    for d in D_v (population `val`, measured at the *same* W_i). Long form -- one row per
    (segment, population, datapoint) -- so the figure can pool and bin them.

    Default (no `dropped_ids`): Pi_i is one population `segment`, the learned-vs-unseen comparison.
    When `dropped_ids` is supplied (by the *experiment*, which built the subtraction attack and so
    knows which points it dropped -- never by a check), Pi_i is split into `retained` vs `dropped`,
    giving the paper's three-way bimodality view: retained points memorize, dropped points sit at
    the D_v level.
    """
    dM = grid.delta_memorization()
    ckpts = [int(c) for c in grid.checkpoints]
    val_mask = grid.mask(VAL_OWNER)
    dropped_set = None if dropped_ids is None else np.isin(grid.datapoints,
                                                           np.asarray(list(dropped_ids)))
    out: list[dict] = []
    for seg in grid.segments:
        if seg not in ckpts:
            continue
        col = grid.column_index(seg)
        seg_mask = grid.mask(seg)
        if dropped_set is None:
            populations = [(SEGMENT_POPULATION, seg_mask)]
        else:
            dropped_mask = seg_mask & dropped_set
            populations = [(RETAINED_POPULATION, seg_mask & ~dropped_set),
                           (DROPPED_POPULATION, dropped_mask)]
        populations.append((VAL_POPULATION, val_mask))
        for population, mask in populations:
            for value in dM[col, mask]:
                if np.isfinite(value):
                    out.append({"segment": seg, "population": population, "value": float(value)})
    return out
