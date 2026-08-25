"""Appendix B -- the statistical data-order test (paper Section 4.3 / Appendix B).

Section 4.3 pins both the initialization W_0 = G_r(s) and the data order S = G_p(s) to the seed
s = H(H(d_1)...H(d_a).s_rand), so a Prover cannot choose either freely: changing one bit of one
datapoint changes s and therefore the whole order (avalanche). The uniqueness property (Section 3)
then says a set of checkpoints matches at most one efficiently-discoverable ordering.

Appendix B turns that into a test. For the checkpoint W_i that closes segment i, and a *candidate*
ordering Pi? that assigns some datapoints to segment i:

    z_i  = median_{d in D} dM(d, W_i)                          (the median over the whole dataset)
    t_i  = sum_{d_j in Pi?_i} 1[ dM(d_j, W_i) > z_i ]          (over the n_t points Pi? puts in seg i)

Under the null (Pi? is unrelated to the weights) t_i ~ Binomial(n_t, 0.5): a datapoint the model
did not just train on is no more likely than a coin flip to sit above the dataset-wide median. The
*true* order gives systematically higher t_i, because segment i's own points memorize at W_i. A
one-sided binomial test separates the two, and the Verifier can raise n_t for more confidence.

The key economy (design crux): dM(d, W_i) is **ordering-independent** -- it is a property of the
datapoint and the weights, not of which segment the Prover claims d belongs to. So the whole test
runs on **one** honest LossGrid (Appendix A step 4a), *regrouped* by whatever candidate ordering is
under test. No retraining, no per-ordering grid.

This is deliberately a separate module from `memorization.py`: it consumes `LossGrid` /
`delta_memorization` read-only and adds nothing to the Section-4.2 machinery. The reference
population is the **median over D** (all claimed training points), which the paper states
explicitly -- *not* the D_v-quantile reference the Section-4.2 F.2/F.3 fraction plots use.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

from .memorization import VAL_OWNER, LossGrid

# --------------------------------------------------------------------------------------------------
# PROVISIONAL constants. Their home is `potd/constants.py`, which is held by another session's lock
# (9d6c6b66) at the time phase 4a is being built; they are staged here and moved to constants.py
# when that lock releases (same pattern phase 5 used for INFERENCE_FLOP_FRACTION). See whiteboard.md.
REORDER_KINDS = ("random_perm", "cyclic_shift", "byte_edit")
# The null success probability of Binomial(n_t, c): a coin flip, since above/below the median is
# 50/50 for data unrelated to the weights (Appendix B).
ORDER_TEST_C = 0.5
# Significance level of the one-sided binomial test used by the `data_order` check. A claimed
# ordering whose per-segment p-value does not clear this fails to beat random -> the segment is
# flagged (its weights do not match the claimed data). The paper gives no numeric cut-off; 0.05 is
# the conventional level, reported alongside the raw t/n_t and p-value so the bound is always visible.
ORDER_TEST_ALPHA = 0.05
# Default number of grid points per candidate segment for the test. None -> use every sampled point
# the candidate ordering assigns to the segment (the most powerful choice; with alpha = 1 that is
# the whole segment). A smaller n_t sub-samples the grid to show power growing with n_t (App B).
N_T_DEFAULT = None
# A small n_t sweep the experiment reports so the figure can show detection power vs n_t.
N_T_SWEEP = (10, 30, 60, 120)


# --------------------------------------------------------------------------------------------------
# candidate orderings as datapoint -> segment assignments
# --------------------------------------------------------------------------------------------------

def assignment_from_partition(partition) -> dict[int, int]:
    """{datapoint id -> 1-based segment} for a `Partition`'s training segments only.

    D_v and unused datapoints are simply absent (they are not assigned to any segment), so a lookup
    that misses is treated as unassigned. This is the claimed ordering the App-B test scores.
    """
    out: dict[int, int] = {}
    for i, seg in enumerate(partition.segments, start=1):
        for d in seg:
            out[int(d)] = i
    return out


def _segment_of(grid: LossGrid, assignment: dict[int, int]) -> np.ndarray:
    """Candidate segment number for each grid datapoint, aligned to grid.datapoints (0 = none)."""
    return np.array([assignment.get(int(d), 0) for d in grid.datapoints], dtype=np.int64)


def _subsample(positions: np.ndarray, n_t: int) -> np.ndarray:
    """Deterministically thin `positions` down to `n_t`, evenly spaced (no RNG, no wall clock).

    Used only for the illustrative n_t sweep: the check itself scores every available point.
    """
    if n_t >= positions.size:
        return positions
    picks = np.floor(np.linspace(0, positions.size, num=n_t, endpoint=False)).astype(int)
    return positions[picks]


# --------------------------------------------------------------------------------------------------
# the Appendix-B statistic
# --------------------------------------------------------------------------------------------------

def order_statistic_rows(
    grid: LossGrid, assignment: dict[int, int], *,
    n_t: int | None = N_T_DEFAULT, c: float = ORDER_TEST_C,
) -> list[dict]:
    """The App-B test for one candidate ordering, per closing checkpoint plus a pooled row.

    `assignment` maps datapoint id -> candidate segment; the grid supplies dM(d, W_i). Returns one
    row per segment i whose closing checkpoint W_i is in the grid:

        {checkpoint, segment, n_t, t, t_over_nt, p_value, median_over_D, pooled=False}

    followed by a single pooled row (checkpoint/segment None, pooled=True) summing t and n_t across
    all segments -- the strongest single statistic, since it aggregates evidence over every W_i.

    z_i is the median of dM(., W_i) over the candidate *training* population (every datapoint the
    ordering assigns to some segment), i.e. the paper's median over D. t_i counts the segment's own
    points above z_i. Both are pure functions of (grid, assignment): no retraining, no provenance.
    """
    dM = grid.delta_memorization()                          # (C, P); nan only before a boundary
    seg_of = _segment_of(grid, assignment)                  # (P,), 0 = unassigned
    ckpts = [int(x) for x in grid.checkpoints]
    rows: list[dict] = []
    pooled_t = pooled_n = 0

    for seg in sorted({int(s) for s in seg_of if s >= 1}):
        if seg not in ckpts:                                # no W_seg to score this segment against
            continue
        values = dM[grid.column_index(seg)]                 # dM(., W_seg) for every grid datapoint
        finite = np.isfinite(values)
        train = (seg_of >= 1) & finite                      # the candidate D, at this checkpoint
        if not train.any():
            continue
        z = float(np.median(values[train]))                 # z_i = median over D
        members = np.flatnonzero((seg_of == seg) & finite)  # Pi?_i's grid points
        if n_t is not None:
            members = _subsample(members, int(n_t))
        nt = int(members.size)
        if nt == 0:
            continue
        t = int(np.count_nonzero(values[members] > z))
        p = float(binomtest(t, nt, c, alternative="greater").pvalue)
        rows.append({
            "checkpoint": seg, "segment": seg, "n_t": nt, "t": t,
            "t_over_nt": t / nt, "p_value": p, "median_over_D": z, "pooled": False,
        })
        pooled_t += t
        pooled_n += nt

    pooled_p = (float(binomtest(pooled_t, pooled_n, c, alternative="greater").pvalue)
                if pooled_n else float("nan"))
    rows.append({
        "checkpoint": None, "segment": None, "n_t": pooled_n, "t": pooled_t,
        "t_over_nt": (pooled_t / pooled_n if pooled_n else float("nan")),
        "p_value": pooled_p, "median_over_D": float("nan"), "pooled": True,
    })
    return rows
