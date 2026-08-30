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

from ..constants import N_T_DEFAULT, ORDER_TEST_C
from .memorization import TRAIN_REF_OWNER, VAL_OWNER, LossGrid

# The test's parameters (ORDER_TEST_C, N_T_DEFAULT) and the attack's arms / n_t sweep / flag level
# (REORDER_KINDS, N_T_SWEEP, ORDER_TEST_ALPHA) all live in potd/constants.py -- named once. This
# module imports only the two it uses as its own defaults; the rest are read from constants directly
# by attacks/reorder.py, experiments/reorder.py and checks.data_order_check's callers.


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


def sampled_order_statistic_rows(
    ref_grid: LossGrid, counted: list[tuple[int, np.ndarray]], *,
    n_t: int | None = N_T_DEFAULT, c: float = ORDER_TEST_C,
) -> list[dict]:
    """The App-B test with `z_i` **estimated by sampling** (`05-init-and-data-order.md:47`).

    This is the *verification* form (Appendix A.1): instead of the exact median over all of D at
    every checkpoint (`order_statistic_rows`, which the phase-4a experiment uses to sweep candidate
    orders), `z_i` is the median over a small random-training reference D_t -- A.1's "losses on
    random training points: alpha*k" row -- so step 4b costs O(alpha*n), not O(alpha*n*m).

    `ref_grid` holds the D_t reference (owner TRAIN_REF_OWNER) plus D_v, at every closing checkpoint;
    `counted` is a list of `(segment i, pi_dm)` where `pi_dm` are the claimed Pi_i points' dM(., W_i),
    lifted from step 4a's windowed grid (no new forward passes for the count). Returns per-segment
    plus one pooled row, in the same shape as `order_statistic_rows`.
    """
    ref_dM = ref_grid.delta_memorization()                  # (C, P); nan only before a boundary
    ref_mask = ref_grid.mask(TRAIN_REF_OWNER)
    ckpts = {int(x) for x in ref_grid.checkpoints}
    rows: list[dict] = []
    pooled_t = pooled_n = 0

    for seg, pi_dm in counted:
        if seg not in ckpts:                                # no W_seg in the reference grid
            continue
        ref_vals = ref_dM[ref_grid.column_index(seg)][ref_mask]
        ref_vals = ref_vals[np.isfinite(ref_vals)]
        pi = np.asarray(pi_dm, dtype=np.float64)
        pi = pi[np.isfinite(pi)]
        if ref_vals.size == 0 or pi.size == 0:
            continue
        if n_t is not None:
            pi = pi[_subsample(np.arange(pi.size), int(n_t))]
        z = float(np.median(ref_vals))                      # z_i = sampled median over D_t
        nt = int(pi.size)
        t = int(np.count_nonzero(pi > z))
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
