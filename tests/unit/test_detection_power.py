"""Fast unit tests for the detection-power analysis (potd/experiments/detection_power.py).

These exercise the pure pieces -- the grid sub-sampler, the val-trajectory reconstruction, the
Wilson interval, and the table assembly -- plus a render of each new figure, all on synthetic data.
The end-to-end `run(...)` (which trains models) is covered by the CLI smoke, not the fast suite.
"""

from __future__ import annotations

import numpy as np
import pytest

from potd import figures
from potd.experiments import detection_power as dp
from potd.metrics.memorization import VAL_OWNER, LossGrid


def _synthetic_grid() -> LossGrid:
    """Three checkpoints (0,1,2 -> segments 1,2), four points each for seg1, seg2 and D_v."""
    owner = np.array([1, 1, 1, 1, 2, 2, 2, 2, VAL_OWNER, VAL_OWNER, VAL_OWNER, VAL_OWNER],
                     dtype=np.int64)
    datapoints = np.arange(owner.size, dtype=np.int64)
    # losses (C=3, P=12): D_v ~ high loss, segment points drop at their own checkpoint (a diagonal)
    losses = np.array([
        [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],      # W0: nothing memorized
        [1, 1, 1, 1, 5, 5, 5, 5, 5, 5, 5, 5],      # W1: seg1 memorized
        [1, 1, 1, 1, 1, 1, 1, 1, 5, 5, 5, 5],      # W2: seg2 memorized too
    ], dtype=np.float64)
    return LossGrid(checkpoints=np.array([0, 1, 2], dtype=np.int64),
                    datapoints=datapoints, owner=owner, losses=losses, alpha=1.0)


# ---------------------------------------------------------------------------------------
# _subsample_grid
# ---------------------------------------------------------------------------------------

def test_subsample_grid_alpha_one_is_identity():
    grid = _synthetic_grid()
    assert dp._subsample_grid(grid, 1.0, b"seed", 0) is grid


def test_subsample_grid_keeps_round_alpha_per_owner():
    grid = _synthetic_grid()
    red = dp._subsample_grid(grid, 0.5, b"seed-abc", 3)
    # each owner had 4 points -> round(0.5*4) = 2 kept
    for owner in (1, 2, VAL_OWNER):
        assert int((red.owner == owner).sum()) == 2
    # checkpoints are never sub-sampled, and losses stay aligned to the kept datapoints
    assert red.checkpoints.tolist() == [0, 1, 2]
    assert red.losses.shape == (3, red.datapoints.size)
    assert red.datapoints.size == 6


def test_subsample_grid_is_deterministic_and_replicate_varies():
    grid = _synthetic_grid()
    a = dp._subsample_grid(grid, 0.5, b"seed", 1).datapoints.tolist()
    a_again = dp._subsample_grid(grid, 0.5, b"seed", 1).datapoints.tolist()
    b = dp._subsample_grid(grid, 0.5, b"seed", 2).datapoints.tolist()
    assert a == a_again                      # pure function of (alpha, seed, replicate)
    assert a != b or grid.datapoints.size <= 2   # a different replicate draws differently


def test_subsample_grid_floor_is_one_point():
    grid = _synthetic_grid()
    red = dp._subsample_grid(grid, 0.01, b"seed", 0)   # round(0.01*4)=0 -> sample_subset floors to 1
    for owner in (1, 2, VAL_OWNER):
        assert int((red.owner == owner).sum()) == 1


# ---------------------------------------------------------------------------------------
# _val_trajectory_from_grid
# ---------------------------------------------------------------------------------------

def test_val_trajectory_matches_val_row_means():
    grid = _synthetic_grid()
    traj = dp._val_trajectory_from_grid(grid)
    assert [r["checkpoint"] for r in traj] == [0, 1, 2]
    assert [r["segment"] for r in traj] == [None, 1, 2]       # ckpt i closes segment i; 0 is init
    # D_v rows are all 5.0 at W0/W1, 5.0 at W2 -> mean 5.0 everywhere here
    assert traj[0]["val_loss_recomputed"] == pytest.approx(5.0)
    assert traj[1]["n_val_points"] == 4


# ---------------------------------------------------------------------------------------
# _wilson
# ---------------------------------------------------------------------------------------

def test_wilson_interval():
    p, lo, hi = dp._wilson(5, 10)
    assert p == pytest.approx(0.5)
    assert 0.0 <= lo < p < hi <= 1.0
    assert dp._wilson(10, 10)[0] == pytest.approx(1.0)
    assert all(np.isnan(x) for x in dp._wilson(0, 0))        # no trials -> nan, not a crash


# ---------------------------------------------------------------------------------------
# _build_tables: the aggregation -> CSV rows
# ---------------------------------------------------------------------------------------

def _counts(mapping):
    from collections import defaultdict
    d = defaultdict(lambda: [0, 0])
    d.update({k: list(v) for k, v in mapping.items()})
    return d


def test_build_tables_shapes_and_joint_and_flat_reference():
    alphas = (0.25, 1.0)
    scenarios = ("subtraction",)
    arm_of = {"subtraction": "kappa50"}
    # subtraction_bound: misses at alpha=0.25 (ai=0), catches at alpha=1.0 (ai=1)
    rec = _counts({("subtraction", "subtraction_bound", 0): [0, 4],
                   ("subtraction", "subtraction_bound", 1): [4, 4]})
    fpr = _counts({("subtraction", "subtraction_bound", 0): [1, 20],
                   ("subtraction", "subtraction_bound", 1): [0, 20]})
    jrec = _counts({("subtraction", 0): [0, 4], ("subtraction", 1): [4, 4]})
    jfpr = _counts({("subtraction", 0): [1, 20], ("subtraction", 1): [0, 20]})
    indep_rec = _counts({("subtraction", "segment_retraining"): [4, 4],
                         ("subtraction", "weight_displacement"): [0, 4]})
    indep_fpr = _counts({("subtraction", "segment_retraining"): [0, 4],
                        ("subtraction", "weight_displacement"): [0, 20]})

    ledger = dp._ResourceLedger()
    ledger.record(seed=0, scenario="-", step="train_A", seconds=1.0, flops=1e9, tokens=100)
    tables = dp._build_tables(rec, fpr, jrec, jfpr, indep_rec, indep_fpr,
                              alphas=alphas, k=240, scenarios=scenarios,
                              arm_of=arm_of, ledger=ledger)

    # every power row carries the required columns
    for row in tables["detection_power"]:
        for col in ("scenario", "check", "alpha", "n_t", "detection_prob",
                    "ci_lo", "ci_hi", "fpr", "n_trials", "alpha_independent"):
            assert col in row

    # the swept detector's detection_prob is non-decreasing in alpha (0 -> 1 here)
    sweep = sorted((r for r in tables["detection_power"]
                    if r["check"] == "subtraction_bound"), key=lambda r: r["alpha"])
    assert [r["detection_prob"] for r in sweep] == [0.0, 1.0]
    assert sweep[0]["fpr"] == pytest.approx(0.05) and sweep[1]["fpr"] == 0.0

    # alpha-independent references are emitted once per alpha as flat lines
    backstop = [r for r in tables["detection_power"] if r["check"] == "segment_retraining"]
    assert len(backstop) == len(alphas)
    assert all(r["alpha_independent"] is True for r in backstop)
    assert all(r["detection_prob"] == 1.0 for r in backstop)

    # joint rows carry the backstop recall and match the union counts
    joint = sorted(tables["detection_joint"], key=lambda r: r["alpha"])
    assert [r["joint_prob"] for r in joint] == [0.0, 1.0]
    assert all(r["backstop_recall"] == 1.0 for r in joint)

    assert tables["resources"] and tables["resources"][0]["step"] == "train_A"


# ---------------------------------------------------------------------------------------
# figure renders on tiny CSV-shaped rows (values are strings, as read back from a CSV)
# ---------------------------------------------------------------------------------------

def _power_rows():
    rows = []
    for check, ai_probs in (("subtraction_bound", (0.0, 1.0)),
                            ("memorization_diagonal", (0.0, 0.0))):
        for alpha, prob in zip(("0.25", "1.0"), ai_probs):
            rows.append({"scenario": "subtraction", "arm": "kappa50", "check": check,
                         "alpha": alpha, "n_t": "60", "detection_prob": str(prob),
                         "ci_lo": "0.0", "ci_hi": "1.0", "fpr": "0.0", "n_trials": "8",
                         "alpha_independent": "False"})
    for alpha in ("0.25", "1.0"):
        rows.append({"scenario": "subtraction", "arm": "kappa50", "check": "segment_retraining",
                     "alpha": alpha, "n_t": "60", "detection_prob": "1.0", "ci_lo": "1.0",
                     "ci_hi": "1.0", "fpr": "0.0", "n_trials": "8", "alpha_independent": "True"})
    return rows


def _joint_rows():
    return [{"scenario": "subtraction", "arm": "kappa50", "alpha": a, "n_t": "60",
             "joint_prob": p, "ci_lo": "0.0", "ci_hi": "1.0", "joint_fpr": "0.0",
             "backstop_recall": "1.0", "n_trials": "8"}
            for a, p in (("0.25", "0.0"), ("1.0", "1.0"))]


def test_detection_vs_alpha_figure_renders():
    import matplotlib.pyplot as plt

    fig = figures.detection_vs_alpha_figure(_power_rows(), _joint_rows(), scenario="subtraction")
    assert fig.get_axes()                                   # a real figure with axes
    plt.close(fig)


def test_detection_joint_figure_renders():
    import matplotlib.pyplot as plt

    fig = figures.detection_joint_figure(_joint_rows())
    assert fig.get_axes()
    plt.close(fig)


def test_resource_breakdown_figure_renders():
    import matplotlib.pyplot as plt

    rows = [{"seed": "0", "scenario": "-", "step": "grid_A", "seconds": "12.0",
             "peak_rss_mb": "500.0", "rss_now_mb": "nan", "flops": "3.7e13", "tokens": "0",
             "cost_usd": "0.0003", "note": ""},
            {"seed": "0", "scenario": "-", "step": "train_A", "seconds": "18.0",
             "peak_rss_mb": "520.0", "rss_now_mb": "nan", "flops": "5.5e12", "tokens": "276480",
             "cost_usd": "0.0005", "note": ""}]
    fig = figures.resource_breakdown_figure(rows, summary={"total_cost_usd": 0.01})
    assert fig.get_axes()
    plt.close(fig)


def test_new_figure_kinds_registered():
    for kind in ("detection_vs_alpha", "detection_joint", "resource_breakdown"):
        assert kind in figures.FIGURE_KINDS
