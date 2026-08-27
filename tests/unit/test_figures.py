"""Rendering tests for potd/figures.py.

Structure, not appearance: that a figure carries the series, boxes and reference lines the paper's
version carries, and that a phase which did not measure something is *reported* as skipped rather
than dropped. Synthetic rows throughout -- no training, no result files, milliseconds.
"""

from __future__ import annotations

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from potd import figures as fig_mod  # noqa: E402
from potd import report  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _disp_rows(labels=("A", "glued"), m=6):
    rows = []
    for label in labels:
        rows.append({"transcript": label, "checkpoint": 0, "segment": None,
                     "displacement": float("nan"), "displacement_per_lr": float("nan")})
        for i in range(1, m + 1):
            spike = 50.0 if (label == "glued" and i == 4) else 1.0 + 0.1 * i
            rows.append({"transcript": label, "checkpoint": i, "segment": i,
                         "displacement": spike, "displacement_per_lr": spike * 1000})
    return rows


def _matrix_rows(transcript="A", m=4, kind="delta_M", diagonal=True):
    matrix, diag = [], []
    for i in range(1, m + 1):
        row = {"transcript": transcript, "segment": i, "kind": kind, "W0": float("nan")}
        for j in range(1, m + 1):
            row[f"W{j}"] = 1.0 if (j == i and diagonal) else 0.1
        matrix.append(row)
        peak = i if diagonal else 1
        diag.append({"transcript": transcript, "segment": i, "kind": kind,
                     "argmax_checkpoint": peak, "hit": diagonal})
    return matrix, diag


# -- series and reference lines ----------------------------------------------------------

def test_displacement_x_axis_is_labelled_by_checkpoint_like_the_paper():
    """The paper indexes these plots by checkpoint and never uses "segment" as an axis label.

    Same positions either way -- R(W_{i-1}, Pi_i) -> W_i makes segment i the interval ending at
    checkpoint i -- but the label has to match the article for the plots to be comparable.
    """
    ax = fig_mod.displacement_figure(_disp_rows()).axes[0]
    assert "checkpoint" in ax.get_xlabel()
    assert "segment" not in ax.get_xlabel()


def test_displacement_draws_one_line_per_transcript():
    ax = fig_mod.displacement_figure(_disp_rows()).axes[0]
    assert {line.get_label() for line in ax.get_lines() if not line.get_label().startswith("_")} \
        == {"A", "glued"}


def test_displacement_drops_the_w0_row_that_has_no_segment():
    """Checkpoint 0 has no predecessor, so it has no displacement and must not be plotted."""
    ax = fig_mod.displacement_figure(_disp_rows(m=6)).axes[0]
    line = next(l for l in ax.get_lines() if l.get_label() == "A")
    assert list(line.get_xdata()) == [1, 2, 3, 4, 5, 6]


def test_displacement_marks_the_attacked_segment():
    rows = _disp_rows(labels=("A", "seg4-same_dist"))
    plain = fig_mod.displacement_figure(rows).axes[0]
    marked = fig_mod.displacement_figure(rows, attacked={"seg4-same_dist": 4}).axes[0]
    assert len(marked.get_lines()) == len(plain.get_lines()) + 1


def test_displacement_normalize_lr_plots_the_other_column():
    rows = _disp_rows(labels=("A",))
    raw = fig_mod.displacement_figure(rows).axes[0].get_lines()[0].get_ydata()
    per_lr = fig_mod.displacement_figure(rows, normalize_lr=True).axes[0].get_lines()[0].get_ydata()
    assert list(per_lr) == [y * 1000 for y in raw]


def test_val_loss_plots_the_recomputed_value_not_the_claim():
    """A Prover's reported metric is a claim; the figure must show what the Verifier recomputed."""
    rows = [{"transcript": "A", "checkpoint": j, "segment": j,
             "val_loss_recomputed": 10.0 - j, "val_loss_claimed": 0.0} for j in range(4)]
    ys = fig_mod.val_loss_figure(rows).axes[0].get_lines()[0].get_ydata()
    assert list(ys) == [10.0, 9.0, 8.0, 7.0]


def _retraining_points(ax):
    """(checkpoint, y) of every marker drawn, with the per-condition dodge rounded back off."""
    return sorted((round(float(x)), float(y)) for line in ax.get_lines()
                  if line.get_marker() == "o"
                  for x, y in zip(line.get_xdata(), line.get_ydata()))


def test_retraining_draws_epsilon_and_separates_honest_from_tampered():
    rows = [
        {"transcript": "A", "segment": 1, "replicate": 0, "eq1_error": 0.0,
         "role": "epsilon_calibration"},
        {"transcript": "glued", "segment": 5, "replicate": 0, "eq1_error": 1.9,
         "role": "glue_point"},
        {"transcript": "glued", "segment": 5, "replicate": 1, "eq1_error": 2.1,
         "role": "glue_point"},
    ]
    ax = fig_mod.retraining_figure(rows, epsilon=1e-6).axes[0]
    assert any(line.get_linestyle() == "--" for line in ax.get_lines()), "no epsilon line"
    # The paper's axis: the error against the checkpoint it was measured at, not a bar chart.
    assert _retraining_points(ax) == [(1, 0.0), (5, 2.0)]
    fills = {line.get_markerfacecolor() for line in ax.get_lines() if line.get_marker() == "o"}
    assert "none" in fills, "honest and tampered points are not visually distinguished"


def test_retraining_dodges_conditions_that_share_a_checkpoint():
    """Under strict determinism two conditions can share x *and* y; one would hide the other."""
    rows = [{"transcript": t, "segment": 3, "replicate": 0, "eq1_error": 0.0, "role": r}
            for t, r in (("A", "epsilon_calibration"), ("glued", "pre_glue"))]
    ax = fig_mod.retraining_figure(rows, epsilon=1e-6).axes[0]
    xs = {float(x) for line in ax.get_lines() if line.get_marker() == "o"
          for x in line.get_xdata()}
    assert len(xs) == 2 and all(abs(x - 3) < 0.25 for x in xs)


def test_retraining_uses_the_median_across_replicates():
    rows = [{"transcript": "g", "segment": 2, "replicate": r, "eq1_error": e, "role": "fabricated"}
            for r, e in enumerate([1.0, 2.0, 9.0])]
    ax = fig_mod.retraining_figure(rows, epsilon=1e-6).axes[0]
    assert _retraining_points(ax) == [(2, 2.0)]


def test_retraining_collapses_arms_onto_the_papers_conditions():
    """Figure 6's legend is the addition condition; the attacked position is the x axis."""
    rows = [
        {"config": "A", "segment": 1, "replicate": 0, "eq1_error": 0.0,
         "role": "epsilon_calibration"},
        {"config": "seg1-same_dist-+50%", "segment": 1, "replicate": 0, "eq1_error": 0.7,
         "role": "attacked_segment"},
        {"config": "seg8-same_dist-+50%", "segment": 8, "replicate": 0, "eq1_error": 0.4,
         "role": "attacked_segment"},
        {"config": "seg8-same_dist-+50%", "segment": 7, "replicate": 0, "eq1_error": 0.0,
         "role": "honest_segment"},
    ]
    conditions = {"seg1-same_dist-+50%": "+50% same_dist", "seg8-same_dist-+50%": "+50% same_dist"}
    ax = fig_mod.retraining_figure(rows, epsilon=1e-6, conditions=conditions).axes[0]

    named = [t.get_text() for t in ax.get_legend().get_texts()]
    assert named[:2] == [fig_mod.TRUTHFUL_ADDITION, "+50% same_dist"], named
    # Two arms, one condition: both attacked segments land on the same series.
    assert _retraining_points(ax) == [(1, 0.0), (1, 0.7), (7, 0.0), (8, 0.4)]


def test_retraining_spans_every_segment_when_the_run_length_is_known():
    """Only retrained segments carry markers, but the axis shows how much was not examined."""
    rows = [{"transcript": "A", "segment": 3, "replicate": 0, "eq1_error": 0.0, "role": "pre_glue"}]
    ax = fig_mod.retraining_figure(rows, epsilon=1e-6, segments=18).axes[0]
    assert list(ax.get_xticks()) == list(range(1, 19))
    assert ax.get_xlim() == pytest.approx((0.4, 18.6))


def test_decay_adds_a_mean_over_the_per_segment_curves():
    rows = [{"transcript": "A", "segment": s, "checkpoint": s + o, "offset": o, "value": v}
            for s in (1, 2) for o, v in enumerate([0.2, 0.1, 0.05])]
    ax = fig_mod.decay_figure(rows, transcript="A").axes[0]
    labelled = [l for l in ax.get_lines() if l.get_label() == "mean over segments"]
    assert len(labelled) == 1
    assert list(labelled[0].get_ydata()) == [0.2, 0.1, 0.05]


# -- the paper's red/magenta argmax boxes ------------------------------------------------

def test_memorization_boxes_are_red_on_the_diagonal_and_magenta_off_it():
    for diagonal, expected in ((True, fig_mod.HIT_COLOR), (False, fig_mod.MISS_COLOR)):
        matrix, diag = _matrix_rows(diagonal=diagonal)
        fig = fig_mod.memorization_matrix_figure(matrix, diag, transcript="A")
        boxes = [p for p in fig.axes[0].patches if not p.get_fill()]
        assert len(boxes) == 4
        assert {matplotlib.colors.to_hex(b.get_edgecolor()) for b in boxes} == {expected}


def test_memorization_box_sits_at_the_reported_argmax():
    matrix, _ = _matrix_rows(m=3)
    diag = [{"transcript": "A", "segment": 2, "kind": "delta_M",
             "argmax_checkpoint": 3, "hit": False}]
    fig = fig_mod.memorization_matrix_figure(matrix, diag, transcript="A")
    box = next(p for p in fig.axes[0].patches if not p.get_fill())
    # columns are W0..W3, so checkpoint 3 is column index 3; segments 1..3 -> row index 1
    assert box.get_xy() == (2.5, 0.5)


def test_memorization_w0_is_masked_rather_than_plotted_as_zero():
    """delta_M is undefined at W_0. Drawing it as 0.0 would invent a value."""
    matrix, diag = _matrix_rows()
    fig = fig_mod.memorization_matrix_figure(matrix, diag, transcript="A")
    assert fig.axes[0].images[0].get_array().mask[:, 0].all()


def test_memorization_over_time_draws_one_line_per_data_segment():
    """Figure 4-right: "average M for each data segment across time"."""
    matrix, _ = _matrix_rows(m=4, kind="M")
    ax = fig_mod.memorization_over_time_figure(matrix, transcript="A", kind="M").axes[0]
    series = [l for l in ax.get_lines() if l.get_label().startswith("$")]
    assert len(series) == 4
    # x is the absolute checkpoint, W0..W4 -- not an offset from each segment's own diagonal
    assert list(series[0].get_xdata()) == [0, 1, 2, 3, 4]


def test_memorization_over_time_differs_from_the_decay_view():
    """decay collapses every segment onto a shared origin; this one keeps absolute time."""
    matrix, _ = _matrix_rows(m=4, kind="M")
    over_time = fig_mod.memorization_over_time_figure(matrix, transcript="A", kind="M").axes[0]
    rows = [{"transcript": "A", "segment": s, "checkpoint": s + o, "offset": o, "value": 0.1}
            for s in (1, 2) for o in range(3)]
    decay = fig_mod.decay_figure(rows, transcript="A").axes[0]
    assert over_time.get_xlabel() != decay.get_xlabel()


def test_memorization_rejects_an_unknown_transcript():
    matrix, diag = _matrix_rows()
    with pytest.raises(ValueError, match="nope"):
        fig_mod.memorization_matrix_figure(matrix, diag, transcript="nope")


# -- provenance stamp --------------------------------------------------------------------

def test_subtitle_names_the_scale_and_the_threshold_origin():
    held_out = fig_mod.subtitle({
        "spec": {"tier": "test", "segments_m": 18, "steps_per_segment": 20},
        "z_thresholds_used": {"weight_displacement": 5.81}, "calibrated_on_holdout": True,
    })
    assert "m=18" in held_out and "held-out" in held_out and "5.81" in held_out

    fixed = fig_mod.subtitle({"spec": {"tier": "test", "segments_m": 8}, "z_threshold": 4.0})
    assert "m=8" in fixed and "fixed z=4" in fixed


def test_subtitle_is_empty_without_a_summary():
    assert fig_mod.subtitle(None) == ""


# -- phase 3: subtraction figures --------------------------------------------------------

def test_lambda_vs_kappa_one_line_per_mode_p_plus_diagonal():
    rows = []
    for seg in range(1, 6):                       # honest rows exist but this figure ignores them
        for p in (0.1, 0.2):
            rows.append({"config": "A", "mode": "honest", "p": p, "kappa": 0.0,
                         "segment": seg, "attacked": False, "lambda": 0.05})
    for mode in ("resample_retained", "fewer_steps"):
        for p in (0.1, 0.2):
            for seg in (1, 3):
                for kappa, lam in [(0.0, 0.0), (0.5, 0.6), (0.95, 0.95)]:
                    rows.append({"config": f"seg{seg}-{mode}", "mode": mode, "p": p,
                                 "kappa": kappa, "segment": seg, "attacked": True, "lambda": lam})
    ax = fig_mod.lambda_vs_kappa_figure(rows, segment=1).axes[0]
    labels = [l.get_label() for l in ax.get_lines()]
    # one line per (mode, p) = 4, plus the dashed lambda=kappa reference
    assert sum(1 for x in labels
               if x.startswith("resample_retained") or x.startswith("fewer_steps")) == 4
    assert any(r"\lambda=\kappa" in x for x in labels)
    line = next(l for l in ax.get_lines() if l.get_label() == "resample_retained, p=0.1")
    assert list(line.get_xdata()) == [0.0, 0.5, 0.95]   # x is the kappa sweep, sorted
    with pytest.raises(ValueError, match="no lambda rows for attacked segment"):
        fig_mod.lambda_vs_kappa_figure(rows, segment=99)


def test_quantile_fraction_heatmap_shape_and_bounds():
    rows = []
    for seg in (1, 2, 3):
        row = {"transcript": "A", "segment": seg, "kind": "frac_below_p10"}
        for w in range(4):
            row[f"W{w}"] = 0.1 * seg
        rows.append(row)
    ax = fig_mod.quantile_fraction_figure(rows, transcript="A", kind="frac_below_p10").axes[0]
    img = ax.images[0]
    assert img.get_array().shape == (3, 4)
    assert img.get_clim() == (0.0, 1.0)
    with pytest.raises(ValueError, match="no frac_below_p10 rows"):
        fig_mod.quantile_fraction_figure(rows, transcript="B", kind="frac_below_p10")


def test_delta_m_histogram_overlays_three_populations():
    rows = []
    for pop, vals in [("retained", [0.5, 0.6, 0.7]), ("dropped", [0.0, 0.01, -0.01]),
                      ("val", [0.0, 0.05, -0.05])]:
        for v in vals:
            rows.append({"config": "seg2-kappa50-resample_retained", "population": pop, "value": v})
    ax = fig_mod.delta_m_histogram_figure(rows, config="seg2-kappa50-resample_retained").axes[0]
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("retained" in x for x in legend)
    assert any("dropped" in x for x in legend)
    assert any("val" in x for x in legend)
    with pytest.raises(ValueError, match="no delta-distribution rows"):
        fig_mod.delta_m_histogram_figure(rows, config="absent")


# -- the Appendix-B data-order test (phase 4a) -------------------------------------------

def _data_order_rows():
    """A true order (A) that sits high and a fabricated order that sits at the coin-flip null."""
    rows = []
    for ordering, base in (("A", 0.92), ("random_perm", 0.50)):
        kind = "honest" if ordering == "A" else "random_perm"
        for i in range(1, 5):
            rows.append({"ordering": ordering, "kind": kind, "n_t_requested": 0,
                         "checkpoint": i, "segment": i, "n_t": 200, "t": int(base * 200),
                         "t_over_nt": base, "p_value": 0.0 if base > 0.6 else 0.5,
                         "median_over_D": 0.0, "pooled": False})
        rows.append({"ordering": ordering, "kind": kind, "n_t_requested": 0, "checkpoint": None,
                     "segment": None, "n_t": 800, "t": int(base * 800), "t_over_nt": base,
                     "p_value": 0.0 if base > 0.6 else 0.5, "median_over_D": float("nan"),
                     "pooled": True})
    return rows


def test_data_order_draws_one_line_per_ordering_and_a_null_band():
    ax = fig_mod.data_order_figure(_data_order_rows()).axes[0]
    labels = [ln.get_label() for ln in ax.get_lines()]
    assert "A" in labels and "random_perm" in labels
    assert ax.collections, "expected a shaded Binom(n_t, 0.5) null band"


def test_data_order_ignores_pooled_and_subsampled_rows():
    rows = _data_order_rows()
    # a sub-sampled sweep row must not become its own point on the full-n_t line
    rows.append({"ordering": "A", "kind": "honest", "n_t_requested": 30, "checkpoint": 1,
                 "segment": 1, "n_t": 30, "t": 28, "t_over_nt": 0.93, "p_value": 0.0,
                 "median_over_D": 0.0, "pooled": False})
    ax = fig_mod.data_order_figure(rows).axes[0]
    a_line = [ln for ln in ax.get_lines() if ln.get_label() == "A"][0]
    assert len(a_line.get_xdata()) == 4          # four checkpoints, not the sweep row


def test_data_order_render_directory(tmp_path):
    report.write_rows(tmp_path / "data_order.csv", _data_order_rows())
    written, _ = fig_mod.render_directory(tmp_path, only=["data_order"])
    assert {p.name for p in written} == {"data_order.png"}


# -- init_deviation (phase 4b) -----------------------------------------------------------

def _init_deviation_rows(atol=1e-6):
    """Honest at zero, a perturbation sweep crossing atol, and a foreign init far above it."""
    rows = [{"config": "A", "kind": "honest", "delta": 0.0,
             "max_abs_diff": 0.0, "l2_distance": 0.0, "atol": atol, "detected": False}]
    for delta in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4):
        dev = 4.0 * delta                                   # deviation grows with the perturbation
        rows.append({"config": f"perturbed-{delta:.0e}", "kind": "perturbed", "delta": delta,
                     "max_abs_diff": dev, "l2_distance": dev * 100, "atol": atol,
                     "detected": dev > atol})
    rows.append({"config": "foreign_init", "kind": "foreign_init", "delta": float("nan"),
                 "max_abs_diff": 3.0, "l2_distance": 300.0, "atol": atol, "detected": True})
    return rows


def test_init_deviation_draws_the_sweep_and_the_atol_line():
    ax = fig_mod.init_deviation_figure(_init_deviation_rows(atol=1e-6)).axes[0]
    assert ax.get_yscale() == "log"
    # a horizontal reference line sits exactly at atol (reject above it)
    hlines = [ln for ln in ax.get_lines()
              if len(set(ln.get_ydata())) == 1 and float(ln.get_ydata()[0]) == 1e-6]
    assert hlines, "expected an atol reference line at 1e-6"


def test_init_deviation_marks_detected_arms_filled_and_missed_hollow():
    ax = fig_mod.init_deviation_figure(_init_deviation_rows(atol=1e-6)).axes[0]
    # the swept points are single-marker lines; those above atol are filled, those below are hollow
    faces = [ln.get_markerfacecolor() for ln in ax.get_lines()
             if ln.get_linestyle() == "None" and len(ln.get_xdata()) == 1]
    assert any(f == "none" for f in faces), "a sub-atol perturbation should be drawn hollow (missed)"
    assert any(f != "none" for f in faces), "a supra-atol perturbation should be drawn filled (caught)"


def test_init_deviation_render_directory(tmp_path):
    report.write_rows(tmp_path / "init_deviation.csv", _init_deviation_rows())
    written, _ = fig_mod.render_directory(tmp_path, only=["init_deviation"])
    assert {p.name for p in written} == {"init_deviation.png"}


# -- discovery ---------------------------------------------------------------------------

def test_render_directory_reports_what_it_could_not_draw(tmp_path):
    """Coverage a phase does not have must be named, never silently missing (caveat C7)."""
    report.write_rows(tmp_path / "displacement.csv", _disp_rows())
    written, skipped = fig_mod.render_directory(tmp_path)

    assert {p.name for p in written} == {"displacement.png", "displacement_per_lr.png"}
    assert all(p.parent.name == "figures" for p in written)
    assert {s.split(":")[0] for s in skipped} == {
        "val_loss", "memorization_matrix", "memorization_over_time", "retraining", "decay",
        "lambda_vs_kappa", "frac_above_p50", "frac_below_p10", "delta_m_histogram",
        "data_order", "init_deviation",
        "detection_vs_alpha", "detection_joint", "resource_breakdown"}


def test_render_directory_honours_only(tmp_path):
    report.write_rows(tmp_path / "displacement.csv", _disp_rows())
    written, _ = fig_mod.render_directory(tmp_path, only=["displacement"])
    assert len(written) == 2

    with pytest.raises(ValueError, match="unknown figure kind"):
        fig_mod.render_directory(tmp_path, only=["histogram"])


def test_render_directory_splits_phase_1b_by_addition_mode(tmp_path):
    """A dozen arms on one axis is unreadable, so each convention gets its own figure."""
    rows = []
    for config in ("seg1-same-extra_steps", "seg1-same-larger_batches", "A"):
        for i in range(1, 4):
            rows.append({"config": config, "checkpoint": i, "segment": i,
                         "displacement": 1.0, "displacement_per_lr": 10.0})
    report.write_rows(tmp_path / "displacement.csv", rows)
    report.write_rows(tmp_path / "configs.csv", [
        {"config": "seg1-same-extra_steps", "segment": 1, "mode": "extra_steps"},
        {"config": "seg1-same-larger_batches", "segment": 1, "mode": "larger_batches"},
    ])
    written, _ = fig_mod.render_directory(tmp_path)
    assert {p.stem for p in written} == {
        "displacement-extra_steps", "displacement-larger_batches",
        "displacement_per_lr-extra_steps", "displacement_per_lr-larger_batches",
    }


def test_render_directory_only_emits_delta_m_memorization_figures(tmp_path):
    """ΔM tracks the diagonal (F7); the bare-M heatmap/line adds no signal, so it is not drawn.

    The CSV carries both kinds -- render_directory picks ΔM and leaves M unrendered.
    """
    matrix, diag = [], []
    for kind in ("M", "delta_M"):
        m, d = _matrix_rows("A", m=4, kind=kind)
        matrix += m
        diag += d
    report.write_rows(tmp_path / "memorization_matrix.csv", matrix)
    report.write_rows(tmp_path / "diagonal.csv", diag)

    written, _ = fig_mod.render_directory(
        tmp_path, only=["memorization_matrix", "memorization_over_time"])
    names = {p.name for p in written}
    assert names == {"memorization_matrix-A-delta_M.png",
                     "memorization_over_time-A-delta_M.png"}
    assert not any(n.endswith("-M.png") for n in names)


def test_render_tier_skips_directories_with_no_plottable_tables(tmp_path):
    (tmp_path / "train-A").mkdir()
    report.write_rows(tmp_path / "train-A" / "metrics.csv", [{"checkpoint": 0, "step": 0}])
    (tmp_path / "phase1a-glue").mkdir()
    report.write_rows(tmp_path / "phase1a-glue" / "displacement.csv", _disp_rows())

    written, skipped = fig_mod.render_tier(tmp_path)
    assert all("phase1a-glue" in str(p) for p in written)
    assert "train-A: no figure tables here" in skipped


# -- the CSV round-trip the figures depend on --------------------------------------------

def test_read_rows_restores_the_types_write_rows_flattened(tmp_path):
    path = tmp_path / "t.csv"
    report.write_rows(path, [{"transcript": "A", "segment": 3, "flagged": True,
                              "statistic": 1.5, "peak": float("nan"), "note": ""}])
    row = report.read_rows(path)[0]
    assert row["transcript"] == "A" and row["segment"] == 3
    assert row["flagged"] is True and row["statistic"] == 1.5
    assert row["peak"] != row["peak"]      # nan round-trips as nan
    assert row["note"] is None             # an empty cell is absent, not ""
