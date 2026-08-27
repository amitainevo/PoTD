"""Paper-style figures, rendered from this project's own result CSVs.

The paper (arXiv:2307.00682) presents its empirical section as figures; this project measures the
same quantities and writes them as raw tables. This module renders those tables in the paper's plot
types so the comparison can be made by eye instead of number by number.

**The direction of information matters.** Figures are built *only* from `results/<tier>/<phase>/*.csv`
-- our own measurements. Nothing here reads values off the article's plots, which remains forbidden:
the article is what our numbers get compared *against*, never a source of numbers.

Five figure types, one per quantity the paper plots:

  displacement          ||W_i - W_{i-1}||_2 per segment            Fig 4-left, Fig 6-middle
  val_loss              L(D_v, W_j) recomputed per checkpoint      Fig 5-left
  memorization_matrix   dM over segments x checkpoints, with the   Fig 4-middle, Fig 5-right,
                        red/magenta argmax boxes                   App F.1
  memorization_over_time  the same grid read as lines over        Fig 4-right, Fig 6-left
                        absolute checkpoints, one per segment
  retraining            Eq. 1 error against checkpoint, one series  Fig 6-right
                        per attack condition, whiskers across
                        hardware-noise replicates, epsilon drawn
  decay                 dM after the diagonal -- "forgetting"      Section 4.2, App F

Each takes already-parsed rows (`report.read_rows`) and returns a matplotlib Figure, so the
rendering is testable without touching the filesystem and independent of how the rows were
obtained. This module imports no model, no trainer and no experiment -- it sees rows and nothing
else.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")  # headless: figures are files, never windows

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from . import constants, paths  # noqa: E402
from . import report  # noqa: E402

FIGURE_KINDS = ("displacement", "val_loss", "memorization_matrix", "memorization_over_time",
                "retraining", "decay",
                "lambda_vs_kappa", "frac_above_p50", "frac_below_p10", "delta_m_histogram",
                "data_order", "init_deviation",
                "detection_vs_alpha", "detection_joint", "resource_breakdown")

# The memorization figures come in an `M` and a `ΔM` flavour, but only ΔM is auto-rendered:
# ΔM is the statistic that tracks the diagonal (finding F7) while `M` keeps growing to the end
# of training, so the bare-M heatmap and line plot carry no verification signal the ΔM one lacks.
# `memorization_matrix_figure` / `memorization_over_time_figure` still accept kind="M" for a
# deliberate one-off; `render_directory` just does not produce it.
MEMORIZATION_FIGURE_KIND = "delta_M"

# The honest baseline is drawn heavier and darker than the attacks so it reads as the reference
# line the attacked series are being compared against, exactly as in the paper's figures.
from .constants import HONEST_LABELS  # noqa: E402
HONEST_STYLE = {"color": "#22333b", "linewidth": 2.4, "zorder": 3}
ATTACK_COLORS = ("#c1121f", "#e07a5f", "#3d5a80", "#7b2cbf", "#0b7a75", "#bc6c25",
                 "#7f5539", "#4361ee", "#b5179e", "#606c38", "#f3722c", "#277da1")
HIT_COLOR = "#e63946"       # the paper's red box: argmax sits on the diagonal
MISS_COLOR = "#d81ee3"      # the paper's magenta box: argmax is somewhere else
DPI = 150


# ---------------------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------------------

def series_key(rows: Sequence[dict]) -> str:
    """Which column names the series: phase 1a/2 use `transcript`, phase 1b uses `config`, phase 4
    (the data-order test) uses `ordering`."""
    for candidate in ("transcript", "config", "ordering"):
        if rows and candidate in rows[0]:
            return candidate
    raise KeyError("no series column found (expected 'transcript', 'config' or 'ordering')")


def _labels(rows: Sequence[dict], key: str) -> list[str]:
    """Distinct series labels, honest baseline first so it takes the reference style."""
    seen: list[str] = []
    for row in rows:
        label = str(row[key])
        if label not in seen:
            seen.append(label)
    honest = [x for x in seen if x in HONEST_LABELS]
    return honest + [x for x in seen if x not in honest]


def _style(label: str, index: int) -> dict:
    if label in HONEST_LABELS:
        return dict(HONEST_STYLE)
    return {"color": ATTACK_COLORS[index % len(ATTACK_COLORS)], "linewidth": 1.4,
            "alpha": 0.9, "zorder": 2}


def subtitle(summary: dict | None) -> str:
    """A one-line provenance stamp: scale, and which thresholds were in force.

    On the figure so a plot can never be mistaken for one from a different configuration -- a
    test-tier run for a paper-tier one, or a fixed-threshold run for a calibrated one.
    """
    if not summary:
        return ""
    spec = summary.get("spec", {}) or {}
    bits: list[str] = []
    if spec.get("tier"):
        bits.append(f"{spec['tier']} tier")
    if spec.get("segments_m"):
        bits.append(f"m={spec['segments_m']}")
    if spec.get("steps_per_segment"):
        bits.append(f"{spec['steps_per_segment']} steps/segment")
    if spec.get("datapoints_per_segment_k"):
        bits.append(f"k={spec['datapoints_per_segment_k']}")
    if spec.get("determinism"):
        bits.append(str(spec["determinism"]))

    used = summary.get("z_thresholds_used", summary.get("z_threshold"))
    if isinstance(used, dict):
        shown = ", ".join(f"{k} {v:.2f}" for k, v in sorted(used.items()))
        origin = "held-out" if summary.get("calibrated_on_holdout") else "calibrated"
        bits.append(f"thresholds: {origin} ({shown})")
    elif used is not None:
        bits.append(f"thresholds: fixed z={float(used):g}")
    if summary.get("epsilon") is not None:
        bits.append(f"ε={float(summary['epsilon']):.2g}")
    return " · ".join(bits)


def _finish(fig: Figure, ax, title: str, summary: dict | None) -> Figure:
    sub = subtitle(summary)
    if sub:
        ax.set_title(sub, fontsize=7.5, color="#555555", loc="left", pad=4)
        fig.suptitle(title, fontsize=11, x=ax.get_position().x0, ha="left")
    else:
        ax.set_title(title, fontsize=11, loc="left")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def _numeric(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------------------------------
# 1. weight displacement -- Figure 4 (left), Figure 6 (middle)
# ---------------------------------------------------------------------------------------

def displacement_figure(
    rows: Sequence[dict], *, summary: dict | None = None, normalize_lr: bool = False,
    attacked: dict[str, int] | None = None, title: str | None = None,
) -> Figure:
    """||W_i - W_{i-1}||_2 against segment index, honest and attacked overlaid.

    `normalize_lr` plots the LR-normalized variant instead -- the quantity the outlier check
    actually scores, since an honest segment's step shrinks as the cosine schedule decays.
    `attacked` maps a series label to the segment that was tampered with, which gets a marker.
    """
    key = series_key(rows)
    column = "displacement_per_lr" if normalize_lr else "displacement"
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=DPI)

    for i, label in enumerate(_labels(rows, key)):
        pts = sorted(
            ((int(r["segment"]), _numeric(r.get(column)))
             for r in rows if str(r[key]) == label and r.get("segment") is not None),
            key=lambda p: p[0],
        )
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", markersize=3, label=label, **_style(label, i))
        seg = (attacked or {}).get(label)
        if seg is not None:
            hit = [y for x, y in pts if x == seg]
            if hit:
                ax.plot([seg], hit[:1], marker="v", markersize=9, linestyle="none",
                        color=_style(label, i)["color"], zorder=4)

    # The paper labels this axis by checkpoint, never by segment -- Figure 6's caption uses
    # both words for the same position ("weight-changes between checkpoints ... a suspicious
    # spike at the attacked segments"), because R(W_{i-1}, Pi_i) -> W_i makes segment i
    # exactly the interval ending at checkpoint i. Same values either way; this is the
    # paper's wording, so the plots line up with the article.
    ax.set_xlabel("checkpoint $i$   (change from $W_{i-1}$ to $W_i$)")
    ax.set_ylabel(r"$\|W_i - W_{i-1}\|_2 \,/\, \overline{\eta}_i$" if normalize_lr
                  else r"$\|W_i - W_{i-1}\|_2$")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    default = ("segment weight change per unit learning rate" if normalize_lr
               else "segment weight change")
    return _finish(fig, ax, title or default, summary)


# ---------------------------------------------------------------------------------------
# 2. validation-loss trajectory -- Figure 5 (left)
# ---------------------------------------------------------------------------------------

def val_loss_figure(rows: Sequence[dict], *, summary: dict | None = None,
                    title: str | None = None) -> Figure:
    """L(D_v, W_j) recomputed at every checkpoint, on the *claimed* D_v.

    The recomputed value is plotted, never the Prover's reported one: a claimed metric is a claim.
    """
    key = series_key(rows)
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=DPI)

    for i, label in enumerate(_labels(rows, key)):
        pts = sorted(
            ((int(r["checkpoint"]), _numeric(r.get("val_loss_recomputed")))
             for r in rows if str(r[key]) == label),
            key=lambda p: p[0],
        )
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", markersize=3, label=label, **_style(label, i))

    ax.set_xlabel("checkpoint $j$")
    ax.set_ylabel(r"$L(D_v, W_j)$  (recomputed)")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    return _finish(fig, ax, title or "validation-loss trajectory", summary)


# ---------------------------------------------------------------------------------------
# 3. memorization matrix -- Figure 4 (middle), Figure 5 (right), Appendix F.1
# ---------------------------------------------------------------------------------------

def memorization_matrix_figure(
    matrix_rows: Sequence[dict], diagonal_rows: Sequence[dict] = (), *,
    transcript: str, kind: str = "delta_M", summary: dict | None = None,
    title: str | None = None,
) -> Figure:
    """Data segments (rows) x weight checkpoints (columns), with the paper's argmax boxes.

    An honest transcript shows a bright diagonal: segment i's memorization peaks at W_i, the
    checkpoint that closes it. Each segment's maximum is boxed -- red when it lands on the
    diagonal, magenta when it lands anywhere else, which is the paper's notation.
    """
    key = series_key(matrix_rows) if matrix_rows else "transcript"
    mine = [r for r in matrix_rows
            if str(r[key]) == transcript and str(r.get("kind", kind)) == kind]
    if not mine:
        raise ValueError(f"no {kind} matrix rows for transcript {transcript!r}")

    ckpt_cols = [c for c in mine[0] if isinstance(c, str) and c.startswith("W") and c[1:].isdigit()]
    ckpt_cols.sort(key=lambda c: int(c[1:]))
    segments = sorted(int(r["segment"]) for r in mine)
    by_segment = {int(r["segment"]): r for r in mine}
    grid = np.array([[_numeric(by_segment[s].get(c)) for c in ckpt_cols] for s in segments])

    height = max(3.0, 0.32 * len(segments) + 1.6)
    width = max(5.0, 0.38 * len(ckpt_cols) + 2.6)
    fig, ax = plt.subplots(figsize=(width, height), dpi=DPI)
    masked = np.ma.masked_invalid(grid)
    # W_0 has no dM by construction; grey it out rather than let it read as a real low value.
    cmap = plt.get_cmap("viridis").with_extremes(bad="#eeeeee")
    im = ax.imshow(masked, aspect="auto", cmap=cmap, interpolation="nearest")
    fig.colorbar(im, ax=ax, label=r"$\Delta M$" if kind == "delta_M" else r"$M$", shrink=0.85)

    for row in diagonal_rows:
        if str(row.get(key)) != transcript or str(row.get("kind", kind)) != kind:
            continue
        argmax = row.get("argmax_checkpoint")
        if argmax is None or int(row["segment"]) not in segments:
            continue
        col = next((i for i, c in enumerate(ckpt_cols) if int(c[1:]) == int(argmax)), None)
        if col is None:
            continue
        ax.add_patch(Rectangle(
            (col - 0.5, segments.index(int(row["segment"])) - 0.5), 1, 1, fill=False,
            edgecolor=HIT_COLOR if row.get("hit") else MISS_COLOR, linewidth=2.0, zorder=5,
        ))

    ax.set_xticks(range(len(ckpt_cols)), [c[1:] for c in ckpt_cols], fontsize=7)
    ax.set_yticks(range(len(segments)), [str(s) for s in segments], fontsize=7)
    ax.set_xlabel("weight checkpoint $W_j$", labelpad=6)
    ax.set_ylabel(r"data segment $\Pi_i$")
    ax.grid(False)
    handles = [Rectangle((0, 0), 1, 1, fill=False, edgecolor=HIT_COLOR, linewidth=2.0),
               Rectangle((0, 0), 1, 1, fill=False, edgecolor=MISS_COLOR, linewidth=2.0)]
    ax.legend(handles, ["peak on the diagonal", "peak elsewhere"], fontsize=7.5, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, borderaxespad=0.0)

    label = r"$\Delta M$" if kind == "delta_M" else r"$M$"
    fig.suptitle(title or f"memorization {label} — {transcript}", fontsize=11)
    sub = subtitle(summary)
    if sub:
        ax.set_title(sub, fontsize=7.5, color="#555555", loc="left", pad=4)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------
# 3b. memorization across time -- Figure 4 (right), Figure 6 (left)
# ---------------------------------------------------------------------------------------

def memorization_over_time_figure(
    matrix_rows: Sequence[dict], *, transcript: str, kind: str = "M",
    summary: dict | None = None, title: str | None = None,
) -> Figure:
    """Memorization of each data segment plotted across checkpoints -- the same grid as the
    heatmap, read as lines rather than as colour.

    Figure 4-right: "The same long-term memorization cutoff effect is visible plotting average M
    for each data segment across time." Figure 6-left is the same plot type, showing that the
    memorization test "does not spot any differences" under data addition.

    Distinct from `decay_figure`, which collapses every segment onto a shared origin at its own
    diagonal. Here the x axis is absolute checkpoint, so a cutoff at one checkpoint lines up
    vertically across all the segments it affects -- which is exactly what the glue-ing figure is
    pointing at.
    """
    key = series_key(matrix_rows) if matrix_rows else "transcript"
    mine = [r for r in matrix_rows
            if str(r[key]) == transcript and str(r.get("kind", kind)) == kind]
    if not mine:
        raise ValueError(f"no {kind} rows for transcript {transcript!r}")

    ckpt_cols = [c for c in mine[0] if isinstance(c, str) and c.startswith("W") and c[1:].isdigit()]
    ckpt_cols.sort(key=lambda c: int(c[1:]))
    xs = [int(c[1:]) for c in ckpt_cols]

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=DPI)
    segments = sorted(int(r["segment"]) for r in mine)
    cmap = plt.get_cmap("viridis")
    for row in sorted(mine, key=lambda r: int(r["segment"])):
        seg = int(row["segment"])
        shade = cmap(0.05 + 0.9 * (segments.index(seg) / max(1, len(segments) - 1)))
        ax.plot(xs, [_numeric(row.get(c)) for c in ckpt_cols], marker="o", markersize=2.5,
                linewidth=1.3, color=shade, label=f"$\\Pi_{{{seg}}}$")
    ax.axhline(0.0, color="#22333b", linewidth=0.8, zorder=1)

    ax.set_xlabel("checkpoint $j$")
    ax.set_ylabel(r"$\Delta M(\Pi_i, W_j)$" if kind == "delta_M" else r"$M(\Pi_i, W_j)$")
    ax.legend(fontsize=6.5, frameon=False, ncol=max(1, len(segments) // 6),
              loc="center left", bbox_to_anchor=(1.01, 0.5), title="data segment",
              title_fontsize=7)
    label = r"$\Delta M$" if kind == "delta_M" else r"$M$"
    return _finish(fig, ax, title or f"memorization {label} across time — {transcript}", summary)


# ---------------------------------------------------------------------------------------
# 4. segment retraining -- Figure 6 (right)
# ---------------------------------------------------------------------------------------

# Roles the experiments record for a re-executed segment. Everything genuinely honest is drawn in
# one colour and everything tampered in another, so the separation epsilon has to resolve is the
# thing the eye picks up first.
HONEST_ROLES = ("epsilon_calibration", "honest_segment", "honest_prefix", "pre_glue")


# What to call the honest run in the legend. Figure 6's own wording when the figure is about
# data addition, and a neutral one when the phase is about glue-ing or interpolation, where
# "no addition" would describe an attack that is not on the axis.
TRUTHFUL_ADDITION = "no addition (truthful reporting)"
TRUTHFUL_CONDITION = "honest reference run"


def retraining_figure(
    rows: Sequence[dict], *, epsilon: float | None = None, summary: dict | None = None,
    title: str | None = None, conditions: dict[str, str] | None = None,
    segments: int | None = None,
) -> Figure:
    """Equation 1's reproduction error against checkpoint index -- Figure 6, right panel.

    The paper's layout: the same segment axis its other two panels use, one series per *attack
    condition* rather than per transcript, error bars across the replicate seeds, and the honest
    re-executions drawn alongside as "the distance between multiple runs of the reported data
    ... shown as a reference for setting the tolerance epsilon".

    `conditions` maps a series label to the condition it belongs to, so phase 1b's nine arms
    collapse onto the paper's three legend entries (truthful / +50% same-distribution / +5%
    different-distribution) with the attacked position carried by the x axis instead of the
    legend. Without it every label is its own condition, which is what phases 1a and 2 want.

    Marker fill separates the two kinds of point inside one condition: filled where the segment
    was tampered with, hollow where it was re-executed honestly. Both belong to the same run, and
    a condition that is honest everywhere but its attacked segment is exactly the shape the panel
    exists to show.

    Only re-executed segments carry a marker -- retraining is the expensive check and runs on a
    subset (caveat C5) -- so the series are deliberately not joined by lines: a connector across
    an unmeasured segment would draw a value nobody computed. The value axis is symlog around
    epsilon, because under strict determinism an honest re-execution is bitwise identical and its
    error is exactly 0, which no log axis can place.
    """
    key = series_key(rows)
    if epsilon is None and summary is not None:
        epsilon = summary.get("epsilon")
    if segments is None and summary is not None:
        segments = (summary.get("spec") or {}).get("segments_m")

    truthful = TRUTHFUL_ADDITION if conditions else TRUTHFUL_CONDITION

    def condition_of(label: str) -> str:
        if label in HONEST_LABELS:
            return truthful
        return (conditions or {}).get(label, label)

    # (condition, segment) -> the replicate errors, plus whether that segment was tampered with.
    points: dict[tuple[str, int], list[float]] = {}
    tampered: dict[tuple[str, int], bool] = {}
    for row in rows:
        ident = (condition_of(str(row[key])), int(row["segment"]))
        points.setdefault(ident, []).append(_numeric(row.get("eq1_error")))
        is_attack = str(row.get("role", "")) not in HONEST_ROLES
        tampered[ident] = tampered.get(ident, False) or is_attack

    names = [c for c in dict.fromkeys(condition_of(str(r[key])) for r in rows)]
    names = [c for c in names if c == truthful] + [c for c in names if c != truthful]

    # Conditions are dodged a fraction of a checkpoint apart. Several of them measure the same
    # segment and, under strict determinism, land on exactly the same y as well, so without a
    # dodge the honest reference disappears underneath the attacked point that is drawn over it.
    dodge = 0.10 if len(names) > 1 else 0.0
    centre = (len(names) - 1) / 2

    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=DPI)
    handles: list[Any] = []
    for i, name in enumerate(names):
        style = HONEST_STYLE if name == truthful else _style(name, i)
        color = style["color"]
        for is_attack, fill in ((False, "none"), (True, color)):
            pts = sorted((seg, points[(c, seg)]) for (c, seg) in points
                         if c == name and tampered[(c, seg)] is is_attack)
            if not pts:
                continue
            xs = [seg + (i - centre) * dodge for seg, _ in pts]
            meds = [float(np.median(v)) for _, v in pts]
            lows = [m - float(np.min(v)) for m, (_, v) in zip(meds, pts)]
            highs = [float(np.max(v)) - m for m, (_, v) in zip(meds, pts)]
            ax.errorbar(xs, meds, yerr=[lows, highs], fmt="o", markersize=7,
                        color=color, markerfacecolor=fill, markeredgewidth=1.6,
                        capsize=3, elinewidth=1.1, linestyle="none", zorder=3)
        handles.append(plt.Line2D([], [], marker="o", linestyle="none", color=color,
                                  markersize=7, label=name))

    # One entry per condition -- a condition contributes both hollow and filled points and is
    # still named once -- then the fill convention spelled out.
    handles += [
        plt.Line2D([], [], marker="o", linestyle="none", color="#555555",
                   markerfacecolor="none", markeredgewidth=1.6, markersize=7,
                   label="honestly re-executed segment"),
        plt.Line2D([], [], marker="o", linestyle="none", color="#555555",
                   markerfacecolor="#555555", markersize=7, label="tampered segment"),
    ]
    ax.legend(handles, [h.get_label() for h in handles], fontsize=8, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, borderaxespad=0.0)

    if epsilon:
        ax.set_yscale("symlog", linthresh=float(epsilon))
        ax.axhline(float(epsilon), color="#606c38", linestyle="--", linewidth=1.3, zorder=4)
        ax.annotate(f"ε = {float(epsilon):.2g}", xy=(0.995, float(epsilon)),
                    xycoords=("axes fraction", "data"), fontsize=8, color="#606c38",
                    va="bottom", ha="right")
        ax.set_ylim(bottom=-float(epsilon))

    measured = sorted({seg for _, seg in points})
    if segments:
        ax.set_xlim(0.4, int(segments) + 0.6)
        ax.set_xticks(range(1, int(segments) + 1))
    else:
        ax.set_xticks(measured)
    ax.tick_params(axis="x", labelsize=8)

    # Same axis and same wording as the weight-change panel: R(W_{i-1}, Pi_i) -> W_i makes
    # segment i the interval ending at checkpoint i.
    ax.set_xlabel("checkpoint $i$   (segment re-executed by the Verifier)")
    ax.set_ylabel(r"Eq. 1 error   $\|\hat{W}_i - W_i\|_2 \,/\, \overline{\|\cdot\|}$")
    return _finish(fig, ax, title or "segment re-execution (Equation 1)", summary)


# ---------------------------------------------------------------------------------------
# 5. forgetting curve -- Section 4.2, Appendix F
# ---------------------------------------------------------------------------------------

def decay_figure(rows: Sequence[dict], *, transcript: str | None = None,
                 summary: dict | None = None, title: str | None = None) -> Figure:
    """dM of segment i measured at W_i and at the checkpoints after it.

    Section 4.2's claim in one picture: memorization peaks immediately after the data is used and
    then decays. One faint line per segment, with their mean drawn over the top.
    """
    key = series_key(rows)
    mine = [r for r in rows if transcript is None or str(r[key]) == transcript]
    if not mine:
        raise ValueError(f"no decay rows for transcript {transcript!r}")

    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=DPI)
    by_offset: dict[int, list[float]] = {}
    for segment in sorted({int(r["segment"]) for r in mine}):
        pts = sorted(((int(r["offset"]), _numeric(r.get("value")))
                      for r in mine if int(r["segment"]) == segment), key=lambda p: p[0])
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color="#8d99ae", linewidth=0.9, alpha=0.55, zorder=2)
        for x, y in pts:
            by_offset.setdefault(x, []).append(y)

    if by_offset:
        offsets = sorted(by_offset)
        means = [float(np.nanmean(by_offset[o])) for o in offsets]
        ax.plot(offsets, means, color="#c1121f", linewidth=2.4, marker="o", markersize=4,
                zorder=4, label="mean over segments")
        ax.legend(fontsize=8, frameon=False)
    ax.axhline(0.0, color="#22333b", linewidth=0.8, zorder=1)

    ax.set_xlabel("checkpoints after the segment closed")
    ax.set_ylabel(r"$\Delta M(\Pi_i, W_{i+\mathrm{offset}})$")
    name = f" — {transcript}" if transcript else ""
    return _finish(fig, ax, (title or "forgetting after a segment") + name, summary)


# ---------------------------------------------------------------------------------------
# 7. the data-subtraction lambda bound -- Figure 7 (phase 3)
# ---------------------------------------------------------------------------------------

def lambda_vs_kappa_figure(rows: Sequence[dict], *, segment: int,
                           summary: dict | None = None, title: str | None = None) -> Figure:
    """lambda against the subtraction rate kappa at one attacked segment, one line per (mode, p).

    The paper's Figure 7: lambda is a tight bound (near 0, near the dashed lambda=kappa line) for the
    honest kappa=0 point and rises -- providing no bound -- as kappa grows. x = kappa, y = lambda, at
    the segment's own closing checkpoint W_i (where the subtraction bound is defined). A "lambda over
    checkpoints" trajectory was tried and rejected: lambda is built on dM, a change-across-boundary
    increment, so tracking a fixed segment forward measures forgetting (even the honest line diverges),
    not the bound -- see docs/PROGRESS.md finding F11.
    """
    arms = [r for r in rows if r.get("attacked") and int(r["segment"]) == segment]
    if not arms:
        raise ValueError(f"no lambda rows for attacked segment {segment}")
    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=DPI)

    pairs: list[tuple[str, float]] = []
    for r in arms:
        pair = (str(r["mode"]), float(r["p"]))
        if pair not in pairs:
            pairs.append(pair)
    for i, (mode, p) in enumerate(sorted(pairs)):
        pts = sorted(((float(r["kappa"]), _numeric(r.get("lambda")))
                      for r in arms if str(r["mode"]) == mode and float(r["p"]) == p),
                     key=lambda t: t[0])
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", markersize=4, label=f"{mode}, p={p:g}",
                color=ATTACK_COLORS[i % len(ATTACK_COLORS)], linewidth=1.6, zorder=2)

    hi = max(float(r["kappa"]) for r in arms)
    ax.plot([0.0, hi], [0.0, hi], linestyle="--", color="#8d99ae", linewidth=1.0, zorder=1,
            label=r"$\lambda=\kappa$ (tight bound)")
    ax.set_xlabel(r"subtraction rate $\kappa$")
    ax.set_ylabel(r"$\lambda$  (upper-bound estimate on $\kappa$)")
    ax.legend(fontsize=8, frameon=False)
    return _finish(fig, ax, title or f"data-subtraction bound — segment {segment}", summary)


# ---------------------------------------------------------------------------------------
# 8. the App F.2/F.3 quantile-fraction heatmaps (phase 3)
# ---------------------------------------------------------------------------------------

_FRAC_TITLE = {"frac_above_p50": "fraction above the median (App F.2)",
               "frac_below_p10": "fraction below the 10th percentile (App F.3)"}
_FRAC_LABEL = {"frac_above_p50": r"frac. of $\Pi_i$ with $\Delta M$ > $D_v$ median",
               "frac_below_p10": r"frac. of $\Pi_i$ with $\Delta M$ < $D_v$ 10th pct"}


def quantile_fraction_figure(matrix_rows: Sequence[dict], *, transcript: str, kind: str,
                             summary: dict | None = None, title: str | None = None) -> Figure:
    """App F.2 (kind='frac_above_p50') / F.3 (kind='frac_below_p10'): the fraction of each segment's
    dM above/below a D_v quantile, over segments x checkpoints. The bright/dark diagonal is the
    signal -- F.2 "highlights the diagonal", F.3 "shows the uniqueness of the matching segment"."""
    key = series_key(matrix_rows) if matrix_rows else "transcript"
    mine = [r for r in matrix_rows
            if str(r[key]) == transcript and str(r.get("kind", kind)) == kind]
    if not mine:
        raise ValueError(f"no {kind} rows for transcript {transcript!r}")

    ckpt_cols = [c for c in mine[0] if isinstance(c, str) and c.startswith("W") and c[1:].isdigit()]
    ckpt_cols.sort(key=lambda c: int(c[1:]))
    segments = sorted(int(r["segment"]) for r in mine)
    by_segment = {int(r["segment"]): r for r in mine}
    grid = np.array([[_numeric(by_segment[s].get(c)) for c in ckpt_cols] for s in segments])

    height = max(3.0, 0.32 * len(segments) + 1.6)
    width = max(5.0, 0.38 * len(ckpt_cols) + 2.6)
    fig, ax = plt.subplots(figsize=(width, height), dpi=DPI)
    masked = np.ma.masked_invalid(grid)
    cmap = plt.get_cmap("magma").with_extremes(bad="#eeeeee")
    im = ax.imshow(masked, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, label=_FRAC_LABEL.get(kind, kind), shrink=0.85)

    ax.set_xticks(range(len(ckpt_cols)), [c[1:] for c in ckpt_cols], fontsize=7)
    ax.set_yticks(range(len(segments)), [str(s) for s in segments], fontsize=7)
    ax.set_xlabel("weight checkpoint $W_j$", labelpad=6)
    ax.set_ylabel(r"data segment $\Pi_i$")
    ax.grid(False)

    fig.suptitle(title or f"{_FRAC_TITLE.get(kind, kind)} — {transcript}", fontsize=11)
    sub = subtitle(summary)
    if sub:
        ax.set_title(sub, fontsize=7.5, color="#555555", loc="left", pad=4)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------
# 9. the App F.4 dM histogram -- retained / dropped / D_v (phase 3)
# ---------------------------------------------------------------------------------------

_POP_COLOR = {"retained": ATTACK_COLORS[4], "dropped": ATTACK_COLORS[0],
              "segment": HONEST_STYLE["color"], "val": "#8d99ae"}
_POP_ORDER = ("retained", "dropped", "segment", "val")


def delta_m_histogram_figure(rows: Sequence[dict], *, config: str,
                             summary: dict | None = None, title: str | None = None) -> Figure:
    """App F.4: overlaid dM distributions at W_i. Under a subtraction attack the claimed segment
    splits into a memorized `retained` mode and a `dropped` mode sitting at the `val` (D_v) level --
    the bimodality lambda measures. An honest transcript shows one `segment` mode above `val`."""
    key = "config" if (rows and "config" in rows[0]) else series_key(rows)
    mine = [r for r in rows if str(r[key]) == config]
    if not mine:
        raise ValueError(f"no delta-distribution rows for {config!r}")

    pops: dict[str, list[float]] = {}
    for r in mine:
        v = _numeric(r.get("value"))
        if np.isfinite(v):
            pops.setdefault(str(r["population"]), []).append(v)

    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=DPI)
    all_vals = [v for vs in pops.values() for v in vs]
    bins = np.linspace(min(all_vals), max(all_vals), 30) if all_vals else 30
    for population in [p for p in _POP_ORDER if p in pops]:
        vals = pops[population]
        ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.45,
                color=_POP_COLOR.get(population, "#606c38"),
                label=f"{population} (n={len(vals)})", zorder=2)
    ax.axvline(0.0, color="#22333b", linewidth=0.8, zorder=1)
    ax.set_xlabel(r"$\Delta M(d, W_i)$")
    ax.set_ylabel("density")
    ax.legend(fontsize=8, frameon=False)
    return _finish(fig, ax, title or f"memorization split — {config}", summary)


# ---------------------------------------------------------------------------------------
# 10. the Appendix-B data-order test -- Section 4.3 (phase 4a)
# ---------------------------------------------------------------------------------------

def data_order_figure(rows: Sequence[dict], *, summary: dict | None = None,
                      title: str | None = None) -> Figure:
    """App-B t/n_t against checkpoint, one line per claimed ordering, over the Binom(n_t, 0.5) null.

    For the *true* order each segment's own points memorize at W_i, so t/n_t sits well above 1/2 and
    clears the null band; a fabricated order (random_perm / cyclic_shift / byte_edit) is unrelated to
    the weights, so t/n_t falls inside the band -- the signature the data-order test detects. Uses
    the full-n_t per-checkpoint rows; the shaded band is the two-sided 95% interval of a fair coin.
    """
    key = series_key(rows)
    full = [r for r in rows if not r.get("pooled") and int(r.get("n_t_requested", 0)) == 0
            and r.get("checkpoint") is not None]
    if not full:
        raise ValueError("no per-checkpoint data_order rows (full n_t) to plot")

    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=DPI)
    for i, label in enumerate(_labels(full, key)):
        pts = sorted(
            ((int(r["checkpoint"]), _numeric(r.get("t_over_nt")))
             for r in full if str(r[key]) == label),
            key=lambda p: p[0],
        )
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", markersize=3, label=label, **_style(label, i))

    # The fair-coin null band, at the representative n_t of the plotted points. Under H0 the
    # proportion has SE = sqrt(0.25 / n_t); +/-1.96 SE is the 95% interval a fabricated order sits in.
    n_ts = [int(r["n_t"]) for r in full if r.get("n_t")]
    n_t = int(np.median(n_ts)) if n_ts else 0
    xs_all = sorted({int(r["checkpoint"]) for r in full})
    ax.axhline(0.5, color="#8d99ae", linewidth=1.0, linestyle="--", zorder=1)
    if n_t > 0 and xs_all:
        se = float(np.sqrt(0.25 / n_t))
        ax.fill_between([xs_all[0], xs_all[-1]], 0.5 - 1.96 * se, 0.5 + 1.96 * se,
                        color="#8d99ae", alpha=0.20, zorder=0,
                        label=rf"Binom($n_t \approx {n_t}$, 0.5) 95%")
    ax.set_ylim(0.0, 1.02)

    ax.set_xlabel(r"checkpoint $i$   ($W_i$ closes claimed segment $i$)")
    ax.set_ylabel(r"$t_i / n_t$   (fraction above the median $\Delta M$)")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    return _finish(fig, ax, title or "data-order test (Appendix B)", summary)


# ---------------------------------------------------------------------------------------
# 11. the initialization check -- Section 4.3 / Appendix A step 3 (phase 4b)
# ---------------------------------------------------------------------------------------

def init_deviation_figure(rows: Sequence[dict], *, summary: dict | None = None,
                          title: str | None = None) -> Figure:
    """Init deviation ||W_0 - G_r(s)|| against perturbation magnitude delta, over the atol threshold.

    The Verifier's exact comparison (checks.init_check, Appendix A step 3) rejects when the deviation
    clears `atol`. The perturbed sweep shows the deviation growing with delta and crossing that line:
    filled markers where the check catches the spoof, hollow where the perturbation hides under the
    tolerance. The foreign init sits far above the line (a wholesale-wrong start), and the honest run
    at deviation zero -- accepted -- is noted rather than plotted, since a log axis cannot place zero.
    """
    key = series_key(rows)
    atols = [_numeric(r.get("atol")) for r in rows]
    atol = next((a for a in atols if np.isfinite(a) and a > 0), None)

    def _detected(y: float) -> bool:
        return bool(atol is not None and np.isfinite(y) and y > atol)

    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=DPI)

    perturbed = sorted(
        ((_numeric(r.get("delta")), _numeric(r.get("max_abs_diff")))
         for r in rows if str(r.get("kind")) == "perturbed" and _numeric(r.get("delta")) > 0),
        key=lambda p: p[0],
    )
    if perturbed:
        xs = [d for d, _ in perturbed]
        ys = [max(y, 1e-300) for _, y in perturbed]      # guard log(0) for a perfectly-zero draw
        ax.plot(xs, ys, color=ATTACK_COLORS[0], linewidth=1.4, alpha=0.9, zorder=2)
        for d, y in perturbed:
            det = _detected(y)
            ax.plot([d], [max(y, 1e-300)], marker="o", markersize=7, linestyle="none",
                    color=ATTACK_COLORS[0], markeredgewidth=1.6,
                    markerfacecolor=(ATTACK_COLORS[0] if det else "none"), zorder=3)
        ax.set_xscale("log")

    foreign = [_numeric(r.get("max_abs_diff")) for r in rows
               if str(r.get("kind")) == "foreign_init"]
    if foreign and np.isfinite(foreign[0]) and foreign[0] > 0:
        ax.axhline(foreign[0], color=ATTACK_COLORS[2], linestyle=":", linewidth=1.3, zorder=2)
        ax.annotate("foreign init", xy=(0.995, foreign[0]), xycoords=("axes fraction", "data"),
                    fontsize=8, color=ATTACK_COLORS[2], va="bottom", ha="right")

    if atol is not None:
        ax.axhline(atol, color="#606c38", linestyle="--", linewidth=1.3, zorder=4)
        ax.annotate(f"atol = {atol:.0e}", xy=(0.005, atol), xycoords=("axes fraction", "data"),
                    fontsize=8, color="#606c38", va="bottom", ha="left")

    ax.set_yscale("log")
    ax.set_xlabel(r"perturbation magnitude $\delta$   ($W_0' = G_r(s) + \delta\,\mathcal{N}(0,1)$)")
    ax.set_ylabel(r"$\max\,|W_0' - G_r(s)|$")

    handles = [
        plt.Line2D([], [], color=ATTACK_COLORS[0], marker="o", markerfacecolor=ATTACK_COLORS[0],
                   markeredgewidth=1.6, markersize=7, label="perturbed: rejected"),
        plt.Line2D([], [], color=ATTACK_COLORS[0], marker="o", markerfacecolor="none",
                   markeredgewidth=1.6, markersize=7, linestyle="none",
                   label="perturbed: missed (under atol)"),
    ]
    if foreign and np.isfinite(foreign[0]) and foreign[0] > 0:
        handles.append(plt.Line2D([], [], color=ATTACK_COLORS[2], linestyle=":", label="foreign init"))
    if atol is not None:
        handles.append(plt.Line2D([], [], color="#606c38", linestyle="--", label="atol (reject above)"))
    ax.legend(handles, [h.get_label() for h in handles], fontsize=8, frameon=False)

    honest = [_numeric(r.get("max_abs_diff")) for r in rows if str(r.get("kind")) == "honest"]
    fig = _finish(fig, ax, title or "initialization check (Appendix A step 3)", summary)
    if honest:
        ax.annotate(f"honest: max|W₀−G_r(s)| = {honest[0]:.0e}  (accepted)",
                    xy=(0.5, -0.24), xycoords="axes fraction", fontsize=8,
                    color="#22333b", ha="center")
    return fig


# ---------------------------------------------------------------------------------------
# 12. detection probability vs the Verifier sampling fraction alpha (the analysis)
# ---------------------------------------------------------------------------------------

def _style_extra(ax) -> None:
    """The spine/grid styling `_finish` applies to the primary axis, for a secondary panel."""
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def detection_vs_alpha_figure(power_rows: Sequence[dict], joint_rows: Sequence[dict] | None = None,
                              *, scenario: str, summary: dict | None = None,
                              title: str | None = None) -> Figure:
    """One scenario's per-defense detection probability against alpha (log x), with the honest FPR.

    Top panel: recall vs alpha, one line per cheap check (solid = alpha-dependent detector, with its
    Wilson band; dashed = alpha-independent reference read off full weights), the bold joint (union of
    the scenario's cheap checks), and the retraining backstop as a dotted level. Bottom panel: the
    honest false-positive rate for the same checks -- the other half a detection number needs, since a
    check that flags everything at tiny alpha (noisy sub-sample) is worthless. All from our own CSVs.
    """
    by_check: dict[str, list[dict]] = {}
    for r in power_rows:
        by_check.setdefault(str(r["check"]), []).append(r)

    fig, (ax, axf) = plt.subplots(2, 1, figsize=(8, 6.6), dpi=DPI, sharex=True,
                                  height_ratios=[2, 1])
    for i, check in enumerate(sorted(by_check)):
        pts = sorted(
            ((_numeric(r["alpha"]), _numeric(r["detection_prob"]), _numeric(r["ci_lo"]),
              _numeric(r["ci_hi"]), _numeric(r["fpr"])) for r in by_check[check]),
            key=lambda p: p[0],
        )
        if not pts:
            continue
        xs = [p[0] for p in pts]
        indep = any(str(r.get("alpha_independent")) == "True" for r in by_check[check])
        style = _style(check, i)
        ls = "--" if indep else "-"
        ax.plot(xs, [p[1] for p in pts], marker="o", markersize=3, label=check, linestyle=ls,
                **style)
        if not indep:
            ax.fill_between(xs, [p[2] for p in pts], [p[3] for p in pts],
                            color=style["color"], alpha=0.12, zorder=1)
        axf.plot(xs, [p[4] for p in pts], marker=".", markersize=3, linestyle=ls,
                 color=style["color"], alpha=0.85, linewidth=1.1)

    if joint_rows:
        jp = sorted(
            ((_numeric(r["alpha"]), _numeric(r["joint_prob"]), _numeric(r["joint_fpr"]),
              _numeric(r.get("backstop_recall"))) for r in joint_rows),
            key=lambda p: p[0],
        )
        xs = [p[0] for p in jp]
        ax.plot(xs, [p[1] for p in jp], color="#111111", linewidth=2.6, marker="o",
                markersize=3, label="joint (union)", zorder=5)
        axf.plot(xs, [p[2] for p in jp], color="#111111", linewidth=1.6, alpha=0.85)
        backstop = [p[3] for p in jp if np.isfinite(p[3])]
        if backstop:
            ax.axhline(backstop[0], color="#6c757d", linewidth=1.2, linestyle=":", zorder=1,
                       label=f"retraining backstop ({backstop[0]:.2f})")

    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.03)
    axf.set_ylim(-0.03, 1.03)
    ax.set_ylabel("detection probability (recall)")
    axf.set_ylabel("false-positive rate")
    axf.set_xlabel(r"$\alpha$   (Verifier sampling fraction of the data, log scale)")
    ax.legend(fontsize=7.5, frameon=False, ncol=2)
    _style_extra(axf)
    return _finish(fig, ax, title or f"detection vs α — {scenario}", summary)


def detection_joint_figure(rows: Sequence[dict], *, summary: dict | None = None,
                           title: str | None = None) -> Figure:
    """The joint (union-of-cheap-checks) detection probability vs alpha, one line per scenario.

    The cross-defense view the user asked for: where the defenses differ, each attack's joint curve
    sits at a different place. Recall is solid; the honest joint FPR is the dotted companion of the
    same colour, so both halves are on one axis.
    """
    by_scen: dict[str, list[dict]] = {}
    for r in rows:
        by_scen.setdefault(str(r["scenario"]), []).append(r)

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=DPI)
    for i, scen in enumerate(sorted(by_scen)):
        pts = sorted(
            ((_numeric(r["alpha"]), _numeric(r["joint_prob"]), _numeric(r["joint_fpr"]))
             for r in by_scen[scen]),
            key=lambda p: p[0],
        )
        if not pts:
            continue
        xs = [p[0] for p in pts]
        color = ATTACK_COLORS[i % len(ATTACK_COLORS)]
        ax.plot(xs, [p[1] for p in pts], marker="o", markersize=3, color=color, linewidth=1.9,
                label=f"{scen} (recall)")
        ax.plot(xs, [p[2] for p in pts], marker=".", markersize=3, color=color, linewidth=1.0,
                linestyle=":", alpha=0.7)

    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(r"$\alpha$   (Verifier sampling fraction, log scale)")
    ax.set_ylabel("joint detection probability")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    return _finish(fig, ax, title or "joint detection vs α (union of cheap checks, dotted = FPR)",
                   summary)


def resource_breakdown_figure(rows: Sequence[dict], *, summary: dict | None = None,
                              title: str | None = None) -> Figure:
    """The documented timing / memory / compute breakdown from the resources ledger.

    Left: wall-time summed by step kind (the training runs and grid passes dominate; the NumPy
    alpha-sweep is nearly free). Right: peak RSS in chronological order -- it should *plateau* rather
    than climb, which is the evidence that freeing the transcripts/grids each seed works.
    """
    secs: dict[str, float] = {}
    flops: dict[str, float] = {}
    for r in rows:
        step = str(r["step"])
        secs[step] = secs.get(step, 0.0) + _numeric(r.get("seconds"))
        flops[step] = flops.get(step, 0.0) + _numeric(r.get("flops"))
    steps = sorted((s for s in secs if secs[s] > 0 or flops[s] > 0),
                   key=lambda s: -secs.get(s, 0.0))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=DPI)
    ypos = range(len(steps))
    ax.barh(list(ypos), [secs[s] for s in steps], color=ATTACK_COLORS[2], alpha=0.9)
    ax.set_yticks(list(ypos))
    ax.set_yticklabels(steps, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("wall-time (s, summed over seeds)")
    for y, s in zip(ypos, steps):
        if flops[s] > 0:
            ax.text(secs[s], y, f"  {flops[s]:.1e} FLOP", va="center", fontsize=6.5,
                    color="#555555")

    peaks = [_numeric(r.get("peak_rss_mb")) for r in rows]
    ax2.plot(range(len(peaks)), peaks, color=ATTACK_COLORS[0], linewidth=1.4)
    ax2.set_xlabel("step index (chronological)")
    ax2.set_ylabel("peak RSS (MiB)")
    if peaks:
        ax2.set_ylim(0, max(peaks) * 1.15 or 1.0)
    _style_extra(ax2)

    total_s = sum(secs.values())
    cost = sum(_numeric(r.get("cost_usd")) for r in rows)
    stamp = f"total {total_s:.1f}s"
    if summary and summary.get("total_cost_usd") is not None:
        stamp += f" · ${_numeric(summary['total_cost_usd']):.4f} (nominal)"
    else:
        stamp += f" · ${cost:.4f} (nominal)"
    ax2.annotate(stamp, xy=(0.98, 0.02), xycoords="axes fraction", ha="right", fontsize=7.5,
                 color="#555555")
    return _finish(fig, ax, title or "resource breakdown (timing · memory · compute)", summary)


# ---------------------------------------------------------------------------------------
# discovery: render whatever a results directory can support
# ---------------------------------------------------------------------------------------

def _attacked_map(results_dir: Path) -> dict[str, int]:
    """config -> attacked segment, from phase 1b's configs.csv. Empty when there is none."""
    path = results_dir / "configs.csv"
    if not path.exists():
        return {}
    return {str(r["config"]): int(r["segment"]) for r in report.read_rows(path)
            if r.get("segment") is not None}


def _modes(results_dir: Path) -> dict[str, str]:
    """config -> addition mode, so phase 1b can split its dozen arms into readable figures."""
    path = results_dir / "configs.csv"
    if not path.exists():
        return {}
    return {str(r["config"]): str(r["mode"]) for r in report.read_rows(path) if r.get("mode")}


def _conditions(results_dir: Path) -> dict[str, str]:
    """config -> the paper's attack condition, e.g. `+50% same_dist`.

    Figure 6 has three legend entries -- truthful, +50% same-distribution, +5% different-
    distribution -- and carries the attacked position on the x axis. Our arm labels fold both
    into one string (`seg4-same_dist-+50%-extra_steps`); this splits them back apart so the
    retraining panel can be drawn the paper's way.
    """
    path = results_dir / "configs.csv"
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for row in report.read_rows(path):
        pool, fraction = row.get("pool"), row.get("fraction")
        if pool and fraction is not None:
            out[str(row["config"])] = f"+{float(fraction):.0%} {pool}"
    return out


def _split_by_mode(rows: Sequence[dict], modes: dict[str, str],
                   key: str) -> list[tuple[str, list[dict]]]:
    """[(suffix, rows)] -- one group per addition mode, honest rows repeated in each.

    Without this, phase 1b's twelve arms land on one axis and nothing is readable. The honest
    baseline appears in every group because every group is a comparison against it.
    """
    if not modes:
        return [("", list(rows))]
    honest = [r for r in rows if str(r[key]) in HONEST_LABELS]
    groups: list[tuple[str, list[dict]]] = []
    for mode in sorted(set(modes.values())):
        members = {c for c, m in modes.items() if m == mode}
        subset = [r for r in rows if str(r[key]) in members]
        if subset:
            groups.append((f"-{mode}", honest + subset))
    return groups or [("", list(rows))]


def render_directory(results_dir: str | Path, *, only: Iterable[str] | None = None,
                     out_dir: str | Path | None = None) -> tuple[list[Path], list[str]]:
    """Render every figure this results directory has the data for.

    Returns (written paths, skipped explanations). A phase that did not measure something -- phase
    1b has no memorization matrix by design -- is reported as skipped and named, never silently
    dropped.
    """
    results_dir = Path(results_dir)
    out = Path(out_dir) if out_dir else results_dir / paths.FIGURES_DIRNAME
    wanted = set(only) if only else set(FIGURE_KINDS)
    unknown = wanted - set(FIGURE_KINDS)
    if unknown:
        raise ValueError(f"unknown figure kind(s): {sorted(unknown)}; "
                         f"choose from {list(FIGURE_KINDS)}")

    summary_path = results_dir / paths.SUMMARY_FILE
    summary = report.read_json(summary_path) if summary_path.exists() else None
    written: list[Path] = []
    skipped: list[str] = []

    def _save(fig: Figure, name: str) -> None:
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{name}.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    def _rows(name: str) -> list[dict] | None:
        path = results_dir / f"{name}.csv"
        if not path.exists():
            return None
        rows = report.read_rows(path)
        return rows or None

    attacked, modes = _attacked_map(results_dir), _modes(results_dir)

    if "displacement" in wanted:
        rows = _rows("displacement")
        if rows is None:
            skipped.append("displacement: no displacement.csv")
        else:
            key = series_key(rows)
            for suffix, group in _split_by_mode(rows, modes, key):
                _save(displacement_figure(group, summary=summary, attacked=attacked),
                      f"displacement{suffix}")
                _save(displacement_figure(group, summary=summary, attacked=attacked,
                                          normalize_lr=True),
                      f"displacement_per_lr{suffix}")

    if "val_loss" in wanted:
        rows = _rows("val_loss")
        if rows is None:
            skipped.append("val_loss: no val_loss.csv")
        else:
            _save(val_loss_figure(rows, summary=summary), "val_loss")

    if "memorization_matrix" in wanted:
        rows = _rows("memorization_matrix")
        diag = _rows("diagonal") or []
        if rows is None:
            skipped.append("memorization_matrix: no memorization_matrix.csv "
                           "(expected for phases that do not measure memorization)")
        else:
            key = series_key(rows)
            transcripts = sorted({str(r[key]) for r in rows
                                  if str(r.get("kind", MEMORIZATION_FIGURE_KIND))
                                  == MEMORIZATION_FIGURE_KIND})
            for transcript in transcripts:
                _save(memorization_matrix_figure(rows, diag, transcript=transcript,
                                                 kind=MEMORIZATION_FIGURE_KIND, summary=summary),
                      f"memorization_matrix-{transcript}-{MEMORIZATION_FIGURE_KIND}")

    if "memorization_over_time" in wanted:
        rows = _rows("memorization_matrix")
        if rows is None:
            skipped.append("memorization_over_time: no memorization_matrix.csv")
        else:
            key = series_key(rows)
            transcripts = sorted({str(r[key]) for r in rows
                                  if str(r.get("kind", MEMORIZATION_FIGURE_KIND))
                                  == MEMORIZATION_FIGURE_KIND})
            for transcript in transcripts:
                _save(memorization_over_time_figure(rows, transcript=transcript,
                                                    kind=MEMORIZATION_FIGURE_KIND, summary=summary),
                      f"memorization_over_time-{transcript}-{MEMORIZATION_FIGURE_KIND}")

    if "retraining" in wanted:
        rows = _rows("retraining")
        if rows is None:
            skipped.append("retraining: no retraining.csv")
        else:
            key = series_key(rows)
            conditions = _conditions(results_dir)
            for suffix, group in _split_by_mode(rows, modes, key):
                _save(retraining_figure(group, summary=summary, conditions=conditions),
                      f"retraining{suffix}")

    if "decay" in wanted:
        rows = _rows("decay")
        if rows is None:
            skipped.append("decay: no decay.csv (phase 2 onwards only)")
        else:
            key = series_key(rows)
            for transcript in _labels(rows, key):
                _save(decay_figure(rows, transcript=transcript, summary=summary),
                      f"decay-{transcript}")

    if "lambda_vs_kappa" in wanted:
        rows = _rows("lambda")
        if rows is None:
            skipped.append("lambda_vs_kappa: no lambda.csv (phase 3 only)")
        else:
            positions = sorted({int(r["segment"]) for r in rows if r.get("attacked")})
            if not positions:
                skipped.append("lambda_vs_kappa: lambda.csv has no attacked arms")
            for seg in positions:
                _save(lambda_vs_kappa_figure(rows, segment=seg, summary=summary),
                      f"lambda_vs_kappa-seg{seg}")

    for kind in ("frac_above_p50", "frac_below_p10"):
        if kind in wanted:
            rows = _rows(kind)
            if rows is None:
                skipped.append(f"{kind}: no {kind}.csv (phase 3 only)")
            else:
                key = series_key(rows)
                for transcript in sorted({str(r[key]) for r in rows}):
                    _save(quantile_fraction_figure(rows, transcript=transcript, kind=kind,
                                                   summary=summary),
                          f"{kind}-{transcript}")

    if "delta_m_histogram" in wanted:
        rows = _rows("delta_distribution")
        if rows is None:
            skipped.append("delta_m_histogram: no delta_distribution.csv (phase 3 only)")
        else:
            key = "config" if (rows and "config" in rows[0]) else series_key(rows)
            honest = sorted({str(r[key]) for r in rows if str(r[key]) in HONEST_LABELS})
            attacked_cfgs = sorted({str(r[key]) for r in rows if str(r["population"]) == "dropped"})
            for config in honest + [c for c in attacked_cfgs if c not in honest]:
                _save(delta_m_histogram_figure(rows, config=config, summary=summary),
                      f"delta_m_histogram-{config}")

    if "data_order" in wanted:
        rows = _rows("data_order")
        if rows is None:
            skipped.append("data_order: no data_order.csv (phase 4 only)")
        else:
            _save(data_order_figure(rows, summary=summary), "data_order")

    if "init_deviation" in wanted:
        rows = _rows("init_deviation")
        if rows is None:
            skipped.append("init_deviation: no init_deviation.csv (phase 4b only)")
        else:
            _save(init_deviation_figure(rows, summary=summary), "init_deviation")

    if "detection_vs_alpha" in wanted:
        rows = _rows("detection_power")
        joint = _rows("detection_joint") or []
        if rows is None:
            skipped.append("detection_vs_alpha: no detection_power.csv (analysis only)")
        else:
            for scen in sorted({str(r["scenario"]) for r in rows}):
                prows = [r for r in rows if str(r["scenario"]) == scen]
                jrows = [r for r in joint if str(r["scenario"]) == scen]
                _save(detection_vs_alpha_figure(prows, jrows, scenario=scen, summary=summary),
                      f"detection_vs_alpha-{scen}")

    if "detection_joint" in wanted:
        rows = _rows("detection_joint")
        if rows is None:
            skipped.append("detection_joint: no detection_joint.csv (analysis only)")
        else:
            _save(detection_joint_figure(rows, summary=summary), "detection_joint")

    if "resource_breakdown" in wanted:
        rows = _rows("resources")
        if rows is None:
            skipped.append("resource_breakdown: no resources.csv (analysis only)")
        else:
            _save(resource_breakdown_figure(rows, summary=summary), "resource_breakdown")

    return written, skipped


def render_tier(tier_dir: str | Path, *, only: Iterable[str] | None = None
                ) -> tuple[list[Path], list[str]]:
    """Render every phase directory under `results/<tier>/`."""
    tier_dir = Path(tier_dir)
    written: list[Path] = []
    skipped: list[str] = []
    # Most kinds render from `<kind>.csv`; a few read a differently-named table
    # (lambda_vs_kappa <- lambda.csv, delta_m_histogram <- delta_distribution.csv,
    # detection_vs_alpha <- detection_power.csv, resource_breakdown <- resources.csv), so
    # name those explicitly.
    known = ({f"{kind}.csv" for kind in FIGURE_KINDS}
             | {"lambda.csv", "delta_distribution.csv", "detection_power.csv", "resources.csv"})
    for child in sorted(p for p in tier_dir.iterdir() if p.is_dir() and p.name != paths.FIGURES_DIRNAME):
        present = {f.name for f in child.glob("*.csv")}
        if not present & known:
            # e.g. results/<tier>/train-A, which holds a metrics.csv and nothing plottable.
            skipped.append(f"{child.name}: no figure tables here")
            continue
        w, reasons = render_directory(child, only=only)
        written.extend(w)
        skipped.extend(f"{child.name}/{x}" for x in reasons)
    return written, skipped
