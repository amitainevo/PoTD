# Appendices F and G — the plot definitions

Condensed notes. Full text: https://arxiv.org/abs/2307.00682

These appendices define *what each figure measures*. Useful when deciding which raw tables a phase
should emit, since this project produces numbers rather than reproducing figures.

## Appendix F — memorization plots

Four plot types:

1. **Memorization (`M`) plots.** Measure `M(d,W) = E_{d'∈D_v}[L(d',W)] − L(d,W)`.
   Axes: **data segments (rows) × weight checkpoints (columns)**; colour intensity is the magnitude.
2. **Fraction above the 50th percentile.** The proportion of training points in segment `Π_i` whose
   memorization-delta exceeds the **median**. Highlights the diagonal.
   → This is the same statistic as Appendix B's data-order test `t/n_t`.
3. **Fraction below the 10th percentile.** The percentage of points in `Π_i` falling below the
   **10th percentile** of the `ΔM` distribution. Demonstrates the uniqueness of the matching
   diagonal segment.
   → This is `FBQ(Π_i, p=0.1, W_i)` from §4.2 — the λ machinery.
4. **Memorization delta histograms.** Distributions of `ΔM(d, W_i)`, comparing the **diagonal**
   (matching) segment against the **validation set**. Shows the separation between learned and
   unseen data — and, under a subtraction attack, the bimodality.

**Sampling used:** GPT-2 experiments use **100% of data**; Pythia experiments use **10%** for the
main plots, with additional experiments at **1%** and **0.1%**.

> Caution: at the paper's scale, evaluating 100% of the data at every checkpoint would cost more
> than training. This project keeps `α` a knob, defaulting to **0.01** — the value the attack figures
> use — and treats the "100%" figure as applying to a reduced setting. Open ambiguity #2 in
> `docs/PROGRESS.md`.

## Appendix G — attack plots

### G.1 Data addition (GPT-2)
- A single attacked segment: the **1st, 10th, or 18th**.
- Addition amounts: **50% same-distribution** (OpenWebText) or **5% different-distribution**
  (Github).
- Measured: weight-change norms `‖W_i − W_{i−1}‖₂` and the retraining distance.
- **Error bars across 4 random seeds.**

### G.2 Interpolation (GPT-2)
- Training proceeds to **checkpoint 5**, then checkpoints are linearly interpolated toward the final
  checkpoint: `a·W_j^B + (1−a)·W_i^A`.
- Detection metric: **memorization plots at 1% data sampling**, showing a "clear signature" where the
  expected diagonal disappears.

### G.3 Data subtraction
- Subtraction rates: **0%, 5%, 50%, 95%**.
- Quantiles: **p = 0.1 and p = 0.2**.
- Checkpoint intervals: from standard spacing up to **5,000-step intervals** (Pythia 1B).
- All experiments: **1% of training data, across 20 random seeds**.
- Effectiveness scales with model size: works well for **124M, 410M, 1B**; **less reliably for the
  70M** Pythia variant.

## Mapping to this project's tables

| Paper plot | Where it lands here |
|---|---|
| F.1 memorization heatmap | `memorization_matrix.csv` (`kind = M` and `kind = delta_M`) |
| F.1 red/magenta argmax boxes | `diagonal.csv` (`argmax_checkpoint`, `hit`, `margin`, `expected_rank`) |
| F.2 fraction above 50th pct | phase 3 — `FBQ` at `p = 0.5`; also the App-B test statistic |
| F.3 fraction below 10th pct | phase 3 — `FBQ` at `p = 0.1` |
| F.4 ΔM histograms | phase 3 — per-population `ΔM` distributions (retained / dropped / `D_v`) |
| the forgetting decay | `decay.csv` (`offset`, `value`) |
| G.1 weight-change + retraining | `displacement.csv`, `retraining.csv` (phase 1b) |
| G.2 interpolation signature | `diagonal.csv` for the interpolated transcripts (phase 2a) |
| G.3 λ vs κ | phase 3 — to build |
