# §4.2 (first half) — Memorization-based tests

Condensed notes. Full text: https://arxiv.org/abs/2307.00682

## The observation

Models overfit their recent training data relative to held-out data, and that advantage **peaks
right after the data is used and then decays** — the paper connects this to the "forgetting"
literature. So memorization is a fingerprint of *which data was used when*, and a spoofed checkpoint
sequence does not carry it.

## Definitions

**Degree of memorization** of a datapoint, measured against the validation set:

```
M(d, W) = E_{d' ∈ D_v}[ L(d', W) ]  −  L(d, W)
```

`L` is a loss metric, `d` a datapoint, `W` a weight vector, `D_v` the validation set. Positive `M`
means the model does better on `d` than on average held-out data.

**Memorization delta** — the change across one segment boundary:

```
ΔM(d, i; 𝒲, D_v, L) = M(d, W_i) − M(d, W_{i−1})
```

## The empirical claim

When `Π_i` is the data sequence used in segment `i`, `ΔM` **peaks at checkpoint `W_i`** — immediately
after that segment completes — and then gradually decreases over subsequent checkpoints.

Laid out as a matrix of **data segments (rows) × weight checkpoints (columns)**, an honest transcript
shows a bright **diagonal**. The Verifier marks each segment's maximum: a match at `W_i` is drawn as
a red box, a peak anywhere else (`W_{j≠i}`) as magenta. Fabricated or spliced checkpoints fail this.

## Verifier cost

The Verifier builds memorization plots by computing losses on a **small fraction `α` of the data**
(e.g. α = 1%) across multiple checkpoints, and checking whether the maximum memorization for each
segment sits at the expected position.

## Notes for this reproduction

- Appendix F plots both `M` and `ΔM`. Measured here: **`ΔM` tracks the diagonal, `M` does not**
  (hit rates 0.625 vs 0.125 on the same honest transcript), because `M(d, W_j)` keeps growing as the
  model improves on training-like data, drifting its peak to the end of training. §4.2's wording —
  that **ΔM** peaks at `W_i` — is the one to implement. Finding F7 in `docs/PROGRESS.md`.
- **Scale requirement discovered here:** the diagonal only appears when `steps_per_segment` is much
  larger than Adam's momentum horizon `1/(1−β₁) ≈ 10` steps; otherwise segment `i`'s gradients are
  still driving the optimizer through segment `i+1`. Measured honest hit rate: 0.667 at 10
  steps/segment, 0.333 at 20, **1.000 at 60 and at 120**. The paper's 1,000 steps/segment gives a
  ratio of 0.01 — far inside the safe regime, so this is a small-scale artifact, not a criticism of
  the paper. Finding F6.
- The `D_v` sample must be **the same points at every checkpoint** (Appendix A step 4a), or `ΔM`
  measures a change in the sample rather than a change in the model.
