# §4.2 (second half) — the λ upper bound on data subtraction

Condensed notes. Full text: https://arxiv.org/abs/2307.00682
**This is the file phase 3 needs.**

## The problem

A Prover claims to have trained on `Π_i` but actually trained on only part of it — underreporting
how little data it used. Memorization's *diagonal* test does not catch this directly: the segment
still peaks in the right place. What changes is the **distribution** of `ΔM` over the claimed `Π_i`:
the datapoints that were secretly dropped never got memorized, so they sit low.

## Definitions

**Point-below-quantile.** For a datapoint `d`, quantile `p`, checkpoint `W_i`:

```
PBQ(d, p, W_i) = 𝟙(  E_{d' ∼ D_v}[ 𝟙( ΔM(d', W_i) > ΔM(d, W_i) ) ]  ≤  p  )
```

i.e. an indicator for "`d` falls below the `p`-th quantile of the `ΔM` values seen on `D_v`".

**Fraction below quantile**, over a claimed segment:

```
FBQ(Π, p, W_i) = E_{d ∼ Π}[ PBQ(d, p, W_i) ]
```

**The bound.** If the Prover excluded a κ-fraction of the datapoints of segment `i`:

```
λ(Π_i, p, W_i′)  :=  FBQ(Π_i, p, W_i′) / FBQ(D_v, p, W_i′)   ≥   κ
```

λ is an **upper bound estimate on the fraction of data secretly subtracted**, and it is estimable
from sampled training and validation datapoints. Note `FBQ(D_v, p, ·) ≈ p` by construction, so the
denominator is essentially a normalizer.

## Reported results (Figure 7)

- λ is "a surprisingly **tight** upper bound for the honestly-trained segment" — near 0 at κ = 0%.
- λ provides "**no such upper bound** for the larger subtraction attacks" — it rises for κ > 0.
- At **κ = 50%** the `ΔM` values over the claimed `Π_i` form a **bimodal distribution**, and λ
  captures the relative weight of the **left mode** (the dropped points).

## Parameters used

| Parameter | Value | Source |
|---|---|---|
| subtraction rates κ | **0%, 5%, 50%, 95%** | §6 |
| quantiles `p` | **0.1 and 0.2** | App. G.3 |
| sampling fraction α | **1% of training data** | App. G.3 |
| random seeds | **20** | App. G.3 |
| checkpoint spacing | standard, up to 5,000-step intervals for Pythia 1B | App. G.3 |

App. G.3 also reports the heuristic works well for **124M (GPT-2), 410M and 1B** models but **less
reliably for the 70M Pythia** variant — effectiveness scales with model size.

## Notes for this reproduction

- **[unspecified]:** how the cheating Prover spends its reduced data — does it take proportionally
  **fewer steps**, or keep the step count and **recycle the retained subset**? These are materially
  different (the first changes compute and weight displacement, the second isolates the memorization
  signal). This project implements both as `subtraction_mode` and reports both. Open ambiguity #3 in
  `docs/PROGRESS.md`.
- Appendix F's "fraction above the 50th percentile" and "fraction below the 10th percentile" plots
  are the same `PBQ`/`FBQ` machinery at `p = 0.5` and `p = 0.1` — see `09-appendix-plots.md`. Phase 3
  should produce them alongside λ, since they share the loss grid.
- The `LossGrid` in `potd/metrics/memorization.py` already holds per-datapoint `ΔM` for an α-sample
  of every segment and of `D_v`, which is exactly the input `PBQ`/`FBQ` need. Phase 3 adds the
  quantile layer on top; no new loss computation shape is required.
