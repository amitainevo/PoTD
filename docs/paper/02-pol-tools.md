# §4.1 — Existing tools from the Proof-of-Learning literature

Condensed notes. Full text: https://arxiv.org/abs/2307.00682

The protocol inherits spoof-detection tools from prior Proof-of-Learning work. Three of them:

1. **Validation-loss trajectory.** The Verifier recomputes `L(D_v, W_j)` across checkpoints and
   looks for discontinuities — a jump or spike at some `W_i`.
2. **Segment-wise weight change.** `‖W_i − W_{i−1}‖₂` as a function of `i`; a segment whose
   displacement is a statistical outlier relative to nearby segments is suspicious.
3. **Segment retraining** — the primary and most expensive existing defense. The Verifier
   re-executes a segment and compares.

## Equation 1 — (ε, δ)-reproducibility

Transcript segment `i` is **(ε,δ)-reproducible** when

```
Pr_{c∼C} [  ‖Ŵ_i − W_i‖₂  /  ( (‖Ŵ_i − W_{i−1}‖₂ + ‖W_i − W_{i−1}‖₂) / 2 )  <  ε ]  >  1 − δ
```

where `Ŵ_i = R(W_{i−1}, Π_i, c; M)` is the Verifier's re-execution.

Reading the formula:

- **Numerator** — how far the re-execution landed from the reported checkpoint.
- **Denominator** — the average of how far each of the two actually moved from `W_{i−1}`. This
  normalizes by the size of the step, so `ε` is scale-free across training even though segment
  displacements shrink as the LR decays.
- `ε` and `δ` trade off false-positive against false-negative rate.
- `ε` is **calibrated against the natural variance of repeated honest re-executions** — the paper
  reports error bars over 4 random seeds for the retraining measurements.

## Cost constraint

Retraining is the ground truth, but the Verifier can only afford it for a **subset** of segments —
the list `Q` in Appendix A. That is the whole reason the cheap checks exist: they decide which
segments are worth paying to retrain.

## Notes for this reproduction

- The paper gives **no numeric threshold** for the weight-change or validation-loss outlier tests.
  This project calibrates them from a **held-out honest run**, the same methodology the paper uses
  for `ε`. See `docs/PROGRESS.md` caveat C2.
- Under strict determinism an honest re-execution is bitwise identical, so Eq. 1's error is exactly
  0 and `ε` collapses to a floor. That is correct but degenerate; `ε` only becomes a real calibrated
  threshold in the paper's realistic (hardware-noise) regime. Caveat C3.
