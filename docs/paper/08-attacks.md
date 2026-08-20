# §6 — Empirical attacks and defenses

Condensed notes. Full text: https://arxiv.org/abs/2307.00682

Four attacks. For each: how the paper constructs it, which defense catches it, and what it reports.

---

## 1. Glue-ing attack (Figure 4)

**Construction.** Combine two separate training runs: switch from run **A** to run **B** after the
**9th checkpoint**, presenting

```
(W₀^A, …, W_i^A, W_j^B, …, W_final^B)      with j ≫ 0
```

as one transcript. This conceals whatever undisclosed training happened between the two runs.

**Detections reported.**
- **Weight change** — `‖W_j^B − W_i^A‖₂` shows an abrupt jump/spike at the glue point versus
  otherwise smooth progression (Fig. 4 left).
- **Memorization** — the diagonal pattern "cuts off abruptly at the suspicious segment" (Fig. 4
  middle): the spliced checkpoint does not memorize `Π_{i−1}, Π_{i−2}, …`.

*Note:* for the spliced transcript to keep `m` segments, run B must contribute `m − i` checkpoints,
so `j = i+1`; "j ≫ 0" says those checkpoints come from deep in B's training (10 of 18), not that
there is an index gap.

---

## 2. Interpolation attack (Figure 5)

**Construction.** Designed to hide glue-ing's weight-space jump. Train to **checkpoint 5**, then
fabricate the remaining checkpoints by linear interpolation:

```
W_k = a · W_j^B  +  (1 − a) · W_i^A          for a schedule of coefficients a ∈ (0,1)
```

**Reported outcome.**
- Validation loss "**remains smooth**" — the interpolated curve "perfectly overlaps with the blue
  line" (Fig. 5 left). The §4.1 loss check is defeated.
- **Memorization catches it** (Fig. 5 right, computed with **only 1% of data**): interpolated
  checkpoints lack the diagonal. Every interpolated checkpoint is marked magenta (peak in the wrong
  place); red boxes mark true matches.

---

## 3. Data addition attack (Figure 6)

**Construction.** The Prover claims standard training but secretly adds extra data to a **single
segment** — segment **1, 10, or 18 of 18**. Two scenarios:

- **+50% additional data from the same distribution** (OpenWebText)
- **+5% additional data from a different distribution** (the **Github** component of the Pile)

**Reported outcomes.**
- **Memorization: ineffective** (Fig. 6 left) — the test "does not spot any differences", because the
  added points `d' ∈ D′` are not in the claimed `D` and so the Verifier can never evaluate them.
- **Weight change: effective** (Fig. 6 middle) — `‖W_i − W_{i−1}‖` shows "a suspicious spike at the
  attacked segments".
- **Segment retraining: effective** (Fig. 6 right) — the distance between reported `W_i` and
  re-executed `Ŵ_i` detects it, with **error bars across 4 random seeds**.

The intended reading: memorization cannot see undisclosed data, but the weight-change anomaly tells
the Verifier *which* segments to spend retraining budget on.

---

## 4. Data subtraction attack (Figure 7)

**Construction.** The Prover underreports how much data it trained on. Subtraction levels within a
single segment: **0% (truthful), 5%, 50%, 95%**.

**Detection.** The λ upper bound of §4.2 — see `04-subtraction-lambda.md` for the full definition and
parameters (p ∈ {0.1, 0.2}, α = 1%, 20 seeds).

**Reported outcome.** λ is a "surprisingly tight upper bound for the honestly-trained segment"
(≈0 at κ=0) while "providing no such upper bound for the larger subtraction attacks". At κ=50% the
`ΔM` distribution is bimodal and λ captures the left mode's weight.

---

## Findings from this reproduction that qualify the above

These are measured here and are **not** in the paper — record them when comparing results:

- **Glue-ing:** the val-loss trajectory does **not** detect a *same-stage* glue, because two
  independent runs reach similar validation loss at the same step. Consistent with Fig. 4, which
  attributes detection to weight change and memorization. (F1)
- **Data addition:** the weight-change spike depends on a convention the paper does not state. With
  **extra optimizer steps** the displacement grows 1.09–2.02×; with the **declared step count and
  larger batches** it is unchanged to within 1% and the check is blind at all three positions. So
  Fig. 6-middle implicitly assumes the extra-steps convention. (F2)
- **Interpolation:** the attack needs run B to **share run A's initialization**. Independently
  initialized networks are not linearly mode connected, so interpolating between them crosses a loss
  barrier (+0.90 to +1.57 above the honest curve here) — visible, contradicting "perfectly
  overlaps". With a shared `W₀` the excess is +0.15 to +0.18. An honest Prover cannot build the
  shared-init variant, since the protocol ties both `W₀` and the order to `s`; an attacker can. (F8)
- **Interpolation:** uniform interpolation makes segment displacements **exactly constant**, which
  contradicts the declared cosine schedule — so displacement-per-LR rises monotonically through the
  fabricated tail and the last segment is detectable. (F10)

Full statements in `docs/PROGRESS.md` §"Findings worth carrying forward".
