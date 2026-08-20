# §3 — Formal problem definition and threat model

Condensed notes. Full text: https://arxiv.org/abs/2307.00682

## Notation

| Symbol | Meaning |
|---|---|
| `D ∈ 𝕏ⁿ` | the training dataset, an **ordered** collection of `n` datapoints |
| `M` | hyperparameters: architecture, optimizer, loss, random seeds, hardware details |
| `𝒲 = (W₀, W₁, …, W_{m−1}, W*)` | the **witness**: `m+1` weight checkpoints saved at regular intervals |
| `m` | number of segments; `k = n/m` datapoints per segment |
| `Π_i` | the ordered subset of datapoints used in segment `i` |
| `D_v` | held-out validation subset |
| `T = {D, M, 𝒲}` | the **training transcript** the Prover publishes |
| `W*` | the final weights being claimed |
| `c ~ C` | irreducible hardware noise |

## The training operator

```
R(W_{i−1}, Π_i, c; M) → W_i
```

Takes the previous checkpoint, applies gradient updates over the data sequence `Π_i` under
hyperparameters `M` with hardware-noise draw `c`, and returns the next checkpoint. Segment `i`
trains on `k` consecutive datapoints of the committed order, producing `W_i` from `W_{i−1}`.

## Definition 1 — a valid Proof-of-Training-Data

Three components:

1. **Prover protocol 𝒫.** An honest Prover running training produces `(W*, J*) = 𝒫(D*, M*, c₁)`,
   where `J* ∈ 𝕁` is a witness and `c₁` is irreducible noise.
2. **Acceptance.** The Verifier must accept a true witness and its weights with high probability
   (failure `δ₁ ≪ 1/2`).
3. **Rejection.** For any computationally feasible adversary producing a spoofed `(D, M, J)` with
   `D ≠ D*`, the Verifier rejects with probability `≥ 1 − δ₂` (`δ₂ ≪ 1/2`).

## Two properties the guarantee rests on

- **Uniqueness.** The Prover must not be able to find a second `D ≠ D*` and `M` that would honestly
  yield `W*` through a valid checkpoint sequence, even with substantial compute. (This is what §4.3's
  seed construction buys — see `05-init-and-data-order.md`.)
- **Faithfulness.** If the Prover supplies a checkpoint sequence that could not have come from
  actually training on `D*`, the verification procedures detect it.

## Threat model

1. **Covert adversaries.** A malicious Prover used data against the Verifier's rules, but only
   attempts deception if it believes it will very likely not be caught. (So a detection probability
   well short of 1 can still deter.)
2. **Information access.** The Verifier is trusted with sensitive information and IP — training
   data, model weights — and keeps it confidential.
3. **Computational feasibility.** Defenses target all computationally feasible adversaries, not
   attacks that are merely theoretically possible.
4. **Deviation scale.** The protocol prioritizes catching spoofs that deviate on a **substantial
   fraction** of the points in `D*`, not single-datapoint modifications.
5. **Hardware noise.** Irreducible hardware-level nondeterminism means no two training runs return
   exactly the same final weights — hence Eq. 1's tolerance `ε` rather than bitwise equality.

## Notes for this reproduction

- The paper never fixes what one "datapoint" is for a language model. This project defines
  `d_j` = the non-overlapping token block `tokens[j·B : j·B+B+1]` (`B = block_size`), so
  `n = ⌊(len(tokens)−1)/B⌋`. See `docs/PROGRESS.md` §3.
- `|D_v| = n_v` is **[unspecified]**. This project defaults `n_v = k` (one segment's worth).
