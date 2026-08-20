# §4.4 and Appendix A — the combined verification protocol

Condensed notes. Full text: https://arxiv.org/abs/2307.00682
**This is the file phase 5 needs.**

## Inputs

**Prover provides:** dataset `D` (or the per-datapoint hashes), hyperparameters `M`, the witness
`𝒲 = (W₀ … W*)`, and its 32-bit `s_rand`.

**Verifier chooses:**

| Parameter | Meaning |
|---|---|
| `α` | fraction of data to compute losses on (e.g. 0.01) |
| `β` | nearby-checkpoint window for memorization plots |
| `σ` | number of *additional random* segments to retrain |
| `ε` | Eq. 1 acceptance threshold |
| `p` | quantile for the data-subtraction test (`p ≪ 0.5`) |
| `Q` | the accumulated list of suspicious segments (output of step 4) |

## The seven steps

1. **Final weights.** Check the checkpoint sequence terminates at the claimed `W*`. Reject if
   `W_m ≠ W*`.
2. **Recompute the seed and the derived quantities.** From `D` (or its hashes) compute
   `s(D, s_rand)`, then `Π = G_p(s)` and `D_v` = the last `n_v` points of `Π`.
3. **Verify the initialization.** Check `W₀` against `G_r(s)`.
4. **Flag suspicious segments** — build `Q`. Per segment `i`:
   - **4a. Memorization.** Sample `α·k` points from `Π_i`, `α·n_v` from `D_v` (**the same sample at
     every checkpoint**), and `α·k` random training points `D_t`. Compute losses at `W_i` and
     `W_{i−1}` (optionally over a `±β` window for the plots).
   - **4b. Data-order test.** The Appendix B binomial test (see `05-init-and-data-order.md`). Failing
     adds `i` to `Q`; the sample size can be raised for confirmation.
   - **4c. Data-subtraction bound.** Compute `λ(Π_i, p, W_i)` (see `04-subtraction-lambda.md`).
     Exceeding the acceptable subtraction threshold adds `i` to `Q`.
   - **4d. Validation-loss continuity.** Compute `L(D_v, W_j)` for all `j`; a discontinuity or spike
     at `W_i` adds `i` to `Q`.
   - **4e. Weight-space displacement.** `Δ_i = ‖W_i − W_{i−1}‖₂`; a statistical outlier against
     nearby segments adds `i` to `Q`.
5. **Sample additional segments.** Add `σ` randomly chosen segments to `Q`, so that a *systematic*
   deviation spread thinly across all segments is still caught.
6. **Retrain the flagged segments.** For each `i ∈ Q`, compute `Ŵ_i = R(W_{i−1}, Π_i, c; M)` and
   test Eq. 1's error against `ε`. Reject if the error exceeds `ε`, or if the reported `W_i` is a
   statistical outlier against several independent re-executions.
7. **Accept or reject.** All checks pass → accept; otherwise reject with the evidence.

## A.1 — cost accounting

**Prover:** `h·|D|` hashing + `s·n` gradient computations (one training run).

**Verifier**, assuming the transcript is accepted:

| Operation | Count | Unit cost |
|---|---|---|
| hashing datapoints | `|D|` | `h` |
| losses on `Π_i` samples | `α·n` | `s/3` (inference ≈ ⅓ of training) |
| losses on `D_v` | `α·n_v` | `s/3` |
| losses on random training points | `α·k` | `s/3` |
| retraining flagged segments | `|Q|` segments of `n/m` | `s` |

Totals:

```
O(h·|D|)  +  O(4α·n·s/3)  +  O(s·n·|Q|/m)
```

which is **`O(n)` — linear in the number of training datapoints** assuming `|Q| ≪ m`.

**Worked example:** with `α = 0.01` and inference ≈ ⅓ of training, the core tests cost
`4 × 0.01 × n × (s/3) ≈ 0.013·(s·n)`, so total verification is **≈ 1.3% of the original training
compute** when `|Q| ≪ m`.

**Key constraint:** the Verifier must possess hardware capable of retraining segments, though exact
bitwise reproducibility is not required.

## Notes for this reproduction

- Phase 5 assembles `potd/verify.py` from the checks already built in `potd/checks.py`
  (4a memorization, 4d val-loss, 4e displacement, 6 retraining), adding 4b and 4c from phases 3–4.
- **Invariant already enforced:** a check must never read `transcript.provenance` — that is ground
  truth the evaluation harness has and a Verifier does not.
- The cost accounting should be *measured and reported*, not assumed: count hashes, inferences, and
  gradient steps actually performed, and express them as a percentage of the Prover's training
  compute for comparison against the paper's ≈1.3%.
