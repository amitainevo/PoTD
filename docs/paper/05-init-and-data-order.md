# §4.3 — Fixing the initialization and data order, and App. B — the data-order test

Condensed notes. Full text: https://arxiv.org/abs/2307.00682

## Why

Without pinning the initialization and the data order, an adversary could construct an *alternate*
dataset that yields the same final weights through a valid-looking checkpoint sequence. §4.3 removes
that freedom by making both a function of the dataset itself.

## Seed construction

The Verifier does not let the Prover pick the seed. Let `H` be a publicly known cryptographic hash:

```
s(D, s_rand) = H( H(d₁) ∘ H(d₂) ∘ ⋯ ∘ H(d_a) ∘ s_rand )
```

where `{d₁,…,d_a} = D`, `∘` is concatenation, and `s_rand` is a **Prover-chosen 32-bit random
number**. Changing even a single bit of a single datapoint produces a completely different derived
ordering.

## Derived quantities

Using pseudorandom generators `G_r` and `G_p`:

```
W₀ = G_r(s)        (the initialization)
S  = G_p(s)        (the data ordering)
```

The protocol assumes `H` behaves as a random oracle when composed with `G_r` or `G_p`, so finding two
seeds producing *similar* outputs is infeasible in polynomial time for large `d` and `n`.

## The uniqueness property

Given a fixed ordering `S*`, modifying `D*` into any `D ≠ D*` yields a completely different ordering
`S′`. So if the Verifier can establish statistically that the checkpoints `𝒲` match the claimed order
`S*` **better than random orderings do**, then `S*` is the only efficiently discoverable dataset
that, trained honestly, produces those checkpoints and final weights `W*`.

## Appendix B — the data-order statistical test

Uses median memorization-delta values. For segment `Π_i` and checkpoint `W_i`:

```
z = median_{d ∈ D} ( ΔM(d, W_i) )                      (estimated by sampling)

t(Π?) = Σ_{d_j ∼ Π?, j = 1..n_t}  𝟙( ΔM(d_j, W_i) > z )
```

- Under the null hypothesis (the candidate sequence `Π?` is unrelated to `W_i`), `t` follows a
  **Binomial(n_t, 0.5)**.
- The **true** data sequence yields systematically **higher** `t`.
- Detect with a **one-sided binomial hypothesis test**; the Verifier can increase `n_t` for more
  confidence.

## Appendix D — hardness of spoofing a weight initialization

A hardness argument that a Prover cannot find a dataset whose derived `W₀ = G_r(s)` matches a
chosen initialization. **Cite it; do not re-derive or re-test it.** Phase 4b's check is simply that
the Verifier recomputes `G_r(s)` and compares.

## Notes for this reproduction

- Implemented in `potd/seeds.py`. `H` = SHA-256. `G_p` is an argsort of 64-bit keys drawn from a
  **SHAKE-256** keystream rather than a library PRNG, so the derived order is identical across numpy
  and torch versions and platforms — a Verifier on different hardware must derive exactly the same
  `S`. `G_r` seeds a CPU `torch.Generator`, and `W₀` is built on CPU then moved to the device, so the
  initialization does not depend on the accelerator.
- The avalanche property is already under test (`tests/unit/test_seeds.py`): a one-bit change to one
  datapoint leaves the derived orderings sharing ≤ 10 of 4096 positions.
- Phase 4a's attacks: a globally random permutation, cyclically shifted segments, and a one-byte
  datapoint edit (which changes `s` and therefore the whole order).
