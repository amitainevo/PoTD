# §5 and Appendix E — experimental setup

Condensed notes. Full text: https://arxiv.org/abs/2307.00682
**This is the configuration authority for every tier.**

## GPT-2 experiments (what this project reproduces)

| Setting | Value | Source |
|---|---|---|
| model | **GPT-2, 124M parameters** | §5 |
| dataset | **OpenWebText** | §5 |
| batch size | **491,520 tokens** | §5 |
| training length | **18,000 steps ≈ 8.8B tokens**, "just under 1 epoch" | §5 |
| checkpoint interval | **every 1,000 steps** → `m = 18` segments | §5 |
| LR schedule | **cosine, decaying by a factor of 10× by end of training** | App. E |
| warmup | **linear, 2,000 steps** | App. E |
| peak LR | **0.0006** | App. E |
| hardware | **4 × NVIDIA A40** | §5 |

Derived: 491,520 tokens/step = 480 datapoints × 1024 tokens. Min LR = 6e-5. Warmup is 2000/18000 =
**11.1%** of total steps.

## Pythia experiments (out of scope for now — kept for the modularity target)

- **Pythia 70M, 410M, 1B**, trained on **the Pile with deduplication**, checkpoints published by
  EleutherAI (so no training required — the Verifier reads published checkpoints).
- Three contiguous blocks out of 144 checkpoints: **early** (first 19), **mid** (steps 62,000 to
  80,000), **late** (last 19).
- The **Github component of the Pile** is the proxy for a Prover adding out-of-distribution data.

## Unspecified in the paper

- `n_v` (validation set size).
- Tokenizer and sequence length are not stated explicitly; GPT-2 BPE at 1024 is the obvious reading
  and matches the 491,520 = 480 × 1024 batch arithmetic.
- The exact retraining/reproduction normalization beyond Eq. 1 itself.

## This project's tiers

| | `test` | `reduced` | `paper` |
|---|---|---|---|
| corpus | Shakespeare BPE | OpenWebText slice | OpenWebText |
| model | 2L/2H/64d | GPT-2 124M | GPT-2 124M |
| tokens/step | 256 | 122,880 | **491,520** |
| steps (segments) | 40 (m=4) | 4,500 (m=18) | **18,000 (m=18)** |
| warmup | 11.1% of steps | 500 (11.1%) | **2,000** |
| LR | 6e-4 → 6e-5 | same | **6e-4 → 6e-5** |
| determinism | strict (bitwise) | realistic | realistic |

Structural invariants held across tiers: `m = 18`, warmup as the same *fraction* of total steps,
cosine decaying exactly 10×, a checkpoint at every segment boundary, and `tokens_per_step`
independent of world size.

Phase-specific configs override `steps_per_segment` where a phase needs it — notably
`configs/experiments/memorization-test.yaml` uses 60 steps/segment because the memorization diagonal
needs segments long relative to Adam's momentum horizon (see `03-memorization.md`).

**Appendix E compliance is verified by test** (`tests/unit/test_config.py`): the paper tier has peak
6e-4, exactly 2,000 warmup steps with constant slope, `min_lr/peak = 0.1000`, and 8.8–8.9B total
tokens.

## Cost of the scaled runs (measured estimate, not yet spent)

| | tokens | 1×A100 @35% MFU | 1×H100 | transcript |
|---|---|---|---|---|
| reduced, runs A+B | 0.55 B | 2.4 h (~$4) | 0.8 h | 28 GB/run |
| paper-exact, runs A+B | 8.85 B | 38.6 h (~$50–75) | 12.2 h (~$30–50) | 28 GB/run |

One A100 is roughly 5× an A40, which is why the paper's "4×A40, days" corresponds to well under two
days on a single modern GPU.
