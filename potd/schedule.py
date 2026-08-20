"""Learning-rate schedule, lifted from nanoGPT's train.py:231 `get_lr`.

Kept byte-for-byte equivalent (including the `(it + 1) / (warmup_iters + 1)` warmup form
from commit dc81cb3, which keeps the LR non-zero at iteration 0) so that a transcript
produced here is reproducible by anyone reading the paper's stated schedule: "a cosine
learning rate schedule that decays by a factor of 10x by the end of training, with a
linear warmup of 2000 steps to a peak learning rate of 0.0006" (Appendix E).
"""

from __future__ import annotations

import math


def cosine_lr(step: int, *, learning_rate: float, min_lr: float,
              warmup_steps: int, decay_steps: int) -> float:
    """LR at `step`: linear warmup, then cosine decay to `min_lr`, then flat."""
    if step < warmup_steps:
        return learning_rate * (step + 1) / (warmup_steps + 1)
    if step > decay_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (decay_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def lr_for_spec(step: int, spec) -> float:
    """Convenience wrapper: read the schedule straight off an ExperimentSpec."""
    return cosine_lr(
        step,
        learning_rate=spec.train.learning_rate,
        min_lr=spec.train.min_lr,
        warmup_steps=spec.train.warmup_steps,
        decay_steps=spec.max_steps,
    )


def mean_lr_for_segment(spec, segment: int) -> float:
    """Average LR over the steps of segment `segment` (1-based).

    The Verifier needs this to read ||W_i - W_{i-1}|| fairly: a segment's weight displacement
    scales roughly with its learning rate, so segments inside warmup legitimately move less
    than their neighbours. Comparing raw displacements would flag every honest run's first
    segment. The LR schedule is part of the declared hyperparameters M, so normalizing by it
    costs the Verifier nothing.

    DEVIATION D1 (approved 2026-08-18 as primary; docs/PROGRESS.md §5b): the paper does not describe this.
    Only the checks use it; the trainer's own LR comes from `lr_for_spec`, untouched.
    """
    per_seg = spec.train.steps_per_segment
    lo = (segment - 1) * per_seg
    return sum(lr_for_spec(s, spec) for s in range(lo, lo + per_seg)) / per_seg
