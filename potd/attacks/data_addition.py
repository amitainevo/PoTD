"""The data-addition attack (paper Section 6, Figure 6).

The Prover declares D and trains on it -- plus extra data it never mentions. The paper attacks a
single segment (1, 10 or 18 of 18) with either "50% additional data from the same distribution
(OpenWebText)" or "5% additional data from different distribution (Github)".

Why the memorization test cannot see it (paper's own reasoning, verified in phase 2): the added
points d' are not in the claimed D, so the Verifier cannot compute L(d', W) for them at all. What
it *can* see is that the attacked segment moved the weights further than its neighbours
(Figure 6, middle), and that re-executing the segment on the declared Pi_i does not reproduce the
reported W_i (Figure 6, right).

Two conventions a Prover could use, since the paper does not say which (`mode`):

  extra_steps    keep the batch size and take proportionally more optimizer steps. The Prover
                 genuinely spends more compute. Steps past the declared count hold that segment's
                 final declared learning rate, since the declared schedule M defines no LR for
                 steps that officially do not exist.
  larger_batches keep the declared step count and enlarge each batch proportionally. Compute per
                 step rises but the step count -- and hence the schedule -- matches the claim.

Both are reported, since they are distinguishable in the weight-displacement signal.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from .. import seeds
from ..transcript import Transcript

from ..constants import ADDITION_MODES as MODES


def draw_extra(
    prepared,
    pool: str,
    n_extra: int,
    *,
    tag: bytes = b"attack/data-addition",
) -> np.ndarray:
    """Pick `n_extra` undisclosed datapoints from `pool`, deterministically."""
    available = prepared.index.pool_indices(pool)
    if n_extra > available.size:
        raise ValueError(
            f"pool '{pool}' holds {available.size} datapoints, cannot draw {n_extra}"
        )
    order = seeds.permutation(seeds._subseed(prepared.seed, tag + b"/" + pool.encode()),
                              available.size)
    return np.ascontiguousarray(np.sort(available[order[:n_extra]]))


def interleave(honest: np.ndarray, extra: np.ndarray) -> np.ndarray:
    """Spread the extra datapoints evenly through the segment's consumption order.

    Evenly rather than appended, because a Prover that trained on the extra data only at the end
    of the segment would be making a different (and more detectable) claim about *when* the data
    was seen. Even interleaving is the least conspicuous choice available to the attacker.
    """
    if extra.size == 0:
        return honest
    total = honest.size + extra.size
    # Midpoints of `extra.size` equal buckets of [0, total). Consecutive midpoints are
    # total/extra.size >= 1 apart, so the floors are always distinct -- no dedup needed.
    slots = ((np.arange(extra.size) + 0.5) * total / extra.size).astype(np.int64)
    mask = np.zeros(total, dtype=bool)
    mask[slots] = True
    assert mask.sum() == extra.size
    out = np.empty(total, dtype=np.int64)
    out[mask] = extra
    out[~mask] = honest
    return out


def data_addition(
    honest: Transcript,
    prepared,
    root: str | Path,
    *,
    segment: int,
    pool: str,
    fraction: float,
    mode: str = "extra_steps",
    retrain_forward: bool = False,
    overwrite: bool = False,
) -> Transcript:
    """Build a transcript whose segment `segment` was secretly trained on extra data.

    Only the attacked checkpoint (and, with `retrain_forward`, its successors) is re-derived;
    everything else is copied from the honest run. With `retrain_forward=False` the successor
    segment's displacement changes purely as an artifact of the construction -- the experiment
    module labels it as such so it cannot be read as signal.
    """
    from .. import trainer as trainer_mod

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    spec = prepared.spec
    m = spec.protocol.num_segments
    if not 1 <= segment <= m:
        raise ValueError(f"segment must be in [1, {m}], got {segment}")
    if fraction <= 0:
        raise ValueError(f"fraction must be positive, got {fraction}")

    honest_points = prepared.partition.segments[segment - 1]
    n_extra = int(round(fraction * honest_points.size))
    if n_extra == 0:
        raise ValueError(
            f"fraction {fraction} of a {honest_points.size}-datapoint segment rounds to zero "
            "extra datapoints; use a larger segment or a larger fraction"
        )
    extra = draw_extra(prepared, pool, n_extra)
    attacked_points = interleave(honest_points, extra)

    declared_steps = spec.train.steps_per_segment
    if mode == "extra_steps":
        segment_steps = None  # derived from the datapoint count: more data, more steps
        dps = spec.datapoints_per_step
        if attacked_points.size % dps:
            raise ValueError(
                f"mode 'extra_steps' needs the attacked segment ({attacked_points.size} "
                f"datapoints) to divide into steps of {dps}; adjust the fraction or "
                f"steps_per_segment (fraction x steps_per_segment must be an integer)"
            )
    else:
        segment_steps = declared_steps  # same steps, bigger batches

    attacked = Transcript.create(
        root,
        spec_dict=honest.manifest["spec"],
        summary=honest.manifest["summary"],
        seed_info=honest.manifest["seed"],
        data_info=honest.manifest["data"],
        param_order=honest.param_order,
        provenance={
            "kind": "data_addition",
            "parents": [str(honest.root)],
            "segment": segment,
            "pool": pool,
            "fraction": fraction,
            "n_extra_datapoints": int(n_extra),
            "n_declared_datapoints": int(honest_points.size),
            "mode": mode,
            "retrain_forward": retrain_forward,
            "note": (
                f"segment {segment} secretly trained on {honest_points.size} declared + "
                f"{n_extra} undisclosed datapoints from '{pool}' ({mode})"
            ),
        },
        exist_ok=overwrite,
    )
    for i in range(0, segment):
        attacked.copy_checkpoint_from(honest, src_index=i, dst_index=i,
                                      source=f"honest:ckpt_{i:03d}")

    last = m if retrain_forward else segment
    p_pools = trainer_mod.prepare(spec, with_pools=True)
    trainer = trainer_mod.Trainer(p_pools).build(
        model_state=honest.load_model_state(segment - 1),
        optim_state=honest.load_optim_state(segment - 1),
    )
    trainer.run_segments(
        attacked,
        first_segment=segment,
        last_segment=last,
        segment_indices={segment: attacked_points},
        segment_steps={segment: segment_steps} if segment_steps else None,
        source_label=f"data_addition(+{fraction:.0%} {pool})",
    )
    if not retrain_forward:
        for i in range(segment + 1, m + 1):
            attacked.copy_checkpoint_from(
                honest, src_index=i, dst_index=i,
                source=f"honest:ckpt_{i:03d} (construction artifact)",
            )
    return attacked


def attacked_segment(attacked: Transcript) -> int:
    """Test-only helper: reads provenance, so never call it from a check."""
    return int(attacked.provenance["segment"])
