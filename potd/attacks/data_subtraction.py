"""The data-subtraction attack (paper Section 6, Figure 7).

The Prover declares a segment Pi_i of k datapoints but secretly trains on only a (1 - kappa)
fraction of them, claiming all k. Unlike data *addition*, every datapoint the attack touches is
inside the declared D, so the Verifier *can* evaluate L(d, W) on the dropped points -- and the
memorization test sees exactly what changed: the dropped points were never trained, so their
dM stays at the D_v (held-out) level while the retained points memorize. The claimed segment's
dM distribution therefore goes bimodal, and the quantile bound lambda (Section 4.2, phase 3)
estimates an upper bound on kappa from that split.

Two conventions a Prover could use for the reduced data, since the paper does not say which
(`mode`) -- open ambiguity #3 in docs/PROGRESS.md, both reported:

  resample_retained  keep the declared step count and batch size, refilling the segment's k
                     slots by cycling the retained subset in consumption order (np.resize). The
                     Prover spends the same compute and the weight-change is ~unchanged; only the
                     memorization signal moves. This is the sharpest test of the lambda bound.
  fewer_steps        keep the batch size and take proportionally fewer optimizer steps, one per
                     retained batch. Compute and weight-change drop with kappa.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import seeds
from ..constants import SUBTRACTION_MODES as MODES
from ..transcript import Transcript

_TAG = b"attack/data-subtraction"


def subtraction_drop(
    prepared,
    segment: int,
    fraction: float,
    *,
    draw_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split segment `segment` into (retained, dropped) datapoint ids.

    Pure and reproducible from the transcript seed, the segment and `draw_seed`, so the
    experiment can recover the dropped set for the F.4 histogram without reading provenance,
    and the attack and the analysis always agree on which points were dropped. Both arrays are
    returned in the segment's original consumption order.
    """
    honest_points = prepared.partition.segments[segment - 1]
    n = honest_points.size
    n_drop = int(round(fraction * n))
    if n_drop == 0:
        return np.ascontiguousarray(honest_points), np.zeros(0, dtype=honest_points.dtype)
    tag = _TAG + b"/seg%d/draw%d" % (int(segment), int(draw_seed))
    order = seeds.permutation(seeds._subseed(prepared.seed, tag), n)   # permutation of range(n)
    drop_pos = np.sort(order[:n_drop])
    keep_pos = np.sort(order[n_drop:])
    retained = np.ascontiguousarray(honest_points[keep_pos])
    dropped = np.ascontiguousarray(honest_points[drop_pos])
    return retained, dropped


def data_subtraction(
    honest: Transcript,
    prepared,
    root: str | Path,
    *,
    segment: int,
    fraction: float,
    mode: str = "resample_retained",
    draw_seed: int = 0,
    retrain_forward: bool = False,
    overwrite: bool = False,
) -> Transcript:
    """Build a transcript whose segment `segment` was secretly trained on only (1-fraction) of it.

    Only the attacked checkpoint (and, with `retrain_forward`, its successors) is re-derived;
    everything else is copied from the honest run. With `retrain_forward=False` the successor
    segments are left as honest copies and labelled a construction artifact, exactly as the
    data-addition attack does (caveat C4).
    """
    from .. import trainer as trainer_mod

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    spec = prepared.spec
    m = spec.protocol.num_segments
    if not 1 <= segment <= m:
        raise ValueError(f"segment must be in [1, {m}], got {segment}")
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must be in [0, 1), got {fraction}")

    honest_points = prepared.partition.segments[segment - 1]
    retained, dropped = subtraction_drop(prepared, segment, fraction, draw_seed=draw_seed)

    dps = spec.datapoints_per_step
    if mode == "resample_retained":
        # Cycle the retained subset, in order, back up to the declared segment length k, so the
        # step count and batch size match the honest claim exactly (np.resize tiles row-major).
        consumed = np.resize(retained, honest_points.size) if retained.size else retained
        segment_steps = None  # consumed.size == k, so the derived step count is the declared one
    else:  # fewer_steps: proportionally fewer steps at the declared batch size
        consumed = retained
        if consumed.size == 0 or consumed.size % dps:
            raise ValueError(
                f"mode 'fewer_steps' needs the retained segment ({consumed.size} datapoints) to "
                f"divide into whole steps of {dps}; adjust the fraction or steps_per_segment "
                f"((1-fraction) x steps_per_segment must be a positive integer)"
            )
        segment_steps = None

    attacked = Transcript.create(
        root,
        spec_dict=honest.manifest["spec"],
        summary=honest.manifest["summary"],
        seed_info=honest.manifest["seed"],
        data_info=honest.manifest["data"],
        param_order=honest.param_order,
        provenance={
            "kind": "data_subtraction",
            "parents": [str(honest.root)],
            "segment": segment,
            "fraction": fraction,
            "mode": mode,
            "draw_seed": int(draw_seed),
            "n_declared_datapoints": int(honest_points.size),
            "n_retained_datapoints": int(retained.size),
            "n_dropped_datapoints": int(dropped.size),
            "retrain_forward": retrain_forward,
            "note": (
                f"segment {segment} claims {honest_points.size} datapoints but secretly trained "
                f"on {retained.size} ({fraction:.0%} dropped, {mode})"
            ),
        },
        exist_ok=overwrite,
    )
    for i in range(0, segment):
        attacked.copy_checkpoint_from(honest, src_index=i, dst_index=i,
                                      source=f"honest:ckpt_{i:03d}")

    last = m if retrain_forward else segment
    prepared_fresh = trainer_mod.prepare(spec)
    trainer = trainer_mod.Trainer(prepared_fresh).build(
        model_state=honest.load_model_state(segment - 1),
        optim_state=honest.load_optim_state(segment - 1),
    )
    trainer.run_segments(
        attacked,
        first_segment=segment,
        last_segment=last,
        segment_indices={segment: consumed},
        segment_steps={segment: segment_steps} if segment_steps else None,
        source_label=f"data_subtraction(-{fraction:.0%} {mode})",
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


def dropped_datapoints(attacked: Transcript, prepared) -> np.ndarray:
    """Test-only helper: the datapoint ids the attack secretly dropped. Reads provenance."""
    prov = attacked.provenance
    _, dropped = subtraction_drop(prepared, int(prov["segment"]), float(prov["fraction"]),
                                  draw_seed=int(prov.get("draw_seed", 0)))
    return dropped
