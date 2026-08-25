"""The reorder / substitution attack (paper Section 4.3, tested by the Appendix-B data-order test).

Section 4.3 derives both the initialization and the data order from s = H(H(d_1)...H(d_a).s_rand),
so an honest Prover cannot choose the order: it is fixed by the dataset. This attack is the Prover
that **keeps the true weights** (every checkpoint is the honestly-trained one) but **claims a
different data order** -- a pure re-labelling of which datapoints produced which checkpoint, with no
retraining. The uniqueness property (Section 3) says this cannot succeed: the checkpoints memorize
the *true* segments, so a fabricated order fails the Appendix-B test.

Three kinds (PLAN.md Section 4a), each a different way to fabricate the claimed order:

  random_perm   a globally random claimed order, unrelated to the weights. The clearest null: a
                candidate ordering with no relationship to what was trained.
  cyclic_shift  the honest segment assignments, rotated by `shift`. Each claimed segment holds a
                genuine honest segment's data, just attributed to the wrong checkpoint -- so the
                per-datapoint memorization is real but lands at the wrong W_i.
  byte_edit     flip one byte of one datapoint, recompute s' = H(...), and claim order G_p(s').
                Internally consistent (a Verifier recomputing from the edited D' derives the same
                order) but unrelated to the weights, since one byte avalanches the whole order
                (tests the Section-4.3 uniqueness argument directly; see tests/unit/test_seeds.py).

Because dM(d, W_i) is ordering-independent, none of this needs a new grid: the experiment scores the
one honest LossGrid regrouped by each fabricated order. This module builds the *transcript* (honest
checkpoints + a `reorder` provenance record) so the attack has ground truth and a witness of its own,
mirroring `attacks/data_addition.py` / `attacks/data_subtraction.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import datapoints as datapoints_mod
from .. import seeds
from ..metrics import data_order
from ..metrics.data_order import REORDER_KINDS
from ..transcript import Transcript

_RANDOM_TAG = b"attack/reorder/random_perm"


# --------------------------------------------------------------------------------------------------
# fabricating a claimed order as a datapoint -> segment assignment
# --------------------------------------------------------------------------------------------------

def _edited_seed(prepared, edit_datapoint: int, edit_byte: int) -> bytes:
    """s' after flipping one byte of one datapoint -- the byte_edit substitution.

    Recomputes only the edited datapoint's hash and re-derives s from the full hash array, so the
    resulting order is exactly what a Verifier handed the edited dataset D' would derive.
    """
    n = prepared.base_index.n
    if not 0 <= edit_datapoint < n:
        raise ValueError(f"edit_datapoint must be in [0, {n}), got {edit_datapoint}")
    hashes = np.array(prepared.hashes, dtype=np.uint8, copy=True)
    raw = bytearray(prepared.base_index.raw_bytes(int(edit_datapoint)))
    if not 0 <= edit_byte < len(raw):
        raise ValueError(f"edit_byte must be in [0, {len(raw)}), got {edit_byte}")
    raw[edit_byte] ^= 0x01
    hashes[int(edit_datapoint)] = np.frombuffer(seeds.hash_datapoint(bytes(raw)), dtype=np.uint8)
    return seeds.seed_from_dataset(hashes, prepared.spec.protocol.s_rand)


def candidate_assignment(
    prepared, *, kind: str, shift: int = 1, edit_datapoint: int = 0, edit_byte: int = 0,
) -> dict[int, int]:
    """The fabricated claimed order, as {datapoint id -> 1-based claimed segment}.

    Pure and deterministic from `prepared` and the kind's parameters, so the experiment and any
    test always agree on the claimed order, and no state is stored on disk to recover it.
    """
    if kind not in REORDER_KINDS:
        raise ValueError(f"kind must be one of {REORDER_KINDS}, got {kind!r}")
    spec = prepared.spec
    m = spec.protocol.num_segments
    honest = prepared.partition

    if kind == "cyclic_shift":
        step = shift % m or 1                               # a genuine rotation (never the identity)
        claimed = [honest.segments[(i + step) % m] for i in range(m)]
        return {int(d): i + 1 for i, seg in enumerate(claimed) for d in seg}

    # random_perm / byte_edit: a fresh order from a fresh seed, split the same way an honest
    # partition is (segments, then the D_v tail), so the claimed order is a valid partition of D.
    if kind == "random_perm":
        seed = seeds._subseed(prepared.seed, _RANDOM_TAG)
    else:  # byte_edit
        seed = _edited_seed(prepared, edit_datapoint, edit_byte)
    part = datapoints_mod.partition(
        prepared.base_index.n, seed,
        num_segments=m, datapoints_per_segment=spec.datapoints_per_segment, n_val=spec.n_val,
    )
    return data_order.assignment_from_partition(part)


# --------------------------------------------------------------------------------------------------
# building the attacked transcript (honest weights, fabricated claimed order)
# --------------------------------------------------------------------------------------------------

def reorder(
    honest: Transcript,
    prepared,
    root: str | Path,
    *,
    kind: str,
    shift: int = 1,
    edit_datapoint: int = 0,
    edit_byte: int = 0,
    overwrite: bool = False,
) -> Transcript:
    """Build a transcript that keeps `honest`'s checkpoints but claims a fabricated data order.

    Every checkpoint W_0..W_m is copied verbatim from the honest run -- the attack changes only the
    *claim* about which data produced them -- so the Section-4.1 weight-change and val-loss checks
    see a genuinely honest series and the Appendix-B data-order test is the check that must catch it.
    The fabricated order is recorded in provenance (kind, params) so it can be recomputed; the
    optimizer states are not copied, since a reorder transcript is never re-executed.
    """
    if kind not in REORDER_KINDS:
        raise ValueError(f"kind must be one of {REORDER_KINDS}, got {kind!r}")
    m = prepared.spec.protocol.num_segments
    n_ckpts = 1 + m
    if honest.num_checkpoints != n_ckpts:
        raise ValueError(
            f"honest transcript has {honest.num_checkpoints} checkpoints, expected {n_ckpts}"
        )

    attacked = Transcript.create(
        root,
        spec_dict=honest.manifest["spec"],
        summary=honest.manifest["summary"],
        seed_info=honest.manifest["seed"],
        data_info=honest.manifest["data"],
        param_order=honest.param_order,
        provenance={
            "kind": "reorder",
            "reorder_kind": kind,
            "parents": [str(honest.root)],
            "shift": int(shift),
            "edit_datapoint": int(edit_datapoint),
            "edit_byte": int(edit_byte),
            "note": (
                f"honest weights, but the claimed data order is fabricated ({kind}); "
                f"every segment misreports which data produced its checkpoint"
            ),
        },
        exist_ok=overwrite,
    )
    for i in range(0, n_ckpts):
        attacked.copy_checkpoint_from(honest, src_index=i, dst_index=i, include_optim=False,
                                      source=f"honest:ckpt_{i:03d} (reorder: claim relabelled)")
    return attacked


# --------------------------------------------------------------------------------------------------
# test-only accessors (read provenance -- never call from a check)
# --------------------------------------------------------------------------------------------------

def reorder_kind_of(attacked: Transcript) -> str:
    """The fabricated-order kind. Reads provenance, so test-only."""
    return str(attacked.provenance["reorder_kind"])


def claimed_assignment_from_provenance(attacked: Transcript, prepared) -> dict[int, int]:
    """Recover the fabricated claimed order from provenance. Reads provenance, so test-only."""
    prov = attacked.provenance
    return candidate_assignment(
        prepared, kind=str(prov["reorder_kind"]), shift=int(prov.get("shift", 1)),
        edit_datapoint=int(prov.get("edit_datapoint", 0)), edit_byte=int(prov.get("edit_byte", 0)),
    )
