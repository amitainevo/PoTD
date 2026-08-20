"""The glue-ing attack (paper Section 6, Figure 4).

The Prover has two training runs and stitches them together, presenting

    (W_0^A, ..., W_i^A, W_j^B, ..., W_final^B)

as a single transcript, "where j >> 0". This conceals whatever training happened between the two
runs -- run B has its own initialization and its own data history, none of which is declared.

Note on j: for the spliced transcript to still have m segments, run B must contribute exactly
m - i checkpoints, so j = i + 1. "j >> 0" is then a statement about *where in B's training* those
checkpoints come from (deep into it -- checkpoint 10 of 18 in the paper's figure), not about a
gap in the index. `b_start` is configurable so the misaligned variant can be tested too.

What makes this an attack rather than a copy: run B is an independent run with a different
Prover-chosen s_rand, hence a different seed s, a different W_0 = G_r(s), and a different data
order S = G_p(s). The glued transcript claims run A's dataset commitment and data order.
"""

from __future__ import annotations

from pathlib import Path

from ..transcript import Transcript


def glue(
    a: Transcript,
    b: Transcript,
    root: str | Path,
    *,
    glue_after: int,
    b_start: int | None = None,
    overwrite: bool = False,
) -> Transcript:
    """Build a glued transcript: A's checkpoints up to `glue_after`, then B's from `b_start`.

    The result claims everything about run A -- spec, seed, dataset commitment, param order --
    because that is the transcript being passed off as honest.
    """
    m = a.num_segments
    if not 0 <= glue_after < m:
        raise ValueError(f"glue_after must be in [0, {m}), got {glue_after}")
    b_start = glue_after + 1 if b_start is None else b_start
    n_from_b = m - glue_after
    if b_start + n_from_b - 1 > b.num_segments:
        raise ValueError(
            f"run B has {b.num_segments} segments; cannot take {n_from_b} checkpoints "
            f"starting at {b_start}"
        )
    if a.param_order != b.param_order:
        raise ValueError("runs A and B have different parameter layouts; cannot glue")

    glued = Transcript.create(
        root,
        # The claim is run A's, verbatim.
        spec_dict=a.manifest["spec"],
        summary=a.manifest["summary"],
        seed_info=a.manifest["seed"],
        data_info=a.manifest["data"],
        param_order=a.param_order,
        # The truth, for our bookkeeping only. No check may read this.
        provenance={
            "kind": "glue",
            "parents": [str(a.root), str(b.root)],
            "glue_after": glue_after,
            "b_start": b_start,
            "checkpoints_from_b": list(range(glue_after + 1, m + 1)),
            "note": (
                f"W_0..W_{glue_after} from A; W_{glue_after + 1}..W_{m} are B's "
                f"ckpt_{b_start:03d}..ckpt_{b_start + n_from_b - 1:03d}"
            ),
        },
        exist_ok=overwrite,
    )

    for i in range(0, glue_after + 1):
        glued.copy_checkpoint_from(a, src_index=i, dst_index=i,
                                   source=f"A:ckpt_{i:03d}")
    for offset in range(n_from_b):
        dst = glue_after + 1 + offset
        src = b_start + offset
        # Renumber to keep the claimed step count and segment index consistent with run A's
        # declared schedule; a Prover would not publish B's step numbering.
        glued.copy_checkpoint_from(
            b, src_index=src, dst_index=dst,
            step=a.record(dst).step if dst <= a.num_segments else None,
            segment=dst,
            source=f"B:ckpt_{src:03d}",
        )
    return glued


def glue_point_segment(glued: Transcript) -> int:
    """The segment that straddles the splice, i.e. the one whose weights are inconsistent.

    Test-only helper: it reads provenance, so it must never be called from a check.
    """
    return int(glued.provenance["glue_after"]) + 1
