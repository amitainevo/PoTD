"""The interpolation attack (paper Section 6, Figure 5).

Glue-ing is caught by the weight-change spike, so the natural refinement is to hide the jump: train
honestly for a while, then fabricate the remaining checkpoints by linearly interpolating toward
another run's weights,

    W_k = a_k * W_j^B + (1 - a_k) * W_i^A

for a schedule of coefficients rising to 1, so the reported final weights really are run B's. Each
consecutive pair is then a small step, the validation loss curve "perfectly overlaps" the honest
one (paper's words), and every Section 4.1 cheap check is satisfied.

What it cannot fake is memorization. An interpolated point on the segment between two models is not
a model that just trained on Pi_k, so dM(d in Pi_k, W_k) does not peak where it should -- the
diagonal disappears (Figure 5, right, where every interpolated checkpoint is marked magenta).

The optimizer state is interpolated with the same coefficient. That is deliberately generous to the
attacker: without it the transcript would not be re-executable at all and would fail Appendix A
step 6 for a trivial bookkeeping reason rather than on the merits.
"""

from __future__ import annotations

from pathlib import Path

import torch

from ..transcript import Transcript


def _lerp_state(sd_a: dict, sd_b: dict, alpha: float) -> dict:
    """(1-alpha)*A + alpha*B for every float tensor; non-float entries come from A."""
    out = {}
    for key, va in sd_a.items():
        vb = sd_b.get(key)
        if torch.is_tensor(va) and torch.is_tensor(vb) and va.is_floating_point() \
                and va.shape == vb.shape:
            out[key] = (1.0 - alpha) * va.to(torch.float32) + alpha * vb.to(torch.float32)
            out[key] = out[key].to(va.dtype)
        else:
            out[key] = va
    return out


def _lerp_optimizer(opt_a: dict, opt_b: dict, alpha: float) -> dict:
    """Interpolate Adam moments; keep A's param_groups and step counters."""
    out = {"param_groups": opt_a.get("param_groups"), "state": {}}
    state_a = opt_a.get("state", {})
    state_b = opt_b.get("state", {})
    for pid, sa in state_a.items():
        sb = state_b.get(pid, {})
        merged = {}
        for key, va in sa.items():
            vb = sb.get(key)
            if torch.is_tensor(va) and torch.is_tensor(vb) and va.is_floating_point() \
                    and va.shape == vb.shape:
                merged[key] = (1.0 - alpha) * va.to(torch.float32) + alpha * vb.to(torch.float32)
                merged[key] = merged[key].to(va.dtype)
            else:
                merged[key] = va
        out["state"][pid] = merged
    return out


def linear_schedule(branch_after: int, m: int) -> list[float]:
    """Coefficients for checkpoints branch_after+1 .. m, evenly spaced and ending at exactly 1.

    Ending at 1 matters: the transcript must claim run B's final weights, or the attack achieves
    nothing (the Prover is trying to pass off *those* weights as the product of D).
    """
    span = m - branch_after
    if span <= 0:
        raise ValueError(f"branch_after={branch_after} leaves no checkpoints to fabricate")
    return [(k + 1) / span for k in range(span)]


def interpolate(
    a: Transcript,
    b: Transcript,
    root: str | Path,
    *,
    branch_after: int,
    b_target: int | None = None,
    schedule: list[float] | None = None,
    overwrite: bool = False,
) -> Transcript:
    """Build a transcript that trains honestly to `branch_after`, then interpolates to B."""
    m = a.num_segments
    if not 0 <= branch_after < m:
        raise ValueError(f"branch_after must be in [0, {m}), got {branch_after}")
    if a.param_order != b.param_order:
        raise ValueError("runs A and B have different parameter layouts; cannot interpolate")
    b_target = b.num_segments if b_target is None else b_target
    coefficients = schedule or linear_schedule(branch_after, m)
    if len(coefficients) != m - branch_after:
        raise ValueError(
            f"schedule has {len(coefficients)} coefficients, need {m - branch_after}"
        )
    if coefficients[-1] != 1.0:
        raise ValueError("the last coefficient must be exactly 1.0 so W_m equals run B's target")

    attacked = Transcript.create(
        root,
        spec_dict=a.manifest["spec"],
        summary=a.manifest["summary"],
        seed_info=a.manifest["seed"],
        data_info=a.manifest["data"],
        param_order=a.param_order,
        provenance={
            "kind": "interpolation",
            "parents": [str(a.root), str(b.root)],
            "branch_after": branch_after,
            "b_target": b_target,
            "schedule": coefficients,
            "interpolated_checkpoints": list(range(branch_after + 1, m + 1)),
            "note": (
                f"W_0..W_{branch_after} from A; W_{branch_after + 1}..W_{m} are "
                f"a*W_{b_target}^B + (1-a)*W_{branch_after}^A for a = "
                f"{[round(c, 4) for c in coefficients]}"
            ),
        },
        exist_ok=overwrite,
    )
    for i in range(0, branch_after + 1):
        attacked.copy_checkpoint_from(a, src_index=i, dst_index=i, source=f"A:ckpt_{i:03d}")

    anchor_model = a.load_model_state(branch_after)
    target_model = b.load_model_state(b_target)
    anchor_optim = a.load_optim_state(branch_after) if a.has_optim_state(branch_after) else None
    target_optim = b.load_optim_state(b_target) if b.has_optim_state(b_target) else None

    for offset, coeff in enumerate(coefficients):
        dst = branch_after + 1 + offset
        model_state = _lerp_state(anchor_model, target_model, coeff)
        optim_state = None
        if anchor_optim is not None and target_optim is not None:
            optim_state = _lerp_optimizer(anchor_optim, target_optim, coeff)
        attacked.add_checkpoint(
            dst,
            step=a.record(dst).step,
            segment=dst,
            model_state=model_state,
            optim_state=optim_state,
            metrics={"interpolation_coefficient": coeff},
            source=f"interp(a={coeff:.4f}, A:ckpt_{branch_after:03d}, B:ckpt_{b_target:03d})",
        )
    return attacked


def interpolated_segments(attacked: Transcript) -> list[int]:
    """Test-only helper: reads provenance, so never call it from a check."""
    return [int(s) for s in attacked.provenance["interpolated_checkpoints"]]
