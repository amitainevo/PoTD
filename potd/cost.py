"""Appendix A.1 -- the Verifier's compute, measured and expressed as a fraction of training.

The paper's headline for the combined protocol is a cost: a Verifier decides whether a transcript
is honest for "~1.3% of the training compute". That number is an accounting result, not an assumed
constant, so this module *counts* what the Verifier actually does -- forward passes for the
memorization grid and the validation-loss trajectory, gradient steps for the retraining of the
flagged segments Q -- and divides by what the Prover spent training.

Everything is in one unit: FLOPs, via the model's own per-token FLOP count (the PaLM 6N + 12LHQT
figure `estimate_mfu` already uses, now exposed as `adapter.flops_per_token()`). A training step is
forward+backward; a forward-only (inference) pass is exactly 1/3 of that under the same formula, so
the Verifier's cheap tests are weighed at 1/3 and its retraining at full cost.

This module is deliberately model-free: the caller passes `train_flops_per_token`, obtained from the
adapter it already built to check W_0 = G_r(s). Nothing here imports a model, per the modularity
contract (docs/PROGRESS.md).

Note: this is a *measurement* of our own runs, not a change to any defense, and it makes no claim
that the measured percentage matches the paper's 1.3% -- at test scale alpha = 1.0, so the Verifier
computes losses on every datapoint and the fraction is far larger. The percentage reported is the
actual compute this Verifier demanded on this transcript. (For reference only, the paper's analytic
form is 4*alpha/3 + |Q|/m; it is not computed or asserted here.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .constants import INFERENCE_FLOP_FRACTION

# The protocol-step labels the ledger buckets cost under, matching Appendix A's numbering.
STEP_MEMORIZATION = "4a"        # inference: the memorization grid (also feeds 4c, no extra passes)
STEP_DATA_ORDER = "4b"          # inference: App-B ordering test (its own alpha-sample-of-D grid)
STEP_VAL_LOSS = "4d"            # inference: the validation-loss trajectory
STEP_DISPLACEMENT = "4e"        # weight norms only -- no forward pass, no FLOPs counted
STEP_RETRAINING = "6"           # training: re-execute each segment in Q


@dataclass
class ComputeLedger:
    """Counts the Verifier's work and reports it as a percentage of the Prover's training.

    Costs are accumulated per protocol step in *datapoint-passes* (one pass = one datapoint of
    `block_size` tokens through the model once), separated into inference (forward-only) and
    training (forward+backward) so each is weighed at its own FLOP rate.
    """

    train_flops_per_token: int
    block_size: int
    infer_fraction: float = INFERENCE_FLOP_FRACTION
    hash_count: int = 0
    prover_train_tokens: int = 0
    inference_passes: dict[str, int] = field(default_factory=dict)
    training_passes: dict[str, int] = field(default_factory=dict)

    # -- accumulation -----------------------------------------------------------------
    def add_hashes(self, n: int) -> None:
        """Datapoints hashed to recompute s (Appendix A step 2). Counted, not costed in FLOPs."""
        self.hash_count += int(n)

    def add_inference(self, step: str, datapoints: int, *, checkpoints: int = 1) -> None:
        """`datapoints` forward passes at each of `checkpoints` weights -- the actual grid shape."""
        self.inference_passes[step] = (
            self.inference_passes.get(step, 0) + int(datapoints) * int(checkpoints)
        )

    def add_training(self, step: str, datapoints: int) -> None:
        """`datapoints` forward+backward passes (a retrained segment's gradient steps x batch)."""
        self.training_passes[step] = self.training_passes.get(step, 0) + int(datapoints)

    def set_prover_tokens(self, total_tokens: int) -> None:
        """The Prover's whole training run, in tokens (from the transcript's spec/manifest)."""
        self.prover_train_tokens = int(total_tokens)

    # -- rates ------------------------------------------------------------------------
    @property
    def infer_flops_per_token(self) -> float:
        return self.train_flops_per_token * self.infer_fraction

    def _inference_flops(self, step: str) -> float:
        return self.inference_passes.get(step, 0) * self.block_size * self.infer_flops_per_token

    def _training_flops(self, step: str) -> float:
        return self.training_passes.get(step, 0) * self.block_size * self.train_flops_per_token

    # -- totals -----------------------------------------------------------------------
    @property
    def steps(self) -> list[str]:
        return sorted(set(self.inference_passes) | set(self.training_passes))

    @property
    def verifier_flops(self) -> float:
        return sum(self._inference_flops(s) + self._training_flops(s) for s in self.steps)

    @property
    def prover_flops(self) -> float:
        return self.prover_train_tokens * self.train_flops_per_token

    @property
    def verifier_pct(self) -> float:
        """Verifier FLOPs as a percentage of the Prover's training FLOPs -- the headline number."""
        return 100.0 * self.verifier_flops / self.prover_flops if self.prover_flops else float("nan")

    # -- reporting --------------------------------------------------------------------
    def step_rows(self) -> list[dict]:
        """One row per protocol step plus a TOTAL row: passes, FLOPs, and % of training."""
        prover = self.prover_flops
        rows: list[dict] = []
        for step in self.steps:
            inf = self._inference_flops(step)
            trn = self._training_flops(step)
            flops = inf + trn
            rows.append({
                "step": step,
                "inference_passes": self.inference_passes.get(step, 0),
                "training_passes": self.training_passes.get(step, 0),
                "flops": flops,
                "pct_of_training": 100.0 * flops / prover if prover else float("nan"),
            })
        rows.append({
            "step": "TOTAL",
            "inference_passes": sum(self.inference_passes.values()),
            "training_passes": sum(self.training_passes.values()),
            "flops": self.verifier_flops,
            "pct_of_training": self.verifier_pct,
        })
        return rows

    def summary(self) -> dict:
        return {
            "train_flops_per_token": self.train_flops_per_token,
            "infer_flops_per_token": self.infer_flops_per_token,
            "block_size": self.block_size,
            "hash_count": self.hash_count,
            "prover_train_tokens": self.prover_train_tokens,
            "prover_flops": self.prover_flops,
            "verifier_flops": self.verifier_flops,
            "verifier_pct_of_training": self.verifier_pct,
            "per_step_flops": {r["step"]: r["flops"] for r in self.step_rows()},
        }
