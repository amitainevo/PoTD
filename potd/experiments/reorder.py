"""Phase 4a: the Appendix-B data-order test against the reorder / substitution attack (Section 4.3).

Section 4.3 ties the data order to s = H(H(d_1)...H(d_a).s_rand). The reorder attack keeps the true,
honestly-trained weights but claims a *different* order (a re-labelling, no retraining). Because the
checkpoints memorize the true segments, a fabricated claimed order fails the Appendix-B test:

    z_i = median_{d in D} dM(d, W_i);   t_i = #{ d in claimed segment i : dM(d, W_i) > z_i }

For the true order t_i/n_t is decisively above 1/2 (the segment's own points just memorized), so the
one-sided binomial test is significant and the segment is *not* flagged; for a fabricated order
t_i/n_t sits at 1/2 (Binomial(n_t, 0.5)) and the segment is flagged. dM is ordering-independent, so
the whole sweep runs on **one** honest LossGrid regrouped by each candidate order -- no retraining.

The reorder attack keeps the honest weights, so the Section-4.1 weight-change and val-loss checks
are computed here only for context: they see an honest series and (correctly) catch nothing, which
is the false-negative half of the accounting. The data-order test is the detector §4.3 introduces.

Tables produced:

  data_order.csv        per (ordering, n_t, checkpoint) the App-B t/n_t and binomial p-value, plus a
                        pooled row per (ordering, n_t) -- the figure source and the headline
  checks.csv            every check result (data_order + the Section-4.1 cheap checks for context)
  confusion*.csv        false negatives *and* false positives per check
  union_detection.csv   the protocol-level verdict per ordering

Thresholds for the cheap checks are calibrated on a held-out honest run B, exactly as in phases
1b/2/3, so the honest baseline's false-positive count is measured out of sample.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import constants
from .. import checks as checks_mod
from .. import evaluation
from .. import paths
from .. import trainer as trainer_mod
from ..attacks import reorder as attack_mod
from ..metrics import data_order
from ..metrics import memorization as mem
from ..transcript import Transcript

from ..constants import HOLDOUT_RUN as HOLDOUT
from ..constants import HONEST_RUN as HONEST


@dataclass(frozen=True)
class ReorderConfig:
    """One attack arm: a way of fabricating the claimed order."""

    kind: str
    shift: int = 1
    edit_datapoint: int = 0
    edit_byte: int = 0

    @property
    def label(self) -> str:
        return self.kind


def default_configs(kinds=data_order.REORDER_KINDS, *, shift: int = 1) -> list[ReorderConfig]:
    return [ReorderConfig(kind=k, shift=shift) for k in kinds]


def _honest(spec, root, *, reuse: bool, note: str) -> Transcript:
    if reuse and (Path(root) / paths.MANIFEST_FILE).exists():
        return Transcript.load(root)
    return trainer_mod.train_honest(spec, root, overwrite=True, provenance_note=note)


def run(
    spec,
    workdir: str | Path,
    *,
    kinds: tuple[str, ...] = data_order.REORDER_KINDS,
    shift: int = 1,
    alpha: float | None = None,
    n_t: int | None = None,
    n_t_sweep: tuple[int, ...] = data_order.N_T_SWEEP,
    alpha_level: float = data_order.ORDER_TEST_ALPHA,
    z_threshold: float = constants.Z_THRESHOLD,
    calibrate_on_holdout: bool = True,
    threshold_margin: float = constants.THRESHOLD_MARGIN,
    threshold_floor: float = constants.Z_FLOOR,
    s_rand_holdout: int = 1,
    window: int = constants.OUTLIER_WINDOW,
    reuse: bool = False,
) -> dict:
    workdir = Path(workdir)
    m = spec.protocol.num_segments
    alpha = spec.protocol.alpha if alpha is None else alpha
    # the flagging n_t: the config's Verifier knob wins, else the argument, else all points
    n_t = spec.protocol.n_t if n_t is None else n_t

    honest = _honest(spec, workdir / HONEST, reuse=reuse, note="phase-4a honest baseline")
    prepared = trainer_mod.prepare(spec)

    # -- held-out honest run B: cheap-check threshold reference only, never scored ----------
    thresholds: float | dict[str, float] = z_threshold
    monotonicity_tolerance = None
    holdout = None
    if calibrate_on_holdout:
        spec_b = dataclasses.replace(
            spec, run_id=HOLDOUT,
            protocol=dataclasses.replace(spec.protocol, s_rand=s_rand_holdout),
        ).validate()
        holdout = _honest(spec_b, workdir / HOLDOUT, reuse=reuse,
                          note="phase-4a held-out honest run (threshold calibration only)")
        prepared_b = trainer_mod.prepare(spec_b)
        reference, reference_raw = checks_mod.cheap_checks(
            holdout, prepared_b, z_threshold=float("inf"), window=window
        )
        thresholds = checks_mod.calibrate_thresholds(
            reference, margin=threshold_margin, floor=threshold_floor
        )
        monotonicity_tolerance = checks_mod.calibrate_monotonicity_tolerance(
            reference_raw["val_loss"], spec_b, margin=threshold_margin
        )

    # -- the one honest grid, regrouped by every candidate ordering ------------------------
    honest_grid = mem.evaluate(honest, prepared, alpha=alpha)
    honest_assignment = data_order.assignment_from_partition(prepared.partition)

    tables: dict[str, list[dict]] = {"data_order": [], "checks": []}
    collected: dict[str, list] = {}
    labelled: dict[str, tuple] = {}
    verdicts: dict[str, dict] = {}

    def _score(label: str, kind: str, transcript: Transcript, assignment: dict[int, int]) -> None:
        # the data-order test: one row set per requested n_t (the sweep, plus full = None)
        for requested in list(n_t_sweep) + [None]:
            for row in data_order.order_statistic_rows(honest_grid, assignment, n_t=requested):
                tables["data_order"].append({
                    "ordering": label, "kind": kind,
                    "n_t_requested": (int(requested) if requested is not None else 0), **row,
                })
        results = list(checks_mod.data_order_check(
            honest_grid, assignment, alpha_level=alpha_level, n_t=n_t))
        # the Section-4.1 cheap checks, for context: they see the honest weights and should be blind
        cheap, _raw = checks_mod.cheap_checks(
            transcript, prepared, z_threshold=thresholds, window=window,
            monotonicity_tolerance=monotonicity_tolerance,
        )
        results.extend(cheap)
        collected[label] = results
        labelled[label] = (results, evaluation.ground_truth(transcript, m))
        for row in checks_mod.summarize(results):
            tables["checks"].append({"config": label, "kind": kind, **row})
        flagged = {r.segment for r in results if r.flagged and r.segment is not None}
        verdicts[label] = {
            "flagged_by": sorted({r.name for r in results if r.flagged}),
            "detected_segments": sorted(s for s in flagged if s is not None),
            "rejected": bool(flagged),
        }

    # honest control: the true order (out-of-sample false-positive control)
    _score(HONEST, "honest", honest, honest_assignment)

    # each attack arm: an attacked transcript (honest weights, fabricated order) + its claimed order
    for cfg in default_configs(kinds, shift=shift):
        attacked = attack_mod.reorder(
            honest, prepared, workdir / cfg.label, kind=cfg.kind, shift=cfg.shift,
            edit_datapoint=cfg.edit_datapoint, edit_byte=cfg.edit_byte, overwrite=True,
        )
        assignment = attack_mod.candidate_assignment(
            prepared, kind=cfg.kind, shift=cfg.shift,
            edit_datapoint=cfg.edit_datapoint, edit_byte=cfg.edit_byte,
        )
        _score(cfg.label, cfg.kind, attacked, assignment)

    # -- detection accounting: false negatives and false positives --------------------------
    conf_rows, conf_agg = evaluation.confusion_table(labelled)
    tables["confusion"] = conf_rows
    tables["confusion_aggregate"] = conf_agg
    tables["union_detection"] = evaluation.union_detection(labelled)

    summary = {
        "spec": spec.summary(),
        "kinds": list(kinds),
        "shift": shift,
        "alpha": alpha,
        "n_t_flag": n_t,
        "n_t_sweep": list(n_t_sweep),
        "alpha_level": alpha_level,
        "order_test_c": spec.protocol.order_test_c,
        "num_segments": m,
        "window": window,
        "z_thresholds_used": thresholds,
        "calibrated_on_holdout": calibrate_on_holdout,
        "monotonicity_tolerance": monotonicity_tolerance,
        "holdout_transcript": str(holdout.root) if holdout is not None else None,
        "epsilon": None,  # no re-execution in 4a: the data-order test is inference-only
        "verdicts": verdicts,
    }
    return {"tables": tables, "summary": summary, "honest": honest, "grid": honest_grid}


# -- accessors used by the claim tests ---------------------------------------------------

def order_rows(tables: dict, ordering: str, *, pooled: bool, n_t_requested: int = 0) -> list[dict]:
    """The data_order rows for one ordering: the per-checkpoint set (pooled=False) or the pooled
    row (pooled=True), at the requested n_t (0 = the full-n_t rows)."""
    return [r for r in tables["data_order"]
            if r["ordering"] == ordering and bool(r["pooled"]) is pooled
            and int(r["n_t_requested"]) == n_t_requested]


def pooled_p_value(tables: dict, ordering: str, *, n_t_requested: int = 0) -> float:
    rows = order_rows(tables, ordering, pooled=True, n_t_requested=n_t_requested)
    if not rows:
        raise KeyError(f"no pooled data_order row for {ordering} at n_t={n_t_requested}")
    return float(rows[0]["p_value"])


def mean_t_over_nt(tables: dict, ordering: str, *, n_t_requested: int = 0) -> float:
    rows = order_rows(tables, ordering, pooled=False, n_t_requested=n_t_requested)
    return float(np.mean([r["t_over_nt"] for r in rows])) if rows else float("nan")
