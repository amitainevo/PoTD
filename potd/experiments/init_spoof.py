"""Phase 4b: Appendix-A step 3 (initialization check) against the init-spoofing attack (Section 4.3).

Section 4.3 pins W_0 = G_r(s); the Verifier recomputes G_r(s) from the claimed dataset seed and
rejects any transcript whose claimed W_0 differs (`checks.init_check`). This runner trains one honest
run A, builds the spoofing arms (`attacks/fake_init.py`) -- a perturbation sweep and a foreign init --
runs the init check on each, and reports detection with false negatives *and* false positives.

Unlike the earlier phases there is no calibration and no re-execution: the check is an exact
comparison, so step 3 rejects a spoof before the expensive retraining step (Appendix A step 6). That
matches the paper's attribution of the fake-init attack to step 3, and is why the summary carries
`epsilon = None`.

Tables produced:

  init_deviation.csv    per arm: the deviation ||W_0 - G_r(s)|| (max_abs and L2), delta, whether the
                        check caught it -- the figure source and the headline
  checks.csv            every init_match CheckResult (one per segment; the whole-transcript verdict)
  confusion*.csv        false negatives *and* false positives
  union_detection.csv   the protocol-level verdict per arm
"""

from __future__ import annotations

from pathlib import Path

from .. import checks as checks_mod
from .. import constants
from .. import evaluation
from .. import paths
from .. import trainer as trainer_mod
from ..attacks import fake_init as attack_mod
from ..transcript import Transcript

from ..constants import HONEST_RUN as HONEST


def _honest(spec, root, *, reuse: bool, note: str) -> Transcript:
    if reuse and (Path(root) / paths.MANIFEST_FILE).exists():
        return Transcript.load(root)
    return trainer_mod.train_honest(spec, root, overwrite=True, provenance_note=note)


def run(
    spec,
    workdir: str | Path,
    *,
    kinds: tuple[str, ...] = constants.INIT_SPOOF_KINDS,
    deltas: tuple[float, ...] = constants.INIT_PERTURBATION_DELTAS,
    foreign_s_rand: int = constants.DEFAULT_FOREIGN_S_RAND,
    atol: float = constants.INIT_ATOL,
    reuse: bool = False,
) -> dict:
    workdir = Path(workdir)
    m = spec.protocol.num_segments

    honest = _honest(spec, workdir / HONEST, reuse=reuse, note="phase-4b honest baseline")
    prepared = trainer_mod.prepare(spec)

    tables: dict[str, list[dict]] = {"init_deviation": [], "checks": []}
    labelled: dict[str, tuple] = {}
    verdicts: dict[str, dict] = {}

    def _score(label: str, kind: str, transcript: Transcript, *, delta: float) -> None:
        results = list(checks_mod.init_check(prepared, transcript, num_segments=m, atol=atol))
        labelled[label] = (results, evaluation.ground_truth(transcript, m))
        r0 = results[0]
        detected = bool(r0.flagged)
        tables["init_deviation"].append({
            "config": label, "kind": kind, "delta": float(delta),
            "max_abs_diff": float(r0.detail["max_abs_diff"]),
            "l2_distance": float(r0.detail["l2_distance"]),
            "atol": float(atol), "detected": detected,
        })
        for row in checks_mod.summarize(results):
            tables["checks"].append({"config": label, "kind": kind, **row})
        flagged = sorted({r.segment for r in results if r.flagged and r.segment is not None})
        verdicts[label] = {
            "flagged_by": sorted({r.name for r in results if r.flagged}),
            "detected_segments": flagged,
            "rejected": bool(flagged),
            "max_abs_diff": float(r0.detail["max_abs_diff"]),
        }

    # honest control: the true W_0 = G_r(s) (out-of-sample false-positive control)
    _score(HONEST, "honest", honest, delta=0.0)

    # perturbed arms: G_r(s) + delta * noise, swept to bracket the comparison tolerance
    if "perturbed" in kinds:
        for delta in deltas:
            attacked = attack_mod.fake_init(
                honest, prepared, workdir / f"perturbed-{delta:.0e}",
                kind="perturbed", delta=float(delta), overwrite=True,
            )
            _score(f"perturbed-{delta:.0e}", "perturbed", attacked, delta=float(delta))

    # foreign init: another run's W_0 (a different s_rand on the same D) -- wholesale wrong
    if "foreign_init" in kinds:
        attacked = attack_mod.fake_init(
            honest, prepared, workdir / "foreign_init",
            kind="foreign_init", foreign_s_rand=foreign_s_rand, overwrite=True,
        )
        _score("foreign_init", "foreign_init", attacked, delta=float("nan"))

    # -- detection accounting: false negatives and false positives --------------------------
    conf_rows, conf_agg = evaluation.confusion_table(labelled)
    tables["confusion"] = conf_rows
    tables["confusion_aggregate"] = conf_agg
    tables["union_detection"] = evaluation.union_detection(labelled)

    caught = sorted(row["delta"] for row in tables["init_deviation"]
                    if row["kind"] == "perturbed" and row["detected"])
    smallest_delta_caught = float(caught[0]) if caught else None

    summary = {
        "spec": spec.summary(),
        "kinds": list(kinds),
        "deltas": [float(d) for d in deltas],
        "foreign_s_rand": int(foreign_s_rand),
        "atol": float(atol),
        "num_segments": m,
        "smallest_delta_caught": smallest_delta_caught,
        "epsilon": None,  # no re-execution: step 3 rejects before the retraining step
        "verdicts": verdicts,
        "honest_transcript": str(honest.root),
    }
    return {"tables": tables, "summary": summary, "honest": honest}


# -- accessors used by the claim tests ---------------------------------------------------

def deviation_row(tables: dict, config: str) -> dict:
    for r in tables["init_deviation"]:
        if r["config"] == config:
            return r
    raise KeyError(f"no init_deviation row for {config!r}")


def perturbed_rows(tables: dict) -> list[dict]:
    """The perturbed sweep rows, ascending in delta."""
    return sorted((r for r in tables["init_deviation"] if r["kind"] == "perturbed"),
                  key=lambda r: r["delta"])
