"""Paper claims for phase 5: the Appendix A combined protocol (potd/verify.py) + A.1 cost.

The verifier runs on its OWN transcripts (a self-contained honest run A, a held-out B, and one glue
attack it builds itself) -- it does not reuse or re-run any phase-1/2/3 output. Each test asserts a
qualitative direction, never a figure value, and the cost claim makes no comparison to the paper's
1.3% (at test scale alpha = 1.0, so the measured fraction is far larger; the number is reported as
the actual compute the Verifier demanded).

C17/C18/C22 cover accept + glue-reject and the A.1 cost ledger on the self-contained demo; C19-C21
build one attack transcript each (interpolation / subtraction / addition) and assert the Appendix-A
step the paper credits with catching it fires; C23 pins step 4b (the Appendix-B data-order test),
now wired live into the orchestrator, on the demo's honest and glued transcripts.
"""

from __future__ import annotations

import dataclasses

import pytest

from potd import constants, paths
from potd import spec as spec_mod
from potd import trainer as trainer_mod
from potd import verify as verify_mod
from potd.attacks import data_addition, data_subtraction, interpolate
from potd.experiments import verify as vexp

pytestmark = pytest.mark.slow

CONFIG = paths.experiment_config("verify-test")


@pytest.fixture(scope="module")
def demo(tmp_path_factory, corpus_available):
    if not corpus_available:
        pytest.skip("shakespeare corpus missing -- run data/shakespeare/prepare.py")
    spec = spec_mod.load(CONFIG)
    workdir = tmp_path_factory.mktemp("phase5")
    return vexp.run(spec, workdir, epsilon_replicates=1)


def _reverify(attacked, demo, *, prepared, sigma=None):
    """Run the same Verifier the demo ran (same held-out thresholds, epsilon, alpha/beta/p) on a
    freshly built attack transcript. Reuses the demo's calibrated numbers so C19-C21 measure the
    Verifier, not a re-calibration."""
    s = demo["summary"]
    return verify_mod.verify(
        attacked,
        thresholds=s["thresholds_used"], epsilon=s["epsilon"], prepared=prepared,
        alpha=s["alpha"], beta=s["beta"], p=s["p"],
        sigma=s["sigma"] if sigma is None else sigma, replicates=(0,),
    )


def _fired(rep):
    """The (segment, check) pairs the Verifier rejected on."""
    return {(r["segment"], r["check"]) for r in rep.reason}


# -- C17 --------------------------------------------------------------------------------

def test_c17_honest_transcript_accepted(demo):
    """Appendix A step 7: an honestly produced transcript passes every check and is accepted."""
    rep = demo["reports"][constants.HONEST_RUN]
    assert rep.final_weights_ok and rep.init_ok
    assert rep.verdict == "accept", f"honest run rejected; reason = {rep.reason}"
    assert not any(r.flagged for r in rep.results), \
        f"honest run had flagged segments: {[(r.name, r.segment) for r in rep.results if r.flagged]}"


# -- C18 --------------------------------------------------------------------------------

def test_c18_glued_transcript_rejected_with_pol_reason(demo):
    """Figure 4: glue-ing is caught by the weight-change spike / memorization break (and step 6).

    The Verifier does not know it is glued (it never reads provenance); it rejects because a check
    fired. We only assert the *reason* is one of the steps the paper attributes glue detection to.
    """
    rep = demo["reports"][constants.GLUED_RUN]
    assert rep.verdict == "reject"
    fired = {r["check"] for r in rep.reason}
    assert fired & {"weight_displacement", "memorization_diagonal", "segment_retraining"}, \
        f"glue rejected for an unexpected reason: {fired}"


def test_union_detection_matches_ground_truth(demo):
    """The evaluation harness (which may read provenance) agrees with the verdicts."""
    ud = {row["config"]: row for row in demo["tables"]["union_detection"]}
    assert ud[constants.GLUED_RUN]["rejected"] is True
    assert ud[constants.HONEST_RUN]["rejected"] is False
    assert ud[constants.HONEST_RUN]["n_false_positives"] == 0


# -- C22 --------------------------------------------------------------------------------

def test_c22_cost_accounting_present_and_consistent(demo):
    """Appendix A.1: the Verifier's compute is measured, broken down by step, and reported as a %.

    No comparison to 1.3% -- only internal consistency (per-step FLOPs sum to the total) and that
    step 4b, now wired live, is charged for its own grid rather than skipped.
    """
    for cfg in (constants.HONEST_RUN, constants.GLUED_RUN):
        cost = demo["reports"][cfg].cost
        rows = {r["step"]: r for r in cost.step_rows()}
        assert "TOTAL" in rows
        step_flops = sum(rows[s]["flops"] for s in rows if s != "TOTAL")
        assert rows["TOTAL"]["flops"] == pytest.approx(step_flops)
        assert cost.verifier_flops > 0 and cost.prover_flops > 0 and cost.verifier_pct > 0
        assert cost.hash_count > 0
        # 4b is now a live inference step -- it must be charged its own forward passes.
        assert cost.inference_passes.get("4b", 0) > 0
    assert demo["summary"]["steps_skipped"] == []


def test_rejected_run_pays_more_for_retraining(demo):
    """|Q| is larger for the rejected transcript, so its step-6 (retraining) cost is higher --

    the concrete face of Appendix A.1's assumption that verification stays cheap only when |Q| << m.
    (At test scale alpha = 1.0, so the memorization sweep, not retraining, is the largest single
    term; what step 6 shows is that a flagged transcript costs strictly more to verify.)
    """
    honest = demo["reports"][constants.HONEST_RUN]
    glued = demo["reports"][constants.GLUED_RUN]
    assert len(glued.Q) > len(honest.Q)
    assert glued.cost.training_passes.get("6", 0) > honest.cost.training_passes.get("6", 0)


# -- C23 --------------------------------------------------------------------------------

def test_c23_data_order_step_runs_and_is_faithful(demo):
    """C23 / Appendix B (step 4b): the wired-in data-order test accepts the honest order and
    independently flags the glued tail.

    The honest transcript claims its own order, so every segment's points memorise at their closing
    checkpoint and none is flagged (0 false positives -- the phase-4a honest control). The glued
    transcript claims run A's order but carries run B's weights past the splice, so the App-B
    binomial test fails on the spliced segments: step 4b is a second, independent detector of the
    reorder the splice induces, on top of the weight-change / memorization break. We assert only that
    it fires *somewhere* on the spliced tail and *nowhere* on the honest prefix -- a single spliced
    segment may slip by chance (finding F13), which the union verdict absorbs.
    """
    honest = demo["reports"][constants.HONEST_RUN]
    glued = demo["reports"][constants.GLUED_RUN]

    def _data_order(rep):
        return [r for r in rep.results if r.name == "data_order"]

    honest_do = _data_order(honest)
    assert honest_do, "step 4b did not run on the honest transcript"
    assert all(r.segment is not None for r in honest_do)      # real per-segment rows, not the sentinel
    assert not any(r.flagged for r in honest_do), \
        f"data_order false-positive on the honest order: {[r.segment for r in honest_do if r.flagged]}"

    m = demo["summary"]["num_segments"]
    glue_after = demo["summary"]["glue_after"]
    spliced = set(range(glue_after + 1, m + 1))
    flagged = {r.segment for r in _data_order(glued) if r.flagged}
    assert flagged, "data_order flagged nothing on the glued transcript"
    assert flagged <= spliced, f"data_order flagged an unspliced segment: {sorted(flagged - spliced)}"


# -- C19-C21: the combined Verifier rejects every attack, each via its attributed step ---
# The demo above proves accept + glue-reject; these three build one transcript per remaining
# attack (reusing the demo's honest A/B and its held-out thresholds) and assert the Appendix-A
# step the paper credits with catching that attack is the one that fires.


def test_c19_interpolation_rejected_by_memorization(demo, tmp_path):
    """C19 / Figure 5: interpolation is caught by the memorization diagonal (step 4a).

    Independently-initialised A and B are not mode-connected, so interpolating A->B over the tail
    breaks the memorization diagonal on the fabricated checkpoints (finding F8); the val-loss and
    weight checks alone would not suffice."""
    a, b = demo["transcripts"][constants.HONEST_RUN], demo["transcripts"][constants.HOLDOUT_RUN]
    m = a.num_segments
    prepared = trainer_mod.prepare(spec_mod.load(CONFIG))
    attacked = interpolate.interpolate(a, b, tmp_path / "interp",
                                       branch_after=m // 2, overwrite=True)
    rep = _reverify(attacked, demo, prepared=prepared)

    assert rep.verdict == "reject", f"interpolation accepted; reason={rep.reason}"
    mem_segs = {seg for seg, chk in _fired(rep) if chk == "memorization_diagonal"}
    interpolated = set(range(m // 2 + 1, m + 1))
    assert mem_segs & interpolated, \
        f"memorization flagged no interpolated segment ({interpolated}); fired={_fired(rep)}"


def test_c20_subtraction_rejected_by_lambda_bound(demo, tmp_path):
    """C20 / Figure 7: heavy data subtraction is caught by the lambda bound (step 4c).

    At kappa=95% the retained points cannot memorize the whole claimed segment, so lambda at the
    attacked checkpoint rises to ~1 and clears the held-out threshold (0.5)."""
    a = demo["transcripts"][constants.HONEST_RUN]
    prepared = trainer_mod.prepare(spec_mod.load(CONFIG))
    seg = a.num_segments // 2
    attacked = data_subtraction.data_subtraction(
        a, prepared, tmp_path / "sub", segment=seg, fraction=0.95,
        mode="resample_retained", overwrite=True)
    rep = _reverify(attacked, demo, prepared=prepared)

    assert rep.verdict == "reject", f"subtraction accepted; reason={rep.reason}"
    assert (seg, "subtraction_bound") in _fired(rep), \
        f"lambda bound did not flag attacked segment {seg}; fired={_fired(rep)}"


def test_c21_addition_rejected_by_retraining(demo, tmp_path):
    """C21 / Figure 6-right: data addition is caught only by segment retraining (step 6).

    Memorization is blind to addition (the claimed points were all trained -- caveat C9) and the
    cheap checks miss a small addition, so the attacked segment is caught by the step-5 random
    spot-check feeding step 6: retraining on the *claimed* data reproduces the honest weights, which
    differ from the attacked ones by far more than epsilon. We attack a segment the sigma-sampling
    will examine, which is exactly the Appendix-A mechanism for catching cheap-check-invisible
    tampering."""
    a = demo["transcripts"][constants.HONEST_RUN]
    m = a.num_segments
    spec = spec_mod.load(CONFIG)
    prepared = trainer_mod.prepare(spec)
    # the Prover reaches an undisclosed pool the Verifier cannot address (mapped past the end of D).
    spec_pooled = dataclasses.replace(
        spec, data=dataclasses.replace(spec.data, pools={"same_dist": "data/shakespeare/val.bin"}))
    prepared_attack = trainer_mod.prepare(spec_pooled, with_pools=True)

    sigma = demo["summary"]["sigma"]
    seg = verify_mod._sample_extra_segments(m, [], sigma, prepared.seed)[0]
    attacked = data_addition.data_addition(
        a, prepared_attack, tmp_path / "add", segment=seg, pool="same_dist",
        fraction=0.05, mode="extra_steps", overwrite=True)
    rep = _reverify(attacked, demo, prepared=prepared)

    assert seg in rep.Q, f"attacked segment {seg} was not examined (Q={rep.Q})"
    assert rep.verdict == "reject", f"addition accepted; reason={rep.reason}"
    assert (seg, "segment_retraining") in _fired(rep), \
        f"step 6 did not flag attacked segment {seg}; fired={_fired(rep)}"
