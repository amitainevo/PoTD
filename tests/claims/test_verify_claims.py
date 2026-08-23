"""Paper claims for phase 5: the Appendix A combined protocol (potd/verify.py) + A.1 cost.

The verifier runs on its OWN transcripts (a self-contained honest run A, a held-out B, and one glue
attack it builds itself) -- it does not reuse or re-run any phase-1/2/3 output. Each test asserts a
qualitative direction, never a figure value, and the cost claim makes no comparison to the paper's
1.3% (at test scale alpha = 1.0, so the measured fraction is far larger; the number is reported as
the actual compute the Verifier demanded).

C19-C21 (rejecting interpolation / subtraction / addition transcripts, and matching each to its
attributed step) are the natural next step and are left as explicit follow-ups: they need those
attack transcripts built independently, and the self-contained demo here covers accept + glue-reject
end to end, which is what exercises steps 1-7 and the cost ledger.
"""

from __future__ import annotations

import pytest

from potd import constants, paths
from potd import spec as spec_mod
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

    No comparison to 1.3% -- only internal consistency (per-step FLOPs sum to the total) and that the
    4b skeleton contributed nothing.
    """
    for cfg in (constants.HONEST_RUN, constants.GLUED_RUN):
        cost = demo["reports"][cfg].cost
        rows = {r["step"]: r for r in cost.step_rows()}
        assert "TOTAL" in rows
        step_flops = sum(rows[s]["flops"] for s in rows if s != "TOTAL")
        assert rows["TOTAL"]["flops"] == pytest.approx(step_flops)
        assert cost.verifier_flops > 0 and cost.prover_flops > 0 and cost.verifier_pct > 0
        assert cost.hash_count > 0
        # 4b is a skeleton -- it must not be charged any compute.
        assert "4b" not in cost.inference_passes and "4b" not in cost.training_passes
    assert demo["summary"]["steps_skipped"] == ["4b"]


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


# -- C19-C21: follow-ups (verify against the other attacks) ------------------------------

@pytest.mark.skip(reason="phase-5 follow-up: build an interpolation transcript and assert "
                         "memorization (4a) rejects it")
def test_c19_interpolation_rejected_by_memorization():
    pass


@pytest.mark.skip(reason="phase-5 follow-up: build a subtraction transcript and assert the lambda "
                         "bound (4c) rejects it")
def test_c20_subtraction_rejected_by_lambda_bound():
    pass


@pytest.mark.skip(reason="phase-5 follow-up: build a data-addition transcript and assert step 6 "
                         "(retraining) rejects it")
def test_c21_addition_rejected_by_retraining():
    pass
