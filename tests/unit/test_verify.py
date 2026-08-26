"""Unit tests for the Appendix A orchestrator (potd/verify.py) -- pure logic, no training.

The end-to-end accept/reject behaviour on real transcripts is a claim test
(tests/claims/test_verify_claims.py); here we pin the invariant, the 4b skipped-sentinel, the sigma
sampling, the window shape, and the report row structure.
"""

from __future__ import annotations

import ast
import inspect

from potd import verify as verify_mod
from potd.verify import (
    DATA_ORDER_CHECK, VerifyReport, data_order_results, window_checkpoints,
    _sample_extra_segments,
)
from potd.checks import CheckResult
from potd.cost import ComputeLedger


def test_verify_never_reads_provenance():
    """A Verifier has no ground truth, so `.provenance` must never be *accessed* in verify.py.

    The mention in the module docstring is a string literal, not an attribute access, so parsing
    the source and inspecting Attribute nodes is a precise check that no code path touches it.
    """
    tree = ast.parse(inspect.getsource(verify_mod))
    accessed = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "provenance" not in accessed


def test_data_order_results_skipped_sentinel():
    """run=False (a re-verification aimed at another step): a not-run sentinel that leaves Q
    untouched and lets the orchestrator list 4b in `steps_skipped`. The real run=True path (one
    grid regrouped by the claimed order) is exercised end to end in the claim tests."""
    res = data_order_results(None, None, alpha=1.0, device="cpu")
    assert len(res) == 1
    r = res[0]
    assert r.name == DATA_ORDER_CHECK
    assert r.flagged is False and r.segment is None
    assert r.detail["status"] == "skipped" and r.detail["step"] == "4b"


def test_sample_extra_segments_deterministic_and_disjoint():
    seed = bytes(range(32))
    a = _sample_extra_segments(18, [3, 4], sigma=2, seed=seed)
    b = _sample_extra_segments(18, [3, 4], sigma=2, seed=seed)
    assert a == b                                  # a pure function of the seed
    assert len(a) == 2
    assert all(1 <= s <= 18 for s in a)
    assert all(s not in (3, 4) for s in a)


def test_sample_extra_segments_edge_cases():
    seed = bytes(32)
    assert _sample_extra_segments(4, [1, 2, 3, 4], sigma=2, seed=seed) == []   # none available
    assert _sample_extra_segments(4, [], sigma=0, seed=seed) == []             # sigma 0
    assert sorted(_sample_extra_segments(3, [], sigma=10, seed=seed)) == [1, 2, 3]  # sigma > avail


def test_window_always_brackets_the_diagonal():
    for m in (4, 6, 18):
        for i in range(1, m + 1):
            w = window_checkpoints(i, beta=2, m=m)
            assert i in w and (i - 1) in w
            assert w == sorted(w)
            assert min(w) >= 0 and max(w) <= m


def _report(verdict, results, **kw):
    led = ComputeLedger(train_flops_per_token=10, block_size=1)
    led.set_prover_tokens(100)
    return VerifyReport(
        verdict=verdict, Q=kw.get("Q", [1, 2]), results=results, reason=kw.get("reason", []),
        cost=led, steps_run=["1"], steps_skipped=["4b"],
        final_weights_ok=kw.get("fw", True), init_ok=kw.get("io", True),
    )


def test_verify_report_rows():
    res = [CheckResult("weight_displacement", 3, True, 9.0, 4.0)]
    rep = _report("reject", res, Q=[3], reason=[{"segment": 3, "check": "weight_displacement"}])
    assert rep.accepted is False

    vrow = rep.verdict_row("glued")
    assert vrow["config"] == "glued" and vrow["verdict"] == "reject" and vrow["accepted"] is False
    assert vrow["Q"] == "3"
    assert "weight_displacement" in vrow["reason"]

    crows = rep.cost_rows("glued")
    assert all(r["config"] == "glued" for r in crows)
    assert any(r["step"] == "TOTAL" for r in crows)

    checkrows = rep.check_rows()
    assert checkrows[0]["check"] == "weight_displacement" and checkrows[0]["flagged"] is True
