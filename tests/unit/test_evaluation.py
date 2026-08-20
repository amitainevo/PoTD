"""The detection accounting: ground-truth labelling and confusion arithmetic."""

from __future__ import annotations

import pytest
import torch

from potd import evaluation as ev
from potd.checks import CheckResult
from potd.transcript import Transcript


def _transcript(tmp_path, name, provenance, m=8):
    t = Transcript.create(
        tmp_path / name, spec_dict={}, summary={}, seed_info={}, data_info={},
        param_order=["w"], provenance=provenance,
    )
    for i in range(m + 1):
        t.add_checkpoint(i, step=i, segment=(None if i == 0 else i),
                         model_state={"w": torch.tensor([float(i)])}, metrics={})
    return t


# -- ground truth ------------------------------------------------------------------------

def test_honest_transcript_has_no_tampered_segments(tmp_path):
    t = _transcript(tmp_path, "A", {"kind": "honest"})
    labels = ev.ground_truth(t)
    assert labels.tampered == frozenset()
    assert labels.honest == frozenset(range(1, 9))
    assert labels.excluded == frozenset()


def test_glue_taints_every_segment_from_the_splice_onward(tmp_path):
    """Post-splice segments claim run A's data but were trained on run B's."""
    t = _transcript(tmp_path, "G", {"kind": "glue", "glue_after": 4})
    labels = ev.ground_truth(t)
    assert labels.tampered == frozenset({5, 6, 7, 8})
    assert labels.honest == frozenset({1, 2, 3, 4})
    assert labels.excluded == frozenset()


def test_single_segment_addition_taints_only_that_segment_and_excludes_the_tail(tmp_path):
    """With the tail copied from the honest run, later transitions never happened anywhere."""
    t = _transcript(tmp_path, "P", {"kind": "data_addition", "segment": 4,
                                    "retrain_forward": False})
    labels = ev.ground_truth(t)
    assert labels.tampered == frozenset({4})
    assert labels.honest == frozenset({1, 2, 3})
    assert labels.excluded == frozenset({5, 6, 7, 8})


def test_addition_with_a_retrained_tail_leaves_the_tail_honest(tmp_path):
    """Those segments were trained on their declared data, so re-executing reproduces them.

    Only the segment that consumed undisclosed data misreports anything -- which is exactly why
    the paper can attack a single segment and still describe a coherent transcript.
    """
    t = _transcript(tmp_path, "P", {"kind": "data_addition", "segment": 4,
                                    "retrain_forward": True})
    labels = ev.ground_truth(t)
    assert labels.tampered == frozenset({4})
    assert labels.honest == frozenset({1, 2, 3, 5, 6, 7, 8})
    assert labels.excluded == frozenset()


def test_unknown_provenance_is_refused_rather_than_guessed(tmp_path):
    t = _transcript(tmp_path, "X", {"kind": "teleportation"})
    with pytest.raises(ValueError, match="no ground-truth rule"):
        ev.ground_truth(t)


def test_label_of_covers_every_case(tmp_path):
    t = _transcript(tmp_path, "P", {"kind": "data_addition", "segment": 4,
                                    "retrain_forward": False})
    labels = ev.ground_truth(t)
    assert labels.label_of(4) == "tampered"
    assert labels.label_of(2) == "honest"
    assert labels.label_of(7) == "excluded"
    assert labels.label_of(99) == "unknown"


# -- confusion arithmetic ----------------------------------------------------------------

LABELS = ev.SegmentLabels(tampered=frozenset({4}), honest=frozenset({1, 2, 3}),
                          excluded=frozenset({5, 6}))


def _r(name, segment, flagged):
    return CheckResult(name=name, segment=segment, flagged=flagged,
                       statistic=9.0 if flagged else 0.1, threshold=4.0)


def test_a_perfect_check_scores_recall_one_and_no_false_positives():
    results = [_r("x", 1, False), _r("x", 2, False), _r("x", 3, False), _r("x", 4, True)]
    c = ev.confusion_by_check(results, LABELS)["x"]
    assert (c.tp, c.fp, c.fn, c.tn) == (1, 0, 0, 3)
    assert c.recall == 1.0
    assert c.false_positive_rate == 0.0
    assert c.precision == 1.0


def test_a_check_that_flags_everything_has_perfect_recall_and_terrible_precision():
    """Why false positives must be reported: recall alone cannot distinguish these."""
    results = [_r("y", s, True) for s in (1, 2, 3, 4)]
    c = ev.confusion_by_check(results, LABELS)["y"]
    assert c.recall == 1.0
    assert c.false_positive_rate == 1.0
    assert c.precision == pytest.approx(0.25)


def test_a_check_that_flags_nothing_is_recorded_as_missing_everything():
    results = [_r("z", s, False) for s in (1, 2, 3, 4)]
    c = ev.confusion_by_check(results, LABELS)["z"]
    assert (c.tp, c.fn) == (0, 1)
    assert c.recall == 0.0
    assert c.missed_segments == [4]


def test_excluded_segments_are_counted_neither_way():
    results = [_r("x", s, True) for s in (4, 5, 6)]
    c = ev.confusion_by_check(results, LABELS)["x"]
    assert (c.tp, c.fp, c.fn, c.tn) == (1, 0, 0, 0)
    assert c.examined_honest == 0


def test_coverage_separates_not_examined_from_not_caught():
    """A check run on 1 of 4 tampered segments must not claim to have caught them all."""
    labels = ev.SegmentLabels(tampered=frozenset({5, 6, 7, 8}), honest=frozenset({1, 2, 3, 4}))
    c = ev.confusion_by_check([_r("retrain", 5, True)], labels)["retrain"]
    assert c.recall == 1.0            # caught everything it looked at
    assert c.coverage == 0.25         # but it only looked at one of four
    assert c.total_tampered == 4


def test_offending_segments_are_named():
    results = [_r("x", 1, True), _r("x", 4, False)]
    c = ev.confusion_by_check(results, LABELS)["x"]
    assert c.false_alarm_segments == [1]
    assert c.missed_segments == [4]


def test_checks_are_tallied_separately():
    results = [_r("a", 4, True), _r("b", 4, False), _r("b", 1, True)]
    out = ev.confusion_by_check(results, LABELS)
    assert out["a"].tp == 1 and out["a"].fp == 0
    assert out["b"].fn == 1 and out["b"].fp == 1


def test_transcript_level_results_are_ignored():
    out = ev.confusion_by_check([_r("a", None, True)], LABELS)
    assert out == {}


# -- aggregation and the union verdict ---------------------------------------------------

def test_merge_sums_counts_across_configurations():
    a = ev.Confusion("x", tp=1, fp=0, fn=2, tn=3, examined_tampered=3, examined_honest=3,
                     total_tampered=3, total_honest=3)
    b = ev.Confusion("x", tp=2, fp=1, fn=0, tn=4, examined_tampered=2, examined_honest=5,
                     total_tampered=2, total_honest=5)
    merged = ev.merge([a, b])["x"]
    assert (merged.tp, merged.fp, merged.fn, merged.tn) == (3, 1, 2, 7)
    assert merged.recall == pytest.approx(3 / 5)


def test_union_detection_rejects_when_any_check_catches_any_tampered_segment():
    per_config = {"atk": ([_r("a", 4, False), _r("b", 4, True), _r("a", 1, False)], LABELS)}
    row = ev.union_detection(per_config)[0]
    assert row["rejected"] is True
    assert row["tampered_caught"] == "4"
    assert row["n_false_negatives"] == 0
    assert row["n_false_positives"] == 0


def test_union_detection_records_a_miss_it_examined():
    per_config = {"atk": ([_r("a", 4, False), _r("a", 1, False)], LABELS)}
    row = ev.union_detection(per_config)[0]
    assert row["rejected"] is False
    assert row["tampered_missed"] == "4"
    assert row["n_false_negatives"] == 1


def test_union_detection_records_false_positives_on_an_honest_transcript():
    honest = ev.SegmentLabels(tampered=frozenset(), honest=frozenset({1, 2, 3}))
    per_config = {"A": ([_r("a", 1, True), _r("a", 2, False)], honest)}
    row = ev.union_detection(per_config)[0]
    assert row["rejected"] is False   # nothing tampered, so nothing to catch
    assert row["false_positives"] == "1"
    assert row["n_false_positives"] == 1


def test_confusion_table_produces_per_config_and_aggregate_rows():
    per_config = {
        "A": ([_r("x", 1, False)], ev.SegmentLabels(frozenset(), frozenset({1}))),
        "atk": ([_r("x", 4, True)], LABELS),
    }
    per_rows, agg_rows = ev.confusion_table(per_config)
    assert {r["config"] for r in per_rows} == {"A", "atk"}
    assert len(agg_rows) == 1
    assert agg_rows[0]["config"] == "ALL"
    assert agg_rows[0]["tp"] == 1 and agg_rows[0]["tn"] == 1
    # segment lists are meaningless once aggregated
    assert "false_positives" not in agg_rows[0]
