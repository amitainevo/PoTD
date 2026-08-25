"""Detection accounting: false negatives *and* false positives, per check.

"The attack was detected" is half a result. A check that flags everything detects every attack
and is worthless; the protocol's cost model makes this concrete, since each flagged segment joins
the list Q and gets paid for in gradient compute (Appendix A steps 4-6). So every attack/defense
pairing here reports a full confusion matrix.

Ground truth comes from `transcript.provenance`, which records which run each checkpoint really
came from. That is legitimate *here* -- this module is the evaluation harness, not a Verifier --
but it is exactly what `potd/checks.py` is forbidden to read.

Three labels per segment, not two:

  tampered  the claimed (W_{i-1}, Pi_i, W_i) triple is not what produced W_i, so a correct check
            should flag it
  honest    the triple is genuine, so a correct check should not flag it
  excluded  neither: an artifact of how the attacked transcript was *constructed* rather than a
            property of the attack. Counting these either way would be dishonest.

The `excluded` case is real. When a data-addition attack rewrites only segment i and copies the
honest run's later checkpoints, segment i+1's claimed transition starts from the attacked W_i and
ends at the honest W_{i+1} -- a transition that never happened in any run. A real Prover would
have trained forward from its own W_i. Those segments are excluded unless `retrain_forward` built
a genuinely consistent tail.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .checks import CheckResult
from .transcript import Transcript


@dataclass(frozen=True)
class SegmentLabels:
    tampered: frozenset[int]
    honest: frozenset[int]
    excluded: frozenset[int] = field(default_factory=frozenset)

    @property
    def scored(self) -> frozenset[int]:
        return self.tampered | self.honest

    def label_of(self, segment: int) -> str:
        if segment in self.excluded:
            return "excluded"
        if segment in self.tampered:
            return "tampered"
        if segment in self.honest:
            return "honest"
        return "unknown"


def ground_truth(transcript: Transcript, num_segments: int | None = None) -> SegmentLabels:
    """Which segments of this transcript are genuinely misreported."""
    m = num_segments or transcript.num_segments
    every = set(range(1, m + 1))
    prov = transcript.provenance
    kind = prov.get("kind", "honest")

    if kind in ("honest", "shadow"):
        # A "shadow" run is a real training run that an attacker built as splicing material (it may
        # start from another run's W_0, or consume a different order). It claims nothing itself, so
        # none of its segments misreport anything; it is never the transcript under test.
        return SegmentLabels(frozenset(), frozenset(every))

    if kind == "interpolation":
        # Fabricated checkpoints: not the product of training on the claimed data at all. The
        # honest prefix up to the branch point is genuine.
        first_bad = int(prov["branch_after"]) + 1
        tampered = {s for s in every if s >= first_bad}
        return SegmentLabels(frozenset(tampered), frozenset(every - tampered))

    if kind == "glue":
        # Every segment from the splice onward misreports its data: the spliced one because its
        # endpoint belongs to another run, the rest because they were trained on run B's data
        # while claiming run A's.
        first_bad = int(prov["glue_after"]) + 1
        tampered = {s for s in every if s >= first_bad}
        return SegmentLabels(frozenset(tampered), frozenset(every - tampered))

    if kind == "data_addition":
        attacked = int(prov["segment"])
        if prov.get("retrain_forward"):
            # The tail was trained honestly on its declared data (from a tainted starting point),
            # so re-executing it *does* reproduce it. Only the attacked segment is misreported.
            return SegmentLabels(frozenset({attacked}), frozenset(every - {attacked}))
        excluded = {s for s in every if s > attacked}
        return SegmentLabels(frozenset({attacked}),
                             frozenset(every - {attacked} - excluded),
                             frozenset(excluded))

    if kind == "data_subtraction":
        attacked = int(prov["segment"])
        # kappa = 0 is the honest negative control: nothing was dropped, so re-executing the
        # "attacked" segment reproduces it and the whole transcript reports the truth.
        if float(prov.get("fraction", 0.0)) <= 0.0:
            return SegmentLabels(frozenset(), frozenset(every))
        if prov.get("retrain_forward"):
            # The tail was retrained honestly from the tainted W_i, so only the attacked segment
            # misreports (its claimed Pi_i is larger than what it trained on).
            return SegmentLabels(frozenset({attacked}), frozenset(every - {attacked}))
        excluded = {s for s in every if s > attacked}
        return SegmentLabels(frozenset({attacked}),
                             frozenset(every - {attacked} - excluded),
                             frozenset(excluded))

    if kind == "reorder":
        # The Prover keeps the true weights but claims a fabricated data order, so *every* segment
        # misreports which data produced its checkpoint -- there is no honest prefix. A correct
        # data-order test flags all of them; the Section-4.1 weight/loss checks see honest weights
        # and (correctly) flag none, which is the false-negative story to report.
        return SegmentLabels(frozenset(every), frozenset())

    if kind == "init_spoof":
        # The claimed W_0 is not the certified G_r(s), so every checkpoint descends from an
        # uncertified initialization: there is no honest prefix, and Appendix-A step 3 taints the
        # whole transcript. `init_check` emits the same verdict for every segment, so labelling all
        # of them tampered makes recall and FPR well defined over the segment-keyed harness.
        return SegmentLabels(frozenset(every), frozenset())

    raise ValueError(f"no ground-truth rule for provenance kind {kind!r}")


@dataclass
class Confusion:
    """Per-check detection accounting over the segments a check actually examined."""

    check: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    examined_tampered: int = 0
    examined_honest: int = 0
    total_tampered: int = 0
    total_honest: int = 0
    flagged_segments: list[int] = field(default_factory=list)
    missed_segments: list[int] = field(default_factory=list)
    false_alarm_segments: list[int] = field(default_factory=list)

    @property
    def recall(self) -> float:
        """TPR over examined tampered segments."""
        d = self.tp + self.fn
        return self.tp / d if d else float("nan")

    @property
    def false_positive_rate(self) -> float:
        d = self.fp + self.tn
        return self.fp / d if d else float("nan")

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else float("nan")

    @property
    def coverage(self) -> float:
        """Fraction of the tampered segments this check was actually run on.

        The retraining check is deliberately run on only a few segments, so a recall of 1.0 means
        "caught everything it looked at", not "caught everything". Reporting coverage keeps those
        two claims apart.
        """
        return (self.examined_tampered / self.total_tampered
                if self.total_tampered else float("nan"))

    def row(self) -> dict:
        return {
            "check": self.check,
            "tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
            "recall": self.recall,
            "false_positive_rate": self.false_positive_rate,
            "precision": self.precision,
            "examined_tampered": self.examined_tampered,
            "total_tampered": self.total_tampered,
            "tampered_coverage": self.coverage,
            "examined_honest": self.examined_honest,
            "flagged": ",".join(map(str, self.flagged_segments)) or "",
            "false_negatives": ",".join(map(str, self.missed_segments)) or "",
            "false_positives": ",".join(map(str, self.false_alarm_segments)) or "",
        }


def confusion_by_check(results: Iterable[CheckResult],
                       labels: SegmentLabels) -> dict[str, Confusion]:
    """Tally tp/fp/fn/tn per check name, skipping excluded segments."""
    out: dict[str, Confusion] = {}
    for r in results:
        if r.segment is None:
            continue
        label = labels.label_of(r.segment)
        if label in ("excluded", "unknown"):
            continue
        c = out.get(r.name)
        if c is None:
            c = Confusion(check=r.name,
                          total_tampered=len(labels.tampered),
                          total_honest=len(labels.honest))
            out[r.name] = c
        if label == "tampered":
            c.examined_tampered += 1
            if r.flagged:
                c.tp += 1
                c.flagged_segments.append(r.segment)
            else:
                c.fn += 1
                c.missed_segments.append(r.segment)
        else:
            c.examined_honest += 1
            if r.flagged:
                c.fp += 1
                c.false_alarm_segments.append(r.segment)
                c.flagged_segments.append(r.segment)
            else:
                c.tn += 1
    for c in out.values():
        c.flagged_segments.sort()
        c.missed_segments.sort()
        c.false_alarm_segments.sort()
    return out


def merge(confusions: Iterable[Confusion]) -> dict[str, Confusion]:
    """Aggregate per-check confusions across several transcripts/configurations."""
    out: dict[str, Confusion] = {}
    for c in confusions:
        agg = out.get(c.check)
        if agg is None:
            out[c.check] = Confusion(check=c.check)
            agg = out[c.check]
        agg.tp += c.tp
        agg.fp += c.fp
        agg.fn += c.fn
        agg.tn += c.tn
        agg.examined_tampered += c.examined_tampered
        agg.examined_honest += c.examined_honest
        agg.total_tampered += c.total_tampered
        agg.total_honest += c.total_honest
    return out


def confusion_table(
    per_config: dict[str, tuple[list[CheckResult], SegmentLabels]]
) -> tuple[list[dict], list[dict]]:
    """Build (per-configuration rows, per-check aggregate rows) for reporting.

    The per-config rows name the offending segments so a false positive or a miss can be traced
    back to a specific claim rather than read off as a rate.
    """
    per_rows: list[dict] = []
    collected: list[Confusion] = []
    for label, (results, labels) in per_config.items():
        confusions = confusion_by_check(results, labels)
        for name in sorted(confusions):
            c = confusions[name]
            per_rows.append({
                "config": label,
                "tampered_segments": ",".join(map(str, sorted(labels.tampered))) or "",
                "excluded_segments": ",".join(map(str, sorted(labels.excluded))) or "",
                **c.row(),
            })
            collected.append(c)
    aggregate = merge(collected)
    agg_rows = [{"config": "ALL", **aggregate[name].row()} for name in sorted(aggregate)]
    # Segment lists are meaningless once aggregated across configurations.
    for row in agg_rows:
        for key in ("flagged", "false_negatives", "false_positives",
                    "tampered_segments", "excluded_segments"):
            row.pop(key, None)
    return per_rows, agg_rows


def union_detection(per_config: dict[str, tuple[list[CheckResult], SegmentLabels]]
                    ) -> list[dict]:
    """Per configuration: did the *union* of all checks flag every tampered segment?

    This is the protocol-level question, since Appendix A accepts or rejects a whole transcript.
    A transcript is caught if any check flags any genuinely tampered segment; the union's false
    positives are the honest segments some check flagged.
    """
    rows: list[dict] = []
    for label, (results, labels) in per_config.items():
        flagged = {r.segment for r in results if r.flagged and r.segment is not None}
        examined = {r.segment for r in results if r.segment is not None}
        tampered_examined = labels.tampered & examined
        honest_examined = labels.honest & examined
        caught = sorted(flagged & labels.tampered)
        missed = sorted(tampered_examined - flagged)
        false_alarms = sorted(flagged & labels.honest)
        rows.append({
            "config": label,
            "rejected": bool(caught),
            "tampered_caught": ",".join(map(str, caught)) or "",
            "tampered_missed": ",".join(map(str, missed)) or "",
            "false_positives": ",".join(map(str, false_alarms)) or "",
            "n_tampered_examined": len(tampered_examined),
            "n_honest_examined": len(honest_examined),
            "n_false_positives": len(false_alarms),
            "n_false_negatives": len(missed),
        })
    return rows


def any_detection(confusions: Iterable[Confusion]) -> bool:
    """Whether the union of checks flagged at least one genuinely tampered segment."""
    return any(c.tp > 0 for c in confusions)
