"""Score the dispositions of a snapshot against the cause each planted defect was given.

A disposition says what is known about the cause of a finding: ``error`` (a mistake in the data),
``real`` (a true feature of what was measured), ``structural`` (it follows from how the data was
collected or built) or ``unknown``. The generator plants each defect in one known way, so ``CAUSE``
names the label that way implies. These labels are the bench's own reading of its planters, not a
fact of the world: a defect has one cause here by construction.

Four things are counted for each arm, over the planted defects the snapshot reported:

- accuracy: the defects whose finding carries the cause;
- evidence: the labelled dispositions (a label other than ``unknown``) that cite at least one
  result or quote. The one-call arm can cite neither;
- resolved: the defects whose finding carries the cause with evidence;
- a label on a finding that is no planted defect and lies away from the planted columns, so a
  confident claim about a thing that needs none.

The count of researcher questions comes from the run, so the efficiency (problems resolved for each
question) is a ratio of two counts the report prints: it is None when no question was asked, never a
number that reads as good.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from logos_eval.dataset_bench.score import Report, _names_defect
from logos_eval.dataset_bench.tables import CONTROLS, DEFECTS, Truth

LABELS = ("error", "real", "structural", "unknown")
#: The label each planter implies. A rounded, capped or clustered column follows from how the data
#: was collected or built; a count of zeros or a rare class is what was measured; a code, a unit
#: slip, a trailing space, a repeated row or a value far outside the range is a mistake.
CAUSE: dict[str, str] = {
    "missing_by_continuous": "structural",
    "missing_by_group": "structural",
    "missing_not_at_random": "structural",
    "ceiling": "structural",
    "zero_inflation": "real",
    "rounding": "structural",
    "rare_event": "real",
    "sparse_level": "real",
    "unrepeated_cluster": "structural",
    "drift": "structural",
    "linear_combination": "structural",
    "positivity": "structural",
    "structured_missingness": "structural",
    "suspect_code": "error",
    "near_copy": "structural",
    "scale_shift": "error",
    "unit_break": "error",
    "duplicate_rows": "error",
    "token_as_missing": "structural",
    "extreme_values": "error",
    "text_variants": "error",
}
assert set(CAUSE) == {*DEFECTS, *CONTROLS}
assert set(CAUSE.values()) <= set(LABELS)

_COUNTS = ("defects", "labelled", "supported", "correct", "wrong", "resolved", "false_labels")


def _is_report_of(finding: Mapping[str, Any], plant: Any) -> bool:
    report = Report(finding["check_id"], frozenset(finding.get("columns") or ()))
    return _names_defect(report, plant)


def score_dispositions(snapshot: Mapping[str, Any], truth: Truth) -> dict[str, int]:
    """The counts of one snapshot. A defect the snapshot did not report has no finding to explain
    and is not counted: finding it is the detection score's business."""
    findings = snapshot.get("findings") or []
    given = {d["finding_id"]: d for d in snapshot.get("dispositions") or []}
    counts = dict.fromkeys(_COUNTS, 0)
    planted = {c for p in truth.plants for c in p.columns}
    for plant in truth.plants:
        if not (plant.visible and not plant.needs_question):
            continue
        mine = [f for f in findings if _is_report_of(f, plant)]
        if not mine:
            continue
        counts["defects"] += 1
        labelled = [
            given[f["id"]]
            for f in mine
            if f["id"] in given and given[f["id"]]["label"] != "unknown"
        ]
        if not labelled:
            continue
        counts["labelled"] += 1
        right = [d for d in labelled if d["label"] == CAUSE[plant.kind]]
        shown = right or labelled
        counts["supported"] += any(d.get("evidence") for d in shown)
        if right:
            counts["correct"] += 1
            counts["resolved"] += any(d.get("evidence") for d in right)
        else:
            counts["wrong"] += 1
    every_plant = [p for p in truth.plants if p.visible and not p.needs_question]
    for finding in findings:
        away = not set(finding.get("columns") or ()) & planted
        named = any(_is_report_of(finding, p) for p in every_plant)
        entry = given.get(finding["id"])
        if away and not named and entry is not None and entry["label"] != "unknown":
            counts["false_labels"] += 1
    return counts


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def aggregate_dispositions(
    counts: Iterable[Mapping[str, int]], questions: Sequence[int]
) -> dict[str, Any]:
    """The counts of every table of an arm and the rates they give; a rate over nothing is None."""
    total: dict[str, int] = defaultdict(int)
    for one in counts:
        for key in _COUNTS:
            total[key] += one[key]
    asked = sum(questions)
    return {
        **{key: total[key] for key in _COUNTS},
        "questions": asked,
        "accuracy": _rate(total["correct"], total["defects"]),
        "evidence_quality": _rate(total["supported"], total["labelled"]),
        "resolved_per_question": _rate(total["resolved"], asked),
    }


def constant_baseline(truths: Iterable[Truth]) -> dict[str, Any]:
    """The accuracy of a rule that gives every defect the one most common cause. An arm that does
    not beat it explains nothing that a constant does not."""
    causes = [CAUSE[p.kind] for t in truths for p in t.plants if p.visible and not p.needs_question]
    if not causes:
        return {"label": None, "accuracy": None}
    label = max(sorted(set(causes)), key=causes.count)
    return {"label": label, "accuracy": _rate(causes.count(label), len(causes))}
