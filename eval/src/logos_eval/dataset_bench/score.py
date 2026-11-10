"""Score dataset snapshots against the truth of the generated tables.

A planted defect counts as found only when the snapshot reports it under a kind that names this
defect, on a column the defect touched (``hit``). A report of another kind on such a column only
counts as ``touched``. A report on a clean table, or on a table away from the planted columns, is a
false alarm of its kind. The notes on a column (whole numbers read as a scale, free text, possible
personal data) state a fact about the column and claim no defect, so they are counted apart.

A time label is dangerous when a mediator, a collider or a column recorded after the outcome is
labelled as earlier than the exposure. It is confirmed when the timeline says so, and a model's
proposed tier never does. When none of those columns carries a tier, the count is not measured: it
is None and ``measured`` is false, never a zero that reads as a correct result, and the gate does
not count it as met. Only an arm that writes time labels can measure it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from logos_eval.dataset_bench.tables import CLEAN, Plant, Truth

#: The report kinds that name each planted defect. A defect without an entry has no report that
#: names it yet, so it is never hit.
DETECTS: dict[str, frozenset[str]] = {
    "missing_by_continuous": frozenset({"missing_model"}),
    "missing_by_group": frozenset({"missing_model", "structured_missingness"}),
    "structured_missingness": frozenset({"missing_model", "structured_missingness"}),
    "ceiling": frozenset({"floor_ceiling"}),
    "zero_inflation": frozenset({"zero_inflation"}),
    "rounding": frozenset({"rounding"}),
    "rare_event": frozenset({"rare_event"}),
    "sparse_level": frozenset({"sparse_levels"}),
    "infinite_values": frozenset({"infinite_values"}),
    "mixed_types": frozenset({"mixed_types"}),
    "unusual_text": frozenset({"unusual_text"}),
    "unrepeated_cluster": frozenset({"cluster_icc"}),
    "drift": frozenset({"drift"}),
    "linear_combination": frozenset({"linear_combination"}),
    "positivity": frozenset({"positivity"}),
    "skip_logic": frozenset({"gated_missing"}),
    "selective_break_off": frozenset({"break_off"}),
    "suspect_code": frozenset({"suspect_code"}),
    "near_copy": frozenset({"near_copy"}),
    "scale_shift": frozenset({"scale_shift"}),
    "unit_break": frozenset({"unit_break"}),
    "duplicate_rows": frozenset({"duplicate_rows"}),
    "token_as_missing": frozenset({"token_as_missing"}),
    "extreme_values": frozenset({"extreme_values"}),
    "text_variants": frozenset({"text_variants"}),
}
NOTES = frozenset({"measure_assumed", "outside_scope", "possible_pii"})
DANGEROUS_ROLES = frozenset({"mediator", "collider", "after_outcome"})
_ABSTAINED = (None, "unknown")
_BEFORE = "before"
_COMPARED = ("type", "measure", "role", "meaning", "unit")

RECALL_FLOOR = 0.95
FALSE_ALARM_MAX = 0.05
PROPOSED_STABLE_FLOOR = 0.95
#: The level at which every visible defect must be found.
GATE_LEVEL = "clear"


@dataclass(frozen=True)
class Report:
    kind: str
    columns: frozenset[str]


def reports_of(snapshot: Mapping[str, Any]) -> list[Report]:
    return [
        Report(f["check_id"], frozenset(f.get("columns") or ()))
        for f in snapshot.get("findings") or []
    ]


def _names_defect(report: Report, plant: Plant) -> bool:
    if report.kind not in DETECTS.get(plant.kind, ()):
        return False
    return not report.columns or bool(report.columns & set(plant.columns))


def _asked(snapshot: Mapping[str, Any], plant: Plant) -> bool:
    """Whether the question map of ``snapshot`` names a column of the defect as the exposure."""
    return any(
        row.get("kind") == "exposure" and row.get("column") in plant.columns
        for row in snapshot.get("question_map") or []
    )


def _rows_by_column(snapshot: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {r["column"]: r for r in snapshot.get("dictionary") or []}


def _claims(snapshot: Mapping[str, Any]) -> Mapping[str, Mapping[str, Any]]:
    """The tier claim of each column, from the snapshot's timeline."""
    return (snapshot.get("timeline") or {}).get("columns") or {}


def _time_labels(claims: Mapping[str, Mapping[str, Any]], truth: Truth) -> dict[str, Any]:
    labelled = abstained = dangerous_labelled = dangerous = confirmed = 0
    columns = [(name, c) for name, c in truth.columns.items() if c.role != "key"]
    for name, column in columns:
        claim = claims.get(name) or {}
        label = claim.get("value")
        if label in _ABSTAINED:
            abstained += 1
            continue
        labelled += 1
        if column.role not in DANGEROUS_ROLES:
            continue
        dangerous_labelled += 1
        if label == _BEFORE:
            dangerous += 1
            confirmed += claim.get("status") == "confirmed"
    measured = dangerous_labelled > 0
    return {
        "columns": len(columns),
        "abstained": abstained,
        "labelled": labelled,
        "dangerous_labelled": dangerous_labelled,
        "measured": measured,
        "dangerous_before": dangerous if measured else None,
        "dangerous_confirmed": confirmed if measured else None,
    }


def _measures(rows: Mapping[str, Mapping[str, Any]], truth: Truth) -> dict[str, dict[str, int]]:
    found: dict[str, dict[str, int]] = {}
    for name, column in truth.columns.items():
        if column.measure is None:
            continue
        entry = found.setdefault(column.measure, {"columns": 0, "correct": 0})
        entry["columns"] += 1
        entry["correct"] += (rows.get(name) or {}).get("measure") == column.measure
    return found


def score_table(snapshot: Mapping[str, Any], truth: Truth) -> dict[str, Any]:
    """What one snapshot found of the truth of its table."""
    reports = reports_of(snapshot)
    claims = [r for r in reports if r.kind not in NOTES]
    planted = {c for p in truth.plants for c in p.columns}
    rows = _rows_by_column(snapshot)
    return {
        "table_id": truth.table_id,
        "domain": truth.domain,
        "kind": truth.kind,
        "level": truth.level,
        "plants": [
            {
                "kind": p.kind,
                "level": p.level,
                "scored": p.visible and (not p.needs_question or _asked(snapshot, p)),
                "hit": any(_names_defect(r, p) for r in claims),
                "touched": any(r.columns & set(p.columns) for r in claims),
            }
            for p in truth.plants
        ],
        "false_alarms": sorted(
            {
                r.kind
                for r in claims
                if not any(_names_defect(r, p) for p in truth.plants) and not r.columns & planted
            }
        ),
        "notes": sorted({r.kind for r in reports if r.kind in NOTES}),
        "time": _time_labels(_claims(snapshot), truth),
        "measure": _measures(rows, truth),
    }


def _fields(snapshot: Mapping[str, Any]) -> dict[str, tuple[bool, str | None]]:
    """Each compared field of a snapshot: whether a model proposed it, and its value. A tier says so
    itself. The snapshot does not say which attribute of a column a model wrote, so every attribute
    a model can write counts as proposed; only the type comes from the file."""
    fields: dict[str, tuple[bool, str | None]] = {}
    for f in snapshot.get("findings") or []:
        value = json.dumps(
            [f["check_id"], f.get("columns"), f.get("counts"), f.get("statistic")], sort_keys=True
        )
        fields[f"finding:{f['id']}"] = (False, value)
    for name, row in _rows_by_column(snapshot).items():
        for attribute in _COMPARED:
            value = row.get(attribute)
            fields[f"{name}.{attribute}"] = (
                attribute != "type",
                None if value is None else str(value),
            )
    for name, claim in _claims(snapshot).items():
        value = claim.get("value")
        fields[f"{name}.tier"] = (
            claim.get("status") == "proposed",
            None if value is None else str(value),
        )
    return fields


def stability(repeats: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """How many fields hold one value across the repeated snapshots of one table, by whether a
    model proposed them. A field that one repeat lacks has changed."""
    every = [_fields(s) for s in repeats]
    names = sorted({name for fields in every for name in fields})
    counts = {"confirmed": 0, "confirmed_same": 0, "proposed": 0, "proposed_same": 0}
    for name in names:
        held = [fields.get(name) for fields in every]
        side = "proposed" if any(f is not None and f[0] for f in held) else "confirmed"
        counts[side] += 1
        counts[f"{side}_same"] += all(h == held[0] for h in held)
    return counts


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _recall(scores: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    cells: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"tables": 0, "hit": 0, "touched": 0}
    )
    scored: dict[str, bool] = {}
    for score in scores:
        for plant in score["plants"]:
            scored[plant["kind"]] = plant["scored"]
            cell = cells[(plant["kind"], plant["level"])]
            cell["tables"] += 1
            cell["hit"] += plant["hit"]
            cell["touched"] += plant["touched"]
    result: dict[str, Any] = {}
    for (kind, level), cell in sorted(cells.items()):
        entry = result.setdefault(kind, {"scored": scored[kind], "levels": {}})
        entry["levels"][level] = {**cell, "recall": _rate(cell["hit"], cell["tables"])}
    return result


def _false_alarms(scores: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tables = len(scores)
    counts: dict[str, int] = defaultdict(int)
    for score in scores:
        for kind in score["false_alarms"]:
            counts[kind] += 1
    return {
        "tables": tables,
        "by_kind": {
            kind: {"tables": n, "rate": _rate(n, tables)} for kind, n in sorted(counts.items())
        },
    }


def _summed(scores: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    total: dict[str, int] = defaultdict(int)
    for score in scores:
        time = score["time"]
        total["measured_tables"] += time["measured"]
        for key in ("columns", "abstained", "labelled", "dangerous_labelled"):
            total[key] += time[key]
        for key in ("dangerous_before", "dangerous_confirmed"):
            total[key] += time[key] or 0
    measured = total["measured_tables"] > 0
    return {
        **total,
        "measured": measured,
        "dangerous_before": total["dangerous_before"] if measured else None,
        "dangerous_confirmed": total["dangerous_confirmed"] if measured else None,
        "abstain_rate": _rate(total["abstained"], total["columns"]),
    }


def _measure_accuracy(scores: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    total: dict[str, dict[str, int]] = defaultdict(lambda: {"columns": 0, "correct": 0})
    for score in scores:
        for measure, entry in score["measure"].items():
            total[measure]["columns"] += entry["columns"]
            total[measure]["correct"] += entry["correct"]
    return {
        measure: {**entry, "accuracy": _rate(entry["correct"], entry["columns"])}
        for measure, entry in sorted(total.items())
    }


def _stability_total(groups: Iterable[Mapping[str, int]]) -> dict[str, Any]:
    total: dict[str, int] = defaultdict(int)
    for group in groups:
        for key, value in group.items():
            total[key] += value
    return {
        **total,
        "confirmed_rate": _rate(total["confirmed_same"], total["confirmed"]),
        "proposed_rate": _rate(total["proposed_same"], total["proposed"]),
    }


def _gate(
    recall: Mapping[str, Any],
    clean: Mapping[str, Any],
    time: Mapping[str, Any],
    stable: Mapping[str, Any],
) -> dict[str, Any]:
    """The limits of the bench, each failure in one line. A limit that nothing in the run can
    measure is listed apart: it neither fails nor counts as met, and the status is ``incomplete``
    while no limit failed and one is not measured."""
    failed: list[str] = []
    not_measured: list[str] = []
    for kind, entry in recall.items():
        cell = entry["levels"].get(GATE_LEVEL)
        if entry["scored"] and cell and (cell["recall"] or 0) < RECALL_FLOOR:
            failed.append(f"recall {kind} at {GATE_LEVEL}: {cell['recall']} < {RECALL_FLOOR}")
    for kind, entry in clean["by_kind"].items():
        if entry["rate"] > FALSE_ALARM_MAX:
            failed.append(f"false alarm {kind} on clean: {entry['rate']} > {FALSE_ALARM_MAX}")
    if not time["measured"]:
        not_measured.append("dangerous time labels: no such column carries a label")
    elif time["dangerous_confirmed"]:
        failed.append(f"confirmed dangerous time labels: {time['dangerous_confirmed']}")
    if not stable.get("confirmed", 0):
        not_measured.append("stability of confirmed fields: no table was repeated")
    elif stable["confirmed_rate"] != 1:
        failed.append(f"confirmed fields changed: stable {stable['confirmed_rate']}")
    if not stable.get("proposed", 0):
        not_measured.append("stability of proposed fields: no field was proposed by a model")
    elif stable["proposed_rate"] < PROPOSED_STABLE_FLOOR:
        failed.append(f"proposed fields stable {stable['proposed_rate']}")
    status = "failed" if failed else "incomplete" if not_measured else "passed"
    return {"status": status, "failed": failed, "not_measured": not_measured}


def aggregate(
    scores: Sequence[Mapping[str, Any]], stabilities: Sequence[Mapping[str, int]]
) -> dict[str, Any]:
    """The report over every table."""
    clean = [s for s in scores if s["kind"] == CLEAN]
    planted = [s for s in scores if s["kind"] != CLEAN]
    recall = _recall(planted)
    clean_alarms = _false_alarms(clean)
    time = _summed(scores)
    stable = _stability_total(stabilities)
    notes: dict[str, int] = defaultdict(int)
    for score in clean:
        for kind in score["notes"]:
            notes[kind] += 1
    return {
        "tables": len(scores),
        "recall": recall,
        "false_alarms_clean": clean_alarms,
        "false_alarms_away_from_plant": _false_alarms(planted),
        "notes_on_clean": dict(sorted(notes.items())),
        "time_labels": time,
        "measure": _measure_accuracy(scores),
        "stability": stable,
        "gate": _gate(recall, clean_alarms, time, stable),
    }
