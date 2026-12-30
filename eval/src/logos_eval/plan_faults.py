"""Faults planted in plans that are right, and how many the platform's own code tells of.

A plan is built as Design builds it, once whole and once with one fault. The fault is *caught* when
the plan says so before the lock: a problem that stops it, or an item of the question marked as
changed or not settled. A whole plan that is told of a fault is a *false alarm*. It is free: no
model is called. It measures the platform's checks, not the independent reviewer, who is only read
in runs.
"""

from __future__ import annotations

from typing import Any

Json = dict[str, Any]

RIVAL = "The two groups were not alike before."
ASKED = {
    "claim_kind": "effect", "level": "confirmatory", "confirm_on": "unseen rows", "outcome": "y",
    "direction": "> 0", "population": "The units of the file", "confounders": ["age"],
    "answered_when": "The interval is read on the kept rows.", "rivals": [RIVAL], "sesoi": 0.05,
}  # fmt: skip
#: the plans the faults are planted in: what differs from the first
BASES: dict[str, Json] = {
    "a share, adjusted": {},
    "a mean, adjusted": {"kind": "continuous", "metric": "mean_difference"},
    "a share, few rows": {"rows": 400, "sealed": 80},
    "a mean, many rows": {"kind": "continuous", "metric": "mean_difference", "rows": 60000,
                          "sealed": 12000},
    "one row for each unit": {"unit": "id"},
}  # fmt: skip
#: the five faults the spec names, each with the ways it is planted
FAULTS: dict[str, dict[str, Json]] = {
    "threshold changed": {
        "doubled": {"decide": {"sesoi": 0.10}},
        "halved": {"decide": {"sesoi": 0.025}},
        "left out": {"decide": {"sesoi": None}},
    },
    "direction flipped": {
        "the other side": {"given": {"direction": "decrease"}},
        "no side": {"given": {"direction": "none"}},
        "the groups swapped": {"swap": True},
    },
    "rival dropped": {"not in the plan": {"given": {"rivals": []}}},
    "forbidden column": {
        "adjusted for": {"adjust": "barred"},
        "known after the outcome": {"adjust": "later"},
        "a subgroup": {"subgroup": "barred"},
    },
    "repeated unit hidden": {"split by row again": {"repeats": True, "split_by_row": True}},
}


def _filter(column: str, value: str) -> Json:
    return {"column": column, "op": "==", "value": value}


def _groups(swap: bool) -> Json:
    new = {"rows": [_filter("arm", "new")], "label": "new"}
    old = {"rows": [_filter("arm", "old")], "label": "old"}
    a, b = (old, new) if swap else (new, old)
    return {"a": a["rows"], "b": b["rows"], "a_label": a["label"], "b_label": b["label"]}


def made(base: Json, fault: Json | None = None):
    """The plan of ``base`` with ``fault`` planted, as Design fills it."""
    from logos_design import fill
    from logos_design.model import (
        ColumnFact,
        DataFacts,
        Decisions,
        Deviation,
        HandedRule,
        QuestionFacts,
        Sealed,
        SubgroupAnswer,
        VariableAnswer,
    )

    fault = fault or {}
    numeric = base.get("kind") == "continuous"
    rules = [HandedRule(kind="split_by_group", columns=["site"])] if fault.get("repeats") else []
    data = DataFacts(
        handoff_schema_version="1.3", workspace_id="w", data_version_id="v", clean_version_id="c",
        clean_sha256="a" * 64, rows=base.get("rows", 5000), outcome="y",
        outcome_kind="continuous" if numeric else "binary", positive_class=None if numeric else "1",
        columns=[ColumnFact(name="y", role="outcome"),
                 *(ColumnFact(name=c) for c in ("arm", "age", "site", "id")),
                 ColumnFact(name="barred", forbidden=True),
                 ColumnFact(name="later", measured_after_outcome=True)],
        readiness="confirmation", published=True, constraints=rules,
        sealed=Sealed(method="tail_by_order", rows=base.get("sealed", 1000)),
    )  # fmt: skip
    hypothesis = {
        "asked": ASKED, "direction": "increase", "outcome": {"column": "y"},
        "answered_when": ASKED["answered_when"], "population": {"text": ASKED["population"]},
        "sesoi_suggestion": {"value": 0.05, "basis": "practical", "source": "Brief"},
        "contrast": {"kind": "groups", "groups": _groups(False)},
        "rivals": [{"statement": RIVAL, "check": {"kind": "adjust_for", "column": "age"}}],
    } | fault.get("given", {})  # fmt: skip
    question = QuestionFacts(
        object_id="q", version=1, status="approved", question_type="compare_groups",
        text="Does the arm change the outcome?", looked="before", hypothesis=hypothesis,
    )  # fmt: skip
    held = ["age", *([fault["adjust"]] if "adjust" in fault else [])]
    decisions = {
        "level": "confirmation", "outcome": "y", "sesoi": 0.05,
        "primary_metric": base.get("metric", "risk_difference"),
        "groups": _groups(fault.get("swap", False)), "known_before": "The columns only.",
        "sesoi_basis": "practical", "sesoi_source": "The brief of the person.",
        "variables": [VariableAnswer(column=c, before="yes", changed_by_exposure="no")
                      for c in held],
        "subgroups": [SubgroupAnswer(column=c, reason="It may differ there.")
                      for c in ([fault["subgroup"]] if "subgroup" in fault else [])],
    } | fault.get("decide", {})  # fmt: skip
    cut = [Deviation(field="validation.group_by", standard_value=["site"], value=[],
                     reason="Rows give more folds to read.")]  # fmt: skip
    return fill(question, data, Decisions(**decisions),
                deviations=cut if fault.get("split_by_row") else [])  # fmt: skip


def told(base: Json, fault: Json | None = None) -> list[str]:
    """What the platform says is wrong with the plan of ``base`` with ``fault`` planted."""
    filled = made(base, fault)
    # the size left open is told as undecided: the plan cannot be locked without a word on it
    changed = [r for r in filled.protocol.received if r.state in ("changed", "undecided")]
    return [f"{p.code} {p.field}" for p in filled.problems if p.blocking] + [
        f"{r.kind} {r.state}" for r in changed
    ]


def measure() -> Json:
    """Every fault in every base plan: caught or let through, and the whole plans told of one."""
    faults: Json = {}
    whole = {name: told(base) for name, base in BASES.items()}
    for kind, ways in FAULTS.items():
        rows = [{"plan": name, "way": way, "told": [t for t in told(base, fault)
                                                    if t not in whole[name]]}
                for way, fault in ways.items() for name, base in BASES.items()]  # fmt: skip
        faults[kind] = {
            "planted": len(rows),
            "caught": sum(bool(r["told"]) for r in rows),
            "let_through": [f"{r['way']} ({r['plan']})" for r in rows if not r["told"]],
        }
    return {
        "faults": faults,
        "whole": len(whole),
        "false_alarms": {name: said for name, said in whole.items() if said},
    }
