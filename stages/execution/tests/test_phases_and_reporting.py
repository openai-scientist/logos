"""What the Read phase says before the work leaves it, and what a reporting guideline finds."""

from __future__ import annotations

from logos_execution.phases import PLAN, Progress, rows
from logos_execution.reporting import checklist

READ = {"received": True, "designs": ("d",), "developed": frozenset({"d"}), "read": True,
        "members": ("H1",), "concluded": frozenset({"H1"})}  # fmt: skip


def _read(**kw) -> dict:
    criteria = rows(Progress(**{**READ, **kw}))["read"].criteria
    return {k: c.state for k, c in criteria.items()}


def test_the_read_phase_says_what_was_left_undone_and_never_stops_on_it():
    assert _read()["reviewed"] == _read()["answered"] == "unknown"
    assert _read(reviewed="failed")["reviewed"] == "fail"
    left = _read(reviewed="done", open_points=("9.1",), not_carried_out=("rival_1 of d",))
    assert (left["reviewed"], left["answered"], left["planned"]) == ("pass", "fail", "fail")
    (read,) = [p for p in PLAN.phases if p.key == "read"]
    minimum = {e.key for e in read.exits if e.minimum or e.integrity}
    assert minimum == {"read", "concluded"}


def test_a_failed_run_can_be_run_again_in_every_phase():
    assert not any(PLAN.tools_refused(p.key) for p in PLAN.phases)


def test_a_condition_carries_where_the_record_holds_it():
    found = rows(
        Progress(**READ, evidence={"read": {"records": [41]}, "reviewed": {"records": []}})
    )
    assert found["read"].criteria["read"].evidence == {"records": [41]}
    assert found["read"].criteria["reviewed"].evidence == {}


def test_a_guideline_item_is_held_only_where_the_contents_hold_it():
    design = {k: "x" for k in ("question", "rule", "estimand", "variables", "missing",
                               "sample_size", "estimator", "validation", "leakage")}  # fmt: skip
    contents = {
        "guidelines": ["REFORMS"], "designs": [design], "question": None, "data": {"rows": 10},
        "trace": {"runs": {"d": {}}}, "results": [{"low": 0.1}], "promises": [],
        "limitations": ["x"], "conclusions": {},
    }  # fmt: skip
    found = {x["topic"]: x for x in checklist(contents)}
    assert all(set(x["asked_by"]) == {"REFORMS"} for x in found.values())
    assert found["The leakage checks"]["state"] == "held"
    papers = found["Why the question is asked: the papers behind it"]
    assert papers["state"] == "missing" and papers["where"] is None
    contents["designs"].append({**design, "leakage": []})  # one design without them is a gap
    again = {x["topic"]: x["state"] for x in checklist(contents)}
    assert again["The leakage checks"] == "missing"
    groups = checklist({**contents, "guidelines": ["STROBE"]})
    assert [x["state"] for x in groups if x["asked_by"] == {"STROBE": "22"}] == ["missing"]
