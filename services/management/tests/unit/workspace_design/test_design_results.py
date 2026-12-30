"""The design Workspace's results and what it hands on: every number is in the cells its basis
names, the agent never reads what Execution measured (no peeking), and only what was locked goes."""

from __future__ import annotations

import copy
from contextlib import asynccontextmanager
from datetime import datetime
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from logos_design import fill
from logos_design.fill import Aggregates
from logos_design.lifecycle import lock_hash
from logos_design.model import (
    ColumnFact,
    DataFacts,
    Decisions,
    FamilyFacts,
    Groups,
    Protocol,
    QuestionFacts,
    RowFilter,
)

from management.core.errors import APIError
from management.workspace import report
from management.workspace.design import (
    hand_on,
    initiative,
    results,
    routes,
    service,
)


def _protocol() -> dict[str, Any]:
    data = DataFacts(
        handoff_schema_version="1.2", workspace_id="ws", data_version_id="dv-1",
        clean_version_id="cv-1", clean_sha256="a" * 64, rows=400, outcome="y",
        outcome_kind="binary", positive_class="yes",
        columns=[ColumnFact(name=n) for n in ("y", "balance", "age", "job")],
        readiness="exploration", looks=[], published=True,
    )  # fmt: skip
    question = QuestionFacts(object_id="q", version=1, status="committed",
                             question_type="compare_groups", text="A test")  # fmt: skip
    groups = Groups(a=[RowFilter(column="balance", op=">=", value=1000)],
                    b=[RowFilter(column="balance", op="<", value=1000)],
                    a_label="High", b_label="Low")  # fmt: skip
    decisions = Decisions(level="exploration", outcome="y", primary_metric="risk_difference",
                          groups=groups, sesoi=0.05)  # fmt: skip
    made = fill(question, data, decisions,
                aggregates=Aggregates(n_a=100, n_b=200, p_a=0.2, p_b=0.2)).protocol  # fmt: skip
    p = made.model_dump(mode="json")
    # what a reviewed, rehearsed plan holds besides
    p["critique"] = {"plan_hash": "p", "model": "other", "independent": True, "items": [
        {"id": f"c{i}", "source": "critic", "ref": f"SPIRIT {i}", "verdict": v,
         "text": f"Point {i} on 1,234 rows.", "resolution": r} for i, (v, r) in enumerate(
            [("pass", None)] * 3 + [("fix", "limit")] * 5 + [("limit", None)])]}  # fmt: skip
    p["dry_run"] = {
        "status": "passed",
        "rows": 400,
        "leakage": [
            {
                "code": "L1.4",
                "status": "warn",
                "text": "No copy of a training row.",
                "detail": "77 scoring rows match a training row.",
            },
            {"code": "L1.1", "status": "pass", "text": "Scored rows unseen.", "detail": None},
        ],
    }
    return p


def _view(p: dict[str, Any], id_: str = "d1", status: str = "committed") -> dict[str, Any]:
    return {"id": id_, "title": id_, "status": status, "locked": status == "committed",
            "protocol": p,
            "versions": [{"version": 1, "status": status, "hash": "h" * 8}],
            "data": {"rows": 400, "sealed_rows": 100}, "limits": []}  # fmt: skip


MEASURED = [
    {
        "result": "d1/sealed/C2-C1",
        "expected_se": 0.03,
        "measured_se": 0.0917,
        "se_ratio": 3.06,
        "measured_power": 0.2,
    },
    {
        "result": "d1/development/C2-C1",
        "expected_se": 0.03,
        "measured_se": 0.06,
        "se_ratio": 2.0,
        "measured_power": 0.4,
    },
]


def _made(**more: Any) -> dict[str, Any]:
    return results.results([_view(_protocol())], [], [], {}, MEASURED, **more)["overview"]


def test_every_number_of_every_takeaway_is_in_the_cells_its_basis_names():
    o = _made()
    sections = {"summary": [{"text": t["text"], "from": t.get("basis") or []}
                            for t in o["takeaways"]]}  # fmt: skip
    checked = report.checked(sections, {}, o, results.SECTIONS)
    assert o["failed"] == []
    assert checked["problems"] == [], checked["problems"]


def test_the_designs_agent_never_reads_what_execution_measured():
    o = _made(withheld=True)
    text = repr(o)
    assert "0.0917" not in text
    rows = next(a for a in o["analyses"] if a["key"] == "expected_and_measured")["rows"]
    assert rows and all("measured_se" not in r and r["state"].startswith("withheld") for r in rows)
    assert o["withheld"] == results.WITHHELD
    assert any(t["text"] == results.WITHHELD for t in o["takeaways"])


def test_who_decided_the_plan_is_no_independent_approver_of_it():
    p, day = _protocol(), datetime(2026, 1, 1)
    first = {"title": "Plan", "created_by": "maker", "question": p["question"], "data": p["data"],
             "data_workspace_id": "ws"}  # fmt: skip

    def row(seq, kind, by, who="user", **more):
        return SimpleNamespace(**{
            "object_id": "d", "workspace_id": "w", "object_kind": service.KIND, "seq": seq,
            "kind": kind, "actor_user_id": by, "actor_kind": who, "version": None, "status": None,
            "created_at": day, "labels": [], "payload": {}} | more)  # fmt: skip

    def self_approved(approver):
        rows = [
            row(1, "object.created", "maker", version=1, status="draft", payload={"data": first}),
            row(2, "design.decided", "decider",
                payload={"decisions": p["decisions"], "accepted": []}),
            row(3, "design.decided", "asker", "agent",
                payload={"decisions": p["decisions"], "accepted": [], "approved_by": None}),
            row(4, "object.created", "sender", version=2, status="proposed"),
            row(5, "object.created", approver, version=3, status="committed"),
        ]  # fmt: skip
        found = service._fold(rows, "d")
        service._choose(found, {"combine": "holm", "seq": 3, "by": "reader"})
        return found.versions[-1]["self_approved"]

    # the assistant alone decided at 3: whoever's turn it was made nothing
    made = {x: self_approved(x) for x in ("maker", "decider", "sender", "reader", "asker", "other")}
    assert made == dict.fromkeys(("maker", "decider", "sender", "reader"), True) | {
        "asker": False, "other": False}  # fmt: skip


async def test_a_locked_plan_that_no_longer_has_its_hash_is_not_handed_on(monkeypatch):
    plan = {**_protocol(), "critique": None, "dry_run": None}
    kept = {"protocol": plan, "lock_hash": lock_hash(Protocol.model_validate(plan))}

    async def creation(*_args):
        return SimpleNamespace(payload={"data": kept})

    monkeypatch.setattr(hand_on.objects, "creation", creation)
    design = SimpleNamespace(object_id="d1", title="Plan", status="committed", run_source=None,
                             run_sources=[],
                             committed={"version": 2}, data_workspace_id="ws")  # fmt: skip
    handed = await hand_on._locked(None, None, design)
    assert handed["lock_hash"] == kept["lock_hash"]
    kept["protocol"] = {**plan, "decisions": {**plan["decisions"], "sesoi": 0.01}}
    with pytest.raises(APIError) as refused:
        await hand_on._locked(None, None, design)
    assert refused.value.code == "LOCK_BROKEN"


def _committed(monkeypatch, plans: dict[str, dict[str, Any]]) -> list[Any]:
    """A locked design for each plan, by its id."""

    async def creation(_db, _project, object_id, _version):
        plan = plans[object_id]
        return SimpleNamespace(payload={"data": {
            "protocol": plan, "lock_hash": lock_hash(Protocol.model_validate(plan))}})  # fmt: skip

    monkeypatch.setattr(hand_on.objects, "creation", creation)
    return [
        SimpleNamespace(object_id=k, title=k, status="committed", locked=True, run_source=None,
                        run_sources=[],
                        committed={"version": 2}, data_workspace_id="ws",
                        question=SimpleNamespace(family=None))
        for k in plans
    ]  # fmt: skip


async def test_only_the_run_function_the_dry_run_checked_is_handed_on(monkeypatch):
    checked = "def run():\n    return 1\n"
    plan = {**_protocol(), "critique": None, "dry_run": None,
            "run_function_sha256": hand_on.sha256(checked)}  # fmt: skip
    (design,) = _committed(monkeypatch, {"d1": plan})
    design.run_source = checked
    assert (await hand_on._locked(None, None, design))["run_source"] == checked
    # a newer version with other code takes nothing from the locked one, whatever became of it
    design.run_source = checked.replace("1", "2")
    design.run_sources = [checked, design.run_source]
    for design.status in ("draft", "proposed", "rejected"):
        assert (await hand_on._locked(None, None, design))["run_source"] == checked
    design.run_sources = [design.run_source]
    with pytest.raises(APIError) as refused:
        await hand_on._locked(None, None, design)
    assert refused.value.code == "RUN_FUNCTION_CHANGED"


async def test_a_family_is_handed_on_only_on_one_data_version(monkeypatch):
    plan = {**_protocol(), "critique": None, "dry_run": None}
    # H1 and H2 are locked, the plan of H3 is a draft and H4 has none: the locked ones go
    family = FamilyFacts(key="f", members=[
        {"id": h, "statement": f"{h} holds"} for h in ("H1", "H2", "H3", "H4")])  # fmt: skip
    plan["family"] = {
        **family.model_dump(mode="json"), "this": "H1", "primary": 4, "combine": "holm",
        "alpha": 0.05, "text": "Holm",
    }  # fmt: skip
    plans = {"d1": plan, "d2": copy.deepcopy(plan)}
    plans["d2"]["family"]["this"] = "H2"
    members = _committed(monkeypatch, plans)
    draft = SimpleNamespace(object_id="d3", title="d3", status="draft", committed=None,
                            locked=False, question=SimpleNamespace(family=family))  # fmt: skip
    members.append(draft)
    for m in members:
        m.question.family, m.question.hypothesis, m.family_choice = family, {}, None
        m.closed = False

    async def of_family(*_args):
        return members

    async def nothing(*_args, **_kwargs):
        return None

    async def create(*_args, data, summary, **_kwargs):
        return {**data, "summary": summary}

    monkeypatch.setattr(hand_on, "family_members", of_family)
    monkeypatch.setattr(hand_on.runs, "ensure_open", nothing)
    monkeypatch.setattr(hand_on.objects, "create_object", create)
    db, workspace = SimpleNamespace(scalar=nothing), SimpleNamespace(id=UUID(int=1), project_id=1)
    handed = await hand_on.hand_on(db, None, workspace, "f", actor_user_id=UUID(int=2))
    assert handed["data"]["clean_sha256"] == "a" * 64 and len(handed["members"]) == 2
    said = handed["summary"]
    assert "H3 holds" in said and "H4 holds" in said and "H2 holds" not in said
    assert "read once" in said
    plans["d2"]["data"]["clean_sha256"] = "b" * 64
    with pytest.raises(APIError) as refused:
        await hand_on.hand_on(db, None, workspace, "f", actor_user_id=UUID(int=2))
    assert refused.value.code == "FAMILY_DATA_DIFFERS"
    # nor one member on the newer question beside the old lock of another
    plans["d2"]["data"]["clean_sha256"] = "a" * 64
    plans["d2"]["question"]["family"] = family.model_copy(update={"key": "g"}).model_dump()
    with pytest.raises(APIError, match="versions of their data or their question"):
        await hand_on.hand_on(db, None, workspace, "f", actor_user_id=UUID(int=2))
    # and the screen asks the same gate: it said "hand the locked plan on" all the same
    members.remove(draft)
    for m in members:
        m.family_key, m.started = "f", {}
    monkeypatch.setattr(initiative.service, "designs_of", of_family)
    monkeypatch.setattr(initiative, "_current", list)
    told = await initiative.stands(None, db, workspace)
    assert told.what == refused.value.message


@pytest.mark.parametrize(
    ("status", "committed", "refused"),
    [("draft", None, False), ("proposed", None, True), ("draft", {"version": 2}, True)],
)
async def test_how_a_family_is_read_is_fixed_once_a_plan_of_it_was_submitted(
    monkeypatch, status, committed, refused
):
    kept = []

    async def nothing(*_args, **_kwargs):
        return None

    async def member(*_args, **_kwargs):
        return SimpleNamespace(id=UUID(int=1)), None

    async def of_family(*_args):
        return [SimpleNamespace(title="Plan", status=status, committed=committed)]

    async def record(*_args, payload, **_kwargs):
        kept.append(payload["combine"])

    @asynccontextmanager
    async def writes(*_args):
        yield SimpleNamespace(get=nothing)

    for name, fake in {"_workspace": member, "study_writes": writes, "_family_members": of_family,
                       "_ensure_editor": nothing, "append_record": record}.items():  # fmt: skip
        monkeypatch.setattr(routes, name, fake)
    monkeypatch.setattr(routes.build, "record", nothing)
    put = routes.put_family(
        None, None, "f", routes.FamilyPut(combine="all"),
        SimpleNamespace(app=SimpleNamespace(state=None)),
        SimpleNamespace(user=SimpleNamespace(id=UUID(int=2))), SimpleNamespace(commit=nothing),
    )  # fmt: skip
    if refused:
        with pytest.raises(APIError) as error:
            await put
        assert error.value.reason == "FAMILY_READING_FIXED" and kept == []
    else:
        await put
        assert kept == ["all"]
