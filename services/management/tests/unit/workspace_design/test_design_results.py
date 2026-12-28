"""The design Workspace's results, from a Protocol the platform fills: every number a takeaway
writes is found in the cells its basis names; a failure that could hide a warning is told as one;
the design's agent never reads what Execution measured (no peeking)."""

from __future__ import annotations

import asyncio
import copy
import re
from contextlib import asynccontextmanager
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
from management.workspace.design import hand_on, initiative, intake, reading, results, routes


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
    return {"id": id_, "title": id_, "status": status, "protocol": p,
            "versions": [{"version": 1, "status": status, "hash": "h" * 8}],
            "data": {"rows": 400, "sealed_rows": 100}, "limits": []}  # fmt: skip


MEASURED = [
    {"result": "d1/sealed/C2-C1", "measured_se": 0.0917, "measured_power": 0.2},
    {"result": "d1/development/C2-C1", "measured_se": 0.06, "measured_power": 0.4},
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


def test_expected_and_measured_has_a_row_per_result_in_order_and_names_a_failed_target():
    o = _made()
    rows = next(a for a in o["analyses"] if a["key"] == "expected_and_measured")["rows"]
    assert [r["result"] for r in rows] == ["d1/development/C2-C1", "d1/sealed/C2-C1"]
    failed = [*MEASURED, {"target": "exec-2", "failed": "TimeoutError: slow"}]
    made = results.results([_view(_protocol())], [], [], {}, failed)["overview"]
    rows = made["comparisons"]["expected_and_measured"]
    assert len(rows) == 3 and any("TimeoutError" in r["state"] for r in rows)


def test_the_designs_agent_never_reads_what_execution_measured():
    o = _made(withheld=True)
    text = repr(o)
    assert "0.0917" not in text
    rows = next(a for a in o["analyses"] if a["key"] == "expected_and_measured")["rows"]
    assert rows and all("measured_se" not in r and r["state"].startswith("withheld") for r in rows)
    assert o["withheld"] == results.WITHHELD
    assert any(t["text"] == results.WITHHELD for t in o["takeaways"])


def test_a_failure_that_could_hide_a_warning_is_told_at_importance_5(monkeypatch):
    def broken(h, d, say, n):
        raise RuntimeError("boom")

    groups = tuple((broken, True) if g is results._t_power else (g, w)
                   for g, w in results.GROUPS)  # fmt: skip
    monkeypatch.setattr(results, "GROUPS", groups)
    o = _made()
    told = [t for t in o["takeaways"] if "could not be read" in t["text"]]
    assert told and told[0]["importance"] == 5
    assert o["failed"][0]["may_hide_a_warning"] is True
    shown = {t["text"] for t in o["first_screen"]["most_important"]}
    assert {t["text"] for t in o["takeaways"] if t["importance"] == 5} <= shown


def test_unknown_stays_unknown():
    p = _protocol()
    p["dry_run"].pop("rows")
    view = _view(p)
    view["data"] = {"rows": 400}
    o = results.results([view], [], [], {}, None)["overview"]
    texts = " ".join(t["text"] for t in o["takeaways"])
    assert "an unknown number of rows" in texts and not re.search(r"\b0 rows", texts)
    parts = next(a for a in o["analyses"] if a["key"] == "split_map")["rows"]
    assert not any(r["part"].startswith("left out") for r in parts)
    assert any(r["part"] == "sealed rows" and r["rows"] is None for r in parts)


def test_two_designs_are_compared_over_the_whole_protocol():
    p = _protocol()
    q = copy.deepcopy(p)
    q["estimand"]["population"] = "Another population"
    q["dry_run"]["rows"] = 300
    o = results.results([_view(p), _view(q, "d2", "draft")], [], [], {}, None)["overview"]
    rows = next(a for a in o["analyses"] if a["key"] == "designs_compared")["rows"]
    assert {r["field"] for r in rows} == {"estimand.population", "dry_run.rows"}
    assert {i for t in o["takeaways"] for i in t.get("ids", [])} == {"d1", "d2"}


def test_a_read_that_failed_is_told_as_a_warning_not_as_nothing_measured():
    failed = [{"target": "exec-2", "failed": "TimeoutError: slow"}]
    unread = [{"what": "what the question handed on", "error": "ValueError: bad"}]
    o = results.results([_view(_protocol())], [], [], {}, failed, unread=unread)["overview"]
    told = [t["text"] for t in o["takeaways"] if t["importance"] == 5]
    assert any("TimeoutError" in t for t in told) and any("ValueError" in t for t in told)
    (row,) = o["comparisons"]["expected_and_measured"]
    assert row["state"].startswith("could not be read")


def _linked(monkeypatch, kept_of):
    """Two linked Executions; ``kept_of(id)`` gives what each kept. Returns those computed live."""
    from types import SimpleNamespace

    from management.workspace import kinds, links
    from management.workspace import results as kept_results

    ids = [str(UUID(int=i)) for i in (1, 2)]
    live: list[str] = []

    async def links_of(db, project_id):
        return [{"source": {"workspace_id": "design"}, "status": links.ACCEPTED,
                 "target": {"workspace_id": i}} for i in ids]  # fmt: skip

    async def analysis(app_state, other, actor, key):
        live.append(str(other.id))
        return {"rows": [{"result": f"d1/live/{other.id}"}]}

    async def kept(db, workspace_id):
        return [{"version": 3}, {"version": 2}] if kept_of(str(workspace_id)) else []

    async def read_kept(app_state, db, workspace_id, version):
        assert version == 3
        made = kept_of(str(workspace_id))
        if isinstance(made, Exception):
            raise made
        return {"overview": {"analyses": [{"key": "sensitivity", "rows": made}]}}

    class Db:
        async def get(self, model, id_):
            return SimpleNamespace(id=id_, kind="execution")

    monkeypatch.setattr(links, "links_of", links_of)
    monkeypatch.setattr(
        kinds, "kind_of", lambda k: SimpleNamespace(results=SimpleNamespace(analysis=analysis))
    )
    monkeypatch.setattr(kept_results, "kept", kept)
    monkeypatch.setattr(kept_results, "read_kept", read_kept)
    here = SimpleNamespace(id="design", project_id="p")
    return ids, live, lambda: asyncio.run(reading._measured(None, Db(), here, None))


def test_execution_is_computed_live_only_when_it_kept_no_results(monkeypatch):
    first = str(UUID(int=1))
    ids, live, read = _linked(
        monkeypatch, lambda i: [{"result": "d1/kept"}] if i == first else None
    )
    rows = read()
    assert [r["result"] for r in rows] == ["d1/kept", f"d1/live/{ids[1]}"]
    assert live == [ids[1]]
    # a kept version may be older than the last run: each number says where it was read
    assert "kept as version 3" in rows[0]["read_from"]
    assert "as they stand now" in rows[1]["read_from"]


def test_one_execution_that_fails_leaves_the_others(monkeypatch):
    first = str(UUID(int=1))
    _, _, read = _linked(
        monkeypatch, lambda i: ValueError("bad hash") if i == first else [{"result": "d1/kept"}]
    )
    rows = read()
    assert rows[0] == {"target": first, "failed": "ValueError: bad hash"}
    assert rows[1]["result"] == "d1/kept" and len(rows) == 2


def test_power_without_a_smallest_difference_is_not_assessed():
    p = _protocol()
    p["decisions"]["sesoi"] = None
    p["diagnosis"].update(method="analytic", adequate=None)
    o = results.results([_view(p)], [], [], {}, None)["overview"]
    texts = " ".join(t["text"] for t in o["takeaways"])
    assert "Power not assessed: no smallest difference" in texts


def test_a_number_in_the_prediction_is_not_read_as_the_size_that_matters():
    said = {"prediction": "The gap is 0.3 points", "falsification": "", "statement": "A gap"}
    assert results._sesoi_asked(SimpleNamespace(asked={}, hyp=said))[0] is None
    # a question handed on without a size: the amount the assistant suggests is not the question's
    said["sesoi_suggestion"] = {"value": 0.2}
    handed = SimpleNamespace(asked={"hypothesis": {"id": "H1", "sesoi": None}}, hyp=said)
    assert results._sesoi_asked(handed)[0] is None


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
        SimpleNamespace(object_id=k, title=k, status="committed", run_source=None, run_sources=[],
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
                            question=SimpleNamespace(family=family))  # fmt: skip
    members.append(draft)
    for m in members:
        m.question.family, m.question.hypothesis, m.family_choice = family, {}, None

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
    # and the screen asks the same gate: it said "hand the locked plan on" all the same
    members.remove(draft)
    for m in members:
        m.family_key, m.started = "f", {}
    monkeypatch.setattr(initiative.service, "designs_of", of_family)
    monkeypatch.setattr(initiative, "_current", list)
    told = await initiative.stands(None, db, workspace)
    assert told.what == refused.value.message


def test_the_draft_of_each_hypothesis_is_carried_on():
    def draft(id_, hypothesis, snapshot="q1"):
        question = QuestionFacts(object_id=snapshot, version=1, status="committed",
                                 question_type="describe", text=f"{snapshot} {hypothesis}",
                                 hypothesis={"id": hypothesis})  # fmt: skip
        return SimpleNamespace(object_id=id_, question=question, status="draft", committed=None,
                               handoff={"link_id": "l"})  # fmt: skip

    designs = [draft("d1", "H1"), draft("d2", "H2"), draft("d3", "H2")]
    assert [d.object_id for d in initiative._current(designs)] == ["d1", "d3"]


async def test_the_platform_passes_a_short_unit_on_as_it_is(monkeypatch):
    async def pinned(*_args):
        return dict.fromkeys(intake.PLATFORM_DATA)

    monkeypatch.setattr(intake, "pinned_data", pinned)
    for unit in ("hộ", ""):
        snapshot = SimpleNamespace(document={"question": {"unit": unit}})
        fields = await intake._with_pinned_data(None, None, snapshot, {})
        assert fields["data"].get("unit", "") == unit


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
