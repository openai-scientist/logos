"""The integrity rules in a data Workspace: every run of the sandbox that reads the outcome is a
look of its own, a person (never the agent) is named as who approved a feature or confirmed a
column's role, and not knowing about some columns lowers only those columns."""

from types import SimpleNamespace
from uuid import UUID

import pytest
from agents.testing import assistant_message, function_call
from logos_agent import ShellRun

from management.workspace.data.agent import CLAIM_LOWERED, CLAIM_SCOPED
from management.workspace.data.sandbox import EXPLORATION, RUN_LOOK, data_sandbox
from management.workspace.data.store import core_id
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import agent_session, records, settle, turn
from tests.integration.workspace.test_workspace_data_agent import (
    DONT_KNOW,
    kinds,
    objects_of,
    ready,
)
from tests.integration.workspace.test_workspace_prepare import _approve, _prepared, _say


async def test_two_runs_on_one_load_of_the_outcome_are_two_looks(harness: Harness):
    async with harness.client() as client:
        s, ws, _base = await _prepared(harness, client)
        context = SimpleNamespace(
            app_state=harness.app.state,
            workspace_id=UUID(ws["id"]),
            user_id=UUID(s.session["user"]["id"]),
            role="assistant",
            model="scripted",
        )
        box = await data_sandbox(context)
        box.tables[EXPLORATION] = "0" * 64  # the outcome was loaded once
        made = [
            await box.on_run(ShellRun(f"python3 a{i}.py", "succeeded", "shown", 0, {"y": {"n": 240}}))
            for i in range(2)
        ]
        rows = await records(harness, ws["id"])

    runs = {r["id"]: r for r in objects_of(rows, "data.run")}
    assert {core_id(m) for m in made} <= set(runs)
    assert all(runs[core_id(m)]["reads_outcome"] for m in made)
    looks = [x for x in objects_of(rows, "data.look") if x["check"] == RUN_LOOK]
    assert len(looks) == 2
    assert [core_id(m) in look["based_on"] for m, look in zip(made, looks, strict=True)] == [
        True,
        True,
    ]


async def test_a_feature_approval_and_a_role_confirmation_name_the_person(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        person = s.session["user"]["id"]
        sess = await agent_session(client, s, ws["id"], mode="together")
        await _say(harness, client, s, ws, sess, function_call(
            "data_propose_feature",
            {"kind": "ratio", "name": "income_per_age", "columns": ["income", "age"],
             "reason": "income for each year of age"},
            call_id="f1",
        ))  # fmt: skip
        (feature,) = (await client.get(f"{base}/features")).json()["data"]
        await _say(harness, client, s, ws, sess, function_call(
            "data_approve_feature", {"feature_id": feature["id"]}, call_id="a1"
        ))  # fmt: skip
        await _approve(harness, client, s, ws, sess, "a1", "together")
        (approved,) = (await client.get(f"{base}/features")).json()["data"]

        await _say(harness, client, s, ws, sess, function_call(
            "data_propose_meaning",
            {"column": "y", "meaning": "the client subscribed", "role": "outcome"},
            call_id="m1",
        ))  # fmt: skip
        await _say(harness, client, s, ws, sess, function_call(
            "data_confirm_role", {"column": "y", "role": "outcome"}, call_id="r1"
        ))  # fmt: skip
        await _approve(harness, client, s, ws, sess, "r1", "together")
        rows = await records(harness, ws["id"])

    assert approved["state"] == "approved" and approved["reviewer"] == person
    meanings = [m for m in objects_of(rows, "data.columnmeaning") if m["column"] == "y"]
    assert meanings[-1]["confirmed_by"] == person
    assert not any(str(m.get("confirmed_by") or "").startswith("agent:") for m in meanings)


async def test_not_knowing_about_one_column_lowers_that_column_not_the_workspace(
    harness: Harness,
):
    question = {
        "question": "Was income asked before or after the offer?",
        "kind": "fact",
        "options": ["before", "after"],
        "safe_default": "treat income as exploratory",
        "columns": ["income"],
    }
    steps = [
        [function_call("ask_researcher", question, call_id="q1")],
        [assistant_message("noted")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps, seal=True)
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        url = f"{w.s.base}/{w.ws['id']}/sessions/{w.session['id']}/approvals"
        done = await client.post(
            url, json={"decisions": [{"call_id": "q1", "approve": True, "answer": DONT_KNOW}]},
            headers=w.s.headers,
        )  # fmt: skip
        assert done.status_code == 202, done.text
        await settle(harness)
        rows = await records(harness, w.ws["id"])

    assert CLAIM_LOWERED not in kinds(rows) and kinds(rows).count(CLAIM_SCOPED) == 1
    (scoped,) = [r.payload for r in rows if r.kind == CLAIM_SCOPED]
    assert scoped["columns"] == ["income"]
    (limit,) = objects_of(rows, "data.limitation")
    assert limit["kind"] == "unanswered_question" and limit["columns"] == ["income"]


# ---- the outcome is declared before code runs -------------------------------------------------


async def _unchecked_outcome(harness, client):
    """A data Workspace whose version was checked with no outcome declared."""
    from tests.helpers.datasets import upload_dataset
    from tests.integration.workspace.helpers import study, workspace
    from tests.integration.workspace.test_workspace_data import _job, table

    s = await study(harness, client)
    harness.app.state.workspace_toolkits = None
    harness.app.state.workspace_sandbox = lambda: ("client", "options")  # a sandbox exists
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    up = await upload_dataset(client, s.session, s.project["id"], content=table(), filename="b.csv")
    body = {"dataset_version_id": up.json()["data"]["latest_version"]["id"]}
    await _job(harness, client, base, await client.post(f"{base}/checks", json=body,
                                                         headers=s.headers))  # fmt: skip
    context = SimpleNamespace(
        app_state=harness.app.state,
        workspace_id=UUID(ws["id"]),
        user_id=UUID(s.session["user"]["id"]),
        role="assistant",
        model="scripted",
    )
    return s, ws, base, context


async def test_no_sandbox_starts_before_the_outcome_is_declared_and_a_late_one_lowers_the_claim(
    harness: Harness,
):
    from logos_agent import Refused
    from logos_data.runs import add_run

    from management.workspace.data import service
    from management.workspace.data.jobs import jobs_of
    from management.workspace.data.store import Actor

    async with harness.client() as client:
        s, ws, base, context = await _unchecked_outcome(harness, client)
        box = await data_sandbox(context)
        assert not box.declared and not box.available
        (shell,) = box.tools()
        with pytest.raises(Refused, match="outcome is not declared"):
            await shell.fn(cmd="python3 -c 'print(1)'")

        actor = Actor("user", context.user_id, "test")
        jobs = jobs_of(harness.app.state)

        def no_outcome_then_a_run(r):
            service.cleaning(r).declare_no_outcome()
            version = service.cleaning(r).version.id
            return add_run(r, command="python3 a.py", image="img", status="ok", version_id=version)

        made = await jobs.run(harness.app.state, context.workspace_id, no_outcome_then_a_run, actor)
        box = await data_sandbox(context)
        assert box.declared and box.available
        harness.app.state.workspace_sandbox = lambda: None  # the turns below run no code

        sess = await agent_session(client, s, ws["id"], mode="together")
        await _say(harness, client, s, ws, sess, function_call(
            "data_propose_meaning",
            {"column": "y", "meaning": "the client subscribed", "role": "outcome"},
            call_id="m1",
        ))  # fmt: skip
        await _say(harness, client, s, ws, sess, function_call(
            "data_confirm_role", {"column": "y", "role": "outcome"}, call_id="r1"
        ))  # fmt: skip
        await _approve(harness, client, s, ws, sess, "r1", "together")
        rows = await records(harness, ws["id"])

    outcomes = [c for c in objects_of(rows, "data.constraint") if c["kind"] == "outcome"]
    assert outcomes and outcomes[-1]["columns"] == ["y"]
    (late,) = [x for x in objects_of(rows, "data.look") if x["check"] == "late_outcome"]
    assert late["based_on"] == [made.id] and late["columns"] == ["y"]
    assert kinds(rows).count(CLAIM_LOWERED) == 1
    limits = [x["kind"] for x in objects_of(rows, "data.limitation")]
    assert "outcome_read_before_declared" in limits


# ---- level names a code may need ----------------------------------------------------------------


def test_a_level_held_by_min_cell_rows_is_a_word_and_a_rarer_one_is_withheld():
    import pandas as pd
    from logos_agent import CellDisclosure, Withheld

    from management.workspace.data.sandbox import levels

    frame = pd.DataFrame({"sex": ["male"] * 6 + ["Male "] * 5 + ["Nguyen Van A"], "age": range(12)})
    words = levels(frame, 5)
    assert words == ["Male ", "male"]
    disclosure = CellDisclosure(min_cell=5)
    shown = {"by_level": {"male": {"n": 6}, "Male ": {"n": 5}}}
    assert disclosure.check(shown, allowed=frozenset([*words, "by_level"])) == shown
    with pytest.raises(Withheld):
        disclosure.check(
            {"by_level": {"Nguyen Van A": {"n": 1}}}, allowed=frozenset([*words, "by_level"])
        )
