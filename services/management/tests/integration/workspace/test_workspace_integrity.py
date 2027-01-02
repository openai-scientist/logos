"""The integrity rules in a data Workspace: every run of the sandbox that reads the outcome is a
look of its own, a person (never the agent) is named as who approved a feature or corrected a
column's role (the agent's own settling is named as the agent's)."""

import json
from types import SimpleNamespace
from uuid import UUID

import pytest
from agents.testing import function_call
from logos_agent import ShellRun

from management.workspace.data import service
from management.workspace.data.agent import CLAIM_LOWERED
from management.workspace.data.sandbox import (
    CLEAN,
    EXPLORATION,
    FEATURES,
    RUN_LOOK,
    data_sandbox,
)
from management.workspace.record import core_id
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    at_phase,
    records,
)
from tests.integration.workspace.test_workspace_data import _job
from tests.integration.workspace.test_workspace_data_agent import (
    _docker,
    kinds,
    needs_docker,
    objects_of,
)
from tests.integration.workspace.test_workspace_prepare import (
    _prepared,
    _received,
    _say,
)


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
            await box.on_run(ShellRun(f"python3 a{i}.py", "succeeded", "shown", 0, output))
            for i, output in enumerate(
                ({"y": {"n": 240}}, {"tests": [{"column": "age", "p_value": 0.2}] * 7})
            )
        ]
        rows = await records(harness, ws["id"])

    runs = {r["id"]: r for r in objects_of(rows, "data.run")}
    assert {core_id(m) for m in made} <= set(runs)
    assert all(runs[core_id(m)]["reads_outcome"] for m in made)
    looks = [x for x in objects_of(rows, "data.look") if x["check"] == RUN_LOOK]
    assert [x["comparisons"] for x in looks] == [1, 7]  # each test a run prints is counted
    assert [core_id(m) in look["based_on"] for m, look in zip(made, looks, strict=True)] == [
        True,
        True,
    ]


# ---- the outcome is declared before code runs -------------------------------------------------


async def _unchecked_outcome(harness, client):
    """A data Workspace whose version was checked with no outcome declared."""
    from tests.helpers.datasets import upload_dataset
    from tests.integration.workspace.helpers import read_names, study, workspace
    from tests.integration.workspace.test_workspace_data import table

    s = await study(harness, client)
    harness.app.state.workspace_toolkits = None
    harness.app.state.workspace_sandbox = lambda: ("client", "options")  # a sandbox exists
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    up = await upload_dataset(client, s.session, s.project["id"], content=table(), filename="b.csv")
    await read_names(client, s, up.json()["data"]["id"])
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


async def test_an_outcome_declared_after_code_ran_lowers_the_claim(
    harness: Harness,
):
    from logos_dataset.runs import add_run

    from management.workspace.data.jobs import jobs_of
    from management.workspace.record import Actor

    async with harness.client() as client:
        s, ws, base, context = await _unchecked_outcome(harness, client)
        actor = Actor("user", context.user_id, "test")
        jobs = jobs_of(harness.app.state)

        def a_run(r):
            version = service.cleaning(r).version.id
            return add_run(r, command="python3 a.py", image="img", status="ok", version_id=version)

        made = await jobs.run(harness.app.state, context.workspace_id, a_run, actor)
        assert (await data_sandbox(context)).available  # no declaration opens or closes it
        harness.app.state.workspace_sandbox = lambda: None  # the turns below run no code

        await at_phase(harness, ws["id"], "understand")
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess, function_call(
            "data_declare_outcome",
            {"column": "y", "positive": "yes", "rests_on": "assumed",
             "reason": "the subscription the campaign asked for"},
            call_id="r1",
        ))  # fmt: skip
        rows = await records(harness, ws["id"])

    outcomes = [c for c in objects_of(rows, "data.constraint") if c["kind"] == "outcome"]
    assert outcomes and outcomes[-1]["columns"] == ["y"]
    (late,) = [x for x in objects_of(rows, "data.look") if x["check"] == "late_outcome"]
    assert late["based_on"] == [made.id] and late["columns"] == ["y"]
    assert kinds(rows).count(CLAIM_LOWERED) == 1
    limits = [x["kind"] for x in objects_of(rows, "data.limitation")]
    assert "outcome_read_before_declared" in limits


async def test_the_sandbox_holds_the_table_after_the_recipe_but_not_for_the_blind_critic(
    harness: Harness,
):
    from logos_dataset.rebuild import table_from_bytes

    from management.workspace.data.jobs import jobs_of
    from management.workspace.record import Actor

    async with harness.client() as client:
        s, ws, _base = await _prepared(harness, client)
        context = SimpleNamespace(
            app_state=harness.app.state,
            workspace_id=UUID(ws["id"]),
            user_id=UUID(s.session["user"]["id"]),
            role="assistant",
            model="scripted",
        )
        assert CLEAN not in (await data_sandbox(context)).files  # no step yet

        def code_to_missing(r):
            work = service.cleaning(r)
            step = work.propose(
                "to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"},
                reason="999 is the documented code for no earlier contact", by="ana",
            )  # fmt: skip
            work.approve(step.id, "ana", "the codebook says so")

        actor = Actor("user", context.user_id, "test")
        await jobs_of(harness.app.state).run(
            harness.app.state, context.workspace_id, code_to_missing, actor
        )
        box = await data_sandbox(context)
        blind = await data_sandbox(context, clean=False)

    raw, clean = table_from_bytes(box.files[FEATURES]), table_from_bytes(box.files[CLEAN])
    assert (raw["pdays"] == 999).any() and not (clean["pdays"] == 999).any()
    assert clean["pdays"].isna().sum() == (raw["pdays"] == 999).sum()
    assert "y" not in clean.columns  # the outcome stays out, as in features.parquet
    assert set(clean.columns) - set(raw.columns) <= set(box.columns)  # its flags may be named
    assert CLEAN not in blind.files and blind.files[FEATURES] == box.files[FEATURES]


@pytest.mark.slow  # the container is what is tested
@needs_docker
async def test_no_copy_of_the_table_outlives_a_declaration_or_a_seal(harness: Harness):
    """Code saves the table before the outcome is declared, and the rows it loaded before the
    seal: afterwards neither is there to be read without a look."""

    def code(text: str, call_id: str):
        cmd = f'python3 -c "import pandas as pd; {text}"'
        return function_call("exec_command", {"cmd": cmd}, call_id=call_id)

    async with harness.client() as client:
        s, ws, _base, _context = await _unchecked_outcome(harness, client)
        harness.app.state.workspace_sandbox = _docker
        await at_phase(harness, ws["id"], "understand")
        sess = await agent_session(client, s, ws["id"])
        look = "print(sorted(pd.read_parquet('{}').columns))"
        await _say(
            harness, client, s, ws, sess,
            code("pd.read_parquet('features.parquet').to_parquet('mine.parquet')", "save"),
            code(look.format("mine.parquet"), "before"),
            function_call("data_declare_outcome",
                          {"column": "y", "rests_on": "assumed", "reason": "r"}, call_id="y"),
            code(look.format("mine.parquet"), "copy"),
            code(look.format("features.parquet"), "table"),
            function_call("data_load_outcome", {}, call_id="load"),
            code("pd.read_csv('exploration.csv').to_csv('all.csv')", "all"),
            function_call("data_seal", {"method": "random", "fraction": 0.2, "reason": "r"},
                          call_id="seal"),
            code("print(len(pd.read_csv('all.csv')))", "copy2"),
            code("print(len(pd.read_csv('exploration.csv')))", "rows"),
        )  # fmt: skip
        runs = objects_of(await records(harness, ws["id"]), "data.run")
    assert "'y'" in _received(s, "before")
    for call in ("copy", "copy2", "rows"):
        assert "FileNotFoundError" in _received(s, call), call
    assert json.loads(_received(s, "table"))["execution_status"] == "succeeded"
    assert "'y'" not in _received(s, "table")
    for call in ("y", "seal"):
        assert "starts again" in _received(s, call)
    # only the run with the loaded rows is a look; none after the seal is
    assert [r["reads_outcome"] for r in runs] == [False] * 4 + [True] + [False] * 2


async def test_what_the_agent_assumes_stays_an_assumption_whatever_it_quotes(harness: Harness):
    async with harness.client() as client:
        s, ws, base, _context = await _unchecked_outcome(harness, client)
        harness.app.state.workspace_sandbox = lambda: None  # no code runs in this test
        await at_phase(harness, ws["id"], "understand")
        sess = await agent_session(client, s, ws["id"])
        unknown = {"evidence": [{"ref": "message", "quote": "go"}], "rests_on": "assumed"}
        await _say(
            harness, client, s, ws, sess,
            function_call("data_describe_columns", {"items": [
                {"columns": ["age"], "meaning": "the age", "measured": "before_groups",
                 **unknown},
                {"columns": ["income"], "meaning": "the income", "role": "measure"},
            ]}, call_id="first"),
            function_call("data_describe_columns", {"items": [
                {"columns": ["income"], "role": "weight"},
                {"columns": ["city"], "meaning": "the city", "rests_on": "source"},
            ]}, call_id="role"),
            function_call("data_declare_outcome", {
                "column": "y", "positive": "yes", "reason": "r", **unknown}, call_id="y"),
        )  # fmt: skip
        rows = await records(harness, ws["id"])
    first = json.loads(_received(s, "first"))["columns"]
    assert first["age"]["sourced"] is False
    (timing,) = [r.payload for r in rows if r.kind == "fact.stated"]
    assert (timing["subject"], timing["status"]) == ("age", "assumed")
    role = json.loads(_received(s, "role"))
    assert role["columns"]["income"]["role"] == "weight"  # a role given alone is kept
    assert "nothing cited says it" in role["refused"]["city"]
    declared = [c for c in objects_of(rows, "data.constraint")
                if c["kind"] in ("outcome", "positive_class")]  # fmt: skip
    assert [c["assumed"] for c in declared] == [True, True]
