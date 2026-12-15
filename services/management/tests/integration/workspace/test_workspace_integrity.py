"""The integrity rules in a data Workspace: every run of the sandbox that reads the outcome is a
look of its own, a person (never the agent) is named as who approved a feature or corrected a
column's role (the agent's own settling is named as the agent's)."""

from types import SimpleNamespace
from uuid import UUID

import pytest
from agents.testing import function_call
from logos_agent import ShellRun

from management.workspace.data import service, store
from management.workspace.data.agent import CLAIM_LOWERED
from management.workspace.data.jobs import min_cell_of
from management.workspace.data.sandbox import (
    CLEAN,
    EXPLORATION,
    FEATURES,
    INSTRUCTIONS,
    RUN_LOOK,
    data_sandbox,
)
from management.workspace.models import Workspace
from management.workspace.record import core_id
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import agent_session, at_phase, records
from tests.integration.workspace.test_workspace_data_agent import (
    kinds,
    objects_of,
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
            await box.on_run(
                ShellRun(f"python3 a{i}.py", "succeeded", "shown", 0, {"y": {"n": 240}})
            )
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


async def test_the_thresholds_of_the_record_reach_the_sandbox_the_seal_and_the_overview(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, sealed=False)
        for field, value in (("min_cell", 10), ("seal_fraction", 0.3), ("min_column_charts", 4)):
            changed = await client.post(
                f"{base}/params", headers=s.headers,
                json={"field": field, "value": value, "reason": "the ethics board asks for it"},
            )  # fmt: skip
            assert changed.status_code in (200, 201), changed.text
        context = SimpleNamespace(
            app_state=harness.app.state,
            workspace_id=UUID(ws["id"]),
            user_id=UUID(s.session["user"]["id"]),
            role="assistant",
            model="scripted",
        )
        assert (await data_sandbox(context)).min_cell == 10
        async with harness.factory() as db:
            assert await min_cell_of(harness.app.state, db, UUID(ws["id"])) == 10
            held = await db.get(Workspace, UUID(ws["id"]))
            record = await store.load(db, harness.app.state, held)
        items = service.eda(record)["items"]
        assert len([i for i in items if i["layer"] == "columns"]) == 4
        assert service.seal(record, "random", None, [])["seal"]["fraction"] == 0.3


async def test_a_feature_approval_and_a_role_confirmation_name_the_person(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        person = s.session["user"]["id"]
        sess = await agent_session(client, s, ws["id"], mode="together")
        await at_phase(harness, ws["id"], "treat")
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
        await at_phase(harness, ws["id"], "understand")

        await _say(harness, client, s, ws, sess, function_call(
            "data_propose_meaning",
            {"items": [{"column": "y", "meaning": "the client subscribed", "role": "outcome"}]},
            call_id="m1",
        ))  # fmt: skip
        await _say(harness, client, s, ws, sess, function_call(
            "data_confirm_role",
            {"column": "y", "role": "outcome", "evidence_json": '[{"ref": "column:y"}]',
             "reason": "the subscription the campaign asked for"},
            call_id="r1",
        ))  # fmt: skip
        settled = [m for m in objects_of(await records(harness, ws["id"]), "data.columnmeaning")
                   if m["column"] == "y"]  # fmt: skip
        corrected = await client.post(
            f"{base}/dictionary/y/confirm", json={"role": "outcome"}, headers=s.headers
        )
        assert corrected.status_code == 200, corrected.text
        rows = await records(harness, ws["id"])

    assert approved["state"] == "approved" and approved["reviewer"] == person
    # the agent's settling is named as the agent's, never as the researcher's
    assert settled[-1]["confirmed_by"] == "agent:assistant"
    meanings = [m for m in objects_of(rows, "data.columnmeaning") if m["column"] == "y"]
    assert meanings[-1]["confirmed_by"] == person  # the correction names the person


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
    from logos_dataset.runs import add_run

    from management.workspace.data import service
    from management.workspace.data.jobs import jobs_of
    from management.workspace.record import Actor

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

        await at_phase(harness, ws["id"], "understand")
        sess = await agent_session(client, s, ws["id"], mode="together")
        await _say(harness, client, s, ws, sess, function_call(
            "data_propose_meaning",
            {"items": [{"column": "y", "meaning": "the client subscribed", "role": "outcome"}]},
            call_id="m1",
        ))  # fmt: skip
        await _say(harness, client, s, ws, sess, function_call(
            "data_confirm_role",
            {"column": "y", "role": "outcome", "evidence_json": '[{"ref": "column:y"}]',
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


async def test_the_sandbox_holds_the_table_after_the_recipe_but_not_for_the_blind_critic(
    harness: Harness,
):
    from logos_dataset.rebuild import table_from_bytes

    from management.workspace.data import service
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

    # the agent is told the cleaned table is clean.parquet: the sandbox holds it under that name
    assert CLEAN == "clean.parquet" and "clean.parquet" in INSTRUCTIONS
    raw, clean = table_from_bytes(box.files[FEATURES]), table_from_bytes(box.files[CLEAN])
    assert (raw["pdays"] == 999).any() and not (clean["pdays"] == 999).any()
    assert clean["pdays"].isna().sum() == (raw["pdays"] == 999).sum()
    assert "y" not in clean.columns  # the outcome stays out, as in features.parquet
    assert set(clean.columns) - set(raw.columns) <= set(box.columns)  # its flags may be named
    assert CLEAN not in blind.files and blind.files[FEATURES] == box.files[FEATURES]


async def test_the_project_gives_the_default_thresholds_and_a_new_run_marks_what_they_made(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, sealed=False)
        configuration = f"{s.base.removesuffix('/workspaces')}/configuration"
        # a project may not loosen an integrity rule, and a Workspace sets its own in its record
        loose = await client.patch(
            configuration, json={"version": 0, "set": {"data.min_cell": 3}}, headers=s.headers
        )
        assert loose.status_code == 422 and "integrity rule" in loose.text
        here = await client.patch(
            f"{s.base}/{ws['id']}/configuration",
            json={"version": 0, "set": {"data.min_cell": 8}}, headers=s.headers,
        )  # fmt: skip
        assert here.status_code == 422, here.text
        runs = f"{s.base}/{ws['id']}/runs"
        if not [r for r in (await client.get(runs)).json()["data"] if r["status"] == "running"]:
            opened = await client.post(runs, json={"title": "First"}, headers=s.headers)
            assert opened.status_code == 201, opened.text
        saved = await client.patch(
            configuration, json={"version": 0, "set": {"data.min_cell": 8}}, headers=s.headers
        )
        assert saved.status_code == 200, saved.text
        # the open Run keeps the defaults it was opened with
        async with harness.factory() as db:
            assert await min_cell_of(harness.app.state, db, UUID(ws["id"])) == 5
        (run,) = [r for r in (await client.get(runs)).json()["data"] if r["status"] == "running"]
        ended = await client.post(
            f"{s.base}/{ws['id']}/runs/{run['id']}/finish", headers=s.headers,
            json={"status": "stopped", "reason": "new defaults"},
        )  # fmt: skip
        assert ended.status_code == 200, ended.text
        made = await client.post(
            f"{s.base}/{ws['id']}/runs", json={"title": "Again"}, headers=s.headers
        )
        assert made.status_code == 201, made.text
        async with harness.factory() as db:
            assert await min_cell_of(harness.app.state, db, UUID(ws["id"])) == 8
        stale = [r for r in await records(harness, ws["id"]) if r.kind == "object.stale"]
        assert stale and all("default of min_cell changed" in r.payload["summary"] for r in stale)

        # the Workspace's own change wins over the project's default, and a later default of the
        # same threshold marks nothing it made
        own = await client.post(
            f"{base}/params", headers=s.headers,
            json={"field": "min_cell", "value": 12, "reason": "the ethics board asks for it"},
        )  # fmt: skip
        assert own.status_code in (200, 201), own.text
        await client.patch(
            configuration, json={"version": 1, "set": {"data.min_cell": 9}}, headers=s.headers
        )
        marked = len([r for r in await records(harness, ws["id"]) if r.kind == "object.stale"])
        second = made.json()["data"]
        await client.post(
            f"{s.base}/{ws['id']}/runs/{second['id']}/finish", headers=s.headers,
            json={"status": "stopped", "reason": "again"},
        )  # fmt: skip
        await client.post(f"{s.base}/{ws['id']}/runs", json={"title": "Third"}, headers=s.headers)
        async with harness.factory() as db:
            assert await min_cell_of(harness.app.state, db, UUID(ws["id"])) == 12
        after = len([r for r in await records(harness, ws["id"]) if r.kind == "object.stale"])
        assert after == marked
