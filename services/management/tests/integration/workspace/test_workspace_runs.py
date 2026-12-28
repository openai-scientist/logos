"""The Runs of a Workspace and the links between Workspaces, through the API.

Runs: one open at a time, numbered, finished once with how it ended, what it made and what it
cost; a turn of the agent opens one; a pinned input names the Run of the other Workspace that
made it; every Run of the project in one history.

Links: a researcher asks to hand a completed Run's handoff to a question Workspace; only a
Project Manager decides, on the version they read; asked for changes, the researcher revises;
approved with conditions, the researcher accepts and the question Workspace's next Run starts
from the approved version, or declines and nothing starts."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from uuid import UUID

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from httpx import AsyncClient
from logos_agent import Refused, Role
from logos_design.inputs import DesignInput, tightened
from logos_design.model import DataFacts
from logos_question import proposals
from logos_question.handoff import document_hash
from logos_question.objects import Appraisal, Critique, Decision, Purpose
from sqlalchemy import select, update

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.workspace import context as source_context
from management.workspace import kinds as workspace_kinds
from management.workspace import objects, results, waiting
from management.workspace import review as reviews
from management.workspace.data import critic as data_critic
from management.workspace.data import lifecycle
from management.workspace.design import intake
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.question import critic as question_critic
from management.workspace.question import store as question_store
from management.workspace.record import Actor, append_record, study_reads, study_writes
from management.workspace.turns import WorkspaceContext, read_input_tool, turns_of
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.notifications import kinds
from tests.helpers.projects import add_member
from tests.integration.workspace.helpers import (
    agent_session,
    hand_on,
    records,
    settle,
    study,
    turn,
    verify,
    workspace,
)
from tests.integration.workspace.test_chat_contract import ask
from tests.integration.workspace.test_dataset_lifecycle import _approve, _published, _step
from tests.integration.workspace.test_workspace_context import _upload
from tests.integration.workspace.test_workspace_data_agent import sent
from tests.integration.workspace.test_workspace_design import _dry_run, _local_sandbox
from tests.integration.workspace.test_workspace_multi_outcome import _two_outcome_workspace
from tests.integration.workspace.test_workspace_prepare import _prepared, _say

ORIGIN = "http://localhost:3000"


async def _post(client, path: str, body: dict, headers: dict):
    return await client.post(path, json=body, headers=headers)


def _runs_base(s, ws) -> str:
    return f"{s.base}/{ws['id']}/runs"


async def _start(client, s, ws, title="Survey", **body) -> dict:
    made = await _post(client, _runs_base(s, ws), {"title": title, **body}, s.headers)
    assert made.status_code == 201, made.text
    return made.json()["data"]


async def _finish(client, s, ws, run_id, status="completed", reason=None):
    return await _post(
        client, f"{_runs_base(s, ws)}/{run_id}/finish", {"status": status, "reason": reason},
        s.headers,
    )  # fmt: skip


async def test_a_workspace_keeps_its_runs_one_after_another_and_never_rewrites_one(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base, opened_from = await _two_outcome_workspace(harness, client, "explore")
        assert (await client.get(_runs_base(s, ws))).json()["data"] == []
        first = await _start(client, s, ws, purpose="read the data")
        assert (first["number"], first["status"], first["trigger"]) == (1, "running", "user")
        # the Run names the data it reads: the version opened, its hashes, the revision
        (primary,) = first["datasets"]
        assert (primary["version_id"], primary["kind"], primary["role"]) == (
            opened_from, "intake", "primary")  # fmt: skip
        assert primary["sha256"] and primary["output_sha256"] and primary["dataset_name"]
        assert primary["revision"]["number"] == 1
        env = first["environment"]
        assert env["models"]["source"].startswith("app.state.workspace_models")
        assert env["packages"]["logos-dataset"] and env["suite_version"]
        again = await _post(client, _runs_base(s, ws), {"title": "x"}, s.headers)
        assert again.status_code == 409 and "RUN_OPEN" in again.text
        await verify(harness, client, s, base)
        published = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert published.status_code == 201, published.text
        done = await _finish(client, s, ws, first["id"])
        assert done.status_code == 200, done.text
        ended = done.json()["data"]
        assert ended["status"] == "completed" and ended["finished_by"]
        outputs = ended["outputs"]
        assert outputs["published_versions"] == [published.json()["data"]["id"]]
        (made,) = outputs["published_datasets"]
        assert (made["version_id"], made["kind"], made["number"]) == (
            published.json()["data"]["id"], "published", 1)  # fmt: skip
        assert made["output_sha256"] and made["dataset_id"] == primary["dataset_id"]
        assert ended["datasets_at_end"][0]["version_id"] == opened_from
        assert any(o["kind"] == "data.handoff" for o in outputs["objects"])
        assert ended["metrics"]["records"] > 0 and ended["metrics"]["wall_seconds"] >= 0
        twice = await _finish(client, s, ws, first["id"])
        assert twice.status_code == 409 and "RUN_FINISHED" in twice.text
        second = await _start(client, s, ws, title="Do it again")
        assert second["number"] == 2
        stopped = await _finish(client, s, ws, second["id"], "stopped", "a change of direction")
        assert stopped.json()["data"]["reason"] == "a change of direction"
        listed = (await client.get(_runs_base(s, ws))).json()["data"]
        assert [r["number"] for r in listed] == [2, 1]
        history = (await client.get(f"{s.base[: -len('/workspaces')]}/history")).json()["data"]
        assert [(h["number"], h["workspace"]["name"]) for h in history][:2] == [
            (2, ws["name"]), (1, ws["name"])]  # fmt: skip
        page = await client.get(f"{_runs_base(s, ws)}/{first['id']}", params={"limit": 2})
        detail = page.json()["data"]
        assert len(detail["records"]) == 2 and detail["next_after"] == detail["records"][-1]["seq"]
        assert all(first["seq"]["from"] < r["seq"] < ended["seq"]["to"]
                   for r in detail["records"])  # fmt: skip


async def test_a_turn_opens_a_run_and_a_run_cannot_end_under_a_turn(harness: Harness):
    async with harness.client() as client:
        s, ws, _ = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess, function_call("data_findings", {}, call_id="f1"))
        (opened,) = (await client.get(_runs_base(s, ws))).json()["data"]
        assert (opened["trigger"], opened["status"]) == ("turn", "running")
        live = (await client.get(f"{_runs_base(s, ws)}/{opened['id']}")).json()["data"]
        assert live["metrics"]["turns"] == 1 and live["metrics"]["tool_calls"] >= 1
        async with harness.factory() as db:
            await db.execute(
                update(AgentSession).where(AgentSession.id == UUID(sess["id"]))
                .values(status="running")
            )  # fmt: skip
            await db.commit()
        alive = asyncio.create_task(asyncio.sleep(3600))
        turns_of(harness.app.state).starting[UUID(sess["id"])] = alive
        busy = await _finish(client, s, ws, opened["id"], "stopped", "enough")
        assert busy.status_code == 409 and "RUN_BUSY" in busy.text
        alive.cancel()
        await asyncio.gather(alive, return_exceptions=True)
        # its process is gone, so the row alone holds nothing
        ended = await _finish(client, s, ws, opened["id"], "stopped", "enough")
        assert ended.status_code == 200, ended.text


async def test_stopping_a_run_closes_the_card_nobody_answered(harness: Harness):
    """The person stopped the study over an open question: the session was held by it for good."""
    async with harness.client() as client:
        s, ws, _ = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"])
        question = ask("What is one row?", ["one client", "one call"])
        await _say(harness, client, s, ws, sess,
                   function_call("ask_researcher", question, call_id="q1"))  # fmt: skip
        (run,) = (await client.get(_runs_base(s, ws))).json()["data"]
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            row = await db.get(AgentSession, UUID(sess["id"]))  # one sent as the turn paused
            row.run_state = json.dumps({**json.loads(row.run_state), "inbox": ["Income is in €"]})
        ended = await _finish(client, s, ws, run["id"], "stopped", "enough")
        assert ended.status_code == 200, ended.text
        async with study_reads(harness.app.state) as db:
            held = await db.get(Workspace, UUID(ws["id"]))
        line = (await waiting.stands(harness.app.state, held, []))["line"]
        # a new Run is opened by the next message, and the model is asked nothing left hanging
        s.model = ScriptedModel([[assistant_message("Here I am.")]])
        await turn(harness, client, s, ws["id"], sess["id"], "go on")
        await settle(harness)
        rows = await records(harness, ws["id"])
    assert {"role": "user", "content": "Income is in €"} in s.model.calls[0].input
    assert "What is one row?" not in line and "stopped" in line
    assert not [r for r in rows if r.kind == "approval.decided"]  # nobody declined it
    (closed,) = [r for r in rows if r.payload.get("reason") == "run_ended"]
    assert closed.kind == "turn.finished" and closed.actor_kind == "platform"
    assert "Here I am." in [r.payload.get("text") for r in rows if r.kind == "message.done"]


async def _published_run(harness, client, *, sealed=False):
    """A data Workspace whose Run #001 published a version (so committed a handoff) and is
    completed, and a question Workspace."""
    purpose = "predict_or_test" if sealed else "explore"
    s, ws, base, _ = await _two_outcome_workspace(
        harness, client, purpose, seal_before_checks=sealed
    )

    async def build():
        run = await _start(client, s, ws, title="Prepare the data")
        if sealed:
            timing = await _post(
                client,
                f"{base}/handoff/answers",
                {"column": "city", "known_before": True,
                 "reason": "City is recorded at enrollment, before annual income is measured."},
                s.headers,
            )  # fmt: skip
            assert timing.status_code == 201, timing.text
        await verify(harness, client, s, base)
        published = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert published.status_code == 201, published.text
        open_link = await _post(
            client, f"{s.base[: -len('/workspaces')]}/links",
            {"source_workspace_id": ws["id"], "target_workspace_id": ws["id"], "run_id": run["id"],
             "message": "x"}, s.headers,
        )  # fmt: skip
        assert open_link.status_code == 422  # a link goes to another kind of Workspace
        question = await workspace(client, s, kind="question", name="Hypotheses")
        early = await _post(
            client, f"{s.base[: -len('/workspaces')]}/links",
            {"source_workspace_id": ws["id"], "target_workspace_id": question["id"],
             "run_id": run["id"], "message": "x"}, s.headers,
        )  # fmt: skip
        assert early.status_code == 422 and "RUN_NOT_COMPLETED" in early.text
        assert (await _finish(client, s, ws, run["id"])).status_code == 200
        return question, run

    question, run = await harness.remembered(client, ("published_run",), build)
    return s, ws, question, run


async def _publish_new_revision(harness, client, s, workspace):
    revision = await _step(
        client, s, workspace, 1, kind="cast", columns=["age"], params={"to": "text"}
    )
    revision = await _approve(client, s, workspace, revision)
    return await _published(harness, client, s, workspace, revision["number"])


async def test_a_literature_only_run_stays_literature_only_in_a_project_with_data(harness: Harness):
    async with harness.client() as client:
        s, _, question, _ = await _published_run(harness, client)
        chosen = await _upload(client, s, "method.txt", b"Description of the method", "text/plain")
        other = await _upload(client, s, "unused.txt", b"A different document", "text/plain")
        intake = {"mode": "literature_only", "documents": [{"file_id": chosen["id"]}],
                  "public_sources": "selected_only"}  # fmt: skip
        opened = await _start(client, s, question, question_intake=intake)
        assert opened["question_intake"]["documents"] == [
            {"file_id": chosen["id"], "sha256": chosen["sha256"], "name": "method.txt"}
        ]
        base = f"{s.base}/{question['id']}/question"
        data = (await client.get(f"{base}/progress")).json()["data"]["data"]
        assert data["workspace_id"] is None and data["pin_status"] == "na"
        manifest = await source_context.assemble(harness.app.state, UUID(question["id"]))
        assert [(i.title, i.source) for i in manifest.items] == [("method.txt", "project_document")]
        with pytest.raises(Refused, match="no document"):
            await source_context.document_text(
                harness.app.state, UUID(question["id"]), f"doc:{other['sha256'][:12]}"
            )
        assert (
            await _finish(client, s, question, opened["id"], "abandoned", "Try with data")
        ).is_success
        await _start(client, s, question, question_intake={**intake, "mode": "dsw"})
        missing = (await client.get(f"{base}/progress")).json()["data"]["data"]
        assert missing["workspace_id"] is None and missing["pin_status"] == "fail"
        assert missing["pin_reason"]


async def test_equal_artifacts_in_separate_research_runs_have_distinct_refs(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        question = await workspace(client, s, kind="question")
        base = f"{s.base}/{question['id']}/question"
        intake = {"mode": "literature_only", "public_sources": "selected_only"}
        first = await _start(client, s, question, question_intake=intake)
        purpose = {"use": "Understand student attendance", "if_a": "Review transport",
                   "if_b": "Review schedules"}  # fmt: skip
        original = await _post(client, f"{base}/purpose", purpose, s.headers)
        assert original.status_code == 201, original.text
        ended = await _finish(client, s, question, first["id"], "abandoned", "Fresh study")
        assert ended.is_success, ended.text
        second = await _start(client, s, question)
        repeated = await _post(client, f"{base}/purpose", purpose, s.headers)
        assert repeated.status_code == 201, repeated.text
        short = repeated.json()["data"]["id"]
        assert short == original.json()["data"]["id"]
        output = [
            row.object_id
            for row in await records(harness, question["id"])
            if row.kind == "object.committed" and row.object_kind == "question.purpose"
        ]
        assert len(output) == 2 and output[0] != output[1]
        read = read_input_tool(WorkspaceContext(
            app_state=harness.app.state, workspace_id=UUID(question["id"]),
            study_id=UUID(s.project["id"]), kind="question", user_id=UUID(second["started_by"]),
            role="assistant", model="test",
        )).fn  # fmt: skip
        with pytest.raises(Refused, match="outside the current Research Run"):
            await read(output[0])
        current = await read(short)
        assert current.refs[0]["id"] == output[1] and current.data["use"] == purpose["use"]


async def test_an_accepted_question_intake_keeps_its_data_and_file_versions(harness: Harness):
    async with harness.client() as client:
        s, data, question, run = await _published_run(harness, client)
        chosen = await _upload(client, s, "codebook.txt", b"Definitions", "text/plain")
        project = s.base[: -len("/workspaces")]
        made = await _post(
            client, f"{project}/links",
            {"source_workspace_id": data["id"], "target_workspace_id": question["id"],
             "run_id": run["id"], "message": "Study the dataset",
             "question_intake": {"mode": "dsw", "documents": [{"file_id": chosen["id"]}],
                                 "public_sources": "selected_only"}},
            s.headers,
        )  # fmt: skip
        assert made.status_code == 201, made.text
        request = made.json()["data"]
        assert request["question_intake"]["documents"][0]["sha256"] == chosen["sha256"]
        base = f"{project}/links/{request['id']}"
        approved = await _post(
            client,
            f"{base}/decision",
            {"version": request["version"], "decision": "approve"},
            s.headers,
        )
        assert approved.is_success, approved.text
        assert (await client.get(_runs_base(s, question))).json()["data"] == []
        edited = await _post(
            client,
            f"{base}/revise",
            {"question_intake": {"mode": "dsw", "documents": []}},
            s.headers,
        )
        assert edited.status_code == 409, edited.text
        accepted = await _post(client, f"{base}/response", {"accept": True}, s.headers)
        assert accepted.is_success, accepted.text
        repeated = await _post(client, f"{base}/response", {"accept": True}, s.headers)
        assert repeated.is_success, repeated.text
        assert accepted.json()["data"]["response"] == repeated.json()["data"]["response"]
        (target_run,) = (await client.get(_runs_base(s, question))).json()["data"]
        assert target_run["question_intake"] == request["question_intake"]
        pinned = request["items"][0]
        await _publish_new_revision(harness, client, s, data)
        await settle(harness)  # the Question hears of it: SQLite has no row lock on the audit chain
        await _upload(client, s, "new.txt", b"New unapproved document", "text/plain")
        now = await client.get(f"{s.base}/{question['id']}/question/progress")
        assert now.is_success, now.text
        details = now.json()["data"]["data"]
        assert details["pin_status"] == "pass" and details["workspace_id"] == data["id"]
        assert details["handoff"]["version"] == pinned["version"]
        assert details["handoff"]["product_sha256"] == pinned["preview"]["product_sha256"]
        manifest = await source_context.assemble(harness.app.state, UUID(question["id"]))
        assert [i.title for i in manifest.items if i.source == "project_document"] == [
            "codebook.txt"
        ]
        (source,) = [item.id for item in manifest.items if item.source == "dsw_input"]
        read = read_input_tool(WorkspaceContext(
            app_state=harness.app.state, workspace_id=UUID(question["id"]),
            study_id=UUID(s.project["id"]), kind="question",
            user_id=UUID(accepted.json()["data"]["response"]["by"]), role="assistant", model="test",
        )).fn  # fmt: skip
        result = await read(source, topic="profile", query="y")
        assert result.data["ref"] == source
        assert result.data["publication"]["product_sha256"] == pinned["preview"]["product_sha256"]
        assert [row["column"] for row in result.data["items"]] == ["y"]
        async with asyncio.timeout(5):
            batch = await read(source, also=[f"doc:{chosen['sha256'][:12]}", "input:unknown@1"])
        assert "Definitions" in batch.data["objects"][f"doc:{chosen['sha256'][:12]}"]["text"]
        assert "input:unknown@1" in batch.data["refused"]
        async with harness.factory() as db:
            await db.execute(
                update(DatasetVersion)
                .where(DatasetVersion.id == UUID(pinned["preview"]["dataset_version_id"]))
                .values(status="withdrawn")
            )
            await db.commit()
        withdrawn = (await client.get(f"{s.base}/{question['id']}/question/progress")).json()[
            "data"
        ]["data"]
        assert withdrawn["pin_status"] == "fail" and "withdrawn" in withdrawn["pin_reason"]
        with pytest.raises(Refused, match="withdrawn"):
            await read(source)


async def test_a_link_is_asked_decided_by_the_manager_revised_approved_and_accepted(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, question, run = await _published_run(harness, client)
        projects = s.base[: -len("/workspaces")]
        async with AsyncClient(transport=client._transport, base_url=ORIGIN) as ana:
            signed = await login(harness, ana, uid="ana", email="ana@example.com")
            ana_headers = mutation_headers(signed["csrf_token"])
            await add_member(client, s.session, s.project["id"], "ana@example.com", "researcher")
            asked = await _post(
                ana, f"{projects}/links",
                {"source_workspace_id": ws["id"], "target_workspace_id": question["id"],
                 "run_id": run["id"], "message": "Use the prepared data to form hypotheses"},
                ana_headers,
            )  # fmt: skip
            assert asked.status_code == 201, asked.text
            link = asked.json()["data"]
            assert (link["status"], link["version"], link["source"]["run_number"]) == (
                "submitted", 1, 1)  # fmt: skip
            (handoff,) = link["items"]
            assert handoff["kind"] == "data.handoff" and handoff["preview"]["quality_label"]
            # the manager reads the version's own limitations, those of its label
            assert handoff["preview"]["limitations"]
            assert link["settled"] == []  # nobody was asked anything in this run
            assert "link_requested" in await kinds(client)  # the manager is told
            twice = await _post(
                ana, f"{projects}/links",
                {"source_workspace_id": ws["id"], "target_workspace_id": question["id"],
                 "run_id": run["id"], "message": "again"}, ana_headers,
            )  # fmt: skip
            assert twice.status_code == 409 and "LINK_OPEN" in twice.text
            decide = f"{projects}/links/{link['id']}/decision"
            by_researcher = await _post(ana, decide, {"version": 1, "decision": "approve"},
                                        ana_headers)  # fmt: skip
            assert by_researcher.status_code == 403
            changes = await _post(
                client, decide,
                {"version": 1, "decision": "request_changes",
                 "reason": "Say which outcome the research question will use"}, s.headers,
            )  # fmt: skip
            assert changes.json()["data"]["status"] == "changes_requested"
            assert "link_decided" in await kinds(ana)  # the requester is told
            early = await _post(ana, f"{projects}/links/{link['id']}/response", {"accept": True},
                                ana_headers)  # fmt: skip
            assert early.status_code == 409 and "NOT_APPROVED" in early.text
            revised = await _post(
                ana, f"{projects}/links/{link['id']}/revise",
                {"message": "Use y as the outcome; ask about what comes before it"}, ana_headers,
            )  # fmt: skip
            assert revised.json()["data"]["submission"] == 2
            stale = await _post(client, decide, {"version": 1, "decision": "approve"}, s.headers)
            assert stale.status_code == 409 and "STALE" in stale.text
            approved = await _post(
                client, decide,
                {"version": 3, "decision": "approve", "comments": "Enough to begin",
                 "conditions": ["Use only y as the outcome", "Use no forbidden column"]}, s.headers,
            )  # fmt: skip
            decision = approved.json()["data"]["decision"]
            assert decision["on_version"] == 3 and len(decision["conditions"]) == 2
            assert decision["approved_items"][0]["version"] == handoff["version"]
            assert not decision["self_approved"]
            answered = await _post(ana, f"{projects}/links/{link['id']}/response",
                                   {"accept": True}, ana_headers)  # fmt: skip
            assert answered.status_code == 200, answered.text
            response = answered.json()["data"]["response"]
            assert response["target_run_number"] == 1
            assert "link_answered" in await kinds(client)
        (target_run,) = (await client.get(_runs_base(s, question))).json()["data"]
        assert (target_run["trigger"], target_run["status"]) == ("link", "running")
        assert target_run["conditions"] == ["Use only y as the outcome", "Use no forbidden column"]
        assert target_run["lineage"]["link"]["source_run_number"] == 1
        (pinned,) = target_run["inputs"]
        assert (pinned["object_id"], pinned["version"]) == (handoff["object_id"],
                                                            handoff["version"])  # fmt: skip
        assert pinned["source_run"]["number"] == 1
        assert target_run["lineage"]["from_runs"][0]["run_id"] == run["id"]
        # the question Workspace's Run names the dataset version the handoff hands on
        (linked,) = target_run["datasets"]
        assert (linked["kind"], linked["role"], linked["via"]["object_id"]) == (
            "published", "linked", handoff["object_id"])  # fmt: skip
        history = (await client.get(f"{projects}/links/{link['id']}")).json()["data"]
        assert [v["status"] for v in history["versions"]] == [
            "submitted", "changes_requested", "submitted", "approved", "accepted"]  # fmt: skip
        # the agent of the question Workspace works in that Run, under the manager's conditions
        sess = await agent_session(client, s, question["id"])
        s.model.extend([[assistant_message("Read.")]])
        await turn(harness, client, s, question["id"], sess["id"])
        told = s.model.calls[-1].system_instructions
        assert "Run #001" in told and "- Use only y as the outcome" in told
        # a newer publication of the data Workspace tells the question Workspace its input is old
        again = await _start(client, s, ws, title="Clean further")
        await _publish_new_revision(harness, client, s, ws)
        assert (await _finish(client, s, ws, again["id"])).status_code == 200
        stale = [r for r in await records(harness, question["id"]) if r.kind == "input.stale"]
        assert stale and stale[-1].payload["input_id"] == pinned["input_id"]


async def test_an_accepted_package_starts_the_question(harness: Harness):
    async with harness.client() as client:
        s, ws, question, run = await _published_run(harness, client)
        links = f"{s.base[: -len('/workspaces')]}/links"
        asked = await _post(client, links, {
            "source_workspace_id": ws["id"], "target_workspace_id": question["id"],
            "run_id": run["id"], "message": "go"}, s.headers)  # fmt: skip
        one = f"{links}/{asked.json()['data']['id']}"
        await _post(client, f"{one}/decision", {"version": 1, "decision": "approve"}, s.headers)
        s.model.extend([[assistant_message("What do you want to know?")]] * 5)
        accepted = await _post(client, f"{one}/response", {"accept": True}, s.headers)
        assert accepted.status_code == 200, accepted.text
        await settle(harness)
        found = await records(harness, question["id"])
    # the researcher need not say "begin"
    assert any(r.kind == "turn.finished" for r in found)


async def test_a_declined_or_rejected_or_withdrawn_link_starts_nothing(harness: Harness):
    async with harness.client() as client:
        s, ws, question, run = await _published_run(harness, client)
        projects = s.base[: -len("/workspaces")]
        body = {"source_workspace_id": ws["id"], "target_workspace_id": question["id"],
                "run_id": run["id"], "message": "Form hypotheses"}  # fmt: skip

        async def ask() -> dict:
            made = await _post(client, f"{projects}/links", body, s.headers)
            assert made.status_code == 201, made.text
            return made.json()["data"]

        first = await ask()
        approved = await _post(client, f"{projects}/links/{first['id']}/decision",
                               {"version": 1, "decision": "approve"}, s.headers)  # fmt: skip
        assert approved.json()["data"]["decision"]["self_approved"] is True
        # the list shows it too, and the Study Record says it in words
        (listed,) = [x for x in (await client.get(f"{projects}/links")).json()["data"]
                     if x["id"] == first["id"]]  # fmt: skip
        assert listed["decision"]["self_approved"] is True
        said = [r.payload.get("summary", "") for r in await records(harness, ws["id"])]
        assert any("not an independent check" in t for t in said)
        declined = await _post(client, f"{projects}/links/{first['id']}/response",
                               {"accept": False, "note": "not needed yet"}, s.headers)  # fmt: skip
        assert declined.json()["data"]["status"] == "declined"
        second = await ask()
        rejected = await _post(
            client, f"{projects}/links/{second['id']}/decision",
            {"version": 1, "decision": "reject", "reason": "the same as another link"}, s.headers,
        )  # fmt: skip
        assert rejected.json()["data"]["status"] == "rejected"
        third = await ask()
        withdrawn = await _post(client, f"{projects}/links/{third['id']}/withdraw",
                                {"reason": "sent by mistake"}, s.headers)  # fmt: skip
        assert withdrawn.json()["data"]["status"] == "withdrawn"
        assert (await client.get(_runs_base(s, question))).json()["data"] == []
        statuses = {x["id"]: x["status"] for x in
                    (await client.get(f"{projects}/links")).json()["data"]}  # fmt: skip
        assert statuses == {first["id"]: "declined", second["id"]: "rejected",
                            third["id"]: "withdrawn"}  # fmt: skip


async def test_a_later_run_hands_on_its_own_version_and_replaces_the_run_open_there(
    harness: Harness, monkeypatch
):
    async with harness.client() as client:
        s, ws, question, run1 = await _published_run(harness, client)
        projects = s.base[: -len("/workspaces")]
        body = {"source_workspace_id": ws["id"], "target_workspace_id": question["id"],
                "run_id": run1["id"], "message": "Form hypotheses"}  # fmt: skip
        first = (await _post(client, f"{projects}/links", body, s.headers)).json()["data"]
        approved = await _post(client, f"{projects}/links/{first['id']}/decision",
                               {"version": 1, "decision": "approve"}, s.headers)  # fmt: skip
        assert approved.status_code == 200
        # the data Workspace publishes again in Run #002: the approved v1 is replaced
        run2 = await _start(client, s, ws, title="Publish again")
        await _publish_new_revision(harness, client, s, ws)
        ended = (await _finish(client, s, ws, run2["id"])).json()["data"]
        (made,) = [o for o in ended["outputs"]["objects"] if o["kind"] == "data.handoff"]
        assert (made["version"], made["status"]) == (2, "committed")
        overtaken = await _post(client, f"{projects}/links/{first['id']}/response",
                                {"accept": True}, s.headers)  # fmt: skip
        assert overtaken.status_code == 409 and "ITEM_SUPERSEDED" in overtaken.text
        shown = (await client.get(f"{projects}/links/{first['id']}")).json()["data"]
        assert shown["items"][0]["current_status"] == "superseded"
        closed = await _post(client, f"{projects}/links/{first['id']}/withdraw",
                             {"reason": "there is a newer version"}, s.headers)  # fmt: skip
        assert closed.json()["data"]["status"] == "withdrawn"
        # Run #002 hands on what it made, never Run #001's version
        wrong = await _post(
            client, f"{projects}/links",
            {**body, "run_id": run2["id"], "items": [{"object_id": made["id"], "version": 1}]},
            s.headers,
        )  # fmt: skip
        assert wrong.status_code == 422 and "NOT_IN_RUN" in wrong.text
        second = (await _post(client, f"{projects}/links", {**body, "run_id": run2["id"]},
                              s.headers)).json()["data"]  # fmt: skip
        (item,) = second["items"]
        assert item["version"] == 2 and item["preview"]["quality_label"]
        await _post(client, f"{projects}/links/{second['id']}/decision",
                    {"version": 1, "decision": "approve", "conditions": ["Use only y"]},
                    s.headers)  # fmt: skip
        # the person reads what accepting closes, then the open Run stops at work and gives way
        old = await _start(client, s, question, title="Separate work")
        app, target = harness.app.state, UUID(question["id"])
        never, reached = asyncio.Event(), asyncio.Event()

        async def silent(*args, **kwargs):
            reached.set()
            await never.wait()
            yield

        monkeypatch.setattr(s.model, "stream_response", silent)
        sess = await agent_session(client, s, question["id"])
        begun = await _post(client, f"{s.base}/{question['id']}/sessions/{sess['id']}/turns",
                            {"text": "go"}, s.headers)  # fmt: skip
        assert begun.status_code == 202, begun.text
        await asyncio.wait_for(reached.wait(), 30)
        assert reviews.background_of(app).start(target, never.wait)
        (waits,) = (await client.get(f"{projects}/links?for_me=answer")).json()["data"]
        assert "Run #001 (Separate work)" in waits["closes"] and "results stay" in waits["closes"]
        # a page that showed nothing closing stops nothing: the person is told, and confirms
        answer = {"accept": True, "start_assistant": False}
        unseen = await _post(client, f"{projects}/links/{second['id']}/response", answer,
                             s.headers)  # fmt: skip
        assert unseen.status_code == 409 and "Run #001 (Separate work)" in unseen.text
        assert reviews.background_of(app).running(target) and turns_of(app).running
        assert waits["closes_run_id"] == old["id"]
        accepted = await _post(client, f"{projects}/links/{second['id']}/response",
                               {**answer, "closes_run_id": old["id"]}, s.headers)  # fmt: skip
        assert accepted.status_code == 200, accepted.text
        assert not reviews.background_of(app).running(target) and not turns_of(app).running
        rows = await records(harness, question["id"])
        (over,) = [r for r in rows if r.kind == "run.finished"]
        assert (over.status, over.object_id) == ("stopped", old["id"])
        assert "Replaced by a newer version" in over.payload["data"]["reason"]
        (ended,) = [r for r in rows if r.kind == "turn.finished"]
        assert ended.payload["status"] == "cancelled" and ended.seq < over.seq
        kept = (await client.get(f"{_runs_base(s, question)}/{old['id']}/closing")).json()["data"]
        assert kept["kept"] and kept["run"]["status"] == "stopped"
        runs = (await client.get(_runs_base(s, question))).json()["data"]
        linked = runs[0]
        assert [r["status"] for r in runs] == ["running", "stopped"]
        assert linked["inputs"][0]["version"] == 2
        assert linked["inputs"][0]["source_run"]["number"] == 2
        # the manager's conditions bind the next Run too, while it reads what the link pinned
        ended = await _finish(client, s, question, linked["id"], "abandoned", "Continue later")
        assert ended.status_code == 200, ended.text
        nxt = await _start(client, s, question, title="Go on")
        assert nxt["conditions"] == ["Use only y"]
        assert nxt["lineage"]["bound_by_links"] == [second["id"]]


async def test_a_run_that_cannot_open_leaves_no_session_stuck(harness: Harness, monkeypatch):
    from management.workspace import runs as runs_module

    async with harness.client() as client:
        s, ws, _ = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"])

        def broken(app_state):
            raise RuntimeError("no environment")

        monkeypatch.setattr(runs_module, "environment_of", broken)
        turns = f"{s.base}/{ws['id']}/sessions/{sess['id']}/turns"
        try:
            failed = await client.post(turns, json={"text": "go"}, headers=s.headers)
            assert failed.status_code >= 500
        except RuntimeError:
            pass  # the test transport raises the app's error
        monkeypatch.undo()
        # the session was never set running: the next turn goes, and opens the Run
        await _say(harness, client, s, ws, sess, function_call("data_findings", {}, call_id="f2"))
        (opened,) = (await client.get(_runs_base(s, ws))).json()["data"]
        assert opened["trigger"] == "turn"


@pytest.mark.parametrize("fails", ["not_kept", "withdrawn"])
async def test_an_acceptance_that_falls_through_leaves_no_run_half_stopped(
    harness: Harness, monkeypatch, fails
):
    async with harness.client() as client:
        s, ws, question, run = await _published_run(harness, client)
        links = f"{s.base[: -len('/workspaces')]}/links"
        link = (await _post(client, links, {
            "source_workspace_id": ws["id"], "target_workspace_id": question["id"],
            "run_id": run["id"], "message": "x"}, s.headers)).json()["data"]  # fmt: skip
        url = f"{links}/{link['id']}"
        await _post(client, f"{url}/decision", {"version": 1, "decision": "approve"}, s.headers)
        begun = await _start(client, s, question, title="Separate work")
        keep = results.keep

        async def falls(*args):
            if fails == "not_kept":
                return False
            await _post(client, f"{url}/withdraw", {}, s.headers)
            return await keep(*args)

        monkeypatch.setattr(results, "keep", falls)
        body = {"accept": True, "start_assistant": False, "closes_run_id": begun["id"]}
        answer = await _post(client, f"{url}/response", body, s.headers)
        (old,) = (await client.get(_runs_base(s, question))).json()["data"]
        if fails == "not_kept":
            assert answer.status_code == 503 and "RESULTS_NOT_KEPT" in answer.text
            assert old["status"] == "running"
            monkeypatch.setattr(results, "keep", keep)
            assert (await _post(client, f"{url}/response", body, s.headers)).status_code == 200
        else:
            assert answer.status_code == 409 and "NOT_APPROVED" in answer.text
            assert "Run #001 closed" in answer.text and old["status"] == "stopped"


async def test_any_member_who_may_write_answers_and_a_manager_closes_one(
    harness: Harness, monkeypatch
):
    async with harness.client() as client:
        s, ws, question, run = await _published_run(harness, client)
        projects = s.base[: -len("/workspaces")]
        async with AsyncClient(transport=client._transport, base_url=ORIGIN) as ana:
            signed = await login(harness, ana, uid="ana", email="ana@example.com")
            ana_headers = mutation_headers(signed["csrf_token"])
            await add_member(client, s.session, s.project["id"], "ana@example.com", "researcher")

            async def approved() -> dict:
                link = (await _post(
                    ana, f"{projects}/links",
                    {"source_workspace_id": ws["id"], "target_workspace_id": question["id"],
                     "run_id": run["id"], "message": "Form hypotheses"}, ana_headers,
                )).json()["data"]  # fmt: skip
                await _post(client, f"{projects}/links/{link['id']}/decision",
                            {"version": 1, "decision": "approve"}, s.headers)  # fmt: skip
                return link

            link = await approved()
            async with AsyncClient(transport=client._transport, base_url=ORIGIN) as ben:
                reader = await login(harness, ben, uid="ben", email="ben@example.com")
                await add_member(client, s.session, s.project["id"], "ben@example.com", "reviewer")
                waiting_for = await ben.get(f"{projects}/links?for_me=answer")
                assert waiting_for.json()["data"] == []
                may_not = await _post(
                    ben, f"{projects}/links/{link['id']}/response", {"accept": True},
                    mutation_headers(reader["csrf_token"]),
                )  # fmt: skip
                assert may_not.status_code == 403
            # declining is final: it stays with who asked and the managers
            async with AsyncClient(transport=client._transport, base_url=ORIGIN) as cleo:
                other = await login(harness, cleo, uid="cleo", email="cleo@example.com")
                await add_member(client, s.session, s.project["id"], "cleo@example.com",
                                 "researcher")  # fmt: skip
                may_not = await _post(
                    cleo, f"{projects}/links/{link['id']}/response", {"accept": False},
                    mutation_headers(other["csrf_token"]),
                )  # fmt: skip
                assert may_not.status_code == 403 and "NOT_REQUESTER" in may_not.text
            begun = []
            told = replace(workspace_kinds.kind_of("question"),
                           received=lambda *a: begun.append(a))  # fmt: skip
            monkeypatch.setitem(workspace_kinds.registry(), "question", told)
            # who asked is away: another member who may write there takes it
            (waits,) = (await client.get(f"{projects}/links?for_me=answer")).json()["data"]
            assert waits["id"] == link["id"] and waits["closes"] is None
            theirs = await _post(client, f"{projects}/links/{link['id']}/response",
                                 {"accept": True}, s.headers)  # fmt: skip
            assert theirs.status_code == 200, theirs.text
            again = await _post(ana, f"{projects}/links/{link['id']}/response", {"accept": True},
                                ana_headers)  # fmt: skip
            assert again.status_code == 200 and len(begun) == 1  # only the call that accepted
            assert "link_answered" in await kinds(ana)  # who asked learns that another answered
            made = theirs.json()["data"]
            assert made["requested_by"] == signed["user"]["id"]
            assert made["response"]["by"] == s.session["user"]["id"]
            link = await approved()
            closed = await _post(client, f"{projects}/links/{link['id']}/withdraw", {},
                                 s.headers)  # fmt: skip
            assert closed.json()["data"]["status"] == "withdrawn"
            row = (await records(harness, ws["id"]))[-1]
            assert row.payload["summary"].endswith("withdrawn: no reason given")
            late = await _post(ana, f"{projects}/links/{link['id']}/response", {"accept": True},
                               ana_headers)  # fmt: skip
            assert late.status_code == 409


async def test_a_direct_publication_is_refused_over_an_open_blocker(harness: Harness, monkeypatch):
    async with harness.client() as client:
        s, _ws, base, _ = await _two_outcome_workspace(harness, client, "explore")
        await verify(harness, client, s, base)
        blocker = {"id": 0, "text": "the unit is wrong", "clear_when": "it is right"}
        monkeypatch.setattr(data_critic, "open_blockers", lambda *a, **k: [blocker])
        refused = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert refused.status_code == 409, refused.text
        assert "REVIEW_RECHECK_REQUIRED" in refused.text


async def test_a_publication_with_no_run_open_has_its_own_run_and_can_be_linked_at_once(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base, opened_from = await _two_outcome_workspace(harness, client, "explore")
        await verify(harness, client, s, base)
        published = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert published.status_code == 201, published.text
        version_id = published.json()["data"]["id"]
        (own,) = (await client.get(_runs_base(s, ws))).json()["data"]
        assert (own["trigger"], own["status"], own["purpose"]) == (
            "publish", "completed", "publish")  # fmt: skip
        assert "revision 1" in own["title"] and own["datasets"][0]["version_id"] == opened_from
        assert own["outputs"]["published_versions"] == [version_id]
        (handoff,) = [o for o in own["outputs"]["objects"] if o["kind"] == "data.handoff"]
        # its own Run is completed with it: what it published is linkable at once
        question = await workspace(client, s, kind="question", name="Hypotheses")
        asked = await _post(
            client, f"{s.base[: -len('/workspaces')]}/links",
            {"source_workspace_id": ws["id"], "target_workspace_id": question["id"],
             "run_id": own["id"], "message": "Use the version just published"}, s.headers,
        )  # fmt: skip
        assert asked.status_code == 201, asked.text
        assert asked.json()["data"]["items"][0]["object_id"] == handoff["id"]
        # a publication inside an open Run belongs to that Run: no second Run is opened
        held = await _start(client, s, ws, title="Carry on")
        await _publish_new_revision(harness, client, s, ws)
        listed = (await client.get(_runs_base(s, ws))).json()["data"]
        assert [(r["number"], r["status"]) for r in listed] == [(2, "running"), (1, "completed")]
        assert listed[0]["id"] == held["id"]
        # each dataset has its own handoff: the second publication is a new version of the
        # first's, and another dataset would start its own
        async with harness.factory() as db:
            dataset_id = UUID(own["datasets"][0]["dataset_id"])
            assert await lifecycle.handoff_of(db, UUID(ws["id"]), dataset_id) == handoff["id"]
            assert await lifecycle.handoff_of(db, UUID(ws["id"]), UUID(int=1)) is None
        detail = (await client.get(f"{_runs_base(s, ws)}/{held['id']}")).json()["data"]
        (newer,) = [o for o in detail["outputs"]["objects"] if o["kind"] == "data.handoff"]
        assert (newer["id"], newer["version"]) == (handoff["id"], 2)


async def test_the_project_by_module_the_brief_history_and_each_ones_link_inbox(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, question, run = await _published_run(harness, client)
        projects = s.base[: -len("/workspaces")]
        by_module = (await client.get(f"{projects}/modules")).json()["data"]
        assert [m["kind"] for m in by_module] == ["data", "question", "design", "execution"]
        (line,) = by_module[0]["lines"]
        assert (line["workspace"]["id"], line["runs"], line["open_run"]) == (ws["id"], 1, None)
        (latest,) = line["latest"]
        assert latest["reads"][0]["role"] == "primary"
        assert latest["made"][0]["kind"] == "published" and latest["objects_made"] >= 1
        assert by_module[1]["lines"][0]["runs"] == 0
        brief = (await client.get(f"{projects}/history", params={"brief": True})).json()["data"]
        assert "environment" not in brief[0] and brief[0]["workspace"]["id"] == ws["id"]
        async with AsyncClient(transport=client._transport, base_url=ORIGIN) as ana:
            signed = await login(harness, ana, uid="ana", email="ana@example.com")
            ana_headers = mutation_headers(signed["csrf_token"])
            await add_member(client, s.session, s.project["id"], "ana@example.com", "researcher")
            asked = await _post(
                ana, f"{projects}/links",
                {"source_workspace_id": ws["id"], "target_workspace_id": question["id"],
                 "run_id": run["id"], "message": "Use the data"}, ana_headers,
            )  # fmt: skip
            link = asked.json()["data"]
            # the manager's notice opens the request: its Workspace and the link's id
            notices = (await client.get("/api/v1/notifications")).json()["data"]
            (told,) = [n for n in notices if n["kind"] == "link_requested"]
            assert (told["workspace_id"], told["subject_id"]) == (ws["id"], link["id"])
            inbox = f"{projects}/links"
            assert [x["id"] for x in (await client.get(inbox, params={"for_me": "decide"})).json()[
                "data"]] == [link["id"]]  # fmt: skip
            assert (await ana.get(inbox, params={"for_me": "decide"})).json()["data"] == []
            await _post(client, f"{inbox}/{link['id']}/decision",
                        {"version": 1, "decision": "approve"}, s.headers)  # fmt: skip
            waiting = (await ana.get(inbox, params={"for_me": "answer"})).json()["data"]
            assert [x["id"] for x in waiting] == [link["id"]]
            # any member who may write there may take it, whoever asked
            theirs = (await client.get(inbox, params={"for_me": "answer"})).json()["data"]
            assert [x["id"] for x in theirs] == [link["id"]]
            (decided,) = [n for n in (await ana.get("/api/v1/notifications")).json()["data"]
                          if n["kind"] == "link_decided"]  # fmt: skip
            assert decided["subject_id"] == link["id"]


def _critic(*, objection=None, reviews=1):
    """The independent reviewer, another model: it reads and records ``objection`` if given,
    for ``reviews`` reviews."""
    finding = (
        [[function_call("review_point", objection, call_id="finding")]]
        if objection
        else []
    )
    model = ScriptedModel(
        [
            [function_call("critic_read_brief", {}, call_id="brief")],
            [assistant_message("Locked the blind analysis.")],
            [function_call("question_critic_read", {}, call_id="read")],
            *finding,
            [assistant_message("Recorded an objection." if objection else "Nothing to object.")],
        ]
        * reviews
    )
    model.model = "independent-question-critic"
    return model


def _objection(subject: str, text: str, clear_when: str) -> dict:
    return {"where": subject, "text": text, "evidence": [subject], "level": "important",
            "harm": "The answer would be read as more than it is.",
            "rule": "claim_above_evidence", "clear_when": clear_when}  # fmt: skip


async def test_complete_question_run_hands_on_once_the_review_is_answered(
    harness: Harness,
):
    async with harness.client() as client:
        s, _, ws, _, run_id, chosen = await _ready_question(harness, client)
        assert harness.settings.workspace_final_review_max_rounds == 2
        harness.settings.workspace_final_review_max_rounds = 1
        finish = f"{_runs_base(s, ws)}/{run_id}/finish"
        refused = await _post(client, finish, {"status": "completed", "handoff": True}, s.headers)
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "REVIEW_REQUIRED"
        assert "Critique" in refused.json()["message"]
        await settle(harness)  # the refusal sends the assistant to what is missing
        subject = chosen["id"]
        objection = _objection(subject, "The question does not say which cities are compared.",
                               "Check whether the question names the cities compared.")  # fmt: skip
        model = _critic(objection=objection)
        harness.app.state.workspace_models = lambda role: model if role == Role.CRITIC else s.model
        critique_url = f"{s.base}/{ws['id']}/question/critique"
        reviewed = await _post(client, critique_url, {}, s.headers)
        assert reviewed.status_code == 201 and reviewed.json()["data"]["state"] == "done"
        reviews = [
            row
            for row in await records(harness, ws["id"])
            if row.object_kind == "question.critique"
        ]
        assert reviews and reviews[-1].payload["data"]["state"] == "done"
        # the work did not change: no other round runs
        repeated = await _post(client, critique_url, {}, s.headers)
        assert repeated.status_code == 409, repeated.text
        assert repeated.json()["error"]["code"] == "REVIEW_UNCHANGED"
        assert "answer_review" in repeated.json()["message"]  # the way on, not a dead end
        draft = await client.get(f"{s.base}/{ws['id']}/question/handoff")
        assert draft.is_success, draft.text
        assert any(objection["text"] in line for line in draft.json()["data"]["limitations"])
        # a decision of the manifest is evidence the agent read, like an item of the record
        async with harness.factory() as db:
            decided = await append_record(
                db, UUID(ws["id"]), kind="ask.resolved",
                payload={"summary": "Answered: compare every city?", "answer": "yes"},
                actor_kind="user", actor_user_id=None,
            )  # fmt: skip
            await db.commit()
        decision = f"record:{decided.seq}"
        recheck = {"point": "0", "answer": "disagree",
                   "reason": "The question compares every city the data holds."}  # fmt: skip
        assistant = ScriptedModel(
            [
                [function_call("read_review_feedback", {}, call_id="feedback")],
                [
                    function_call(
                        "answer_review",
                        {"answers": [{**recheck, "evidence": ["nowhere"]}]},
                        call_id="unread",
                    )
                ],  # fmt: skip
                [
                    function_call(
                        "answer_review",
                        {"answers": [{**recheck, "evidence": [subject, decision]}]},
                        call_id="recheck",
                    )
                ],
                [assistant_message("The question already compares every city.")],
            ]
        )
        harness.app.state.workspace_models = lambda role: (
            model if role == Role.CRITIC else assistant
        )
        harness.app.state.workspace_toolkits = None
        session = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], session["id"], "Recheck the Critic feedback")
        ended = await _post(client, finish, {"status": "completed", "handoff": True}, s.headers)
        assert ended.status_code == 200, ended.text
        outputs = ended.json()["data"]["outputs"]["products"]
        assert sum(o["kind"] == "question.handed" for o in outputs) == 1
        (published,) = [
            row for row in await records(harness, ws["id"]) if row.object_kind == "question.handed"
        ]
        document = published.payload["data"]["document"]
        assert document["readiness"]["level"] == "handoff"
        (finding,) = document["critique"]["objections"]
        assert finding["answer"]["outcome"] == "disagree"
        assert finding["answer"]["evidence"] == [subject, decision]
        assert "not found: ['nowhere']" in sent(assistant, "unread")
        # the report says what only another round reads: nothing, the question it read stands
        report = json.loads(json.loads(sent(assistant, "feedback"))["review"])
        assert report["new_since_review"] == []
        # nothing changed since the review: the agent's ask for another round reads nothing again
        from management.workspace import review as reviews

        context = WorkspaceContext(
            app_state=harness.app.state, workspace_id=UUID(ws["id"]),
            study_id=UUID(s.project["id"]), kind="question",
            user_id=UUID(s.session["user"]["id"]), role="tutor", model="m",
        )  # fmt: skip
        (review,) = [t for t in reviews.toolkit(context) if t.name == "read_review_feedback"]

        async def ask_again():
            return json.loads((await review.fn(again=True)).data["review"])["round"]

        assert (await ask_again())["state"] == "current"
        # several findings in one call: each checked as alone, one that does not hold is refused
        (rechecks,) = [
            t for t in reviews.toolkit(context) if t.name == "answer_review"
        ]
        both = await rechecks.fn(
            [reviews.PointAnswer(evidence=evidence, **recheck)
             for evidence in ([subject, decision], [])]
        )  # fmt: skip
        both = json.loads(both.data["answered"])
        assert [r["point"] for r in both["recorded"]] == ["0"]
        assert "Cite what you read" in both["refused"]["0"]


async def test_a_run_stopped_with_no_number_ends_with_a_page_that_says_so(harness: Harness):
    async with harness.client() as client:
        s, _, ws, _, run_id, chosen = await _ready_question(harness, client)
        why = "I have to go on without it."
        assert (await _finish(client, s, ws, run_id, "stopped", why)).status_code == 200
        await results.drain()
        page = (await client.get(f"{_runs_base(s, ws)}/{run_id}/closing")).json()["data"]
    assert page["kept"] and page["question"] == chosen["text"]
    assert not page["answered"] and page["numbers"] == [] and page["level"] is None
    assert page["answer"].startswith("Not answered yet: no test was planned")
    assert page["person_says"] == [{"what": "reason to stop", "text": why}]
    assert "Design: no test was planned" in page["not_done"]


async def test_question_hears_of_newer_data_once_and_keeps_its_pin(harness: Harness):
    async with harness.client() as client:
        s, data_ws, ws, _, _, _ = await _ready_question(harness, client)
        async with study_reads(harness.app.state) as db:
            held = await db.get(Workspace, UUID(ws["id"]))
            before = (await question_store.load(db, held)).data_handoff
        await _publish_new_revision(harness, client, s, data_ws)
        await settle(harness)
        async with study_reads(harness.app.state) as db:
            after = (await question_store.load(db, held)).data_handoff
        await workspace_kinds.data_published(
            harness.app.state, UUID(s.project["id"]), UUID(s.session["user"]["id"])
        )
        await settle(harness)
        rows = await records(harness, ws["id"])
    assert before == after
    (told,) = [r.payload for r in rows if r.kind == "data.newer"]
    assert "cast (age)" in told["summary"] and "A new link takes it" in told["summary"]
    heard = [r for r in rows if r.kind == "turn.started" and told["text"] in str(r.payload)]
    assert len(heard) == 1


async def test_a_new_data_link_keeps_the_whole_work_and_names_what_rests_on_the_old_data(
    harness: Harness,
):
    async with harness.client() as client:
        s, data_ws, ws, _, run_id, chosen = await _ready_question(harness, client, SCREEN_INTAKE)

        async def held():
            async with study_reads(harness.app.state) as db:
                return await question_store.load(db, await db.get(Workspace, UUID(ws["id"])))

        def ids(record, *kinds):
            return [x.id for x in record.items() if type(x).__name__ in kinds]

        async with study_writes(harness.app.state) as db:
            of = await db.get(Workspace, UUID(ws["id"]))
            record = await question_store.load(db, of)
            (card,) = [x for x in record.items() if type(x).__name__ == "SourceCard"]
            record.append(Appraisal(card=card.id, design="cohort", risk_of_bias="low",
                                    applies="yes", why="same clients", proposed_by="agent:q",
                                    confirmed_by="person:ana"))  # fmt: skip
            record.append(Decision(stop="row_order", subject="row_order", choice="yes",
                                   reads_as="yes", by="person:ana"))  # fmt: skip
            record.append(Critique(state="done", model="critic", on=[]))
            taken_back = proposals.hypotheses(record)[-1]
            proposals.withdraw_hypothesis(record, taken_back.id, "a duplicate", "agent:q")
            await question_store.flush(db, of, record, Actor("user", UUID(s.session["user"]["id"])))
        before = await held()
        assert (await _finish(client, s, ws, run_id, "stopped", "newer data")).is_success
        later = await _start(client, s, data_ws, title="Correct the data")
        await _publish_new_revision(harness, client, s, data_ws)
        await settle(harness)
        ended = await _finish(client, s, data_ws, later["id"], "completed", None)
        assert ended.is_success, ended.text
        await _transfer(client, s, data_ws, ws, later, intake=SCREEN_INTAKE)
        await settle(harness)
        after = await held()
        (card,) = ids(after, "SourceCard")
        read = read_input_tool(WorkspaceContext(
            app_state=harness.app.state, workspace_id=UUID(ws["id"]),
            study_id=UUID(s.project["id"]), kind="question", user_id=UUID(s.session["user"]["id"]),
            role="assistant", model="test",
        )).fn  # fmt: skip
        assert (await read(card)).data["title"] == "Regional work"
    kept = ("Purpose", "Protocol", "SourceCard", "Appraisal", "Look", "Question", "Hypothesis")
    assert ids(after, *kept) == ids(before, *kept) and ids(before, "Purpose")
    assert not ids(after, "PhaseEntered", "Handed", "Run")
    # nobody reviewed the study on this version, and an order of rows is of the rows seen
    assert ids(before, "Critique") and not ids(after, "Critique", "Resolution", "BlindReview")
    stops = [d.stop for d in before.items(Decision)]
    assert [d.stop for d in after.items(Decision)] == [s for s in stops if s != "row_order"]
    assert "row_order" in stops
    (main,) = [q for q in proposals.questions(after) if q.main]
    assert main.text == chosen["text"] and main.chosen_by
    assert taken_back.id not in [h.id for h in proposals.hypotheses(after)]
    assert after.data_handoff.version != before.data_handoff.version


async def test_a_review_that_fails_twice_holds_no_question_and_is_its_limitation(harness: Harness):
    """Asked for once more, it is not started a third time, until the person writes again: that no
    review was had is said."""
    async with harness.client() as client:
        s, _, ws, _, run_id, _ = await _ready_question(harness, client)
        critique, finish = f"{s.base}/{ws['id']}/question/critique", {}
        for n, state in enumerate(("failed", "failed", "unavailable") * 2):
            if n == 3:  # the person asks again
                async with study_writes(harness.app.state, UUID(ws["id"])) as db:
                    await append_record(
                        db, UUID(ws["id"]), kind="turn.started", actor_kind="user",
                        actor_user_id=UUID(s.session["user"]["id"]),
                        payload={"said": "Try the review again.", "role": "assistant"},
                    )  # fmt: skip
            model = ScriptedModel([[assistant_message("Looks fine.")]])  # it read nothing
            model.model = "critic-without-evidence"
            harness.app.state.workspace_models = lambda role, model=model: (
                model if role == Role.CRITIC else s.model
            )
            assert (await _post(client, critique, {}, s.headers)).json()["data"]["state"] == state
            assert (model.last_call is None) == (state == "unavailable")
            if n not in (0, 5):
                continue
            finish = await _post(
                client, f"{_runs_base(s, ws)}/{run_id}/finish",
                {"status": "completed", "handoff": True}, s.headers,
            )  # fmt: skip
            if finish.status_code == 409:
                await settle(harness)
        assert finish.status_code == 200, finish.text
        handed = (await client.get(f"{s.base}/{ws['id']}/question/handoff")).json()["data"]
    assert handed["critique"]["state"] == "unavailable"
    assert any("No independent review" in line for line in handed["limitations"])


@pytest.mark.parametrize("rounds", [3, 2])
async def test_new_work_no_review_can_read_goes_on_with_the_review_before_it(
    harness: Harness, monkeypatch, rounds
):
    """A hypothesis written after the review was read by nobody: two failures, one that raises and
    one that ends without reading, or one and no round left, hold the study no more, and the
    points found before stay."""
    async with harness.client() as client:
        harness.settings.workspace_final_review_max_rounds = rounds
        s, _, ws, _, run_id, chosen = await _ready_question(harness, client)
        url, doubt = f"{s.base}/{ws['id']}/question", "The gap may be one of the kind of work."
        first = _critic(objection=_objection(chosen["id"], doubt, "") | {"rule": None})
        harness.app.state.workspace_models = lambda role: first if role == Role.CRITIC else s.model
        done = await _post(client, f"{url}/critique", {}, s.headers)
        assert done.json()["data"]["state"] == "done", done.text
        grounds = (await client.get(f"{url}/handoff")).json()["data"]["hypotheses"][0]["chain"]
        added = await _post(client, f"{url}/hypotheses", {
            "question_id": chosen["id"], "form": "effect", "rival": True, "prediction": "!= 0",
            "statement": "Income differs by city only through the kind of work.",
            "rival_prediction": "no gap once the kind of work is held",
            "columns": {"group": ["city"], "measure": ["income"]},
            "chain": {"theory": "Regional wages", "theory_grounds": grounds["theory_grounds"],
                      "mechanism": "Cities hold other work"},
        }, s.headers)  # fmt: skip
        assert added.status_code == 201, added.text

        async def down(*args, **kwargs):
            raise APIError(504, "REVIEW_TIMED_OUT", "The independent review timed out.")

        with monkeypatch.context() as patch:
            patch.setattr(question_critic, "_critique", down)
            assert (await _post(client, f"{url}/critique", {}, s.headers)).status_code == 504
        early = (await client.get(f"{url}/handoff")).json()["data"]
        silent = ScriptedModel([[assistant_message("Looks fine.")]])  # it read nothing
        silent.model = "critic-without-evidence"
        harness.app.state.workspace_models = lambda role: silent if role == Role.CRITIC else s.model
        again = await _post(client, f"{url}/critique", {}, s.headers)
        assert again.status_code == 201, again.text
        finish = await _post(
            client, f"{_runs_base(s, ws)}/{run_id}/finish",
            {"status": "completed", "handoff": True}, s.headers,
        )  # fmt: skip
        assert finish.status_code == 200, finish.text
        handed = (await client.get(f"{url}/handoff")).json()["data"]
    assert early["critique"]["state"] == "stale" and not early["ready_for_design"]
    assert handed["critique"]["state"] == "unavailable"
    new = added.json()["data"]["id"]
    assert any("No independent review" in x and new in x for x in handed["limitations"])
    assert any(doubt in x for x in handed["limitations"])


async def test_a_question_run_hands_on_with_an_objection_left_open_as_a_limitation(
    harness: Harness,
):
    """The review finds limits, it holds nothing back: a blocking objection nobody could fix in
    the Workspace goes to the handoff in the reviewer's words, and the researcher hands on."""
    async with harness.client() as client:
        s, _, ws, _, run_id, chosen = await _ready_question(harness, client)
        text = "The purpose asks more than this data can answer."
        narrowed = "The purpose is narrowed to what the data can answer."
        model = _critic(objection=_objection(chosen["id"], text, narrowed))
        harness.app.state.workspace_models = lambda role: model if role == Role.CRITIC else s.model
        reviewed = await _post(client, f"{s.base}/{ws['id']}/question/critique", {}, s.headers)
        assert reviewed.json()["data"]["state"] == "done"
        finish = f"{_runs_base(s, ws)}/{run_id}/finish"
        ended = await _post(client, finish, {"status": "completed", "handoff": True}, s.headers)
        assert ended.status_code == 200, ended.text
        (published,) = [
            row for row in await records(harness, ws["id"]) if row.object_kind == "question.handed"
        ]
        document = published.payload["data"]["document"]
        (finding,) = document["critique"]["objections"]
        assert finding["answer"] is None and finding["blocking"] is True
        assert f"Open after the independent review (#0): {text}" in document["limitations"]
        # handed on from the first phase: what the phases not walked leave open is named
        assert any("(not met: " in line for line in document["limitations"])


async def test_a_hypothesis_new_since_the_review_is_read_by_another_round(harness: Harness):
    """The study goes back after its review and states a hypothesis no review read: another round
    reads it, and no round runs again on work that did not change since."""
    async with harness.client() as client:
        s, _, ws, _, _, chosen = await _ready_question(harness, client)
        # the brief is the same in the second round: its blind analysis is reused, only the
        # comparison runs again
        critic = ScriptedModel(
            [
                [function_call("critic_read_brief", {}, call_id="brief")],
                [assistant_message("Locked the blind analysis.")],
                *[
                    [function_call("question_critic_read", {}, call_id="read")],
                    [assistant_message("Nothing to object.")],
                ]
                * 2,
            ]
        )
        critic.model = "independent-question-critic"
        harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else s.model
        question_url = f"{s.base}/{ws['id']}/question"

        async def review():
            return await _post(client, f"{question_url}/critique", {}, s.headers)

        assert (await review()).status_code == 201
        assert (await review()).json()["error"]["code"] == "REVIEW_UNCHANGED"
        held = (await client.get(f"{question_url}/handoff")).json()["data"]["hypotheses"]
        grounds = held[0]["chain"]["theory_grounds"]
        added = await _post(
            client,
            f"{question_url}/hypotheses",
            {
                "question_id": chosen["id"],
                "form": "effect",
                "statement": "Income differs by city only through the kind of work.",
                "prediction": "!= 0",
                "rival": True,
                "rival_prediction": "no gap once the kind of work is held",
                "columns": {"group": ["city"], "measure": ["income"]},
                "chain": {"theory": "Regional wage levels", "theory_grounds": grounds,
                          "mechanism": "Cities hold different kinds of work"},
            },
            s.headers,
        )  # fmt: skip
        assert added.status_code == 201, added.text
        again = await review()
        assert again.status_code == 201, again.text
        assert added.json()["data"]["id"] in again.json()["data"]["on"]
        assert (await review()).json()["error"]["code"] == "REVIEW_UNCHANGED"


async def test_the_agent_has_a_stale_review_read_again_and_the_handoff_becomes_ready(
    harness: Harness,
):
    """The hypotheses change after the review read them: the review is stale and the handoff is
    not ready. The agent asks for another round, the critic reads the study again, and the
    handoff is ready."""
    from logos_data.objects import PhaseEntered
    from logos_question.phases import PLAN

    from management.workspace import review as reviews
    from management.workspace.record import Actor

    async with harness.client() as client:
        s, _, ws, _, _, chosen = await _ready_question(harness, client)
        # the brief is the same in the second round: only the comparison reads the study again
        critic = ScriptedModel(
            [
                [function_call("critic_read_brief", {}, call_id="brief")],
                [assistant_message("Locked the blind analysis.")],
                *[
                    [function_call("question_critic_read", {}, call_id="read")],
                    [assistant_message("Nothing to object.")],
                ]
                * 2,
            ]
        )
        critic.model = "independent-question-critic"
        harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else s.model
        question_url = f"{s.base}/{ws['id']}/question"
        first = await _post(client, f"{question_url}/critique", {}, s.headers)
        assert first.json()["data"]["state"] == "done", first.text
        held = (await client.get(f"{question_url}/handoff")).json()["data"]
        assert held["ready_for_design"] is True
        grounds = held["hypotheses"][0]["chain"]["theory_grounds"]
        added = await _post(
            client,
            f"{question_url}/hypotheses",
            {
                "question_id": chosen["id"],
                "form": "effect",
                "statement": "Income differs by city only through the kind of work.",
                "prediction": "!= 0",
                "rival": True,
                "rival_prediction": "no gap once the kind of work is held",
                "columns": {"group": ["city"], "measure": ["income"]},
                "chain": {"theory": "Regional wage levels", "theory_grounds": grounds,
                          "mechanism": "Cities hold different kinds of work"},
            },
            s.headers,
        )  # fmt: skip
        assert added.status_code == 201, added.text
        stale = (await client.get(f"{question_url}/handoff")).json()["data"]
        assert stale["critique"]["state"] == "stale" and stale["ready_for_design"] is False
        context = WorkspaceContext(
            app_state=harness.app.state, workspace_id=UUID(ws["id"]),
            study_id=UUID(s.project["id"]), kind="question",
            user_id=UUID(s.session["user"]["id"]), role="tutor", model="m",
        )  # fmt: skip
        (review,) = [t for t in reviews.toolkit(context) if t.name == "read_review_feedback"]

        async def ask_again():
            return json.loads((await review.fn(again=True)).data["review"])["round"]

        rounds = [r for r in await records(harness, ws["id"]) if r.kind == reviews.STARTED]
        early = await ask_again()  # asked before its phase: what is open, and no round spent
        assert early["state"] == "not_yet" and early["still_open"]
        after = [r for r in await records(harness, ws["id"]) if r.kind == reviews.STARTED]
        assert len(after) == len(rounds)
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            held = await db.get(Workspace, UUID(ws["id"]))
            record = await question_store.load(db, held)
            now = PLAN.current(record)
            record.append(PhaseEntered(plan="question", phase="critique", from_phase=now,
                                       by="test", number=1))  # fmt: skip
            await question_store.flush(db, held, record, Actor("user", None, None))
        assert (await ask_again())["state"] == "done"
        ready = (await client.get(f"{question_url}/handoff")).json()["data"]
        assert ready["critique"]["state"] == "done" and ready["ready_for_design"] is True


async def test_the_agent_asks_to_hand_on_and_the_researchers_approval_publishes_once(
    harness: Harness,
):
    """The question agent previews the package and asks to hand it on in the handoff phase: the
    researcher approves the card, the package is published under their name, and the Run's
    completion then hands on nothing twice."""
    from logos_data.objects import PhaseEntered
    from logos_question import phases
    from logos_question.phases import PLAN

    from management.workspace.models import Workspace
    from management.workspace.question import store
    from management.workspace.record import Actor, study_writes

    async with harness.client() as client:
        s, _, ws, _, run_id, chosen = await _ready_question(harness, client)
        objection = _objection(chosen["id"], "A study is missing.", "The study is read.")
        critic_model = _critic(objection=objection)
        harness.app.state.workspace_models = lambda role: (
            critic_model if role == Role.CRITIC else s.model
        )
        harness.app.state.workspace_toolkits = None
        reviewed = await _post(client, f"{s.base}/{ws['id']}/question/critique", {}, s.headers)
        assert reviewed.json()["data"]["state"] == "done"
        read = {"title": "City wages", "text": "Wages differ by city.", "reason": "missed",
                "quote": "differ by city", "criterion": "regional income"}  # fmt: skip
        card = await _post(client, f"{s.base}/{ws['id']}/question/sources", read, s.headers)
        assert card.status_code == 201, card.text
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            held = await db.get(Workspace, UUID(ws["id"]))
            record = await store.load(db, held)
            phases.resolve(record, objection=0, outcome="fixed", why="read it", by="test",
                           evidence=[card.json()["data"]["id"]])  # fmt: skip
            assert phases.critique_state(record) == "done"  # a paper asks for no other reading
            now = PLAN.current(record)
            entered = PhaseEntered(plan="question", phase="handoff", from_phase=now, by="test",
                                   number=1)  # fmt: skip
            record.append(entered)
            await store.flush(db, held, record, Actor("user", None, None))
            basis = store.handoff_basis(record, run_id)
        read = f"{s.base}/{ws['id']}/question/handoff"
        before = (await client.get(read, headers=s.headers)).json()["data"]
        # the verified repair restates itself: the reading says what the hand-on would do
        assert before["ready_for_design"] is True and before["not_ready"] == []
        summary = "Income differs by city: two hypotheses for design to test."
        s.model.extend([
            [function_call("question_request_handoff", {"summary": summary}, call_id="h1")],
            [assistant_message("Handed on.")],
        ])  # fmt: skip
        session = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], session["id"], "Hand it on")
        (card,) = [r.payload["preview"] for r in await records(harness, ws["id"])
                   if r.kind == "approval.requested"]  # fmt: skip
        assert card["basis"] == basis  # the card is the preview the approval holds to
        assert not [r for r in await records(harness, ws["id"])
                    if r.object_kind == "question.handed"]  # the card waits  # fmt: skip
        decided = await client.post(
            f"{s.base}/{ws['id']}/sessions/{session['id']}/approvals",
            json={"decisions": [{"call_id": "h1", "approve": True}]}, headers=s.headers,
        )  # fmt: skip
        assert decided.status_code == 202, decided.text
        await settle(harness)
        (handed,) = [r for r in await records(harness, ws["id"])
                     if r.object_kind == "question.handed"]  # fmt: skip
        assert handed.actor_kind == "user"
        document = handed.payload["data"]["document"]
        assert document["outcome"] == "handed" and document["readiness"]["level"] == "handoff"
        assert document["critique"]["state"] == "done"
        # reading the handoff gives what was published, not a recomputation without its repairs
        got = (await client.get(read, headers=s.headers)).json()["data"]
        assert got["ready_for_design"] is document["ready_for_design"] is True
        assert got["readiness"] == document["readiness"] and got["critique"] == document["critique"]
        finish = f"{_runs_base(s, ws)}/{run_id}/finish"
        ended = await _post(client, finish, {"status": "completed", "handoff": True}, s.headers)
        assert ended.status_code == 200, ended.text
        after = await records(harness, ws["id"])
        assert sum(r.object_kind == "question.handed" for r in after) == 1
        # a later Run of the unchanged study: the hand-on its researcher approved is its completion
        run2 = (await _start(client, s, ws, title="Again"))["id"]
        s.model.extend([
            [function_call("question_request_handoff", {"summary": summary}, call_id="h2")],
            [assistant_message("Handed on again.")],
        ])  # fmt: skip
        await turn(harness, client, s, ws["id"], session["id"], "Hand it on again")
        await client.post(
            f"{s.base}/{ws['id']}/sessions/{session['id']}/approvals",
            json={"decisions": [{"call_id": "h2", "approve": True}]}, headers=s.headers,
        )  # fmt: skip
        await settle(harness)
        finish = f"{_runs_base(s, ws)}/{run2}/finish"
        ended = await _post(client, finish, {"status": "completed", "handoff": True}, s.headers)
        assert ended.status_code == 200, ended.text


async def test_a_question_changed_or_handed_on_again_after_the_approval_is_not_accepted(
    harness: Harness,
):
    """The manager approved one version of the question's result. Once the study changed, or a
    newer version was handed on, the approval is of something else: accepting it is refused and
    the design Workspace reads nothing."""
    async with harness.client() as client:
        s, _, question, _, run_id, _ = await _ready_question(harness, client)
        projects = s.base[: -len("/workspaces")]
        design = await workspace(client, s, kind="design", name="Design")
        base = f"{s.base}/{question['id']}/question"
        critic = _critic(reviews=2)
        harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else s.model
        handed = await hand_on(harness, client, s, question["id"], run_id)
        asked = await _post(
            client, f"{projects}/links",
            {"source_workspace_id": question["id"], "target_workspace_id": design["id"],
             "run_id": run_id, "message": "Design the measurement for the chosen question"},
            s.headers,
        )  # fmt: skip
        assert asked.status_code == 201, asked.text
        link = asked.json()["data"]
        (item,) = link["items"]
        assert item["kind"] == "question.handed"
        assert item["preview"]["document_sha256"] == handed["document_sha256"]
        assert len(item["preview"]["product_sha256"]) == 64
        receipt_url = f"{s.base}/{design['id']}/design/handoff/{link['id']}"
        assert (await client.get(receipt_url)).status_code == 409
        approved = await _post(client, f"{projects}/links/{link['id']}/decision",
                               {"version": 1, "decision": "approve"}, s.headers)  # fmt: skip
        assert approved.status_code == 200, approved.text
        assert (await client.get(receipt_url)).status_code == 409
        accept = f"{projects}/links/{link['id']}/response"
        changed = await _post(
            client,
            f"{base}/purpose",
            {"use": "plan a regional campaign", "if_a": "plan by city",
             "if_b": "plan for all cities"},
            s.headers,
        )  # fmt: skip
        assert changed.status_code == 201, changed.text
        stale = await _post(client, accept, {"accept": True}, s.headers)
        assert stale.status_code == 409, stale.text
        assert stale.json()["error"]["code"] == "HANDOFF_STALE"
        newer = await hand_on(harness, client, s, question["id"])  # a Run of its own
        assert newer["document_sha256"] != handed["document_sha256"]
        superseded = await _post(client, accept, {"accept": True}, s.headers)
        assert superseded.status_code == 409, superseded.text
        assert superseded.json()["error"]["code"] == "ITEM_SUPERSEDED"
        assert (await client.get(receipt_url)).status_code == 409


async def _transfer(client, s, source, target, run, conditions=(), intake=None):
    """Link ``run`` of ``source`` to ``target`` the way every link goes: asked, approved by the
    manager, accepted. The accepted link."""
    project = s.base.removesuffix("/workspaces")

    async def send(path, body, status=201):
        response = await _post(client, path, body, s.headers)
        assert response.status_code == status, response.text
        return response.json()["data"]

    link = await send(
        f"{project}/links",
        {
            "source_workspace_id": source["id"],
            "target_workspace_id": target["id"],
            "run_id": run["id"],
            "message": "Use the verified snapshot",
            **({"question_intake": intake} if intake else {}),
        },
    )  # fmt: skip
    base = f"{project}/links/{link['id']}"
    decision = {"version": 1, "decision": "approve", "conditions": list(conditions)}
    decided = await send(f"{base}/decision", decision, 200)
    answer = {"accept": True, "closes_run_id": decided["closes_run_id"]}
    return await send(f"{base}/response", answer, 200)


#: what the screen sends with a link from Data to Question
SCREEN_INTAKE = {"mode": "dsw", "public_sources": "search_allowed"}


async def _ready_question(harness, client, intake=None):
    """A question Workspace that reads a sealed data handoff and holds what design takes: a
    chosen question with two hypotheses design can test, and the context decided. The
    independent review is left to the test. Returns the study, the data Workspace, the question
    Workspace, the data Run, the question Run's id and the chosen question."""
    s, data_ws, question_ws, dataset_run = await _published_run(harness, client, sealed=True)

    async def build():
        question_url = f"{s.base}/{question_ws['id']}/question"

        async def send(path, body, status=201):
            response = await _post(client, path, body, s.headers)
            assert response.status_code == status, response.text
            return response.json()["data"]

        inherited = await _transfer(client, s, data_ws, question_ws, dataset_run,
                                    ("Exploratory use only",), intake)  # fmt: skip
        run_id = inherited["response"]["target_run_id"]
        for stop, choice in (("domain", "Bank clients"), ("sensitive", "no")):
            await send(
                f"{question_url}/decisions", {"stop": stop, "subject": "study", "choice": choice}
            )
        await send(
            f"{question_url}/purpose",
            {
                "use": "allocate follow-up interviews",
                "if_a": "sample by area",
                "if_b": "sample together",
            },
        )
        question = await send(
            f"{question_url}/questions",
            {
                "text": "Does income differ between cities?",
                "kind": "compare",
                "family": "compare",
                "unit": "client",
                "population": "Bank clients",
                "done_when": "report a difference interval",
                "targets": {"group": ["city"], "measure": ["income"]},
            },
        )
        await send(f"{question_url}/protocol", {"include": ["regional income"]})
        card = await send(
            f"{question_url}/sources",
            {
                "title": "Regional work",
                "text": "Regional wages differ.",
                "quote": "wages differ",
                "criterion": "regional income",
                "reason": "same population",
            },
        )
        await send(
            f"{question_url}/hypotheses",
            {
                "question_id": question["id"],
                "form": "effect",
                "statement": "Income differs by city.",
                "prediction": "!= 0",
                "columns": {"group": ["city"], "measure": ["income"]},
                "chain": {
                    "theory": "Regional wage levels",
                    "theory_grounds": [card["id"]],
                    "mechanism": "Local employers share wage levels",
                },
            },
        )
        await send(
            f"{question_url}/hypotheses",
            {
                "question_id": question["id"],
                "form": "effect",
                "statement": "Income differs by city only through the share of older workers.",
                "prediction": "!= 0",
                "rival": True,
                "rival_prediction": "no gap once age is held",
                "columns": {"group": ["city"], "measure": ["income"]},
                "chain": {
                    "theory": "Regional wage levels",
                    "theory_grounds": [card["id"]],
                    "mechanism": "Older workers earn more and cluster in some cities",
                },
            },
        )
        chosen = await send(
            f"{question_url}/questions/{question['id']}/choose", {"reason": "study purpose"}
        )
        await settle(harness)  # the choice sends the assistant on
        return run_id, chosen

    run_id, chosen = await harness.remembered(client, ("ready_question", bool(intake)), build)
    return s, data_ws, question_ws, dataset_run, run_id, chosen


async def test_a_question_of_how_much_goes_from_question_to_a_plan_without_a_hypothesis(
    harness: Harness,
):
    async with harness.client() as client:
        s, data_ws, question_ws, dataset_run = await _published_run(harness, client, sealed=True)
        url = f"{s.base}/{question_ws['id']}/question"

        async def send(path, body, status=201):
            response = await _post(client, path, body, s.headers)
            assert response.status_code == status, response.text
            return response.json()["data"]

        link = await _transfer(client, s, data_ws, question_ws, dataset_run)
        run_id = link["response"]["target_run_id"]
        for stop, choice in (("domain", "Bank clients"), ("sensitive", "no")):
            await send(f"{url}/decisions", {"stop": stop, "subject": "study", "choice": choice})
        await send(f"{url}/purpose", {"use": "set a budget"})
        asked = {"text": "What is the average income of a client?", "kind": "describe",
                 "family": "describe", "unit": "client", "population": "Bank clients",
                 "done_when": "the average is given with its range",
                 "targets": {"target": ["income"]}}  # fmt: skip
        question = await send(f"{url}/questions", asked)
        await send(f"{url}/questions/{question['id']}/choose", {"reason": "study purpose"})
        await settle(harness)
        critic = ScriptedModel(
            [
                [function_call("critic_read_brief", {}, call_id="b1")],
                [assistant_message("Locked.")],
                [function_call("question_critic_read", {}, call_id="r1")],
                [assistant_message("No unresolved objections.")],
            ]
        )
        critic.model = "independent-review"
        harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else s.model
        assert (await send(f"{url}/critique", {}))["state"] == "done"
        finished = await _finish(client, s, question_ws, run_id)
        assert finished.status_code == 200, finished.text

        design = await workspace(client, s, kind="design", name="Design")
        accepted = await _transfer(client, s, question_ws, design, {"id": run_id})
        receipt = f"{s.base}/{design['id']}/design/handoff/{accepted['id']}"
        (received,) = (await client.get(receipt)).json()["data"]
        chosen = received["document"]["question"]
        assert received["document"]["hypotheses"] == [] and received["document"]["ready_for_design"]
        plan = await send(
            f"{receipt}/designs",
            {"title": "Average income", "hypothesis_id": chosen["id"],
             "sha256": received["sha256"],
             "fields": {
                 "data": {"source": "Synthetic bank clients", "unit": "one client",
                          "dictionary": [{"name": "income", "meaning": "Annual income",
                                          "kind": "numeric", "role": "outcome",
                                          "measured": "at_outcome"}]},
                 "researcher": {"prior_knowledge": "Nothing else"},
                 "hypotheses": [{"id": chosen["id"], "claim": "descriptive",
                                 "outcome": {"column": "income"},
                                 "origin": {"kind": "exploration"}}]}},
        )  # fmt: skip
        assert plan["question"]["text"] == asked["text"]
        assert plan["data"]["outcome"] == "income"


async def _designed_from_handoff(harness: Harness, client) -> SimpleNamespace:
    """A reviewed question published, accepted by a design Workspace, and planned there from its
    handoff: what the tests below read of it."""
    s, data_ws, question_ws, _, run_id, _ = await _ready_question(harness, client)
    question_url = f"{s.base}/{question_ws['id']}/question"

    async def send(path, body, status=201):
        response = await _post(client, path, body, s.headers)
        assert response.status_code == status, response.text
        return response.json()["data"]

    critic = ScriptedModel(
        [
            [function_call("critic_read_brief", {}, call_id="b1")],
            [assistant_message("Locked.")],
            [function_call("question_critic_read", {}, call_id="r1")],
            [assistant_message("No unresolved objections.")],
        ]
    )
    critic.model = "independent-review"
    harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else s.model
    assert (await send(f"{question_url}/critique", {}))["state"] == "done"
    snapshot = {"document": (await client.get(f"{question_url}/handoff")).json()["data"]}
    readiness = snapshot["document"]["readiness"]
    main, _rival = snapshot["document"]["hypotheses"]
    hypothesis = main
    assert readiness["level"] == "handoff", (
        [c for level in readiness["levels"] for c in level["conditions"] if not c["holds"]],
        [item for item in snapshot["document"]["question"]["feasibility"] if not item["met"]],
        hypothesis["look"],
    )
    # the phase the agent works in reads the same gate, the pinned data included
    phases = (await client.get(f"{s.base}/{question_ws['id']}/phases")).json()["data"]
    critique_phase = next(p for p in phases["phases"] if p["key"] == "critique")
    assert {e["key"]: e["met"] for e in critique_phase["exit"]}["ready"] is True
    assert (await _finish(client, s, question_ws, run_id)).status_code == 200
    (published,) = [r.payload["data"] for r in await records(harness, question_ws["id"])
                    if r.object_kind == "question.handed"]  # fmt: skip
    assert published["run_id"] == run_id and published["document"] == snapshot["document"]
    snapshot["sha256"] = published["document_sha256"]

    design = await workspace(client, s, kind="design", name="Design")
    accepted = await _transfer(client, s, question_ws, design, {"id": run_id})
    # the design Workspace received the published document; no Run of its own has to open
    assert "target_run_id" not in accepted["response"]
    assert (await client.get(_runs_base(s, design))).json()["data"] == []
    receipt_url = f"{s.base}/{design['id']}/design/handoff/{accepted['id']}"
    (received,) = (await client.get(receipt_url)).json()["data"]
    assert received["sha256"] == snapshot["sha256"]
    assert received["document"]["outcome"] == "handed"
    assert len(received["document"]["hypotheses"]) == 2
    endpoint = f"{receipt_url}/input"
    incomplete = await _post(
        client, endpoint, {"sha256": snapshot["sha256"], "fields": {}}, s.headers
    )
    assert incomplete.status_code == 409, incomplete.text
    assert incomplete.json()["error"]["code"] == "INPUT_INCOMPLETE"
    version_id = (await client.get(_runs_base(s, data_ws))).json()["data"][0]["outputs"][
        "published_versions"
    ][0]
    async with harness.factory() as db:
        version = await db.get(DatasetVersion, UUID(version_id))
    data = {
        "workspace_id": data_ws["id"],
        "clean_version_id": version_id,
        "sha256": version.sha256,
        "rows": version.row_count,
        "source": "Synthetic bank clients",
        "unit": "one client",
        "dictionary": [
            {
                "name": "city",
                "meaning": "Client city",
                "kind": "categorical",
                "role": "exposure",
                "measured": "before_time_zero",
            },
            {
                "name": "income",
                "meaning": "Annual income",
                "kind": "numeric",
                "role": "outcome",
                "measured": "at_outcome",
            },
        ],
    }
    fields = {
        "data": data,
        "researcher": {"prior_knowledge": "Only the published sample description"},
        "hypotheses": [
            {
                "id": hypothesis["id"],
                "question_type": "compare_groups",
                "claim": "exploratory",
                "population": {"text": "Bank clients"},
                "outcome": {"column": "income"},
                "direction": "differ",
                "prediction": "Income differs",
                "origin": {"kind": "exploration" if hypothesis["look"] == "after" else "theory"},
                "contrast": {
                    "kind": "groups",
                    "text": "Hanoi versus Hue",
                    "groups": {
                        "a": [{"column": "city", "op": "==", "value": "hanoi"}],
                        "b": [{"column": "city", "op": "==", "value": "hue"}],
                        "a_label": "Hanoi",
                        "b_label": "Hue",
                    },
                },
            }
        ],
    }

    exported = await send(endpoint, {"sha256": snapshot["sha256"], "fields": fields}, 200)
    assert exported["schema"] == "logos.design-input/1.0"
    assert exported["hypotheses"][0]["statement"] == hypothesis["statement"]
    create = f"{s.base}/{design['id']}/design/designs/from-input"
    plan = await send(
        create,
        {
            "title": "Regional income study",
            "hypothesis_id": hypothesis["id"],
            "input": exported,
        },
    )
    assert plan["data"]["clean_version_id"] == version_id
    assert plan["data"]["sealed_rows"] > 0
    assert plan["question"]["text"] == hypothesis["statement"]
    linked_plan = await send(
        f"{endpoint.removesuffix('/input')}/designs",
        {
            "title": "Regional income from approved handoff",
            "hypothesis_id": hypothesis["id"],
            "sha256": snapshot["sha256"],
            "fields": fields,
        },
    )
    return SimpleNamespace(
        s=s, data_ws=data_ws, design=design, question_url=question_url, snapshot=snapshot,
        hypothesis=hypothesis, published=published, accepted=accepted, endpoint=endpoint,
        version=version, data=data, fields=fields, exported=exported, create=create,
        linked_plan=linked_plan, send=send,
    )  # fmt: skip


async def test_a_reviewed_question_exports_the_design_input_from_the_pinned_publication(
    harness: Harness, monkeypatch,
):  # fmt: skip
    async with harness.client() as client:
        made = await _designed_from_handoff(harness, client)
        s, design, published, send = made.s, made.design, made.published, made.send
        question_url, snapshot, hypothesis = made.question_url, made.snapshot, made.hypothesis
        accepted, endpoint, create = made.accepted, made.endpoint, made.create
        data, fields, exported = made.data, made.fields, made.exported
        linked_plan, version = made.linked_plan, made.version
        await settle(harness)  # the Design turn it began writes through the same connection
        version_id = str(version.id)
        assert linked_plan["question"]["external"] is False
        assert linked_plan["question"]["text"] == hypothesis["statement"]
        assert linked_plan["handoff"]["document_sha256"] == snapshot["sha256"]
        assert linked_plan["handoff"]["link_id"] == accepted["id"]
        assert linked_plan["handoff"]["conditions"] == ["Exploratory use only"]
        assert len(published["data_handoff"]["product_sha256"]) == 64
        # one nobody reviewed comes in all the same, and that is the first limit of its data
        received = intake.received

        async def unreviewed(*given):
            link, (handed,) = await received(*given)
            document = {**handed.document, "critique": None}
            return link, [handed.model_copy(update={
                "document": document, "document_sha256": document_hash(document)})]  # fmt: skip

        monkeypatch.setattr(intake, "received", unreviewed)
        async with harness.factory() as db:
            home = await db.get(Workspace, UUID(design["id"]))
            sha = (await unreviewed(db, home, accepted["id"]))[1][0].document_sha256
            unread = await intake.build_input(db, home, accepted["id"], sha, fields)
        monkeypatch.undo()
        assert linked_plan["data"]["clean_version_id"] == version_id
        assert linked_plan["data"]["outcome"] == "income"
        assert linked_plan["data"]["outcome_kind"] == "continuous"
        # a design made before its input carried what the question asked: the copy is made
        # again from the snapshot it pinned, so its plan is still read against the question
        from management.workspace.design import service as design_service

        async with harness.factory() as db:
            first = await db.scalar(
                select(StudyRecord).where(
                    StudyRecord.object_id == linked_plan["id"], StudyRecord.version == 1
                )
            )
            data_of = json.loads(json.dumps(first.payload["data"]))
            asked = data_of["question"]["hypothesis"].pop("asked")
            first.payload = {**first.payload, "data": data_of}
            await db.commit()
            again = await design_service.design_of(db, UUID(design["id"]), linked_plan["id"])
            listed = await design_service.designs_of(db, UUID(design["id"]))
        assert again.question.hypothesis["asked"] == asked
        limits = intake.with_conditions(again.data, unread).limitations
        assert limits[0].text == intake.UNREVIEWED
        (in_list,) = [d for d in listed if d.object_id == linked_plan["id"]]
        assert in_list.question.hypothesis["asked"] == asked

        unspecified_event = {
            **fields,
            "data": {
                **data,
                "dictionary": [
                    {**column, "kind": "binary"} if column["name"] == "income" else column
                    for column in data["dictionary"]
                ],
            },
        }
        refused_event = await _post(
            client,
            f"{endpoint.removesuffix('/input')}/designs",
            {
                "title": "A binary outcome must name its event",
                "hypothesis_id": hypothesis["id"],
                "sha256": snapshot["sha256"],
                "fields": unspecified_event,
            },
            s.headers,
        )
        assert refused_event.status_code == 409, refused_event.text
        assert refused_event.json()["error"]["code"] == "INPUT_INCOMPLETE"
        assert "positive class" in refused_event.json()["message"]

        design_url = f"{s.base}/{design['id']}/design/designs/{linked_plan['id']}"
        # An existing lock can name the same data with the historical clean-frame hash.
        design_id = UUID((await workspace(client, s, kind="design", name="Another design"))["id"])
        async with study_writes(harness.app.state, design_id) as db:
            target = await db.get(Workspace, design_id)
            other_lock = await objects.create_object(
                db,
                target,
                object_kind="design.protocol",
                data={
                    "protocol": {
                        "level": "confirmation",
                        "validation": {"sealed": True},
                        "data": {
                            "clean_sha256": version.source_details["research_contract"][
                                "clean_version"
                            ]["tier2_sha256"]
                        },
                    }
                },
                status="committed",
                actor_kind="user",
                actor_user_id=UUID(s.session["user"]["id"]),
            )
        response = await client.get(design_url)
        assert response.status_code == 200, response.text
        view = response.json()["data"]
        assert view["sealed_held_by"] == other_lock.object_id
        # sessions share one SQLite connection here: a Design turn that fails now would roll back
        # the Workspace made next
        await settle(harness)
        explore = await workspace(client, s, kind="explore")
        binding = published["data_handoff"]
        pin = await send(
            f"{s.base}/{explore['id']}/inputs",
            {
                "object_id": binding["object_id"],
                "version": binding["version"],
            },
        )
        await send(
            f"{s.base}/{explore['id']}/explore/inputs/{pin['id']}/open-confirmation",
            {"reason": "Explore all rows for a separate descriptive study."},
        )
        opened = await client.get(design_url)
        assert opened.status_code == 200, opened.text
        assert opened.json()["data"]["data"]["sealed_spent"] is True
        bad = {**exported, "data": {**exported["data"], "sha256": "0" * 64}}
        mismatch = await _post(
            client,
            create,
            {
                "title": "Mismatched data",
                "hypothesis_id": hypothesis["id"],
                "input": bad,
            },
            s.headers,
        )
        assert mismatch.status_code == 409, mismatch.text
        assert mismatch.json()["error"]["code"] == "INPUT_DATA_MISMATCH"
        data["sha256"] = "0" * 64
        rejected = await _post(
            client, endpoint, {"sha256": snapshot["sha256"], "fields": fields}, s.headers
        )
        assert rejected.status_code == 409, rejected.text
        assert rejected.json()["error"]["code"] == "INPUT_DATA_MISMATCH"
        data["sha256"] = version.sha256
        await send(
            f"{question_url}/protocol",
            {
                "include": ["regional income only"],
                "reason": "tighten the inclusion rule",
            },
        )
        again = await _post(client, endpoint, {"sha256": snapshot["sha256"], "fields": fields},
                            s.headers)  # fmt: skip
        # work that went on in the Question changes nothing of what was accepted
        assert again.status_code == 200, again.text
        assert (await client.get(design_url)).json()["data"]["stale"]["question"] is False
        submitted = await _post(client, f"{design_url}/submit", {}, s.headers)
        assert submitted.json()["error"]["code"] == "DESIGN_BLOCKED", submitted.text


async def test_a_plan_made_from_a_handoff_runs_dry_and_leaves_the_sealed_rows_alone(
    harness: Harness,
):
    async with harness.client() as client:
        made = await _designed_from_handoff(harness, client)
        s, linked_plan = made.s, made.linked_plan
        design_url = f"{s.base}/{made.design['id']}/design/designs/{linked_plan['id']}"
        decided = await client.put(
            f"{design_url}/decisions",
            json={
                "decisions": {**linked_plan["decisions"], "primary_metric": "mean_difference",
                              "sesoi": 100, "level": "exploration"},
                "base_seq": linked_plan["base_seq"],
            },
            headers=s.headers,
        )  # fmt: skip
        assert decided.status_code == 200, decided.text
        _local_sandbox(harness)
        checked = await _dry_run(harness, client, s, design_url)
        dry = checked["protocol"]["dry_run"]
        assert dry["status"] == "passed", dry["problems"]
        exposure = dry["provenance"]["data"]
        assert exposure["clean_version_id"] == str(made.version.id)
        assert exposure["sealed_rows_untouched"] == linked_plan["data"]["sealed_rows"]
        assert exposure["outcome"] == "income"


async def test_two_hypotheses_of_one_question_are_one_family_however_each_is_drafted(harness):
    """Each plan was made from a document of its own hypothesis alone: they shared no family, so
    no correction for their number, and the second could not be confirmed on the kept rows."""
    from management.workspace.design import prepare, service

    async with harness.client() as client:
        s, _, question_ws, _, run_id, chosen = await _ready_question(harness, client, SCREEN_INTAKE)
        url = f"{s.base}/{question_ws['id']}/question"
        there = (await client.get(f"{url}/handoff")).json()["data"]["hypotheses"]
        first, rival = (next(h for h in there if h["rival"] is r) for r in (False, True))
        added = await _post(client, f"{url}/hypotheses", {
            "question_id": chosen["id"], "form": "effect", "prediction": "> 0",
            "statement": "Income is higher in Hanoi than in Hue.",
            "columns": {"group": ["city"], "measure": ["income"]},
            "chain": {"theory": "Regional wages", "mechanism": "Cities hold other work",
                      "theory_grounds": first["chain"]["theory_grounds"]},
        }, s.headers)  # fmt: skip
        assert added.status_code == 201, added.text
        critic = _critic()
        harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else s.model
        assert (await _post(client, f"{url}/critique", {}, s.headers)).status_code == 201
        assert (await _finish(client, s, question_ws, run_id)).status_code == 200
        design = await workspace(client, s, kind="design", name="Design")
        s.model.extend([[assistant_message("The package arrived.")]])
        await _transfer(client, s, question_ws, design, {"id": run_id})
        await settle(harness)
        context = WorkspaceContext(
            app_state=harness.app.state, workspace_id=UUID(design["id"]),
            study_id=UUID(s.project["id"]), kind="design", user_id=UUID(s.session["user"]["id"]),
            role="assistant", model="test",
        )  # fmt: skip
        create = {t.name: t.fn for t in prepare.toolkit(context)}["design_create"]
        sides = {"a": [{"column": "city", "op": "==", "value": "hanoi"}], "a_label": "Hanoi",
                 "b": [{"column": "city", "op": "==", "value": "hue"}],
                 "b_label": "Hue"}  # fmt: skip
        ids = [first["id"], added.json()["data"]["id"], rival["id"]]
        for i, h in enumerate(ids):
            await create(
                title=f"Plan {i}", hypothesis_id=h, question_type="compare_groups",
                claim="associational", population=f"Clients, as plan {i} says",
                contrast=prepare.Compared(kind="groups", text="Hanoi versus Hue", groups=sides),
            )  # fmt: skip
        async with study_reads(harness.app.state, UUID(design["id"])) as db:
            one, two, other = await service.designs_of(db, UUID(design["id"]))
        assert one.question.family == two.question.family == other.question.family
        family = one.question.family
        assert {m.id: m.primary for m in family.members} == dict(
            zip(ids, (True, True, False), strict=True)
        )
        # the rival is told apart by the checks of the others: its own plan explores
        plan = service.filled(other).protocol
        assert plan.level == plan.ceiling.level == "exploration" and not plan.validation.sealed
        # the first locked as a confirmation holds the kept rows for the family, not against it
        locked = {
            "question": one.question.model_dump(mode="json"), "level": "confirmation",
            "data": one.data.model_dump(mode="json"), "validation": {"sealed": True},
        }  # fmt: skip
        assert service._sealed_holder([(one.object_id, locked)], two) is None
        # drafts and locks stored before each plan of a snapshot had the same family
        async with harness.factory() as db:
            for d, stored in ((one, None), (two, {"key": family.key, "members": [
                {"id": ids[1], "statement": "It", "claim": "associational"}]})):  # fmt: skip
                row = await db.scalar(select(StudyRecord).where(
                    StudyRecord.object_id == d.object_id, StudyRecord.version == 1))  # fmt: skip
                data = json.loads(json.dumps(row.payload["data"]))
                data["question"].pop("family")
                if stored:
                    data["question"]["family"] = stored
                row.payload = {**row.payload, "data": data}
            await db.commit()
            listed = await service.designs_of(db, UUID(design["id"]))
            again = await service.design_of(db, UUID(design["id"]), one.object_id)
        assert [d.question.family for d in (*listed, again)] == [family] * 4
        locked["question"].pop("family")
        assert service._sealed_holder([(one.object_id, locked)], two) is None


async def test_the_design_agent_drafts_on_the_data_the_question_was_built_on_without_ids(
    harness: Harness,
):
    """Data, then Question, then Design: the design agent leaves the data version and its hash
    out and the platform fills them from its records, so no id is typed by anyone. The
    data handoff behind the question is still not a pinned input of Design: reading it is
    refused, as for every object of another Workspace that is not pinned."""
    async with harness.client() as client:
        s, data_ws, question_ws, _, run_id, _ = await _ready_question(
            harness, client, SCREEN_INTAKE
        )
        question_url = f"{s.base}/{question_ws['id']}/question"
        critic = ScriptedModel(
            [
                [function_call("critic_read_brief", {}, call_id="read_brief")],
                [assistant_message("Locked.")],
                [function_call("question_critic_read", {}, call_id="read_question")],
                [assistant_message("No unresolved objections.")],
            ]
        )
        critic.model = "independent-review"
        harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else s.model
        critiqued = await _post(client, f"{question_url}/critique", {}, s.headers)
        assert critiqued.json()["data"]["state"] == "done", critiqued.text
        assert (await _finish(client, s, question_ws, run_id)).status_code == 200
        (published,) = [r.payload["data"] for r in await records(harness, question_ws["id"])
                        if r.object_kind == "question.handed"]  # fmt: skip
        hypothesis = published["document"]["hypotheses"][0]
        design = await workspace(client, s, kind="design", name="Design")
        # the turn the platform starts when the package arrives
        s.model.extend([[assistant_message("The package arrived.")]])
        accepted = await _transfer(client, s, question_ws, design, {"id": run_id})
        await settle(harness)

        version_id = (await client.get(_runs_base(s, data_ws))).json()["data"][0]["outputs"][
            "published_versions"
        ][0]
        async with harness.factory() as db:
            version = await db.get(DatasetVersion, UUID(version_id))
        fields = {
            "data": {
                "source": "Synthetic bank clients",
                "unit": "one client",
                "dictionary": [
                    {"name": "city", "meaning": "Client city", "kind": "categorical",
                     "role": "exposure", "measured": "before_time_zero"},
                    {"name": "income", "meaning": "Annual income", "kind": "numeric",
                     "role": "outcome", "measured": "at_outcome"},
                ],
            },
            "researcher": {"prior_knowledge": "Only the published sample description"},
            "hypotheses": [
                {
                    "id": hypothesis["id"], "question_type": "compare_groups",
                    "claim": "exploratory", "population": {"text": "Bank clients"},
                    "outcome": {"column": "income"}, "direction": "differ",
                    "prediction": "Income differs",
                    "origin": {"kind": "exploration" if hypothesis["look"] == "after"
                               else "theory"},
                    "contrast": {
                        "kind": "groups", "text": "Hanoi versus Hue",
                        "groups": {"a": [{"column": "city", "op": "==", "value": "hanoi"}],
                                   "b": [{"column": "city", "op": "==", "value": "hue"}],
                                   "a_label": "Hanoi", "b_label": "Hue"},
                    },
                }
            ],
        }  # fmt: skip
        # what the assistant used to type whole, beside what it types now
        typed = (await _post(
            client, f"{s.base}/{design['id']}/design/handoff/{accepted['id']}/input",
            {"sha256": published["document_sha256"], "fields": fields}, s.headers,
        )).json()["data"]  # fmt: skip
        spec = fields["hypotheses"][0]
        create = {
            "title": "Income by city", "hypothesis_id": hypothesis["id"],
            "question_type": spec["question_type"], "claim": spec["claim"],
            "population": "Bank clients", "direction": "differ", "prediction": "Income differs",
            "origin": spec["origin"]["kind"], "contrast": spec["contrast"],
        }  # fmt: skip
        data_handoff = published["data_handoff"]["object_id"]
        harness.app.state.workspace_toolkits = None  # the platform's own tools
        s.model.extend(
            [
                [function_call("design_inputs", {}, call_id="read_inputs")],
                [function_call("design_create", create, call_id="create_draft")],
                [
                    function_call(
                        "read_input", {"object_id": data_handoff}, call_id="read_data_handoff"
                    )
                ],
                [assistant_message("Drafted.")],
            ]
        )
        sess = await agent_session(client, s, design["id"])
        # the draft is created with no approval: the researcher decides when the plan is fixed
        await turn(harness, client, s, design["id"], sess["id"])
        await settle(harness)

        rows = await records(harness, design["id"])
        finished = {r.payload["call_id"]: r.payload for r in rows if r.kind == "tool.finished"}
        assert finished["read_inputs"]["status"] == "ran"
        assert finished["create_draft"]["status"] == "ran", finished["create_draft"].get("refusal")
        assert finished["read_data_handoff"]["status"] == "refused"  # not a pinned input of Design
        assert "only pinned inputs may be read" in finished["read_data_handoff"]["refusal"]
        (made,) = [r for r in rows if r.object_kind == "design.protocol" and r.version == 1]
        stored = made.payload["data"]
        # the version, hash and rows came from the records: the model sent none of them
        assert stored["input"]["data"]["clean_version_id"] == version_id
        assert stored["input"]["data"]["sha256"] == version.sha256
        assert stored["input"]["data"]["rows"] == version.row_count
        assert stored["data_workspace_id"] == data_ws["id"]
        # the same document either way: what Data settled of a column is copied, never retyped
        made_from = stored["input"]
        typed = DesignInput.model_validate(typed).model_dump(mode="json", by_alias=True)
        assert made_from["hypotheses"] == typed["hypotheses"]
        assert made_from["data"]["unit"] and made_from["data"]["source"]
        columns = {c["name"]: c for c in made_from["data"]["dictionary"]}
        assert list(columns) == version.column_names
        # and the plan reads the same of each column, from the publication itself
        both = [
            tightened(DataFacts.model_validate(stored["data"]), DesignInput.model_validate(x))
            for x in (made_from, typed)
        ]
        assert [c for c in zip(*(b.columns for b in both), strict=True) if c[0] != c[1]] == []
        plan_url = f"{s.base}/{design['id']}/design/designs/{made.object_id}"
        plan = (await client.get(plan_url)).json()["data"]
        assert plan["data"]["clean_version_id"] == version_id
        assert plan["handoff"]["link_id"] == accepted["id"]

        # Data published a corrected version, here of the outcome itself: the open plan reads it
        # with nobody asked again. A live newcomer had approved the correction and stopped, as
        # neither they nor any assistant could bring it to the plan
        s.model.extend([[assistant_message("The plan reads the corrected table.")]])
        moved = await _step(
            client, s, data_ws, 1, kind="convert_units", columns=["income"],
            params={"factor": 0.5, "above": 0},
        )  # fmt: skip
        moved = await _approve(client, s, data_ws, moved)
        await _published(harness, client, s, data_ws, moved["number"])
        await settle(harness)
        after = (await client.get(plan_url)).json()["data"]
        assert after["data"]["clean_version_id"] != version_id and not after["stale"]["data"]
        assert after["decisions"] == plan["decisions"]
        assert after["data"]["sealed_rows"] == plan["data"]["sealed_rows"] > 0
        assert after["data"]["outcome"] == "income"
        # the numbers of the plan are worked out again on the corrected values
        assert after["protocol"]["precision"]
        assert after["protocol"]["precision"] != plan["protocol"]["precision"]
        from management.workspace.design import intake as design_intake
        from management.workspace.design import prepare

        context = WorkspaceContext(
            app_state=harness.app.state, workspace_id=UUID(design["id"]),
            study_id=UUID(s.project["id"]), kind="design", user_id=UUID(s.session["user"]["id"]),
            role="assistant", model="test",
        )  # fmt: skip
        tools = {spec.name: spec.fn for spec in prepare.toolkit(context)}
        (shown,) = json.loads((await tools["design_inputs"]()).data["inputs"])
        assert shown["data"]["status"] == "superseded" and shown["note"] == design_intake.REPLACED
        # what is left out is named, and read whole by its name
        assert "critique" not in shown["document"] and shown["apart"]["critique"] > 0
        (one,) = json.loads((await tools["design_inputs"](part="critique")).data["inputs"])
        assert one["document"]["objections"] is not None
        # a plan made now from the same question, which names the version before, reads it too
        async with harness.factory() as db:
            await db.execute(
                update(StudyRecord)
                .where(StudyRecord.object_id == made.object_id, StudyRecord.version == 1)
                .values(object_kind="design.set_aside")
            )
            await db.commit()
        again = (await tools["design_create"](
            **create | {"contrast": prepare.Compared(**create["contrast"])}
        )).data["created"]  # fmt: skip
        assert again != made.object_id
        second = (await client.get(plan_url.replace(made.object_id, again))).json()["data"]
        assert second["data"]["clean_version_id"] == after["data"]["clean_version_id"]
        plan_url = plan_url.replace(made.object_id, again)

        async def withdrawn(version: str) -> dict:
            async with harness.factory() as db:
                await db.execute(
                    update(DatasetVersion).where(DatasetVersion.id == UUID(version))
                    .values(status="withdrawn", status_reason="wrong unit")
                )  # fmt: skip
                await db.commit()
            answer = (await _post(client, f"{plan_url}/submit", {}, s.headers)).json()
            return {"message": answer["message"], **answer["error"]}

        # the version Question still pins holds nothing: the plan reads the one after it
        first = await withdrawn(version_id)
        assert first["code"] != "HANDOFF_STALE", first
        # the one the plan reads, withdrawn, is not to be used by anyone: how to move is said
        refused = await withdrawn(after["data"]["clean_version_id"])
        assert refused["code"] == "HANDOFF_STALE", refused
        assert "wrong unit" in refused["message"] and "newest data" in refused["message"]


async def test_the_question_stage_analyses_the_pinned_rows_and_writes_nothing_to_the_data(
    harness: Harness,
):
    """The question agent mines the exploration rows of the pinned version with the data stage's
    method: the look goes on the question stage's own ledger, the data Workspace gains no
    record, and the run is evidence a candidate or a hypothesis may rest on."""
    from logos_question import data_view

    from management.workspace.question import agent as question_agent
    from management.workspace.question import store
    from management.workspace.question.agent import question_toolkit
    from tests.integration.workspace.test_explore_workspace import LocalSandbox

    async with harness.client() as client:
        s, data_ws, question_ws, dataset_run = await _published_run(harness, client, sealed=True)
        project = s.base.removesuffix("/workspaces")
        link = await _post(client, f"{project}/links", {
            "source_workspace_id": data_ws["id"], "target_workspace_id": question_ws["id"],
            "run_id": dataset_run["id"], "message": "Use the verified snapshot",
        }, s.headers)  # fmt: skip
        base = f"{project}/links/{link.json()['data']['id']}"
        await _post(client, f"{base}/decision", {"version": 1, "decision": "approve"}, s.headers)
        accepted = await _post(client, f"{base}/response", {"accept": True}, s.headers)
        assert accepted.status_code == 200, accepted.text
        user = accepted.json()["data"]["response"].get("accepted_by") or dataset_run["started_by"]
        # the data stage takes one more step: the version pinned here stays the one worked on
        moved = await _step(
            client, s, data_ws, 1, kind="cast", columns=["age"], params={"to": "text"}
        )
        await _approve(client, s, data_ws, moved)
    before = len(await records(harness, data_ws["id"]))
    context = WorkspaceContext(
        app_state=harness.app.state, workspace_id=UUID(question_ws["id"]),
        study_id=UUID(s.project["id"]), kind="question", user_id=UUID(user),
        role="assistant", model="test",
    )  # fmt: skip
    tools = {spec.name: spec.fn for spec in question_toolkit(context)}
    found = await tools["question_run_code"](["city"], method="subgroups")
    assert found.data["method"] == "subgroups" and found.data["run"]
    assert len(await records(harness, data_ws["id"])) == before  # nothing written to the data
    async with study_writes(harness.app.state, UUID(question_ws["id"])) as db:
        held = await db.get(Workspace, UUID(question_ws["id"]))
        record = await store.load(db, held)
        data = data_view.read(record, None, record.facts)
        own = [look for look in data.looks if look.check == "mining_subgroups"]
        assert own and "city" in own[-1].columns and own[-1].seal != "unsealed"
        assert data_view.evidence_ids(record)[found.data["run"]] == "analyses"
    with pytest.raises(Refused, match="not a column"):
        await tools["question_run_code"](["nope"], method="subgroups")

    # the agent's own code runs on the same rows: the pilot of a comparison no method computes
    sandbox = LocalSandbox()
    harness.app.state.workspace_sandbox = lambda: (sandbox, None)
    code = (
        "import json, pandas as pd\n"
        "t = pd.read_parquet('exploration.parquet')\n"
        "print(json.dumps({'n': len(t), 'columns': len(t.columns)}))\n"
    )
    ran = await tools["question_run_code"](["city"], code, 2, "pilot of the question")
    assert ran.data["execution_status"] == "succeeded" and ran.data["outcome"]
    # the step says what it took of its time, so the next one is sized to it
    assert ran.data["limit_seconds"] == 300 and 0 <= ran.data["seconds"] <= 300
    assert sandbox.deleted == 1
    again = await tools["question_run_code"](["city"], code, 2, "pilot of the question")
    assert again.data["run_id"] == ran.data["run_id"] and len(sandbox.commands) == 1
    other = await tools["question_run_code"](["city"], code + "\n", 1, "once more")
    with pytest.raises(Refused, match="not a column"):
        await tools["question_run_code"](["nope"], code, 1, "a column nobody has")
    # a step goes on from an earlier one: its variables are there, its columns too, and only what
    # the new step prints comes back; the whole code is kept, so the step can be run again alone
    step = "print(json.dumps({'rows': len(t), 'has_city': int('city' in t.columns)}))"
    went_on = await tools["question_run_code"]([], step, 1, "goes on", ran.data["run_id"])
    assert went_on.data["output"] == {"rows": ran.data["rows"], "has_city": 1}
    typed = "print(json.dumps({'number': int(pd.api.types.is_numeric_dtype(t['age']))}))"
    pinned = await tools["question_run_code"](["city", "age"], code + typed, 1, "the pinned rows")
    assert pinned.data["output"] == {"number": 1}  # the later cast to text did not reach them
    with pytest.raises(Refused, match="start afresh"):
        await tools["question_run_code"]([], step, 1, "goes on from nothing", "run-none")
    assert len(await records(harness, data_ws["id"])) == before
    async with study_writes(harness.app.state, UUID(question_ws["id"])) as db:
        record = await store.load(db, await db.get(Workspace, UUID(question_ws["id"])))
        looks = [x for x in data_view.read(record, None, record.facts).looks
                 if x.check == "question_code"]  # fmt: skip
        # each run that read the outcome is a look of its own, with the contrasts it made
        assert [x.comparisons for x in looks] == [2, 1, 1, 1]
        assert looks[0].rows_read == ran.data["rows"] and ran.data["run_id"] in looks[0].based_on
        assert data_view.evidence_ids(record)[other.data["run_id"]] == "analyses"
        timing = record.facts["known_before"]
    assert timing.get("city") is True
    entry = question_agent.Settled(stop="timing", subject="city", choice="after", because="guess",
                                   rests_on="assumed")  # fmt: skip
    with pytest.raises(Refused, match="already settled"):
        await tools["question_settle"]([entry])
    said = entry.model_copy(update={"subject": "age", "rests_on": "researcher"})
    with pytest.raises(Refused, match="assumed"):
        await tools["question_settle"]([said.model_copy(update={"ref": "decision-none"})])
    # what the researcher did not settle is never recorded as theirs: it stays an assumption

    from management.workspace.record import Actor

    async with study_writes(harness.app.state, UUID(question_ws["id"])) as db:
        held = await db.get(Workspace, UUID(question_ws["id"]))
        record = await store.load(db, held)
        record.append(Decision(stop="timing", subject="age", choice="does not know",
                               known=False, by="user:r"))  # fmt: skip
        await store.flush(db, held, record, Actor("user", None, None))
        unknown = list(record.items(Decision))[-1].id
    with pytest.raises(Refused, match="assumed"):
        await tools["question_settle"]([said.model_copy(update={"ref": unknown})])
    made = await tools["question_settle"]([entry, said.model_copy(update={"rests_on": "assumed"})])
    (row,) = made.data["settled"]
    assert (row["subject"], row["choice"], row["assumed"]) == ("age", "after", True)
    # one that does not hold costs the others nothing
    assert "already settled" in made.data["not_saved"][0]["why"]


async def test_a_word_in_a_finished_question_hides_nothing_of_the_study(harness: Harness):
    """The turn opens a Run on the intake of the one before: the study, and what was approved of
    it, are the same."""
    async with harness.client() as client:
        s, _, question, _, run_id, _ = await _ready_question(harness, client, SCREEN_INTAKE)
        projects = s.base[: -len("/workspaces")]
        design = await workspace(client, s, kind="design", name="Design")
        critic = _critic(reviews=1)
        harness.app.state.workspace_models = lambda role: (
            critic if role == Role.CRITIC else s.model
        )
        await hand_on(harness, client, s, question["id"], run_id)

        async def held():
            async with study_reads(harness.app.state) as db:
                of = await db.get(Workspace, UUID(question["id"]))
                return [x.id for x in (await question_store.load(db, of)).items()]

        before = await held()
        asked = {"source_workspace_id": question["id"], "target_workspace_id": design["id"],
                 "run_id": run_id, "message": "Plan it"}  # fmt: skip
        link = (await _post(client, f"{projects}/links", asked, s.headers)).json()["data"]
        await _post(client, f"{projects}/links/{link['id']}/decision",
                    {"version": 1, "decision": "approve"}, s.headers)  # fmt: skip
        s.model.extend([[assistant_message("You are welcome.")]])
        session = await agent_session(client, s, question["id"])
        await turn(harness, client, s, question["id"], session["id"], "Thank you!")
        latest = (await client.get(_runs_base(s, question))).json()["data"][0]
        assert (latest["number"], latest["trigger"]) == (2, "turn")
        assert before and await held() == before
        # handed on again with nothing changed: the link still carries the current handoff
        again = await _finish(client, s, question, latest["id"])
        assert again.status_code == 200, again.text
        assert await held() == before
        # and a link from the Run that found it unchanged hands on the same one
        late = await _post(client, f"{projects}/links", asked | {"run_id": latest["id"]}, s.headers)
        assert late.status_code == 201, late.text
        accepted = await _post(
            client, f"{projects}/links/{link['id']}/response", {"accept": True}, s.headers
        )
        assert accepted.status_code == 200, accepted.text


async def test_a_word_after_a_new_start_goes_on_with_the_new_study(harness: Harness):
    """A person started anew on the same intake: that study is the one a later turn continues."""
    async with harness.client() as client:
        s = await study(harness, client)
        question = await workspace(client, s, kind="question")
        intake = {"mode": "literature_only", "public_sources": "selected_only"}

        async def studied(use, **given):
            run = await _start(client, s, question, **given)
            made = await _post(client, f"{s.base}/{question['id']}/question/purpose",
                               {"use": use, "if_a": "One", "if_b": "Two"}, s.headers)  # fmt: skip
            assert made.status_code == 201, made.text
            assert (await _finish(client, s, question, run["id"], "abandoned", "Over")).is_success

        async def uses():
            async with study_reads(harness.app.state) as db:
                of = await db.get(Workspace, UUID(question["id"]))
                state = await question_store.load(db, of)
            return [x.use for x in state.items(Purpose)]

        await studied("The first study", question_intake=intake)
        await studied("The second study")
        s.model.extend([[assistant_message("You are welcome.")]])
        session = await agent_session(client, s, question["id"])
        await turn(harness, client, s, question["id"], session["id"], "Thanks")
        latest = (await client.get(_runs_base(s, question))).json()["data"][0]
        assert (latest["number"], latest["trigger"]) == (3, "turn")
        assert await uses() == ["The second study"]
