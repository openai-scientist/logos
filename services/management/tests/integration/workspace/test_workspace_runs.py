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
import sys
from uuid import UUID

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from httpx import AsyncClient
from logos_agent import Refused, Role
from sqlalchemy import update

from management.datasets.models import DatasetVersion
from management.workspace import context as source_context
from management.workspace import objects
from management.workspace.data import critic as data_critic
from management.workspace.data import lifecycle
from management.workspace.models import AgentSession, Workspace
from management.workspace.record import append_record, study_writes
from management.workspace.turns import WorkspaceContext, read_input_tool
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


async def _start(client, s, ws, title="Khảo sát", **body) -> dict:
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
        first = await _start(client, s, ws, purpose="đọc dữ liệu")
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
        assert (await client.get(_runs_base(s, ws))).json()["data"][0]["id"] == first["id"]
        await verify(harness, client, s, base)
        published = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert published.status_code == 201, published.text
        bare = await _finish(client, s, ws, first["id"], status="stopped")
        assert bare.status_code == 422 and "REASON_REQUIRED" in bare.text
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
        second = await _start(client, s, ws, title="Làm lại")
        assert second["number"] == 2
        stopped = await _finish(client, s, ws, second["id"], "stopped", "chuyển hướng")
        assert stopped.json()["data"]["reason"] == "chuyển hướng"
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
        busy = await _finish(client, s, ws, opened["id"])
        assert busy.status_code == 409 and "RUN_BUSY" in busy.text


async def _published_run(harness, client, *, sealed=False):
    """A data Workspace whose Run #001 published a version (so committed a handoff) and is
    completed, and a question Workspace."""
    from management.workspace.data.jobs import jobs_of
    from management.workspace.run_scope import requested_run
    from tests.helpers.datasets import upload_dataset
    from tests.integration.workspace.helpers import intake_of
    from tests.integration.workspace.test_workspace_data import _job
    from tests.integration.workspace.test_workspace_multi_outcome import (
        AGENT,
        _declare,
        two_outcomes,
    )

    purpose = "predict_or_test" if sealed else "explore"
    s = await study(harness, client)
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    upload = await upload_dataset(
        client, s.session, s.project["id"], content=two_outcomes(), filename="two.csv"
    )
    assert upload.status_code == 201, upload.text
    version_id = await intake_of(client, s, upload.json()["data"])
    if sealed:
        run = await _start(client, s, ws, title="Chuẩn bị dữ liệu", aim=purpose, outcome="y",
                           inputs=[{"dataset_version_id": version_id}], defer_checks=True)
        seal = await client.post(
            f"{base}/seal?run_id={run['id']}",
            json={"method": "random", "fraction": 0.2}, headers=s.headers,
        )
        await _job(harness, client, base, seal)
        checks = await client.post(
            f"{base}/checks?run_id={run['id']}",
            json={"dataset_version_id": version_id, "outcome": "y"}, headers=s.headers,
        )
        await _job(harness, client, base, checks)
    else:
        run = await _start(client, s, ws, title="Chuẩn bị dữ liệu", aim=purpose, outcome="y",
                           inputs=[{"dataset_version_id": version_id, "role": "primary"}])
        await jobs_of(harness.app.state).settle()
    token = requested_run.set((UUID(ws["id"]), run["id"]))
    try:
        await jobs_of(harness.app.state).run(
            harness.app.state, UUID(ws["id"]), _declare("y2"), AGENT
        )
    finally:
        requested_run.reset(token)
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
    question = await workspace(client, s, kind="question", name="Giả thuyết")
    early = await _post(
        client, f"{s.base[: -len('/workspaces')]}/links",
        {"source_workspace_id": ws["id"], "target_workspace_id": question["id"],
         "run_id": run["id"], "message": "x"}, s.headers,
    )  # fmt: skip
    assert early.status_code == 422 and "RUN_NOT_COMPLETED" in early.text
    assert (await _finish(client, s, ws, run["id"])).status_code == 200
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
        missing = await _post(client, _runs_base(s, question),
                              {"title": "Data", "question_intake": {**intake, "mode": "dsw"}},
                              s.headers)
        assert missing.status_code == 422 and "INVALID_INTAKE" in missing.text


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
        assert (await client.get(_runs_base(s, question))).json()["data"] == []
        target_run = await _start(client, s, question, question_link_id=request["id"])
        assert target_run["question_intake"] == request["question_intake"]
        pinned = request["items"][0]
        from management.workspace.data.jobs import jobs_of

        await _start(
            client, s, data, title="New publication", aim="explore", outcome="y",
            inputs=[{"dataset_version_id": run["datasets"][0]["version_id"], "role": "primary"}],
        )
        await jobs_of(harness.app.state).settle()
        await _publish_new_revision(harness, client, s, data)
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
                 "run_id": run["id"], "message": "Dùng dữ liệu đã chuẩn bị để lập giả thuyết"},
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
            no_reason = await _post(client, decide, {"version": 1, "decision": "reject"},
                                    s.headers)  # fmt: skip
            assert no_reason.status_code == 422 and "REASON_REQUIRED" in no_reason.text
            changes = await _post(
                client, decide,
                {"version": 1, "decision": "request_changes",
                 "reason": "Nói rõ câu hỏi nghiên cứu sẽ dùng outcome nào"}, s.headers,
            )  # fmt: skip
            assert changes.json()["data"]["status"] == "changes_requested"
            assert "link_decided" in await kinds(ana)  # the requester is told
            early = await _post(ana, f"{projects}/links/{link['id']}/response", {"accept": True},
                                ana_headers)  # fmt: skip
            assert early.status_code == 409 and "NOT_APPROVED" in early.text
            revised = await _post(
                ana, f"{projects}/links/{link['id']}/revise",
                {"message": "Dùng y làm outcome; hỏi về các yếu tố đi trước nó"}, ana_headers,
            )  # fmt: skip
            assert revised.json()["data"]["submission"] == 2
            stale = await _post(client, decide, {"version": 1, "decision": "approve"}, s.headers)
            assert stale.status_code == 409 and "STALE" in stale.text
            approved = await _post(
                client, decide,
                {"version": 3, "decision": "approve", "comments": "Đủ để bắt đầu",
                 "conditions": ["Chỉ dùng y làm outcome", "Không dùng cột cấm"]}, s.headers,
            )  # fmt: skip
            decision = approved.json()["data"]["decision"]
            assert decision["on_version"] == 3 and len(decision["conditions"]) == 2
            assert decision["approved_items"][0]["version"] == handoff["version"]
            assert not decision["self_approved"]
            answered = await _post(ana, f"{projects}/links/{link['id']}/response",
                                   {"accept": True}, ana_headers)  # fmt: skip
            assert answered.status_code == 200, answered.text
            response = answered.json()["data"]["response"]
            assert "target_run_number" not in response
            assert "link_answered" in await kinds(client)
        assert (await client.get(_runs_base(s, question))).json()["data"] == []
        target_run = await _start(client, s, question)
        assert (target_run["trigger"], target_run["status"]) == ("user", "running")
        assert target_run["conditions"] == ["Chỉ dùng y làm outcome", "Không dùng cột cấm"]
        assert link["id"] in target_run["lineage"]["bound_by_links"]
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
        s.model.extend([[assistant_message("Đã đọc.")]])
        await turn(harness, client, s, question["id"], sess["id"])
        told = s.model.calls[-1].system_instructions
        assert "Run #001" in told and "- Chỉ dùng y làm outcome" in told
        # a newer publication of the data Workspace tells the question Workspace its input is old
        again = await _start(client, s, ws, title="Làm sạch thêm")
        await _publish_new_revision(harness, client, s, ws)
        assert (await _finish(client, s, ws, again["id"])).status_code == 200
        stale = [r for r in await records(harness, question["id"]) if r.kind == "input.stale"]
        assert stale and stale[-1].payload["input_id"] == pinned["input_id"]


async def test_a_declined_or_rejected_or_withdrawn_link_starts_nothing(harness: Harness):
    async with harness.client() as client:
        s, ws, question, run = await _published_run(harness, client)
        projects = s.base[: -len("/workspaces")]
        body = {"source_workspace_id": ws["id"], "target_workspace_id": question["id"],
                "run_id": run["id"], "message": "Lập giả thuyết"}  # fmt: skip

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
        assert any("approved their own request" in t for t in said)
        declined = await _post(client, f"{projects}/links/{first['id']}/response",
                               {"accept": False, "note": "chưa cần"}, s.headers)  # fmt: skip
        assert declined.json()["data"]["status"] == "declined"
        second = await ask()
        rejected = await _post(
            client, f"{projects}/links/{second['id']}/decision",
            {"version": 1, "decision": "reject", "reason": "trùng một liên kết khác"}, s.headers,
        )  # fmt: skip
        assert rejected.json()["data"]["status"] == "rejected"
        third = await ask()
        withdrawn = await _post(client, f"{projects}/links/{third['id']}/withdraw",
                                {"reason": "gửi nhầm"}, s.headers)  # fmt: skip
        assert withdrawn.json()["data"]["status"] == "withdrawn"
        assert (await client.get(_runs_base(s, question))).json()["data"] == []
        statuses = {x["id"]: x["status"] for x in
                    (await client.get(f"{projects}/links")).json()["data"]}  # fmt: skip
        assert statuses == {first["id"]: "declined", second["id"]: "rejected",
                            third["id"]: "withdrawn"}  # fmt: skip


async def test_a_later_run_hands_on_its_own_version_and_an_approval_overtaken_is_not_run(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, question, run1 = await _published_run(harness, client)
        projects = s.base[: -len("/workspaces")]
        body = {"source_workspace_id": ws["id"], "target_workspace_id": question["id"],
                "run_id": run1["id"], "message": "Lập giả thuyết"}  # fmt: skip
        first = (await _post(client, f"{projects}/links", body, s.headers)).json()["data"]
        approved = await _post(client, f"{projects}/links/{first['id']}/decision",
                               {"version": 1, "decision": "approve"}, s.headers)  # fmt: skip
        assert approved.status_code == 200
        # the data Workspace publishes again in Run #002: the approved v1 is replaced
        run2 = await _start(client, s, ws, title="Công bố lại")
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
                             {"reason": "đã có bản mới"}, s.headers)  # fmt: skip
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
                    {"version": 1, "decision": "approve", "conditions": ["Chỉ dùng y"]},
                    s.headers)  # fmt: skip
        blocking = await _start(client, s, question, title="Việc riêng")
        busy = await _post(client, f"{projects}/links/{second['id']}/response",
                           {"accept": True}, s.headers)  # fmt: skip
        assert busy.status_code == 200, busy.text
        await _finish(client, s, question, blocking["id"], "abandoned", "nhường chỗ")
        accepted = await _post(client, f"{projects}/links/{second['id']}/response",
                               {"accept": True}, s.headers)  # fmt: skip
        assert accepted.status_code == 200, accepted.text
        linked = await _start(client, s, question, title="Từ handoff")
        assert linked["inputs"][0]["version"] == 2
        assert linked["inputs"][0]["source_run"]["number"] == 2
        # the manager's conditions bind the next Run too, while it reads what the link pinned
        ended = await _finish(client, s, question, linked["id"], "abandoned", "Continue later")
        assert ended.status_code == 200, ended.text
        nxt = await _start(client, s, question, title="Tiếp tục")
        assert nxt["conditions"] == ["Chỉ dùng y"]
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


async def test_only_the_requester_answers_and_a_manager_closes_with_a_reason(harness: Harness):
    async with harness.client() as client:
        s, ws, question, run = await _published_run(harness, client)
        projects = s.base[: -len("/workspaces")]
        async with AsyncClient(transport=client._transport, base_url=ORIGIN) as ana:
            signed = await login(harness, ana, uid="ana", email="ana@example.com")
            ana_headers = mutation_headers(signed["csrf_token"])
            await add_member(client, s.session, s.project["id"], "ana@example.com", "researcher")
            link = (await _post(
                ana, f"{projects}/links",
                {"source_workspace_id": ws["id"], "target_workspace_id": question["id"],
                 "run_id": run["id"], "message": "Lập giả thuyết"}, ana_headers,
            )).json()["data"]  # fmt: skip
            await _post(client, f"{projects}/links/{link['id']}/decision",
                        {"version": 1, "decision": "approve"}, s.headers)  # fmt: skip
            not_theirs = await _post(client, f"{projects}/links/{link['id']}/response",
                                     {"accept": True}, s.headers)  # fmt: skip
            assert not_theirs.status_code == 403 and "NOT_REQUESTER" in not_theirs.text
            silent = await _post(client, f"{projects}/links/{link['id']}/withdraw", {},
                                 s.headers)  # fmt: skip
            assert silent.status_code == 422 and "REASON_REQUIRED" in silent.text
            closed = await _post(client, f"{projects}/links/{link['id']}/withdraw",
                                 {"reason": "người gửi đã rời dự án"}, s.headers)  # fmt: skip
            assert closed.json()["data"]["status"] == "withdrawn"
            late = await _post(ana, f"{projects}/links/{link['id']}/response", {"accept": True},
                               ana_headers)  # fmt: skip
            assert late.status_code == 409


async def test_a_direct_publication_is_refused_over_an_open_blocker(harness: Harness, monkeypatch):
    async with harness.client() as client:
        s, _ws, base, _ = await _two_outcome_workspace(harness, client, "explore")
        await verify(harness, client, s, base)
        blocker = {"index": 0, "text": "the unit is wrong", "rechecked": True}
        monkeypatch.setattr(data_critic, "open_blockers", lambda *a, **k: [blocker])
        refused = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert refused.status_code == 409 and "REVIEW_BLOCKED" in refused.text, refused.text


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
        question = await workspace(client, s, kind="question", name="Giả thuyết")
        asked = await _post(
            client, f"{s.base[: -len('/workspaces')]}/links",
            {"source_workspace_id": ws["id"], "target_workspace_id": question["id"],
             "run_id": own["id"], "message": "Dùng bản vừa công bố"}, s.headers,
        )  # fmt: skip
        assert asked.status_code == 201, asked.text
        assert asked.json()["data"]["items"][0]["object_id"] == handoff["id"]
        # a publication inside an open Run belongs to that Run: no second Run is opened
        held = await _start(client, s, ws, title="Làm tiếp")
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
                 "run_id": run["id"], "message": "Dùng dữ liệu"}, ana_headers,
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
            assert (await client.get(inbox, params={"for_me": "answer"})).json()["data"] == []
            (decided,) = [n for n in (await ana.get("/api/v1/notifications")).json()["data"]
                          if n["kind"] == "link_decided"]  # fmt: skip
            assert decided["subject_id"] == link["id"]


def _critic(*, objection=None, reviews=1):
    """The independent reviewer, another model: it reads and records ``objection`` if given,
    for ``reviews`` reviews."""
    finding = (
        [[function_call("question_critic_object", objection, call_id="finding")]]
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
    return {"subject": subject, "text": text, "evidence": [subject], "severity": "high",
            "blocking": True, "clear_when": clear_when}  # fmt: skip


@pytest.mark.parametrize(
    ("review_limit", "held_by"), [(1, "REVIEW_LIMIT"), (2, "REVIEW_UNCHANGED")]
)
async def test_complete_question_run_hands_on_once_the_review_is_answered(
    harness: Harness, review_limit, held_by
):
    async with harness.client() as client:
        s, _, ws, _, run_id, chosen = await _ready_question(harness, client)
        assert harness.settings.workspace_final_review_max_rounds == 3
        harness.settings.workspace_final_review_max_rounds = review_limit
        finish = f"{_runs_base(s, ws)}/{run_id}/finish"
        refused = await _post(client, finish, {"status": "completed", "handoff": True}, s.headers)
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "REVIEW_REQUIRED"
        assert "Critique" in refused.json()["message"]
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
        # the budget spent, or nothing changed since the review: no round runs on the same state
        repeated = await _post(client, critique_url, {}, s.headers)
        assert repeated.status_code == 409 and repeated.json()["error"]["code"] == held_by
        assert "record_finding_recheck" in repeated.json()["message"]  # the way on, not a dead end
        draft = await client.get(f"{s.base}/{ws['id']}/question/handoff")
        assert draft.is_success, draft.text
        assert any(objection["text"] in line for line in draft.json()["data"]["limitations"])
        review_id = reviews[-1].payload["data"]["id"]
        # a decision of the manifest is evidence the agent read, like an item of the record
        async with harness.factory() as db:
            decided = await append_record(
                db, UUID(ws["id"]), kind="ask.resolved",
                payload={"summary": "Answered: compare every city?", "answer": "yes"},
                actor_kind="user", actor_user_id=None,
            )  # fmt: skip
            await db.commit()
        decision = f"record:{decided.seq}"
        recheck = {"review_id": review_id, "version": 1, "index": 0, "verdict": "dismissed",
                   "reason": "The question compares every city the data holds."}  # fmt: skip
        assistant = ScriptedModel(
            [
                [function_call("read_review_feedback", {}, call_id="feedback")],
                [
                    function_call(
                        "record_finding_recheck",
                        {**recheck, "evidence": ["nowhere"]},
                        call_id="unread",
                    )
                ],  # fmt: skip
                [
                    function_call(
                        "record_finding_recheck",
                        {**recheck, "evidence": [subject, decision]},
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
        assert '"new_since_review": []' in sent(assistant, "feedback")
        # the review ran once: another round is the researcher's to ask for, not the agent's
        from management.workspace import final_review

        context = WorkspaceContext(
            app_state=harness.app.state, workspace_id=UUID(ws["id"]),
            study_id=UUID(s.project["id"]), kind="question",
            user_id=UUID(s.session["user"]["id"]), role="tutor", model="m",
        )  # fmt: skip
        (again,) = [t for t in final_review.toolkit(context) if t.name == "run_final_review"]
        with pytest.raises(Refused, match="The researcher decides"):
            await again.fn()
        # several findings in one call: each checked as alone, one that does not hold is refused
        (rechecks,) = [
            t for t in final_review.toolkit(context) if t.name == "record_finding_recheck"
        ]
        both = await rechecks.fn(
            review_id, 1, 0, "dismissed", [subject, decision], recheck["reason"],
            also=[final_review.FindingRecheck(index=0, verdict="dismissed", evidence=[],
                                              reason="none cited")],
        )  # fmt: skip
        assert [r["index"] for r in both.data["recorded"]] == [0]
        assert "Cite evidence" in both.data["refused"][0]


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


@pytest.mark.parametrize("repaired", [False, True])
async def test_the_agent_asks_to_hand_on_and_the_researchers_approval_publishes_once(
    harness: Harness, repaired: bool
):
    """The question agent previews the package and asks to hand it on in the handoff phase: the
    researcher approves the card, the package is published under their name, and the Run's
    completion then hands on nothing twice. ``repaired``: the study was repaired after the review
    read it, so the review itself is of an earlier state."""
    from logos_data.objects import PhaseEntered
    from logos_question import phases
    from logos_question.phases import PLAN

    from management.workspace.models import Workspace
    from management.workspace.question import store
    from management.workspace.record import Actor, study_writes

    async with harness.client() as client:
        s, _, ws, _, run_id, chosen = await _ready_question(harness, client)
        objection = _objection(chosen["id"], "A study is missing.", "The study is read.")
        critic_model = _critic(objection=objection if repaired else None)
        harness.app.state.workspace_models = lambda role: (
            critic_model if role == Role.CRITIC else s.model
        )
        harness.app.state.workspace_toolkits = None
        reviewed = await _post(client, f"{s.base}/{ws['id']}/question/critique", {}, s.headers)
        assert reviewed.json()["data"]["state"] == "done"
        if repaired:
            read = {"title": "City wages", "text": "Wages differ by city.", "reason": "missed",
                    "quote": "differ by city", "criterion": "regional income"}  # fmt: skip
            card = await _post(client, f"{s.base}/{ws['id']}/question/sources", read, s.headers)
            assert card.status_code == 201, card.text
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            held = await db.get(Workspace, UUID(ws["id"]))
            record = await store.load(db, held)
            if repaired:
                phases.resolve(record, objection=0, outcome="fixed", why="read it", by="test",
                               evidence=[card.json()["data"]["id"]])  # fmt: skip
                assert phases.critique_state(record) == "stale"
            now = PLAN.current(record)
            entered = PhaseEntered(plan="question", phase="handoff", from_phase=now, by="test",
                                   number=1)  # fmt: skip
            record.append(entered)
            await store.flush(db, held, record, Actor("user", None, None))
            basis = store.handoff_basis(record, run_id)
        summary = "Income differs by city: two hypotheses for design to test."
        s.model.extend([
            [function_call("question_preview_handoff", {}, call_id="p1")],
            [function_call("question_request_handoff", {"summary": summary, "basis": basis},
                           call_id="h1")],
            [assistant_message("Handed on.")],
        ])  # fmt: skip
        session = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], session["id"], "Hand it on")
        assert basis in sent(s.model, "p1")  # the preview the request is made from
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
        assert document["critique"]["state"] == ("repaired" if repaired else "done")
        finish = f"{_runs_base(s, ws)}/{run_id}/finish"
        ended = await _post(client, finish, {"status": "completed", "handoff": True}, s.headers)
        assert ended.status_code == 200, ended.text
        after = await records(harness, ws["id"])
        assert sum(r.object_kind == "question.handed" for r in after) == 1


@pytest.mark.parametrize("outcome", ["handed", "superseded", "evidence_changed"])
async def test_a_question_handed_on_reaches_the_design_workspace_once_the_manager_approves(
    harness: Harness,
    outcome: str,
):
    """The question Workspace hands its result to the design Workspace the way every link goes:
    asked from a completed Run, decided by the manager, accepted by the one who asked."""
    async with harness.client() as client:
        s, _, question, _, run_id, _ = await _ready_question(harness, client)
        projects = s.base[: -len("/workspaces")]
        design = await workspace(client, s, kind="design", name="Thiết kế")
        base = f"{s.base}/{question['id']}/question"
        critic = _critic(reviews=2)
        harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else s.model
        handed = await hand_on(harness, client, s, question["id"], run_id)
        asked = await _post(
            client, f"{projects}/links",
            {"source_workspace_id": question["id"], "target_workspace_id": design["id"],
             "run_id": run_id, "message": "Thiết kế phép đo cho câu hỏi đã chọn"},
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
        if outcome == "superseded":
            changed = await _post(
                client,
                f"{base}/purpose",
                {"use": "plan a regional campaign", "if_a": "plan by city",
                 "if_b": "plan for all cities"},
                s.headers,
            )  # fmt: skip
            assert changed.status_code == 201, changed.text
            newer = await hand_on(harness, client, s, question["id"])  # a Run of its own
            assert newer["document_sha256"] != handed["document_sha256"]
        if outcome == "evidence_changed":
            changed = await _post(
                client,
                f"{base}/protocol",
                {
                    "include": ["replication"],
                    "exclude": ["unrelated"],
                    "reason": "a replication was published",
                },  # fmt: skip
                s.headers,
            )
            assert changed.status_code == 201, changed.text
        accepted = await _post(client, f"{projects}/links/{link['id']}/response",
                               {"accept": True}, s.headers)  # fmt: skip
        if outcome == "superseded":
            assert accepted.status_code == 409, accepted.text
            assert accepted.json()["error"]["code"] == "ITEM_SUPERSEDED"
            return
        if outcome == "evidence_changed":
            assert accepted.status_code == 409, accepted.text
            assert accepted.json()["error"]["code"] == "HANDOFF_STALE"
            return
        assert accepted.status_code == 200, accepted.text
        receipt = await client.get(receipt_url)
        assert receipt.status_code == 200, receipt.text
        assert [r["sha256"] for r in receipt.json()["data"]] == [handed["document_sha256"]]
        target_runs = (await client.get(_runs_base(s, design))).json()["data"]
        document = receipt.json()["data"][0]["document"]
        assert document["outcome"] == "handed" and len(document["hypotheses"]) == 2
        exported = await _post(
            client,
            f"{receipt_url}/input",
            {"sha256": handed["document_sha256"], "fields": {}},
            s.headers,
        )
        assert exported.status_code == 409, exported.text
        assert exported.json()["error"]["code"] == "INPUT_INCOMPLETE"
        assert "target_run_id" not in accepted.json()["data"]["response"]
        assert target_runs == []
        await settle(harness)  # the Design turn the accepted package starts ends before teardown


async def _transfer(client, s, source, target, run, conditions=()):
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
        },
    )
    base = f"{project}/links/{link['id']}"
    decision = {"version": 1, "decision": "approve", "conditions": list(conditions)}
    await send(f"{base}/decision", decision, 200)
    return await send(f"{base}/response", {"accept": True}, 200)


async def _ready_question(harness, client):
    """A question Workspace that reads a sealed data handoff and holds what design takes: a
    chosen question with two hypotheses design can test, and the context decided. The
    independent review is left to the test. Returns the study, the data Workspace, the question
    Workspace, the data Run, the question Run's id and the chosen question."""
    s, data_ws, question_ws, dataset_run = await _published_run(harness, client, sealed=True)
    question_url = f"{s.base}/{question_ws['id']}/question"

    async def send(path, body, status=201):
        response = await _post(client, path, body, s.headers)
        assert response.status_code == status, response.text
        return response.json()["data"]

    await _transfer(client, s, data_ws, question_ws, dataset_run,
                                ("Exploratory use only",))  # fmt: skip
    run_id = (await _start(client, s, question_ws))["id"]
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
    return s, data_ws, question_ws, dataset_run, run_id, chosen


async def test_a_reviewed_question_exports_ed_input_from_the_pinned_publication(harness: Harness):
    harness.app.state.design_auto_review = False
    async with harness.client() as client:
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

        design = await workspace(client, s, kind="design", name="Thiết kế")
        accepted = await _transfer(client, s, question_ws, design, {"id": run_id})
        endpoint = f"{s.base}/{design['id']}/design/handoff/{accepted['id']}/input"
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
                    "origin": {
                        "kind": "exploration" if hypothesis["look"] == "after" else "theory"
                    },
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

        changed_outcome = {
            **fields,
            "hypotheses": [{**fields["hypotheses"][0], "outcome": {"column": "city"}}],
        }
        refused_outcome = await _post(
            client, endpoint, {"sha256": snapshot["sha256"], "fields": changed_outcome}, s.headers
        )
        assert refused_outcome.status_code == 422, refused_outcome.text
        assert refused_outcome.json()["error"]["code"] == "INPUT_INVALID"
        assert "approved outcome" in refused_outcome.json()["message"]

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
        assert linked_plan["question"]["external"] is False
        assert linked_plan["question"]["text"] == hypothesis["statement"]
        assert linked_plan["handoff"]["document_sha256"] == snapshot["sha256"]
        assert linked_plan["handoff"]["link_id"] == accepted["id"]
        assert linked_plan["handoff"]["conditions"] == ["Exploratory use only"]
        assert len(published["data_handoff"]["product_sha256"]) == 64
        assert linked_plan["data"]["clean_version_id"] == version_id
        assert linked_plan["data"]["outcome"] == "income"
        assert linked_plan["data"]["outcome_kind"] == "continuous"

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
        if sys.platform != "win32":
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
            assert exposure["clean_version_id"] == version_id
            assert exposure["sealed_rows_untouched"] == linked_plan["data"]["sealed_rows"]
            assert exposure["outcome"] == "income"
        # An existing lock can name the same data with the historical clean-frame hash.
        design_id = UUID(design["id"])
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
        stale = await _post(client, endpoint, {"sha256": snapshot["sha256"], "fields": fields},
                            s.headers)  # fmt: skip
        assert stale.status_code == 409, stale.text
        assert stale.json()["error"]["code"] == "HANDOFF_STALE"
        design_response = await client.get(design_url)
        assert design_response.status_code == 200
        assert design_response.json()["data"]["stale"]["question"] is True
        blocked_submit = await _post(client, f"{design_url}/submit", {}, s.headers)
        assert blocked_submit.status_code == 409, blocked_submit.text
        assert blocked_submit.json()["error"]["code"] == "HANDOFF_STALE"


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
    before = len(await records(harness, data_ws["id"]))
    context = WorkspaceContext(
        app_state=harness.app.state, workspace_id=UUID(question_ws["id"]),
        study_id=UUID(s.project["id"]), kind="question", user_id=UUID(user),
        role="assistant", model="test",
    )  # fmt: skip
    tools = {spec.name: spec.fn for spec in question_toolkit(context)}
    found = await tools["question_analyse_data"]("subgroups", ["city"])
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
        await tools["question_analyse_data"]("subgroups", ["nope"])

    # the agent's own code runs on the same rows: the pilot of a comparison no method computes
    sandbox = LocalSandbox()
    harness.app.state.workspace_sandbox = lambda: (sandbox, None)
    code = (
        "import json, pandas as pd\n"
        "t = pd.read_parquet('exploration.parquet')\n"
        "print(json.dumps({'n': len(t), 'columns': len(t.columns)}))\n"
    )
    ran = await tools["question_run_code"](code, ["city"], 2, "pilot of the question")
    assert ran.data["execution_status"] == "succeeded" and ran.data["outcome"]
    # the step says what it took of its time, so the next one is sized to it
    assert ran.data["limit_seconds"] == 300 and 0 <= ran.data["seconds"] <= 300
    assert sandbox.deleted == 1
    again = await tools["question_run_code"](code, ["city"], 2, "pilot of the question")
    assert again.data["run_id"] == ran.data["run_id"] and len(sandbox.commands) == 1
    other = await tools["question_run_code"](code + "\n", ["city"], 1, "once more")
    with pytest.raises(Refused, match="not a column"):
        await tools["question_run_code"](code, [ran.data["outcome"]], 1, "the outcome by name")
    # a step goes on from an earlier one: its variables are there, its columns too, and only what
    # the new step prints comes back; the whole code is kept, so the step can be run again alone
    step = "print(json.dumps({'rows': len(t), 'has_city': int('city' in t.columns)}))"
    went_on = await tools["question_run_code"](step, [], 1, "goes on", ran.data["run_id"])
    assert went_on.data["output"] == {"rows": ran.data["rows"], "has_city": 1}
    with pytest.raises(Refused, match="start afresh"):
        await tools["question_run_code"](step, [], 1, "goes on from nothing", "run-none")
    assert len(await records(harness, data_ws["id"])) == before
    async with study_writes(harness.app.state, UUID(question_ws["id"])) as db:
        record = await store.load(db, await db.get(Workspace, UUID(question_ws["id"])))
        looks = [x for x in data_view.read(record, None, record.facts).looks
                 if x.check == "question_code"]  # fmt: skip
        # each run that read the outcome is a look of its own, with the contrasts it made
        assert [x.comparisons for x in looks] == [2, 1, 1]
        assert looks[0].rows_read == ran.data["rows"] and ran.data["run_id"] in looks[0].based_on
        assert data_view.evidence_ids(record)[other.data["run_id"]] == "analyses"
        timing = record.facts["known_before"]
    assert timing.get("city") is True
    entry = question_agent.ColumnTiming(column="city", known_before=False, reason="guess",
                                        ref="decision-none")  # fmt: skip
    with pytest.raises(Refused, match="already settled"):
        await tools["question_settle_timing"]([entry])
    unsettled = entry.model_copy(update={"column": "age"})
    with pytest.raises(Refused, match="not the researcher's answer"):
        await tools["question_settle_timing"]([unsettled])
    # a researcher who does not know leaves it to the assistant's judgement, not to a source
    from logos_question.objects import Decision

    from management.workspace.record import Actor

    async with study_writes(harness.app.state, UUID(question_ws["id"])) as db:
        held = await db.get(Workspace, UUID(question_ws["id"]))
        record = await store.load(db, held)
        record.append(Decision(stop="timing", subject="age", choice="does not know",
                               known=False, by="user:r"))  # fmt: skip
        await store.flush(db, held, record, Actor("user", None, None))
        unknown = list(record.items(Decision))[-1].id
    with pytest.raises(Refused, match="yours to decide"):
        await tools["question_settle_timing"]([unsettled.model_copy(update={"ref": unknown})])
