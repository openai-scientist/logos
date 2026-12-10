"""The Runs of a Workspace and the links between Workspaces, through the API.

Runs: one open at a time, numbered, finished once with how it ended, what it made and what it
cost; a turn of the agent opens one; a pinned input names the Run of the other Workspace that
made it; every Run of the project in one history.

Links: a researcher asks to hand a completed Run's handoff to a question Workspace; only a
Project Manager decides, on the version they read; asked for changes, the researcher revises;
approved with conditions, the researcher accepts and the question Workspace's next Run starts
from the approved version, or declines and nothing starts."""

from __future__ import annotations

from uuid import UUID

from agents.testing import assistant_message, function_call
from httpx import AsyncClient
from sqlalchemy import update

from management.workspace.data import lifecycle
from management.workspace.models import AgentSession
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.notifications import kinds
from tests.helpers.projects import add_member
from tests.integration.workspace.helpers import agent_session, records, turn, workspace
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
        again = await _post(client, _runs_base(s, ws), {"title": "x"}, s.headers)
        assert again.status_code == 409 and "RUN_OPEN" in again.text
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


async def _published_run(harness, client):
    """A data Workspace whose Run #001 published a version (so committed a handoff) and is
    completed, and a question Workspace."""
    s, ws, base, _ = await _two_outcome_workspace(harness, client, "explore")
    run = await _start(client, s, ws, title="Chuẩn bị dữ liệu")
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
            assert response["target_run_number"] == 1
            assert "link_answered" in await kinds(client)
        (target_run,) = (await client.get(_runs_base(s, question))).json()["data"]
        assert (target_run["trigger"], target_run["status"]) == ("link", "running")
        assert target_run["conditions"] == ["Chỉ dùng y làm outcome", "Không dùng cột cấm"]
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
        s.model.extend([[assistant_message("Đã đọc.")]])
        await turn(harness, client, s, question["id"], sess["id"])
        told = s.model.calls[-1].system_instructions
        assert "Run #001" in told and "- Chỉ dùng y làm outcome" in told
        # a newer publication of the data Workspace tells the question Workspace its input is old
        again = await _start(client, s, ws, title="Làm sạch thêm")
        republished = await client.post(
            f"{s.base}/{ws['id']}/data/revisions/1/publish", headers=s.headers
        )
        assert republished.status_code == 201, republished.text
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
        again = await client.post(f"{s.base}/{ws['id']}/data/revisions/1/publish",
                                  headers=s.headers)  # fmt: skip
        assert again.status_code == 201, again.text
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
        assert busy.status_code == 409 and "TARGET_RUN_OPEN" in busy.text
        await _finish(client, s, question, blocking["id"], "abandoned", "nhường chỗ")
        accepted = await _post(client, f"{projects}/links/{second['id']}/response",
                               {"accept": True}, s.headers)  # fmt: skip
        assert accepted.status_code == 200, accepted.text
        runs = (await client.get(_runs_base(s, question))).json()["data"]
        linked = runs[0]
        assert linked["inputs"][0]["version"] == 2
        assert linked["inputs"][0]["source_run"]["number"] == 2
        # the manager's conditions bind the next Run too, while it reads what the link pinned
        await _finish(client, s, question, linked["id"])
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


async def test_a_publication_with_no_run_open_has_its_own_run_and_can_be_linked_at_once(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base, opened_from = await _two_outcome_workspace(harness, client, "explore")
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
        again = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert again.status_code == 201, again.text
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
