"""Links between the Workspaces of a Study: pinned inputs, external sources, stale marks,
requests back up the chain, and the shared life of objects."""

from uuid import UUID

import pytest
from agents.testing import assistant_message, function_call

from management.core.errors import APIError
from management.workspace import objects
from management.workspace.models import Workspace
from management.workspace.record import RecordMoved, expect, head, study_writes
from tests.helpers.harness import Harness
from tests.helpers.projects import PROJECTS, create_project
from tests.integration.workspace.helpers import (
    agent_session,
    make_object,
    records,
    study,
    turn,
    workspace,
)

EXTERNAL = "external source, not checked"


async def test_a_pinned_input_stays_on_its_version_and_nothing_else_outside_is_read(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        a = await workspace(client, s, name="A")
        b = await workspace(client, s, kind="question", name="B")
        v1 = await make_object(harness, a["id"], "dataset_version")
        other = await make_object(harness, a["id"], "finding")
        pinned = await client.post(
            f"{s.base}/{b['id']}/inputs",
            json={"object_id": v1["id"], "version": 1},
            headers=s.headers,
        )
        assert pinned.status_code == 201, pinned.text
        v2 = await make_object(harness, a["id"], "dataset_version", object_id=v1["id"])
        assert v2["version"] == 2

        s.model.extend(
            [
                [function_call("read_input", {"object_id": v1["id"]}, call_id="r1")],
                [function_call("read_input", {"object_id": other["id"]}, call_id="r2")],
                [function_call("read_input", {"object_id": "seal"}, call_id="r3")],
                [assistant_message("read")],
            ]
        )
        sess = await agent_session(client, s, b["id"])
        await turn(harness, client, s, b["id"], sess["id"])

    finished = {
        r.payload["call_id"]: r.payload for r in await records(harness, b["id"])
        if r.kind == "tool.finished"
    }  # fmt: skip
    assert finished["r1"]["status"] == "ran"
    assert finished["r1"]["refs"] == [{"kind": "dataset_version", "id": v1["id"], "version": 1}]
    assert finished["r2"]["status"] == "refused"  # not a pinned input
    # a kind is no id: the refusal names what may be read, so the agent need not guess again
    assert finished["r3"]["status"] == "refused"
    assert f"pinned input: {v1['id']}" in str(s.model.last_call.input)


async def test_a_new_version_upstream_marks_the_pinned_input_and_what_was_built_on_it_stale(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        a = await workspace(client, s, name="A")
        b = await workspace(client, s, kind="question", name="B")
        v1 = await make_object(harness, a["id"], "dataset_version")
        await client.post(
            f"{s.base}/{b['id']}/inputs",
            json={"object_id": v1["id"], "version": 1},
            headers=s.headers,
        )
        question = await make_object(harness, b["id"], "question", based_on=[v1])
        before = len(await records(harness, b["id"]))
        await make_object(harness, a["id"], "dataset_version", object_id=v1["id"])
        graph = (await client.get(f"{s.base}/graph", headers=s.headers)).json()["data"]

    added = (await records(harness, b["id"]))[before:]
    assert [r.kind for r in added] == ["input.stale", "object.stale"]
    assert added[1].object_id == question["id"]
    assert [r.actor_kind for r in added] == ["user", "platform"]  # nothing ran: only marks
    assert [i["stale"] for i in graph["inputs"]] == [True]
    superseded = [r for r in await records(harness, a["id"]) if r.kind == "object.superseded"]
    assert [(r.object_id, r.version) for r in superseded] == [(v1["id"], 1)]
    # replaced once more: what was built on it is told only once
    await make_object(harness, a["id"], "dataset_version", object_id=v1["id"])
    marks = [r for r in await records(harness, b["id"]) if r.kind == "object.stale"]
    assert len(marks) == 1


async def test_an_external_input_labels_everything_built_on_it(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        b = await workspace(client, s, name="B")
        pinned = await client.post(
            f"{s.base}/{b['id']}/inputs",
            json={"external": {"source": "https://example.org/data.csv", "title": "Outside table"}},
            headers=s.headers,
        )
        assert pinned.status_code == 201, pinned.text
        source = pinned.json()["data"]
        assert source["external"] is True
        s.model.extend(
            [
                [function_call(
                    "save_object",
                    {"kind": "finding", "object_id": "", "based_on_id": source["object_id"],
                     "based_on_version": 1},
                    call_id="w1",
                )],
                [assistant_message("saved")],
            ]
        )  # fmt: skip
        sess = await agent_session(client, s, b["id"])
        await turn(harness, client, s, b["id"], sess["id"])

    rows = await records(harness, b["id"])
    (made,) = [r for r in rows if r.kind == "object.committed" and r.object_kind == "finding"]
    assert made.labels == [EXTERNAL]
    assert made.actor_kind == "agent"
    assert made.based_on == [{"kind": None, "id": source["object_id"], "version": 1}]
    (saved,) = [r for r in rows if r.kind == "tool.finished"]
    assert saved.payload["refs"] == [{"kind": "finding", "id": made.object_id, "version": 1}]


async def test_a_request_back_goes_through_its_life_in_the_target_stream(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        a = await workspace(client, s, name="A")
        b = await workspace(client, s, kind="design", name="B")
        sent = await client.post(
            f"{s.base}/{b['id']}/requests",
            json={
                "target_workspace_id": a["id"],
                "kind": "data_request",
                "message": "The age column is needed",
            },
            headers=s.headers,
        )
        assert sent.status_code == 201, sent.text
        request = sent.json()["data"]
        open_graph = (await client.get(f"{s.base}/graph", headers=s.headers)).json()["data"]
        url = f"{s.base}/{a['id']}/requests/{request['object_id']}/decision"
        decided = await client.post(url, json={"approve": True}, headers=s.headers)
        assert decided.status_code == 200, decided.text
        again = await client.post(url, json={"approve": False}, headers=s.headers)
        closed_graph = (await client.get(f"{s.base}/graph", headers=s.headers)).json()["data"]

    assert again.status_code == 409  # a decided request stays decided
    assert again.json()["error"]["code"] == "LIFECYCLE_REFUSED"
    rows_a = await records(harness, a["id"])
    proposed = [r for r in rows_a if r.kind == "object.proposed"]
    assert [(r.object_kind, r.refs) for r in proposed] == [
        ("data_request", [{"kind": "workspace", "id": b["id"], "version": None}])
    ]
    assert proposed[0].payload["data"]["preview"]["available"] is False
    assert [r.kind for r in rows_a][-1] == "object.approved"
    rows_b = [r.kind for r in await records(harness, b["id"])]
    assert [k for k in rows_b if k.startswith("request.")] == [
        "request.sent", "request.decided",
    ]  # fmt: skip
    assert [(r["kind"], r["to_workspace_id"]) for r in open_graph["requests"]] == [
        ("data_request", a["id"])
    ]
    assert closed_graph["requests"] == []


async def test_a_workspace_opens_only_in_its_project_and_a_decision_only_on_its_latest_state(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        a = await workspace(client, s, name="A")
        other = await create_project(client, s.session, name="Another study")
        assert (await client.get(f"{s.base}/{a['id']}/sessions")).status_code == 200
        crossed = await client.get(f"{PROJECTS}/{other['id']}/workspaces/{a['id']}/sessions")
        assert crossed.status_code == 404
        here = UUID(a["id"])
        async with study_writes(harness.app.state) as db:
            read = await head(db, here)
            await expect(db, here, read)
        await make_object(harness, a["id"], "finding")  # what a colleague wrote meanwhile
        async with study_writes(harness.app.state) as db:
            with pytest.raises(RecordMoved):
                await expect(db, here, read)


async def test_nothing_overwrites_an_approved_or_committed_object(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        a = await workspace(client, s, name="A")
        b = await workspace(client, s, name="B")
        made = await make_object(harness, a["id"], "dataset_version")
    async with study_writes(harness.app.state) as db:
        ws_a = await db.get(Workspace, UUID(a["id"]))
        ws_b = await db.get(Workspace, UUID(b["id"]))
        study_id = ws_a.project_id
        attempts = [
            objects.transition(db, study_id, made["id"], 1, "committed", actor_kind="user",
                               actor_user_id=None),
            objects.transition(db, study_id, made["id"], 1, "draft", actor_kind="user",
                               actor_user_id=None),
            objects.transition(db, study_id, made["id"], 1, "proposed", actor_kind="user",
                               actor_user_id=None),
            objects.create_object(db, ws_a, object_kind="x", data={}, status="approved",
                                  actor_kind="user", actor_user_id=None),
            # another Workspace cannot version it either
            objects.create_object(db, ws_b, object_kind="dataset_version", data={},
                                  status="committed", actor_kind="user", actor_user_id=None,
                                  object_id=made["id"]),
        ]  # fmt: skip
        for attempt in attempts:
            with pytest.raises(APIError) as refused:
                await attempt
            assert refused.value.code == "LIFECYCLE_REFUSED"
        assert await objects.status_of(db, study_id, made["id"], 1) == "committed"
