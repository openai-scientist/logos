"""Links between the Workspaces of a Study: pinned inputs, external sources, stale marks,
requests back up the chain, the shared life of objects, and a Workspace used on its own."""

import pytest
from agents.testing import assistant_message, function_call

from management.core.errors import APIError
from management.workspace import objects
from management.workspace.record import study_writes
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    make_object,
    records,
    settle,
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
    assert f"{v1['id']}: pinned input" in str(s.model.last_call.input)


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
    assert all(r.actor_kind == "user" for r in added)  # nothing ran: only marks
    assert [i["stale"] for i in graph["inputs"]] == [True]
    superseded = [r for r in await records(harness, a["id"]) if r.kind == "object.superseded"]
    assert [(r.object_id, r.version) for r in superseded] == [(v1["id"], 1)]


async def test_an_external_input_labels_everything_built_on_it(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        b = await workspace(client, s, name="B")
        pinned = await client.post(
            f"{s.base}/{b['id']}/inputs",
            json={"external": {"source": "https://example.org/data.csv", "title": "Bộ ngoài"}},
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


@pytest.mark.parametrize("approve", [True, False])
async def test_a_request_back_goes_through_its_life_in_the_target_stream(harness: Harness, approve):
    async with harness.client() as client:
        s = await study(harness, client)
        a = await workspace(client, s, name="A")
        b = await workspace(client, s, kind="design", name="B")
        sent = await client.post(
            f"{s.base}/{b['id']}/requests",
            json={
                "target_workspace_id": a["id"],
                "kind": "xin_du_lieu",
                "message": "Cần thêm cột tuổi",
            },
            headers=s.headers,
        )
        assert sent.status_code == 201, sent.text
        request = sent.json()["data"]
        open_graph = (await client.get(f"{s.base}/graph", headers=s.headers)).json()["data"]
        url = f"{s.base}/{a['id']}/requests/{request['object_id']}/decision"
        decided = await client.post(url, json={"approve": approve}, headers=s.headers)
        assert decided.status_code == 200, decided.text
        again = await client.post(url, json={"approve": not approve}, headers=s.headers)
        closed_graph = (await client.get(f"{s.base}/graph", headers=s.headers)).json()["data"]

    assert again.status_code == 409  # a decided request stays decided
    assert again.json()["error"]["code"] == "LIFECYCLE_REFUSED"
    rows_a = await records(harness, a["id"])
    proposed = [r for r in rows_a if r.kind == "object.proposed"]
    assert [(r.object_kind, r.refs) for r in proposed] == [
        ("xin_du_lieu", [{"kind": "workspace", "id": b["id"], "version": None}])
    ]
    assert proposed[0].payload["data"]["preview"]["available"] is False
    status = "approved" if approve else "rejected"
    assert [r.kind for r in rows_a][-1] == f"object.{status}"
    rows_b = [r.kind for r in await records(harness, b["id"])]
    assert rows_b[-2:] == ["request.sent", "request.decided"]
    assert [(r["kind"], r["to_workspace_id"]) for r in open_graph["requests"]] == [
        ("xin_du_lieu", a["id"])
    ]
    assert closed_graph["requests"] == []


async def test_a_registered_preview_comes_with_the_request(harness: Harness, monkeypatch):
    monkeypatch.setitem(
        objects.IMPACT_PREVIEWS,
        ("data", "doi_pham_vi"),
        lambda target, body: {"available": True, "rows_affected": 12},
    )
    async with harness.client() as client:
        s = await study(harness, client)
        a = await workspace(client, s, name="A")
        b = await workspace(client, s, kind="question", name="B")
        sent = await client.post(
            f"{s.base}/{b['id']}/requests",
            json={
                "target_workspace_id": a["id"],
                "kind": "doi_pham_vi",
                "message": "Bỏ nhóm trẻ em",
            },
            headers=s.headers,
        )
    assert sent.json()["data"]["payload"]["data"]["preview"] == {
        "available": True,
        "rows_affected": 12,
    }


async def test_nothing_overwrites_an_approved_or_committed_object(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        a = await workspace(client, s, name="A")
        b = await workspace(client, s, name="B")
        made = await make_object(harness, a["id"], "dataset_version")
    async with study_writes(harness.app.state) as db:
        from management.workspace.models import Workspace

        ws_a = await db.get(Workspace, __import__("uuid").UUID(a["id"]))
        ws_b = await db.get(Workspace, __import__("uuid").UUID(b["id"]))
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


async def test_a_study_with_one_workspace_and_no_input_does_everything(harness: Harness):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("drop_rows", {"dataset": "d", "rule": "x"}, call_id="c1")],
                [assistant_message("ok")],
                [function_call("slow", {"group": "a"}, call_id="s1")],
                [assistant_message("never")],
            ],
        )
        only = await workspace(client, s, name="Only")
        listed = (await client.get(s.base, headers=s.headers)).json()["data"]
        assert [w["id"] for w in listed] == [only["id"]]
        graph = (await client.get(f"{s.base}/graph", headers=s.headers)).json()["data"]
        assert (len(graph["workspaces"]), graph["inputs"], graph["requests"]) == (1, [], [])
        sess = await agent_session(client, s, only["id"])
        await turn(harness, client, s, only["id"], sess["id"])
        decided = await client.post(
            f"{s.base}/{only['id']}/sessions/{sess['id']}/approvals",
            json={"decisions": [{"call_id": "c1", "approve": True}]},
            headers=s.headers,
        )
        assert decided.status_code == 202
        await settle(harness)
        sent = await client.post(
            f"{s.base}/{only['id']}/sessions/{sess['id']}/turns",
            json={"text": "slow"},
            headers=s.headers,
        )
        assert sent.status_code == 202
        await s.gate["started"].wait()
        s.gate["release"].set()
        cancel = await client.post(
            f"{s.base}/{only['id']}/sessions/{sess['id']}/cancel", headers=s.headers
        )
        await settle(harness)

    assert cancel.status_code in (200, 409)  # 409 when the turn ended before the cancel
    statuses = [r.payload["status"] for r in await records(harness, only["id"])
                if r.kind == "turn.finished"]  # fmt: skip
    assert statuses[:2] == ["waiting_approval", "done"]
    assert statuses[2] in ("cancelled", "done")
