"""Exploration threads of a data Workspace: kept steps, follow-ups on a parent step (the explorer
gets the parent's dialog), branches, and what never leaves (the dialog, the model's key)."""

import json

import httpx

from tests.integration.workspace.helpers import records, workspace
from tests.integration.workspace.test_workspace_eda_gate import _checked_and_sealed
from tests.integration.workspace.test_workspace_formulator import (
    ANSWER,
    KEY,
    _explorer,
    _model,  # noqa: F401 - the autouse fixture
)

DIALOG = [
    {"role": "system", "content": "SECRET-SYSTEM"},
    {"role": "user", "content": "SECRET-DIALOG-1"},
    {"role": "assistant", "content": "SECRET-DIALOG-2"},
]


def _reply(n: int = 1) -> dict:
    return {**ANSWER, "dialog": [*DIALOG, {"role": "user", "content": f"turn {n}"}]}


async def _thread(client, s, base, title=None):
    body = {} if title is None else {"title": title}
    made = await client.post(f"{base}/threads", json=body, headers=s.headers)
    assert made.status_code == 201, made.text
    return made.json()["data"]


async def _ask(client, s, base, thread, question="q?", parent=None):
    body = {"question": question}
    if parent:
        body["parent_step_id"] = parent
    return await client.post(f"{base}/threads/{thread['id']}/ask", json=body, headers=s.headers)


async def test_create_list_get_rename_delete(harness):
    _explorer(harness, [], _reply())
    async with harness.client() as client:
        s, _ws, base = await _checked_and_sealed(harness, client)
        first = await _thread(client, s, base)
        second = await _thread(client, s, base, "Mine")
        assert first["title"] == "Thread 1" and second["title"] == "Mine"
        assert first["step_count"] == 0 and first["last_step_at"] is None
        await _ask(client, s, base, first)
        listed = (await client.get(f"{base}/threads", headers=s.headers)).json()["data"]
        assert [t["id"] for t in listed] == [second["id"], first["id"]]
        assert listed[1]["step_count"] == 1 and listed[1]["last_step_at"]
        got = (await client.get(f"{base}/threads/{first['id']}", headers=s.headers)).json()["data"]
        assert got["thread"]["id"] == first["id"] and len(got["steps"]) == 1
        renamed = await client.patch(
            f"{base}/threads/{first['id']}", json={"title": "Jobs"}, headers=s.headers
        )
        assert renamed.json()["data"]["title"] == "Jobs"
        gone = await client.delete(f"{base}/threads/{first['id']}", headers=s.headers)
        assert gone.status_code == 204
        again = await client.get(f"{base}/threads/{first['id']}", headers=s.headers)
        assert again.status_code == 404
        listed = (await client.get(f"{base}/threads", headers=s.headers)).json()["data"]
        assert [t["id"] for t in listed] == [second["id"]]


async def test_ask_without_and_with_a_parent_sends_the_parents_dialog(harness):
    sent: list[dict] = []
    _explorer(harness, sent, _reply())
    async with harness.client() as client:
        s, ws, base = await _checked_and_sealed(harness, client)
        thread = await _thread(client, s, base)
        first = await _ask(client, s, base, thread, "jobs?")
        assert first.status_code == 201, first.text
        step = first.json()["data"]
        assert step["status"] == "ok" and step["parent_step_id"] is None
        assert step["rows"] == ANSWER["rows"] and step["label"] == "khám phá"
        assert step["part"] == "exploration" and step["with_outcome"] is True
        assert "dialog" not in step and "dialog" not in first.text and KEY not in first.text
        assert "dialog" not in sent[0]  # the first ask carries no dialog
        looks = sum(1 for r in await records(harness, ws["id"]) if r.object_kind == "data.look")
        second = await _ask(client, s, base, thread, "and by age?", step["id"])
        after = sum(1 for r in await records(harness, ws["id"]) if r.object_kind == "data.look")
    assert second.status_code == 201, second.text
    child = second.json()["data"]
    assert child["parent_step_id"] == step["id"]
    assert sent[1]["dialog"] == _reply()["dialog"] and sent[1]["data_sample"] == ANSWER["rows"]
    assert sent[1]["question"] == "and by age?" and sent[1]["lease"] == KEY
    assert after == looks + 1  # a follow-up reads the table again: one more Look
    for text in (first.text, second.text):
        assert "SECRET-DIALOG" not in text


async def test_branches_share_a_parent(harness):
    sent: list[dict] = []
    _explorer(harness, sent, _reply())
    async with harness.client() as client:
        s, _ws, base = await _checked_and_sealed(harness, client)
        thread = await _thread(client, s, base)
        root = (await _ask(client, s, base, thread, "root")).json()["data"]
        a = (await _ask(client, s, base, thread, "a", root["id"])).json()["data"]
        b = (await _ask(client, s, base, thread, "b", root["id"])).json()["data"]
        got = (await client.get(f"{base}/threads/{thread['id']}", headers=s.headers)).json()["data"]
    assert a["parent_step_id"] == b["parent_step_id"] == root["id"]
    assert [x["question"] for x in got["steps"]] == ["root", "a", "b"]
    assert got["thread"]["step_count"] == 3
    assert "dialog" not in json.dumps(got)


async def test_a_step_of_another_thread_or_workspace_is_not_found(harness):
    _explorer(harness, [], _reply())
    async with harness.client() as client:
        s, ws, base = await _checked_and_sealed(harness, client)
        one = await _thread(client, s, base)
        two = await _thread(client, s, base)
        step = (await _ask(client, s, base, one)).json()["data"]
        other = await workspace(client, s)
        other_base = f"{s.base}/{other['id']}/data"
        across = await _ask(client, s, base, two, parent=step["id"])
        foreign_read = await client.get(f"{other_base}/threads/{one['id']}", headers=s.headers)
        foreign_ask = await _ask(client, s, other_base, one)
        foreign_rename = await client.patch(
            f"{other_base}/threads/{one['id']}", json={"title": "x"}, headers=s.headers
        )
        foreign_delete = await client.delete(f"{other_base}/threads/{one['id']}", headers=s.headers)
        unknown = await _ask(client, s, base, one, parent="00000000-0000-0000-0000-000000000000")
        listed = (await client.get(f"{other_base}/threads", headers=s.headers)).json()["data"]
    assert across.status_code == 404
    assert foreign_read.status_code == foreign_ask.status_code == 404
    assert foreign_rename.status_code == foreign_delete.status_code == 404
    assert unknown.status_code == 404 and listed == []
    assert ws["id"] != other["id"]


async def test_an_error_is_a_stored_step_and_cannot_be_followed_up(harness):
    _explorer(harness, [], {"status": "error", "message": f"401 for key {KEY}"})
    async with harness.client() as client:
        s, _ws, base = await _checked_and_sealed(harness, client)
        thread = await _thread(client, s, base)
        failed = await _ask(client, s, base, thread, "q?")
        got = (await client.get(f"{base}/threads/{thread['id']}", headers=s.headers)).json()["data"]
        follow = await _ask(client, s, base, thread, "more", failed.json()["data"]["id"])
    assert failed.status_code == 201
    step = failed.json()["data"]
    assert step["status"] == "error" and "[key]" in step["message"] and KEY not in failed.text
    assert step["rows"] == [] and step["code"] is None
    assert len(got["steps"]) == 1 and got["steps"][0]["status"] == "error"
    assert follow.status_code == 409 and follow.json()["error"]["code"] == "PARENT_NOT_ANSWERED"


async def test_an_unreachable_explorer_is_an_error_step(harness):
    _explorer(harness, [], _reply())

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    async with harness.client() as client:
        s, _ws, base = await _checked_and_sealed(harness, client)
        harness.app.state.explorer_transport = httpx.MockTransport(down)
        thread = await _thread(client, s, base)
        failed = await _ask(client, s, base, thread)
    assert failed.status_code == 201 and failed.json()["data"]["status"] == "error"


async def test_off_without_an_explorer(harness):
    async with harness.client() as client:
        s, _ws, base = await _checked_and_sealed(harness, client)
        thread = await _thread(client, s, base)
        harness.app.state.settings.explorer_url = ""
        off = await _ask(client, s, base, thread)
    assert off.status_code == 503 and off.json()["error"]["code"] == "FORMULATOR_OFF"
