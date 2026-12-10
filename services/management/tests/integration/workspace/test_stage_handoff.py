"""The request to move from the data stage to the question stage: a Researcher sends it, a
Project Manager decides, and only the Researcher's accept opens the question stage."""

from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, code, create_project
from tests.integration.workspace.helpers import records

NOTIFICATIONS = "/api/v1/notifications"
FORM = {
    "purpose": {
        "use": "Phòng CTSV quyết định có mở quỹ hỗ trợ",
        "users": "Phòng CTSV",
    },
    "ethics": {"purpose": "khảo sát của trường, SV đồng ý", "identify": "Tôi không biết"},
}


async def _team(harness: Harness, pm_client, res_client):
    pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
    res = await login(harness, res_client, uid="res", email="res@example.com")
    project = await create_project(pm_client, pm)
    await add_member(pm_client, pm, project["id"], "res@example.com", "researcher")
    base = f"{PROJECTS}/{project['id']}"
    made = await res_client.post(
        f"{base}/workspaces",
        json={"kind": "data", "name": "Dữ liệu"},
        headers=mutation_headers(res["csrf_token"]),
    )
    assert made.status_code == 201, made.text
    return pm, res, base


def _post(client, session, url, body=None):
    return client.post(url, json=body, headers=mutation_headers(session["csrf_token"]))


async def _kinds(client) -> list[str]:
    rows = (await client.get(NOTIFICATIONS)).json()["data"]
    return [n["kind"] for n in rows if n["kind"].startswith("handoff_")]


async def test_the_question_stage_opens_only_after_approval_and_accept(harness: Harness):
    async with harness.client() as pm_client, harness.client() as res_client:
        pm, res, base = await _team(harness, pm_client, res_client)

        direct = await _post(
            res_client, res, f"{base}/workspaces", {"kind": "question", "name": "Q"}
        )
        assert code(direct) == (409, "HANDOFF_REQUIRED")

        bad = await _post(res_client, res, f"{base}/handoffs", {**FORM, "ethics": {"harm": "no"}})
        assert code(bad) == (422, "HANDOFF_INVALID")  # the form asks only about the data
        sent = await _post(res_client, res, f"{base}/handoffs", FORM)
        assert sent.status_code == 201, sent.text
        handoff = sent.json()["data"]
        assert handoff["state"] == "submitted" and len(handoff["digest"]) == 64
        assert handoff["payload"]["purpose"]["if_a"] == ""  # A and B are taught in the stage
        assert "text" in handoff["payload"]["from_dataset"]["identify_seen"]
        assert "from_dataset" in handoff["payload"]
        assert await _kinds(pm_client) == ["handoff_pending_approval"]
        hid = f"{base}/handoffs/{handoff['id']}"

        early = await _post(res_client, res, f"{hid}/accept")
        assert code(early) == (409, "HANDOFF_STATE")
        not_pm = await _post(res_client, res, f"{hid}/decision", {"decision": "approve"})
        assert not_pm.status_code == 403

        approved = await _post(
            pm_client, pm, f"{hid}/decision", {"decision": "approve", "conditions": "ẩn danh"}
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["data"]["state"] == "approved"
        assert await _kinds(res_client) == ["handoff_approved"]
        listed = (await res_client.get(f"{base}/workspaces")).json()["data"]
        assert [w["kind"] for w in listed] == ["data"]  # nothing runs before the accept

        not_requester = await _post(pm_client, pm, f"{hid}/accept")
        assert code(not_requester) == (403, "NOT_REQUESTER")
        accepted = await _post(res_client, res, f"{hid}/accept")
        assert accepted.status_code == 200, accepted.text
        qid = accepted.json()["data"]["question_workspace_id"]
        assert accepted.json()["data"]["state"] == "accepted"

        progress = (await res_client.get(f"{base}/workspaces/{qid}/question/progress")).json()
        frame = next(p for p in progress["data"]["phases"] if p["key"] == "frame")
        exits = {e["key"]: e["met"] for e in frame["exit"]}
        assert exits["goal"] is True  # the purpose came with the form, not asked again
        rows = await records(harness, qid)
        decisions = {
            (r.payload["data"]["stop"], r.payload["data"]["subject"])
            for r in rows
            if r.object_kind == "question.decision"
        }
        assert ("ethics", "purpose") in decisions and ("ethics", "identify") in decisions
        seeded = [r.payload["data"] for r in rows if r.object_kind == "question.decision"]
        assert seeded
        assert all(d["phase"] == "frame" for d in seeded)
        assert all(d["response"] is None and d["own_reason"] == "" for d in seeded)

        again = await _post(res_client, res, f"{base}/handoffs", FORM)
        assert code(again) == (409, "HANDOFF_OPEN")


async def test_changes_are_asked_with_a_reason_and_the_edit_is_sent_again(harness: Harness):
    async with harness.client() as pm_client, harness.client() as res_client:
        pm, res, base = await _team(harness, pm_client, res_client)
        hid = (
            f"{base}/handoffs/"
            + (await _post(res_client, res, f"{base}/handoffs", FORM)).json()["data"]["id"]
        )

        silent = await _post(pm_client, pm, f"{hid}/decision", {"decision": "changes"})
        assert code(silent) == (422, "REASON_REQUIRED")
        asked = await _post(
            pm_client, pm, f"{hid}/decision", {"decision": "changes", "reason": "ghi rõ người dùng"}
        )
        assert asked.json()["data"]["state"] == "changes_requested"
        assert asked.json()["data"]["reason"] == "ghi rõ người dùng"
        assert await _kinds(res_client) == ["handoff_changes_requested"]

        second = await _post(res_client, res, f"{base}/handoffs", FORM)
        assert code(second) == (409, "HANDOFF_OPEN")  # edit the one there is
        body = {**FORM, "purpose": {**FORM["purpose"], "users": "Phòng CTSV, Ban giám hiệu"}}
        edited = await res_client.put(hid, json=body, headers=mutation_headers(res["csrf_token"]))
        assert edited.status_code == 200, edited.text
        assert edited.json()["data"]["state"] == "submitted"
        assert edited.json()["data"]["payload"]["purpose"]["users"] == "Phòng CTSV, Ban giám hiệu"
        assert await _kinds(pm_client) == ["handoff_pending_approval"] * 2

        approved = await _post(pm_client, pm, f"{hid}/decision", {"decision": "approve"})
        assert approved.json()["data"]["state"] == "approved"
        locked = await res_client.put(hid, json=FORM, headers=mutation_headers(res["csrf_token"]))
        assert code(locked) == (409, "HANDOFF_STATE")  # what was approved no longer changes


async def test_a_rejected_or_declined_handoff_starts_nothing_and_frees_the_project(
    harness: Harness,
):
    async with harness.client() as pm_client, harness.client() as res_client:
        pm, res, base = await _team(harness, pm_client, res_client)
        first = (await _post(res_client, res, f"{base}/handoffs", FORM)).json()["data"]["id"]
        rejected = await _post(
            pm_client,
            pm,
            f"{base}/handoffs/{first}/decision",
            {"decision": "reject", "reason": "x"},
        )
        assert rejected.json()["data"]["state"] == "rejected"
        assert await _kinds(res_client) == ["handoff_rejected"]

        second = (await _post(res_client, res, f"{base}/handoffs", FORM)).json()["data"]["id"]
        await _post(pm_client, pm, f"{base}/handoffs/{second}/decision", {"decision": "approve"})
        declined = await _post(res_client, res, f"{base}/handoffs/{second}/decline")
        assert declined.json()["data"]["state"] == "declined"
        listed = (await res_client.get(f"{base}/workspaces")).json()["data"]
        assert [w["kind"] for w in listed] == ["data"]

        third = await _post(res_client, res, f"{base}/handoffs", FORM)
        assert third.status_code == 201, third.text


async def test_a_finding_not_in_the_data_stage_cannot_be_carried(harness: Harness):
    async with harness.client() as pm_client, harness.client() as res_client:
        _, res, base = await _team(harness, pm_client, res_client)
        sent = await _post(res_client, res, f"{base}/handoffs", {**FORM, "candidates": ["nope"]})
        assert code(sent) == (422, "HANDOFF_INVALID")


async def test_a_manager_may_approve_their_own_handoff(harness: Harness):
    async with harness.client() as pm_client, harness.client() as res_client:
        pm, _, base = await _team(harness, pm_client, res_client)
        hid = (await _post(pm_client, pm, f"{base}/handoffs", FORM)).json()["data"]["id"]
        approved = await _post(
            pm_client, pm, f"{base}/handoffs/{hid}/decision", {"decision": "approve"}
        )
        assert approved.json()["data"]["state"] == "approved"
        accepted = await _post(pm_client, pm, f"{base}/handoffs/{hid}/accept")
        assert accepted.json()["data"]["state"] == "accepted"
