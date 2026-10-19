from uuid import UUID

import pytest
from httpx import AsyncClient

from management.research.models import RunGate
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.research import start_run

HYPOTHESES_GATE = {
    "id": "gate-s08-a1",
    "gate_id": "gate-s08-a1",
    "kind": "hypotheses",
    "stage_key": "r1-hypothesize",
    "title": "Approve the hypotheses",
    "options": [{"id": "approve"}, {"id": "drop"}, {"id": "reject"}],
    "droppable": ["H1", "H2", "H3"],
    "keepable": ["T1"],
    "selection": {
        "key": "hypothesis_ids",
        "noun_singular": "hypothesis",
        "noun_plural": "hypotheses",
        "valid_ids": ["H1", "H2", "H3"],
    },
}


async def run_with_gate(harness: Harness, client: AsyncClient, session: dict) -> tuple[str, dict]:
    project = await create_project(client, session)
    started = await start_run(client, session, project["id"], "")
    assert started.status_code == 201, started.text
    run = started.json()["data"]
    async with harness.factory() as db:
        db.add(
            RunGate(
                run_id=UUID(run["id"]),
                gate_key=HYPOTHESES_GATE["gate_id"],
                kind=HYPOTHESES_GATE["kind"],
                spec=HYPOTHESES_GATE,
                opened_seq=1,
            )
        )
        await db.commit()
    return f"{PROJECTS}/{project['id']}/runs", run


@pytest.mark.asyncio
async def test_the_hypotheses_gate_drops_and_keeps(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        runs, run = await run_with_gate(harness, client, session)
        url = f"{runs}/{run['id']}/gates/gate-s08-a1"
        headers = mutation_headers(session["csrf_token"])

        unknown = await client.post(
            url, json={"option_id": "drop", "kept": ["M2"]}, headers=headers
        )
        assert unknown.status_code == 422 and unknown.json()["error"]["code"] == "INVALID_KEEP"
        everyone = await client.post(
            url, json={"option_id": "drop", "dropped": ["H1", "H2", "H3"]}, headers=headers
        )
        assert everyone.status_code == 422
        assert everyone.json()["message"] == "Keep at least one hypothesis"
        nothing = await client.post(url, json={"option_id": "drop"}, headers=headers)
        assert nothing.status_code == 422 and nothing.json()["error"]["code"] == "INVALID_DROP"

        answered = await client.post(
            url,
            json={"option_id": "drop", "dropped": ["H3"], "kept": ["T1"], "note": "worth it"},
            headers=headers,
        )
        assert answered.status_code == 200, answered.text
        events = (await client.get(f"{runs}/{run['id']}/events")).json()["data"]
        resolved = next(e for e in events if e["type"] == "gate.resolved")
        assert resolved["stage_key"] == "r1-hypothesize"
        assert resolved["payload"]["summary"] == (
            "Approved the hypotheses without 1 hypothesis and keeping T1, set aside by the debate."
        )
        assert resolved["payload"]["answer"]["kept"] == ["T1"]

        same = await client.post(
            url,
            json={"option_id": "drop", "dropped": ["H3"], "kept": ["T1"], "note": "worth it"},
            headers=headers,
        )
        assert same.status_code == 200  # the same answer is not an error
        conflict = await client.post(url, json={"option_id": "reject"}, headers=headers)
        assert conflict.status_code == 409
        assert conflict.json()["error"]["code"] == "GATE_ALREADY_RESOLVED"
