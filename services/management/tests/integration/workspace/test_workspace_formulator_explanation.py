"""Each Data Formulator answer carries a short plain-language explanation of its result: kept on
the step, returned by /ask and the thread routes, and never given for rows that are held back."""

import httpx

from tests.integration.workspace.test_workspace_formulator import (
    ANSWER,
    KEY,
    _explorer,
    _model,  # noqa: F401 - the autouse fixture
)
from tests.integration.workspace.test_workspace_formulator_passthrough import _explorer as _shaped
from tests.integration.workspace.test_workspace_load_flow import _loaded

TEXT = "Class 2 has the most wines (71); class 3 the fewest (48)."


async def test_the_explanation_is_stored_and_returned_everywhere(harness):
    _explorer(harness, [], {**ANSWER, "explanation": TEXT})
    async with harness.client() as client:
        s, _ws, base, _ = await _loaded(harness, client)
        asked = await client.post(f"{base}/ask", json={"question": "q?"}, headers=s.headers)
        thread = (await client.post(f"{base}/threads", json={}, headers=s.headers)).json()["data"]
        step = await client.post(
            f"{base}/threads/{thread['id']}/ask", json={"question": "q?"}, headers=s.headers
        )
        listed = await client.get(f"{base}/threads/{thread['id']}", headers=s.headers)
    assert asked.json()["data"]["explanation"] == TEXT
    assert step.json()["data"]["explanation"] == TEXT
    assert listed.json()["data"]["steps"][0]["explanation"] == TEXT
    assert KEY not in listed.text


async def test_an_answer_without_an_explanation_is_still_ok(harness):
    _explorer(harness, [], ANSWER)
    async with harness.client() as client:
        s, _ws, base, _ = await _loaded(harness, client)
        asked = await client.post(f"{base}/ask", json={"question": "q?"}, headers=s.headers)
        thread = (await client.post(f"{base}/threads", json={}, headers=s.headers)).json()["data"]
        step = await client.post(
            f"{base}/threads/{thread['id']}/ask", json={"question": "q?"}, headers=s.headers
        )
        listed = await client.get(f"{base}/threads/{thread['id']}", headers=s.headers)
    assert asked.json()["data"]["status"] == "ok" and asked.json()["data"]["explanation"] is None
    assert step.json()["data"]["status"] == "ok" and step.json()["data"]["explanation"] is None
    assert listed.json()["data"]["steps"][0]["explanation"] is None


async def test_a_long_explanation_is_cut(harness):
    _explorer(harness, [], {**ANSWER, "explanation": "word " * 400})
    async with harness.client() as client:
        s, _ws, base, _ = await _loaded(harness, client)
        asked = await client.post(f"{base}/ask", json={"question": "q?"}, headers=s.headers)
    assert len(asked.json()["data"]["explanation"]) <= 600


async def test_rows_held_back_have_no_explanation(harness):
    _shaped(harness, lambda f: f)
    inner = harness.app.state.explorer_transport

    def with_text(request: httpx.Request) -> httpx.Response:
        body = inner.handler(request).json()
        return httpx.Response(200, json={**body, "explanation": "It describes raw rows."})

    harness.app.state.explorer_transport = httpx.MockTransport(with_text)
    async with harness.client() as client:
        s, _ws, base, _ = await _loaded(harness, client)
        asked = await client.post(f"{base}/ask", json={"question": "q?"}, headers=s.headers)
        thread = (await client.post(f"{base}/threads", json={}, headers=s.headers)).json()["data"]
        step = await client.post(
            f"{base}/threads/{thread['id']}/ask", json={"question": "q?"}, headers=s.headers
        )
        listed = await client.get(f"{base}/threads/{thread['id']}", headers=s.headers)
    for data in (asked.json()["data"], step.json()["data"], listed.json()["data"]["steps"][0]):
        assert data["rows_hidden"] is True and data["explanation"] is None
    assert "raw rows" not in listed.text


async def test_a_markdown_explanation_keeps_its_bullets_and_is_cut_at_a_bullet(harness):
    lead = "Students have the highest rate, 28.7%."
    bullets = [f"- Group {i}: {'x' * 150}" for i in range(6)]
    text = "\n\n".join([lead, *bullets])
    _explorer(harness, [], {**ANSWER, "explanation": text})
    async with harness.client() as client:
        s, _ws, base, _ = await _loaded(harness, client)
        asked = await client.post(f"{base}/ask", json={"question": "q?"}, headers=s.headers)
    got = asked.json()["data"]["explanation"]
    assert got.startswith(lead + "\n- Group 0") and len(got) <= 600
    assert got.endswith("x" * 150) and "\n\n" not in got and got.count("\n- ") == 3
