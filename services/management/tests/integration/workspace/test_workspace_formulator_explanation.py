"""Each Data Formulator answer carries a short plain-language explanation of its result: kept on
the step and returned by /ask and the thread routes."""

from tests.integration.workspace.test_workspace_formulator import (
    ANSWER,
    KEY,
    _explorer,
    _model,  # noqa: F401 - the autouse fixture
)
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
