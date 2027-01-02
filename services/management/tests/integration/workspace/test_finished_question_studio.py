"""A finished Question run remains readable without exposing a live sibling's work."""

from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import study, workspace


async def test_finished_question_studio_is_read_only_and_isolated(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        base = f"{s.base}/{ws['id']}"
        runs = f"{base}/runs"

        async def start(title):
            response = await client.post(
                runs,
                json={"title": title, "question_intake": {"mode": "literature_only"}},
                headers=s.headers,
            )
            assert response.status_code == 201, response.text
            return response.json()["data"]["id"]

        async def question(run_id, text):
            response = await client.post(
                f"{base}/question/questions?run_id={run_id}",
                json={"text": text, "kind": "describe", "family": "describe"},
                headers=s.headers,
            )
            assert response.status_code == 201, response.text
            return response.json()["data"]

        old = await start("Old")
        original = await question(old, "How many earlier participants responded?")
        opened = await client.post(
            f"{base}/sessions?run_id={old}",
            json={"role": "assistant"},
            headers=s.headers,
        )
        assert opened.status_code == 201, opened.text
        old_session = opened.json()["data"]["id"]
        original_phases = await client.get(f"{base}/phases?run_id={old}")
        assert original_phases.status_code == 200, original_phases.text
        ended = await client.post(
            f"{runs}/{old}/finish",
            json={"status": "stopped", "reason": "finished working"},
            headers=s.headers,
        )
        assert ended.status_code == 200, ended.text
        live = await start("Live")
        current = await question(live, "How many new participants responded?")
        new_session = await client.post(
            f"{base}/sessions?run_id={live}",
            json={"role": "assistant"},
            headers=s.headers,
        )
        assert new_session.status_code == 201, new_session.text
        new_session_id = new_session.json()["data"]["id"]

        for selected, expected, excluded in ((old, original, current), (live, current, original)):
            progress = await client.get(f"{base}/question/progress?run_id={selected}")
            assert progress.status_code == 200, progress.text
            texts = [row["text"] for row in progress.json()["data"]["questions"]]
            assert expected["text"] in texts and excluded["text"] not in texts
            phases = await client.get(f"{base}/phases?run_id={selected}")
            assert phases.status_code == 200, phases.text
            assert phases.json()["data"]["phases"]
            if selected == old:
                # who it waits for is of now: the Run was open when the first was read
                shown, was = phases.json()["data"], original_phases.json()["data"]
                assert {**shown, "waiting": None} == {**was, "waiting": None}
        historical_session = await client.get(f"{base}/sessions/{old_session}?run_id={old}")
        assert historical_session.status_code == 200, historical_session.text
        assert historical_session.json()["data"]["id"] == old_session
        foreign_session = await client.get(f"{base}/sessions/{new_session_id}?run_id={old}")
        assert foreign_session.status_code == 404, foreign_session.text
        before = (await client.get(f"{base}/question/progress?run_id={old}")).json()["data"]
        rejected = await client.post(
            f"{base}/question/purpose?run_id={old}",
            json={"use": "alter old", "if_a": "A", "if_b": "B"},
            headers=s.headers,
        )
        assert rejected.status_code == 409 and "RUN_MISMATCH" in rejected.text
        after = await client.get(f"{base}/question/progress?run_id={old}")
        assert after.json()["data"] == before


async def test_completed_question_studio_remains_readable(harness: Harness):
    from agents.testing import ScriptedModel, assistant_message, function_call
    from logos_agent import Role

    from tests.integration.workspace.test_workspace_runs import _ready_question

    harness.app.state.design_auto_review = False
    async with harness.client() as client:
        s, _, ws, _, run_id, _ = await _ready_question(harness, client)
        base = f"{s.base}/{ws['id']}"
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
        reviewed = await client.post(
            f"{base}/question/critique?run_id={run_id}", json={}, headers=s.headers
        )
        assert reviewed.status_code == 201, reviewed.text
        before = await client.get(f"{base}/question/progress?run_id={run_id}")
        assert before.status_code == 200, before.text
        finished = await client.post(
            f"{base}/runs/{run_id}/finish", json={"status": "completed"}, headers=s.headers
        )
        assert finished.status_code == 200, finished.text
        assert finished.json()["data"]["status"] == "completed"
        sibling = await client.post(f"{base}/runs", json={"title": "Next"}, headers=s.headers)
        assert sibling.status_code == 201, sibling.text
        historical = await client.get(f"{base}/question/progress?run_id={run_id}")
        assert historical.status_code == 200, historical.text
        assert historical.json()["data"]["questions"] == before.json()["data"]["questions"]
        summary = await client.get(f"{base}/question/studio-summary?run_id={run_id}")
        assert summary.status_code == 200, summary.text
        view = summary.json()["data"]
        assert [h["detail"]["id"] for h in view["hypotheses"]] == [
            h["id"] for h in before.json()["data"]["hypotheses"]
        ]
        assert view["review"]["critique"]["id"]
        assert view["review"]["handoff"]["latest"]["document_available"]
        phases = await client.get(f"{base}/phases?run_id={run_id}")
        assert phases.status_code == 200, phases.text
        refused = await client.post(
            f"{base}/question/purpose?run_id={run_id}",
            json={"use": "late change", "if_a": "A", "if_b": "B"},
            headers=s.headers,
        )
        assert refused.status_code == 409 and "RUN_MISMATCH" in refused.text
