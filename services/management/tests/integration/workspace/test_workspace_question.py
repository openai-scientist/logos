"""A question Workspace through the API: it reads the project's data Workspace, a person
proposes and chooses a question, the handoff waits for that choice, going back needs a reason,
and nothing is written to the data Workspace."""

from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import intake_of, open_data, records, study, workspace
from tests.integration.workspace.test_workspace_data import _job, table


async def test_a_question_is_proposed_chosen_and_handed_on(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"

        progress = (await client.get(f"{base}/progress")).json()["data"]
        assert [p["key"] for p in progress["phases"]][0] == "frame"
        assert progress["data"]["workspace_id"] == data["id"]

        refused = await client.get(f"{base}/handoff")
        assert refused.status_code == 422, refused.text

        proposed = await client.post(
            f"{base}/questions",
            json={"text": "What share of clients subscribe?", "kind": "describe",
                  "family": "describe"},
            headers=s.headers,
        )  # fmt: skip
        assert proposed.status_code == 201, proposed.text
        question = proposed.json()["data"]
        assert question["ceiling"] == "describe"

        chosen = await client.post(
            f"{base}/questions/{question['id']}/choose",
            json={"reason": "the goal of the study"},
            headers=s.headers,
        )
        assert chosen.status_code == 201, chosen.text
        assert chosen.json()["data"]["main"] is True

        handed = await client.get(f"{base}/handoff")
        assert handed.status_code == 200, handed.text
        assert handed.json()["data"]["question"]["text"] == "What share of clients subscribe?"

        forward = await client.post(f"{base}/phase", json={"to": "literature"}, headers=s.headers)
        assert forward.status_code == 201, forward.text
        back = await client.post(f"{base}/phase", json={"to": "frame"}, headers=s.headers)
        assert back.status_code == 422, back.text

    kinds = [r.object_kind for r in await records(harness, ws["id"]) if r.object_kind]
    assert "question.question" in kinds and "question.decision" in kinds
    assert not any(
        (r.object_kind or "").startswith("question.") for r in await records(harness, data["id"])
    )


async def test_a_question_route_refuses_a_data_workspace(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s)
        answer = await client.get(f"{s.base}/{data['id']}/question/progress")
        assert answer.status_code == 409, answer.text


async def test_a_question_names_only_columns_of_the_data_version(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s)
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        assert uploaded.status_code == 201, uploaded.text
        version_id = await intake_of(client, s, uploaded.json()["data"])
        await open_data(client, s, data, version_id, outcome="y")
        await _job(
            harness,
            client,
            f"{s.base}/{data['id']}/data",
            await client.post(
                f"{s.base}/{data['id']}/data/checks",
                json={"dataset_version_id": version_id, "outcome": "y", "positive": "yes"},
                headers=s.headers,
            ),
        )
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"

        progress = (await client.get(f"{base}/progress")).json()["data"]
        assert progress["data"]["version"] is not None

        answer = await client.post(
            f"{base}/questions",
            json={"text": "How old are clients?", "kind": "describe", "family": "describe",
                  "targets": {"target": ["no_such_column"]}},
            headers=s.headers,
        )  # fmt: skip
        assert answer.status_code == 422, answer.text
        assert "no_such_column" in answer.text
