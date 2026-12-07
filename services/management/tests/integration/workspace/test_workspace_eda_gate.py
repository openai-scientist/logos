"""The gate of the outcome holds on every route: sealed, with no prediction stated, the findings,
the timing questions, the handoff and the progress name no column's relation to the outcome nor
its p value, and say only how many questions wait; once a prediction opens the chart of the
outcome through ``eda/outcome``, they show it. The handoff of a branch holds only the constraints
of the steps of its own recipe."""

import json

from management.workspace.data.jobs import jobs_of
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import records, study, workspace
from tests.integration.workspace.test_workspace_eda import table

ROUTES = ("findings", "handoff/questions", "handoff", "progress")


async def _job(harness, client, base: str, answer) -> dict:
    assert answer.status_code == 202, answer.text
    await jobs_of(harness.app.state).settle()
    state = await client.get(f"{base}/jobs/{answer.json()['data']['id']}")
    job = state.json()["data"]
    assert job["status"] == "finished", job
    return job["result"]


async def _bodies(client, base: str) -> dict[str, str]:
    out = {}
    for route in ROUTES:
        answer = await client.get(f"{base}/{route}")
        assert answer.status_code == 200, (route, answer.text)
        out[route] = answer.text
    return out


async def _checked_and_sealed(harness, client):
    s = await study(harness, client)
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    uploaded = await upload_dataset(
        client, s.session, s.project["id"], content=table(), filename="bank.csv"
    )
    version_id = uploaded.json()["data"]["latest_version"]["id"]
    await _job(
        harness,
        client,
        base,
        await client.post(
            f"{base}/checks",
            json={"dataset_version_id": version_id, "outcome": "y", "positive": "yes"},
            headers=s.headers,
        ),
    )
    await _job(
        harness,
        client,
        base,
        await client.post(
            f"{base}/seal", json={"method": "tail_by_order", "fraction": 0.2}, headers=s.headers
        ),
    )
    return s, ws, base


async def test_the_handoff_of_main_leaves_out_a_step_approved_on_another_branch(
    harness: Harness,
):
    async with harness.client() as client:
        s, _, base = await _checked_and_sealed(harness, client)
        made = await client.post(
            f"{base}/branches", json={"name": "exp", "reason": "try scaling"}, headers=s.headers
        )
        assert made.status_code == 201, made.text
        step = await client.post(
            f"{base}/steps",
            json={"kind": "standardize", "columns": ["age"], "reason": "scale", "branch": "exp"},
            headers=s.headers,
        )
        assert step.status_code == 201, step.text
        approved = await client.post(
            f"{base}/steps/{step.json()['data']['id']}/approve", json={}, headers=s.headers
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["data"]["constraint"]["kind"] == "learn_in_fold"

        exp = (await client.get(f"{base}/handoff", params={"branch": "exp"})).json()["data"]
        assert "learn_in_fold" in {c["kind"] for c in exp["constraints"]}
        main = (await client.get(f"{base}/handoff", params={"branch": "main"})).json()["data"]
        assert "learn_in_fold" not in {c["kind"] for c in main["constraints"]}


async def test_no_route_names_a_relation_to_the_outcome_before_a_prediction(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _checked_and_sealed(harness, client)
        found = [(r.payload or {}).get("data") for r in await records(harness, ws["id"])]
        related = [
            f for f in found if isinstance(f, dict) and f.get("kind") == "outcome_association"
        ]
        assert "duration" in {f["columns"][0] for f in related}

        before = await _bodies(client, base)
        for route, body in before.items():
            for f in related:
                assert f["id"] not in body, route
                assert json.dumps(f["statistics"]["p_value"]) not in body, route
            assert "timing:duration" not in body and "Is duration known" not in body, route
        data = {route: json.loads(body)["data"] for route, body in before.items()}
        assert not [f for f in data["findings"] if f["kind"] == "outcome_association"]
        waiting = data["handoff/questions"]
        assert waiting and all(q["withheld"] and q["column"] is None for q in waiting)
        assert data["handoff"]["open_questions"] == []
        timing = next(
            c
            for x in data["progress"]["readiness"]["levels"]
            for c in x["conditions"]
            if c["name"] == "timing_answered"
        )
        assert f"{len(waiting)} timing questions open" in timing["why"]

        opened = await client.post(
            f"{base}/eda/outcome", json={"expected": ["duration"]}, headers=s.headers
        )
        assert opened.status_code == 200, opened.text
        bodies = await _bodies(client, base)
        after = {route: json.loads(body)["data"] for route, body in bodies.items()}
        assert "duration" in [
            f["columns"][0] for f in after["findings"] if f["kind"] == "outcome_association"
        ]
        assert "duration" in [q["column"] for q in after["handoff/questions"]]
        assert "duration" in [q["column"] for q in after["handoff"]["open_questions"]]


async def test_a_workspace_opened_without_a_seal_opens_the_chart_with_a_prediction(
    harness: Harness,
):
    from tests.integration.workspace.test_dataset_lifecycle import _intake, _opened, _upload

    async with harness.client() as client:
        s = await study(harness, client)
        intake = await _intake(client, s, await _upload(client, s, table(), "Bank"))
        ws = await _opened(client, s, intake["id"], "explore", "y")
        base = f"{s.base}/{ws['id']}/data"
        checked = await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/checks",
                json={"dataset_version_id": intake["id"], "outcome": "y", "positive": "yes"},
                headers=s.headers,
            ),
        )
        assert checked["seal"] is None
        before = (await client.get(f"{base}/findings")).json()["data"]
        assert not [f for f in before if f["kind"] == "outcome_association"]
        waiting = (await client.get(f"{base}/handoff/questions")).json()["data"]
        assert waiting and all(q["withheld"] for q in waiting)

        bare = await client.post(f"{base}/eda/outcome", json={}, headers=s.headers)
        assert bare.status_code == 422, bare.text
        opened = await client.post(
            f"{base}/eda/outcome", json={"expected": ["duration"]}, headers=s.headers
        )
        assert opened.status_code == 200, opened.text
        assert opened.json()["data"]["item"]["part"] == "all"
        after = (await client.get(f"{base}/findings")).json()["data"]
        assert "duration" in [f["columns"][0] for f in after if f["kind"] == "outcome_association"]
        asked = (await client.get(f"{base}/handoff/questions")).json()["data"]
        assert "duration" in [q["column"] for q in asked]


async def test_the_handoff_phase_is_done_while_a_version_published_from_the_recipe_is_active(
    harness: Harness,
):
    from tests.helpers.projects import PROJECTS
    from tests.integration.workspace.test_dataset_lifecycle import (
        _intake,
        _opened,
        _published,
        _upload,
        bank,
    )

    async def handoff_state(base: str) -> str:
        phases = (await client.get(f"{base}/progress")).json()["data"]["phases"]
        return next(p["state"] for p in phases if p["key"] == "handoff")

    async with harness.client() as client:
        s = await study(harness, client)
        dataset = await _upload(client, s, bank(), "Bank")
        intake = await _intake(client, s, dataset)
        ws = await _opened(client, s, intake["id"], "explore", "y")
        other = await _opened(client, s, intake["id"], "explore", "y", name="Other")
        for opened in (ws, other):
            base = f"{s.base}/{opened['id']}/data"
            await _job(
                harness,
                client,
                base,
                await client.post(
                    f"{base}/checks",
                    json={"dataset_version_id": intake["id"], "outcome": "y"},
                    headers=s.headers,
                ),
            )
        base = f"{s.base}/{ws['id']}/data"
        assert await handoff_state(base) != "done"

        published = await _published(client, s, ws, 1)
        assert await handoff_state(base) == "done"
        # a version published from another Workspace's recipe does not count
        assert await handoff_state(f"{s.base}/{other['id']}/data") != "done"

        withdrawn = await client.post(
            f"{PROJECTS}/{s.project['id']}/datasets/{dataset['id']}/versions/"
            f"{published['id']}/withdraw",
            json={"reason": "wrong codebook"},
            headers=s.headers,
        )
        assert withdrawn.status_code == 200, withdrawn.text
        assert await handoff_state(base) != "done"
