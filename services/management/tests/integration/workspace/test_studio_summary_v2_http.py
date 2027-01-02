"""HTTP coverage for read-only Data Studio summaries across runs."""

from uuid import UUID

from management.workspace.data.jobs import jobs_of
from management.workspace.record import append_record, study_writes
from management.workspace.run_scope import requested_run
from tests.helpers.datasets import upload_dataset
from tests.integration.workspace.helpers import intake_of, records, study, workspace
from tests.integration.workspace.test_dataset_lifecycle import _verified
from tests.integration.workspace.test_workspace_run_contract import _done, _fresh


async def test_summary_before_setup_and_run_isolation(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}"
        before = await client.get(f"{base}/data/studio-summary")
        assert before.status_code == 200, before.text
        assert before.json()["data"]["diagnose"]["total"] == 0
        assert before.json()["data"]["review"] is not None

        s, ws, _, version_id = await _fresh(harness, client)
        base = f"{s.base}/{ws['id']}"
        other = await upload_dataset(
            client,
            s.session,
            s.project["id"],
            name="Other",
            filename="other.csv",
            content=b"different,amount\na,1\nb,2\nc,3\nd,4\ne,5\nf,6\n",
        )
        other_id = await intake_of(client, s, other.json()["data"])
        summaries = []
        for selected in (version_id, other_id):
            made = await client.post(
                f"{base}/runs",
                json={
                    "title": "Prepare",
                    "inputs": [{"dataset_version_id": selected}],
                    "aim": "explore",
                },
                headers=s.headers,
            )
            assert made.status_code == 201, made.text
            run_id = made.json()["data"]["id"]
            await _done(harness)
            if selected == version_id:
                eda = await client.post(f"{base}/data/eda?run_id={run_id}", headers=s.headers)
                assert eda.status_code == 202, eda.text
                await jobs_of(harness.app.state).settle()
                chart_job = await client.get(f"{base}/data/eda?run_id={run_id}")
                assert chart_job.json()["data"]["result"]["items"]
                await _verified(harness, client, s, ws)
            response = await client.get(f"{base}/data/studio-summary?run_id={run_id}")
            assert response.status_code == 200, response.text
            if selected == version_id:
                assert response.json()["data"]["eda"]["observations"]
                assert all(
                    o["source"] == "saved_eda" and o["part"] and o["n"] is not None
                    for o in response.json()["data"]["eda"]["observations"]
                )
                assert response.json()["data"]["review"]["verification"]["available"]
            summaries.append((run_id, response.json()["data"]))
            if selected == version_id:
                ended = await client.post(
                    f"{base}/runs/{run_id}/finish",
                    json={"status": "stopped", "reason": "Done"},
                    headers=s.headers,
                )
                assert ended.status_code == 200, ended.text
        old, old_data = summaries[0]
        live, live_data = summaries[1]
        assert old_data["survey"]["dataset_version"] != live_data["survey"]["dataset_version"]
        assert "different" not in str(old_data["diagnose"])
        assert "different" in str(live_data["diagnose"])
        scope = requested_run.set((UUID(ws["id"]), live))
        try:
            async with study_writes(harness.app.state, UUID(ws["id"])) as db:
                await append_record(
                    db,
                    UUID(ws["id"]),
                    kind="job.finished",
                    payload={"job": "eda", "job_id": "legacy", "result": {"items": None}},
                    actor_kind="user",
                    actor_user_id=None,
                )
        finally:
            requested_run.reset(scope)
        malformed = await client.get(f"{base}/data/studio-summary?run_id={live}")
        assert malformed.status_code == 200, malformed.text
        assert malformed.json()["data"]["eda"]["observations"] == []
        count = len(await records(harness, ws["id"]))
        historical = await client.get(f"{base}/data/studio-summary?run_id={old}")
        assert historical.status_code == 200, historical.text
        assert historical.json()["data"] == old_data
        assert len(await records(harness, ws["id"])) == count
        invalid = await client.get(f"{base}/data/studio-summary?run_id=unknown")
        assert invalid.status_code == 409
        assert live != old
