"""A finished run keeps its own clean versions even with a running sibling."""

from tests.integration.workspace.helpers import latest_revision, records
from tests.integration.workspace.test_dataset_lifecycle import _approve, _step, _verified
from tests.integration.workspace.test_workspace_run_contract import _done, _fresh, _runs


async def test_read_finished_version_comparison(harness):
    async with harness.client() as client:
        s, ws, _, version_id = await _fresh(harness, client)
        base = f"{s.base}/{ws['id']}/data"

        async def start():
            response = await client.post(
                _runs(s, ws),
                json={
                    "title": "Prepare",
                    "inputs": [{"dataset_version_id": version_id}],
                    "aim": "explore",
                },
                headers=s.headers,
            )
            assert response.status_code == 201, response.text
            await _done(harness)
            return response.json()["data"]["id"]

        old = await start()
        await _verified(harness, client, s, ws)
        revision = await _step(
            client,
            s,
            ws,
            await latest_revision(harness, ws),
            kind="clip",
            columns=["age"],
            params={"upper": 70},
        )
        await _approve(client, s, ws, revision)
        await _verified(harness, client, s, ws)
        ended = await client.post(
            f"{_runs(s, ws)}/{old}/finish",
            json={"status": "stopped", "reason": "Done"},
            headers=s.headers,
        )
        assert ended.status_code == 200, ended.text
        live = await start()
        versions = await client.get(f"{base}/versions", params={"run_id": old})
        items = sorted(versions.json()["data"], key=lambda v: v["number"])
        assert len(items) >= 2
        pair = {"a": items[0]["id"], "b": items[-1]["id"]}
        before = len(await records(harness, ws["id"]))
        result = await client.get(f"{base}/compare", params={"run_id": old, **pair})
        assert result.status_code == 200, result.text
        data = result.json()["data"]
        assert (data["a"], data["b"]) == (pair["a"], pair["b"])
        assert data["steps"]["b"]
        assert len(await records(harness, ws["id"])) == before
        other = await client.get(f"{base}/compare", params={"run_id": live, **pair})
        assert 400 <= other.status_code < 500, other.text
