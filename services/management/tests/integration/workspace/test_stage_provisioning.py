"""Project creation provisions stages without opening runs."""

from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import study


async def test_new_project_has_four_empty_stage_workspaces(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        response = await client.get(s.base)
        assert response.status_code == 200, response.text
        stages = response.json()["data"]
        assert [w["kind"] for w in stages] == ["data", "question", "design", "execution"]
        for stage in stages:
            runs = await client.get(f"{s.base}/{stage['id']}/runs")
            assert runs.status_code == 200, runs.text
            assert runs.json()["data"] == []
