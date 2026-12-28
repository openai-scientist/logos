"""The Research Package of a project through the API: it opens with stages missing and names
them, and every file it lists downloads."""

import io
import zipfile

from management.workspace import research
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.integration.workspace.helpers import study, workspace


async def test_the_research_package_opens_with_two_stages_and_names_the_rest(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        await workspace(client, s)
        await workspace(client, s, kind="question", name="Questions")
        base = s.base.removesuffix("/workspaces") + "/research"

        response = await client.get(base)
        assert response.status_code == 200, response.text
        page = response.json()["data"]
        assert page["failed"] == []
        missing = {m["kind"] for m in page["stages_missing"]}
        assert missing >= {"design", "execution"}
        assert not missing & set(page["stages_made"])
        assert [f["kind"] for f in page["flow"]] == ["data", "question", "design", "execution"]
        assert page["first_screen"]["answered"] is False
        assert len(page["handovers"]) == 3
        assert all(h["joined"] is False for h in page["handovers"])
        stage_files = [f for f in page["take_away"] if f.get("inside")]
        assert {f["name"] for f in stage_files} == {
            "workspaces/execution/research-package.zip",
            "workspaces/data/notebook.ipynb",
            "workspaces/design/plan.ipynb",
        }
        assert all(f["available"] is False and f["why_not"] for f in stage_files)
        for f in page["take_away"]:
            if f.get("inside"):
                continue
            got = await client.get(f"{base}/files/{f['name']}")
            assert got.status_code == 200, (f["name"], got.text)
            assert got.content
            if f["name"] == "research.zip":
                names = zipfile.ZipFile(io.BytesIO(got.content)).namelist()
                assert {"SHA256SUMS", "NOT_INCLUDED.txt"} <= set(names)
        assert (await client.get(f"{base}/files/nope")).status_code == 404


async def test_someone_outside_the_project_gets_404_even_when_the_package_is_kept(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        await workspace(client, s)
        base = s.base.removesuffix("/workspaces") + "/research"
        assert (await client.get(base)).status_code == 200
        async with harness.client() as stranger:
            await login(harness, stranger, uid="nobody", email="nobody@example.com")
            for path in ("", *(f"/files/{f['name']}" for f in research.FILES)):
                assert (await stranger.get(base + path)).status_code == 404, path
