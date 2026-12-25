"""The Research Package of a project through the API: it opens with stages missing and names
them, and every file it lists downloads."""

import io
import zipfile

from management.workspace import research
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.integration.workspace.helpers import open_run, study
from tests.integration.workspace.helpers import workspace as made


async def workspace(client, s, **given):
    """A stage Workspace with a Run: one without has made nothing yet."""
    ws = await made(client, s, **given)
    await open_run(client, s, ws["id"])
    return ws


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
        assert "sections" in page["report"]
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


async def test_a_study_is_read_by_itself(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        await workspace(client, s)
        questions = await made(client, s, kind="question", name="Questions")
        first = await open_run(client, s, questions["id"])
        second = await open_run(client, s, questions["id"])
        base = s.base.removesuffix("/workspaces") + "/research"

        found = (await client.get(f"{base}/studies")).json()["data"]
        assert {x["id"] for x in found["studies"]} == {first, second}
        assert len(found["unused_data"]) == 1  # no question was asked of it
        page = (await client.get(base, params={"study": first})).json()["data"]
        assert page["failed"] == []
        # the data Run is not of this study, however new it is
        assert [f["workspace"] is not None for f in page["flow"]] == [False, True, False, False]
        file = await client.get(f"{base}/files/report.md", params={"study": first})
        assert file.status_code == 200
        for wrong in ({"study": "nope"}, {"study": first, "line": "nope"}):
            assert (await client.get(base, params=wrong)).status_code == 404
        async with harness.client() as stranger:
            await login(harness, stranger, uid="nobody", email="nobody@example.com")
            assert (await stranger.get(f"{base}/studies")).status_code == 404


async def test_the_package_is_kept_until_a_stage_records_something(harness: Harness, monkeypatch):
    calls: list[str] = []
    gather = research.results.gather

    async def counted(app_state, ws, actor, wait=None):
        calls.append(ws.kind)
        return await gather(app_state, ws, actor, wait)

    monkeypatch.setattr(research.results, "gather", counted)
    monkeypatch.setattr(research, "_CACHE", {})
    async with harness.client() as client:
        s = await study(harness, client)
        await workspace(client, s)
        base = s.base.removesuffix("/workspaces") + "/research"
        assert (await client.get(base)).status_code == 200
        assert (await client.get(base)).status_code == 200
        assert calls == ["data"]  # the second read came from what was kept
        await workspace(client, s, kind="question", name="Questions")
        page = (await client.get(base)).json()["data"]
        assert calls[1:] == ["data", "question"]
        assert page["flow"][1]["workspace"]["name"] == "Questions"


async def test_a_stage_at_work_is_named_and_the_other_files_still_download(
    harness: Harness, monkeypatch
):
    at_work = {"data", "question"}
    gather = research.results.gather

    async def slow(app_state, ws, actor, wait=None):
        if ws.kind in at_work:
            return {"working": True, "overview": None, "first_screen": None, "phases": []}
        return {
            **await gather(app_state, ws, actor, wait),
            "working": False,
            "first_screen": {"what_it_is": "x"},
        }

    monkeypatch.setattr(research.results, "gather", slow)
    async with harness.client() as client:
        s = await study(harness, client)
        await workspace(client, s)
        await workspace(client, s, kind="question", name="Questions")
        base = s.base.removesuffix("/workspaces") + "/research"
        none_yet = await client.get(f"{base}/files/report.md")
        assert none_yet.status_code == 202
        assert none_yet.json()["stages_working"] == ["data", "question"]

        at_work.remove("data")
        for f in research.FILES:
            got = await client.get(f"{base}/files/{f['name']}")
            assert got.status_code == 200, f["name"]
            assert got.headers["X-Stages-Working"] == "question"
        z = zipfile.ZipFile(io.BytesIO(got.content))
        assert b"Question: its results are still being made" in z.read("NOT_INCLUDED.txt")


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
