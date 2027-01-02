"""The writing engine as a job of a Workspace: it starts, asks on the record, goes on once
answered, keeps its files, and is taken up again by a server that starts anew. The engine here is
the small one of ``logos_engine.testing``; its own steps are tested with the writing stage."""

from __future__ import annotations

import asyncio
import json
from uuid import UUID

import pytest
from logos_contract import Models
from logos_engine.testing.fake_llm import FakeLLMFactory
from logos_engine.testing.harness import keys
from logos_engine.testing.sample import sample_spec

from management.workspace import continuity
from management.workspace.models import Workspace
from management.workspace.record import study_reads
from management.workspace.run_scope import requested_run
from management.workspace.writing import engine, host
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import records, study, workspace

DOCUMENTS = ({"what": "result"}, {"status": "settled"}, {"cards": []})


@pytest.fixture
def small(harness: Harness, monkeypatch, tmp_path):
    state = harness.app.state
    monkeypatch.setattr(state.settings, "storage_local_root", str(tmp_path))
    state.writing_spec = sample_spec()
    state.writing_clients = FakeLLMFactory({"stage": ["A draft"], "review": ["PASS"]})

    async def models_of(app_state, workspace_id):
        return Models.model_validate(keys()["models"])

    monkeypatch.setattr(host, "models_of", models_of)
    monkeypatch.setattr(host, "SETTINGS", {})
    return state


async def _until(client, url: str, told) -> dict:
    for _ in range(100):
        now = (await client.get(url)).json()["data"]
        if told(now):
            return now
        await asyncio.sleep(0.05)
    raise AssertionError(now)


async def _started(harness, client, s, paper=None, run_id=None):
    paper = paper or await workspace(client, s, kind="writing", name="Paper")
    async with study_reads(harness.app.state, UUID(paper["id"])) as db:
        row = await db.get(Workspace, UUID(paper["id"]))
    requested_run.set((row.id, run_id) if run_id else None)  # as the route binds it
    await host.start(
        harness.app.state, row, UUID(s.session["user"]["id"]), documents=DOCUMENTS,
        plans=[{"id": "p"}], source={"package": {"title": "T"}}, summary="Writing a paper.",
    )  # fmt: skip
    return row, f"{s.base}/{paper['id']}/writing/manuscript"


async def test_a_paper_is_written_asks_and_keeps_its_files(harness: Harness, small):
    async with harness.client() as client:
        s = await study(harness, client)
        row, url = await _started(harness, client, s)
        asked = await _until(client, url, lambda x: x["question"])
        assert asked["state"] == "writing" and asked["step"] == "write"
        async with study_reads(small, row.id) as db:
            assert (await engine.stands(small, db, row)).on == "you"

        gate = f"{url}/questions/{asked['question']['gate_id']}"
        wrong = await client.post(gate, json={"action": "answer", "option_id": "x"},
                                  headers=s.headers)  # fmt: skip
        assert wrong.status_code == 422, wrong.text
        said = await client.post(gate, json={"action": "approve"}, headers=s.headers)
        assert said.status_code == 200, said.text
        done = await _until(client, url, lambda x: x["state"] != "writing")
        assert done["state"] == "written", done["problem"]
        (report,) = [f for f in done["files"] if f["primary"]]
        got = await client.get(f"{url}/files/{report['file_id']}")
        assert got.text == "A draft [narrow]"
        await host.settle()

        kinds = [r.kind for r in await records(harness, str(row.id))]
        for kind in ("writing.started", "writing.asked", "writing.answered", "writing.done"):
            assert kinds.count(kind) == 1, kind
        told = json.dumps([r.payload for r in await records(harness, str(row.id))])
        assert "sk-model-secret" not in told  # no key of a model reaches the record


async def test_a_server_that_starts_anew_takes_the_paper_up(harness: Harness, small):
    async with harness.client() as client:
        s = await study(harness, client)
        row, url = await _started(harness, client, s)
        asked = await _until(client, url, lambda x: x["question"])
        await host.close(small)  # the server stops while the question is open
        assert not host.held()
        del small.writing_host

        requested_run.set(None)
        await continuity.recover(small)  # as the server does when it starts
        lost = [r for r in await records(harness, str(row.id)) if r.kind == "writing.failed"]
        assert len(lost) == 1 and lost[0].run_id
        again = await _until(client, url, lambda x: x["question"])
        assert again["question"]["gate_id"] == asked["question"]["gate_id"]
        await client.post(f"{url}/questions/{asked['question']['gate_id']}",
                          json={"action": "approve"}, headers=s.headers)  # fmt: skip
        done = await _until(client, url, lambda x: x["state"] != "writing")
        assert done["state"] == "written", done["problem"]
        await host.settle()


async def test_a_run_of_the_workspace_that_is_stopped_ends_the_paper(
    harness: Harness, small, monkeypatch
):
    monkeypatch.setattr(host, "LOOK_AGAIN", 0.1)
    async with harness.client() as client:
        s = await study(harness, client)
        row, url = await _started(harness, client, s)
        await _until(client, url, lambda x: x["question"])
        run = (await client.get(f"{s.base}/{row.id}/runs")).json()["data"]
        run_id = (run[0] if isinstance(run, list) else run["items"][0])["id"]
        said = await client.post(f"{s.base}/{row.id}/runs/{run_id}/finish",
                                 json={"status": "stopped"}, headers=s.headers)  # fmt: skip
        assert said.status_code < 300, said.text
        # the Run is over, so it is read as that Run held it
        over = f"{url}?run_id={run_id}"
        done = await _until(client, over, lambda x: x["phase"] == "cancelled")
        assert done["state"] == "failed" and "ended" in done["problem"]
        await host.settle()


async def test_two_papers_written_at_once_keep_to_their_own_run(harness: Harness, small):
    async with harness.client() as client:
        s = await study(harness, client)
        paper = await workspace(client, s, kind="writing", name="Paper")
        ids = []
        for title in ("One", "Two"):
            made = await client.post(
                f"{s.base}/{paper['id']}/runs", json={"title": title}, headers=s.headers
            )
            ids.append(made.json()["data"]["id"])
            _, url = await _started(harness, client, s, paper, ids[-1])
        one, two = [
            await _until(client, f"{url}?run_id={x}", lambda now: now["question"]) for x in ids
        ]
        assert one["manuscript"] != two["manuscript"]
        said = await client.post(f"{url}/questions/{one['question']['gate_id']}?run_id={ids[0]}",
                                 json={"action": "approve"}, headers=s.headers)  # fmt: skip
        assert said.status_code == 200, said.text
        done = await _until(client, f"{url}?run_id={ids[0]}", lambda x: x["state"] != "writing")
        assert done["state"] == "written" and done["files"]
        assert (await client.get(f"{url}?run_id={ids[1]}")).json()["data"]["question"]
        requested_run.set(None)
        for x in await records(harness, paper["id"]):
            if x.kind.startswith("writing."):
                assert x.run_id == x.payload.get("run_id", x.run_id) and x.run_id in ids, x.kind
        spent = (await client.get(f"{s.base}/{paper['id']}/runs/{ids[0]}")).json()["data"]
        assert spent["metrics"]["tokens"], "the tokens of a paper are its Run's"
        await host.close(small)
