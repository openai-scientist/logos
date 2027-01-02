"""The writing engine as a job of a Workspace: it starts, asks on the record, goes on once
answered, keeps its files, and is taken up again by a server that starts anew. The engine here is
the small one of ``logos_engine.testing``; its own steps are tested with the writing stage."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from uuid import UUID

import pytest
from logos_contract import Models
from logos_engine.testing.fake_llm import FakeLLMFactory
from logos_engine.testing.harness import keys
from logos_engine.testing.sample import sample_spec

from management.composition import writing_runs
from management.research.writing_bank import frame as frames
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


def _asks(run: dict) -> dict | None:
    return run["current_stage"]["open_gate"]


def _over(run: dict) -> bool:
    return run["status"] not in ("running", "paused")


def _gate(url: str, run: dict) -> str:
    """Where the studio sends the answer to the question open now."""
    return f"{url}/stages/{run['current_stage']['stage_run_id']}/gates/{_asks(run)['gate_id']}"


async def _started(harness, client, s, paper=None, run_id=None):
    paper = paper or await workspace(client, s, kind="writing", name="Paper")
    async with study_reads(harness.app.state, UUID(paper["id"])) as db:
        row = await db.get(Workspace, UUID(paper["id"]))
    requested_run.set((row.id, run_id) if run_id else None)  # as the route binds it
    await host.start(
        harness.app.state, row, UUID(s.session["user"]["id"]), documents=DOCUMENTS,
        plans=[{"id": "p"}], source={"package": {"title": "T"}}, summary="Writing a paper.",
    )  # fmt: skip
    return row, f"{s.base}/{paper['id']}/writing/run"


async def test_a_paper_is_written_asks_and_keeps_its_files(harness: Harness, small):
    async with harness.client() as client:
        s = await study(harness, client)
        row, url = await _started(harness, client, s)
        asked = await _until(client, url, _asks)
        assert asked["status"] == "running" and asked["current_stage"]["step_key"] == "write"
        async with study_reads(small, row.id) as db:
            assert (await engine.stands(small, db, row)).on == "you"

        gate = _gate(url, asked)
        wrong = await client.post(gate, json={"action": "answer", "option_id": "x"},
                                  headers=s.headers)  # fmt: skip
        assert wrong.status_code == 422, wrong.text
        said = await client.post(gate, json={"action": "approve"}, headers=s.headers)
        assert said.status_code == 200, said.text
        done = await _until(client, url, _over)
        assert done["status"] == "completed", done["failure_message"]
        files = (await client.get(f"{url}/artifacts")).json()["data"]
        (report,) = [f for f in files if f["primary"]]
        got = await client.get(f"{url}/artifacts/{report['id']}/download")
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
        asked = await _until(client, url, _asks)
        await host.close(small)  # the server stops while the question is open
        assert not host.held()
        del small.writing_host

        requested_run.set(None)
        await continuity.recover(small)  # as the server does when it starts
        lost = [r for r in await records(harness, str(row.id)) if r.kind == "writing.failed"]
        assert len(lost) == 1 and lost[0].run_id
        again = await _until(client, url, _asks)
        assert _asks(again)["gate_id"] == _asks(asked)["gate_id"]
        await client.post(_gate(url, asked), json={"action": "approve"}, headers=s.headers)
        done = await _until(client, url, _over)
        assert done["status"] == "completed", done["failure_message"]
        await host.settle()


async def test_a_run_of_the_workspace_that_is_stopped_ends_the_paper(
    harness: Harness, small, monkeypatch
):
    monkeypatch.setattr(host, "LOOK_AGAIN", 0.1)
    async with harness.client() as client:
        s = await study(harness, client)
        row, url = await _started(harness, client, s)
        await _until(client, url, _asks)
        run = (await client.get(f"{s.base}/{row.id}/runs")).json()["data"]
        run_id = (run[0] if isinstance(run, list) else run["items"][0])["id"]
        said = await client.post(f"{s.base}/{row.id}/runs/{run_id}/finish",
                                 json={"status": "stopped"}, headers=s.headers)  # fmt: skip
        assert said.status_code < 300, said.text
        # the Run is over, so it is read as that Run held it
        over = f"{url}?run_id={run_id}"
        done = await _until(client, over, _over)
        assert done["status"] in ("failed", "stopped") and "ended" in done["failure_message"]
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
        one, two = [await _until(client, f"{url}?run_id={x}", _asks) for x in ids]
        assert one["id"] != two["id"]
        said = await client.post(f"{_gate(url, one)}?run_id={ids[0]}",
                                 json={"action": "approve"}, headers=s.headers)  # fmt: skip
        assert said.status_code == 200, said.text
        done = await _until(client, f"{url}?run_id={ids[0]}", _over)
        assert done["status"] == "completed"
        assert _asks((await client.get(f"{url}?run_id={ids[1]}")).json()["data"])
        requested_run.set(None)
        for x in await records(harness, paper["id"]):
            if x.kind.startswith("writing."):
                assert x.run_id == x.payload.get("run_id", x.run_id) and x.run_id in ids, x.kind
        spent = (await client.get(f"{s.base}/{paper['id']}/runs/{ids[0]}")).json()["data"]
        assert spent["metrics"]["tokens"], "the tokens of a paper are its Run's"
        await host.close(small)


#: what the writing studio of the platform's front end asks of a Workspace's writing
STUDIO = {
    "get": ("", "/stages", "/artifacts", "/artifacts/bundle", "/artifacts/{artifact_id}/download",
            "/events", "/events/stream", "/pi/consultations", "/writing-frame"),
    "put": ("/writing-frame",),
    "post": ("/stages/{stage_run_id}/gates/{gate_id}", "/stages/{stage_run_id}/accept", "/pause",
             "/resume", "/stop", "/sync"),
}  # fmt: skip


def test_the_studio_finds_every_route_it_calls(harness: Harness):
    """A merge once renamed them, and no screen could follow a paper: the screens live in another
    repository, so only this says that one is gone."""
    paths = harness.app.openapi()["paths"]
    project = "/api/v1/projects/{project_id}"
    run = project + "/workspaces/{workspace_id}/writing/run"
    for method, tails in STUDIO.items():
        for tail in tails:
            assert method in paths.get(run + tail, {}), f"{method} {tail}"
    for path in (f"{project}/runs/{{run_id}}/writing-frame", "/api/v1/writing-bank/journals",
                 "/api/v1/writing-bank/journals/{journal_id}/contexts/{context_id}",
                 "/api/v1/writing-bank/library/{collection}",
                 "/api/v1/writing-bank/library/{collection}/{entry_id}"):  # fmt: skip
        assert "get" in paths.get(path, {}), path


async def test_the_studio_follows_a_paper_by_its_events_and_files(harness: Harness, small):
    async with harness.client() as client:
        s = await study(harness, client)
        _, url = await _started(harness, client, s)
        asked = await _until(client, url, _asks)
        state = (await client.get(url.removesuffix("/run"))).json()["data"]
        assert state["manuscript"]["run_id"] == asked["id"]
        first = (await client.get(f"{url}/events")).json()["data"]
        opened = next(e for e in first if e["type"] == "run.gate_opened")
        assert opened["payload"]["gate_id"] == _asks(asked)["gate_id"]
        assert {"seq", "run_id", "ts", "payload"} <= set(opened)
        assert opened["stage_run_id"] == asked["current_stage"]["stage_run_id"]
        await client.post(_gate(url, asked), json={"action": "approve"}, headers=s.headers)
        await _until(client, url, _over)
        await host.settle()
        # the stream tells all of it again, goes on past what was read, and says that it ended
        told = (await client.get(f"{url}/events/stream")).text
        seqs = [int(x.removeprefix("id: ")) for x in told.splitlines() if x.startswith("id: ")]
        assert seqs == sorted(set(seqs)) and seqs[-1] > first[-1]["seq"]
        assert '"run.published"' in told and "event: run-ended" in told
        bundle = (await client.get(f"{url}/artifacts/bundle")).json()["data"]
        assert "A draft [narrow]" in [f["content"] for f in bundle]


async def test_a_paper_is_paused_taken_up_and_stopped(harness: Harness, small):
    async with harness.client() as client:
        s = await study(harness, client)
        _, url = await _started(harness, client, s)
        asked = await _until(client, url, _asks)
        held = await client.post(f"{url}/pause", headers=s.headers)
        assert held.json()["data"]["status"] == "paused", held.text
        went = await client.post(f"{url}/resume", headers=s.headers)
        assert went.status_code == 200, went.text
        again = await _until(client, url, _asks)
        assert again["status"] == "running" and _asks(again)["gate_id"] == _asks(asked)["gate_id"]
        ended = await client.post(f"{url}/stop", headers=s.headers)
        assert ended.json()["data"]["status"] == "stopped", ended.text
        events = (await client.get(f"{url}/events")).json()["data"]
        assert events[-1]["payload"] == {"status": "STOPPED"}
        await host.settle()


async def test_a_paper_waits_for_its_journal_where_there_is_a_bank(
    harness: Harness, small, monkeypatch
):
    """The screen starts the paper first and asks for the journal then."""
    given = []

    async def capture(bank, db, journal_id, context_id, designs):
        given.append((journal_id, context_id, designs))
        return SimpleNamespace(model_dump=lambda **_: {"journal_id": journal_id})

    async def material(request, principal, workspace, studies):
        return DOCUMENTS, [], {"package": {"title": "T"}}, "Writing a paper."

    monkeypatch.setattr(writing_runs, "_material", material)
    monkeypatch.setattr(frames, "capture", capture)
    monkeypatch.setattr(frames, "frame_view", lambda f, key: {"journal_id": "j", "context_id": "c"})
    monkeypatch.setattr(small, "writing_bank", SimpleNamespace(configured=True))
    async with harness.client() as client:
        s = await study(harness, client)
        paper = await workspace(client, s, kind="writing", name="Paper")
        url = f"{s.base}/{paper['id']}/writing/run"
        made = await client.post(f"{s.base}/{paper['id']}/writing/manuscript", headers=s.headers)
        assert made.status_code == 202, made.text
        key = made.json()["data"]["manuscript"]["run_id"]
        events = (await client.get(f"{url}/events")).json()["data"]
        assert [e["type"] for e in events] == ["writing.frame_needed"]
        frame = f"{s.base.removesuffix('/workspaces')}/runs/{key}/writing-frame"
        assert (await client.get(frame)).json()["data"]["awaiting"] is True
        body = {"journal_id": "j", "context_id": "c", "designs": {}}
        chosen = await client.put(frame, json=body, headers=s.headers)
        assert chosen.status_code == 200, chosen.text
        assert given == [("j", "c", {})] and chosen.json()["data"]["awaiting"] is False
        asked = await _until(client, url, _asks)
        assert asked["id"] == key  # the writing the screen follows is still the same one
        events = (await client.get(f"{url}/events")).json()["data"]
        assert [e["type"] for e in events][:2] == [
            "writing.frame_needed",
            "writing.frame_confirmed",
        ]
        assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
        late = await client.put(frame, json=body, headers=s.headers)
        assert late.json()["error"]["code"] == "WRITING_FRAME_LOCKED"
        await client.post(f"{url}/stop", headers=s.headers)
        await host.settle()
