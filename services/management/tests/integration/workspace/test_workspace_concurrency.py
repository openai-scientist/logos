"""Data Workspaces working at the same time on Postgres, through the API, with a scripted model:
no answer is a 500, nothing deadlocks, each Workspace's records are numbered without gaps and
hold nothing of another, and the results are those of the same Workspaces run one by one. Plus
the writes that cross Workspaces: two opened from one version, a version superseded or withdrawn
under the Workspaces on it. Skipped without ``PLATFORM_POSTGRES_TEST_URL``."""

import asyncio
import json
import logging
import re
from collections import Counter
from types import SimpleNamespace

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Role
from sqlalchemy import text

from management.workspace.data import lifecycle, lifecycle_routes, routes
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.projects import PROJECTS, create_project
from tests.integration.db.test_postgres_invariants import postgres_harness  # noqa: F401
from tests.integration.workspace.helpers import (
    add_step,
    agent_session,
    approve_step,
    at_phase,
    change,
    intake_of,
    phases_url,
    propose,
    records,
    study,
    verify,
    workspace,
)
from tests.integration.workspace.test_workspace_data import table

NAMES = ("alpha", "beta", "gamma")


class PerWorkspace(ScriptedModel):
    """One script per Workspace: the turn's text names which one is asking."""

    def __init__(self) -> None:
        super().__init__()
        self.scripts: dict[str, ScriptedModel] = {}
        self.approved: set[str] = set()

    def script(self, name: str) -> None:
        # a later turn of the same Workspace asks for another feature: the same one is refused
        given = (
            {"formula": "frequency", "name": "city_share", "columns": ["city"]}
            if name in self.scripts
            else {"formula": "ratio", "name": "income_per_age", "columns": ["income", "age"]}
        )
        calls = [
            function_call("data_findings", {}, call_id=f"{name}-1"),
            function_call("study_record", {}, call_id=f"{name}-2"),
            propose(f"{name}-3", change("feature", "a view the model may use", **given)),
        ]
        self.scripts[name] = ScriptedModel(
            [*([call] for call in calls), [assistant_message("done")]]
        )

    def _of(self, given) -> ScriptedModel:
        said = json.dumps(given, default=str)
        return next(model for name, model in self.scripts.items() if f"work of {name}" in said)

    async def get_response(self, system_instructions, input, *args, **kwargs):
        return await self._of(input).get_response(system_instructions, input, *args, **kwargs)

    async def stream_response(self, system_instructions, input, *args, **kwargs):
        model = self._of(input)
        # the runtime does not let a turn end on a proposal left undecided: it names the call,
        # the model makes it once, and after the researcher's decision it answers
        if not model._steps:
            asked = re.findall(r"nobody decided them: ([\w-]+)", str(input))
            new = [a for a in asked if a not in self.approved]
            if new:
                self.approved.add(new[-1])
                decide = {"approve": [new[-1]]}
                model.enqueue([function_call("data_decide", decide, call_id=f"approve-{new[-1]}")])
            model.enqueue([assistant_message("done")])
        async for event in model.stream_response(system_instructions, input, *args, **kwargs):
            yield event


@pytest.fixture(autouse=True)
def opened_before(monkeypatch):
    """Workspaces on a published version with rows kept aside: opened before that was refused."""

    async def nothing(*_):
        return None

    for module in (lifecycle_routes, routes):
        monkeypatch.setattr(module, "refuse_kept", nothing)


@pytest.fixture
def watched(caplog):
    """The log of the test: a deadlock the app swallowed (a failed job or turn) shows here."""
    caplog.set_level(logging.INFO)
    return caplog


async def _client(harness: Harness):
    """A client that keeps every server error it was answered with."""
    client = harness.client()
    client.errors = []

    async def keep(response):
        if response.status_code >= 500:
            client.errors.append(f"{response.request.method} {response.request.url.path}")

    client.event_hooks["response"].append(keep)
    return client


async def _study(harness: Harness, client):
    s = await study(harness, client)
    s.router = PerWorkspace()
    harness.app.state.workspace_toolkits = None  # the platform's own tools
    harness.app.state.workspace_models = lambda role: None if role == Role.CRITIC else s.router
    return s


def _in_project(s, project):
    return SimpleNamespace(
        **{**vars(s), "project": project, "base": f"{PROJECTS}/{project['id']}/workspaces"}
    )


async def _version(client, s, seed: int, name: str) -> tuple[str, str]:
    """A dataset of its own: (dataset id, intake id)."""
    up = await upload_dataset(
        client, s.session, s.project["id"], name=name, content=table(seed=seed),
        filename=f"{name}.csv",
    )  # fmt: skip
    assert up.status_code == 201, up.text
    return up.json()["data"]["id"], await intake_of(client, s, up.json()["data"])


async def _job(client, base: str, what: str, **body):
    answer = await client.post(f"{base}/{what}", json=body, headers=client.headers_of)
    assert answer.status_code == 202, answer.text
    job = answer.json()["data"]
    async with asyncio.timeout(120):
        while job["status"] == "queued":
            await asyncio.sleep(0.05)
            job = (await client.get(f"{base}/jobs/{job['id']}")).json()["data"]
    assert job["status"] == "finished", job


async def _turn(harness, client, s, ws: dict, name: str) -> None:
    s.router.script(name)
    session = await agent_session(client, s, ws["id"])
    started = await client.post(
        f"{s.base}/{ws['id']}/sessions/{session['id']}/turns",
        json={"text": f"work of {name}"},
        headers=s.headers,
    )
    assert started.status_code == 202, started.text
    turn_id = started.json()["data"]["turn_id"]
    answered: set[str] = set()
    async with asyncio.timeout(120):
        while True:
            rows = await records(harness, ws["id"])
            ended = [
                r.payload
                for r in rows
                if r.kind == "turn.finished" and r.payload.get("turn_id") == turn_id
            ]
            if ended and ended[-1]["status"] == "waiting_approval":
                # a proposed feature waits for the researcher in every mode: approve it as the
                # screen does, and the turn goes on
                pending = [r.payload["call_id"] for r in rows
                           if r.kind == "approval.requested" and r.payload.get("turn_id") == turn_id
                           and r.payload["call_id"] not in answered]  # fmt: skip
                if pending:
                    answered.update(pending)
                    answer = await client.post(
                        f"{s.base}/{ws['id']}/sessions/{session['id']}/approvals",
                        json={"decisions": [{"call_id": c, "approve": True} for c in pending]},
                        headers=s.headers,
                    )
                    assert answer.status_code == 202, answer.text
            elif ended:
                break
            await asyncio.sleep(0.05)
    assert ended[-1]["status"] == "done", ended[-1]
    tools = [
        r.payload["status"]
        for r in await records(harness, ws["id"])
        if r.kind == "tool.finished" and r.payload.get("turn_id") == turn_id
    ]
    said = [r.payload for r in await records(harness, ws["id"]) if r.kind == "tool.finished"]
    # the three calls, and the approval when the feature was new to the Workspace
    assert tools[:3] == ["ran"] * 3 and set(tools) == {"ran"}, said[-4:]


async def _open(client, s, ws: dict, version_id: str) -> None:
    answer = await client.post(
        f"{s.base}/{ws['id']}/data/open",
        json={"version_id": version_id, "purpose": "predict_or_test", "outcome": "y"},
        headers=s.headers,
    )
    assert answer.status_code == 201, answer.text


async def _ready(client, s, ws: dict, version_id: str) -> None:
    """The checks and the seal: what a Workspace needs before it can verify and publish."""
    base = f"{s.base}/{ws['id']}/data"
    await _job(client, base, "checks", dataset_version_id=version_id, outcome="y", positive="yes")
    await _job(client, base, "seal", method="tail_by_order", fraction=0.2)


async def _work(harness, client, s, ws: dict, version_id: str, name: str) -> None:
    """The checks, the seal, a turn of the agent, one step proposed and approved, and the reads
    the screen makes."""
    base = f"{s.base}/{ws['id']}/data"
    await _job(client, base, "checks", dataset_version_id=version_id, outcome="y", positive="yes")
    await _job(client, base, "seal", method="tail_by_order", fraction=0.2)
    await at_phase(harness, ws["id"], "treat")  # a feature is the work of Treat
    await _turn(harness, client, s, ws, name)
    proposed = await add_step(
        harness, client, s, ws, kind="to_missing", columns=["pdays"],
        params={"values": [999], "reason": "not_applicable"}, reason="999 is no number of days",
    )  # fmt: skip
    assert proposed.status_code == 201, proposed.text
    approved = await approve_step(
        harness, client, s, ws, proposed.json()["data"]["steps"][-1]["id"]
    )
    assert approved.status_code == 200, approved.text
    for route in ("findings", "progress"):
        read = await client.get(f"{base}/{route}")
        assert read.status_code == 200, read.text


async def _publish(harness, client, s, ws: dict) -> dict:
    number = max(r.version for r in await records(harness, ws["id"]) if r.object_kind == "recipe")
    await verify(harness, client, s, f"{s.base}/{ws['id']}/data")
    answer = await client.post(
        f"{s.base}/{ws['id']}/data/revisions/{number}/publish", headers=s.headers
    )
    assert answer.status_code == 201, answer.text
    return answer.json()["data"]


async def _outcome(harness, client, s, ws: dict, published: dict) -> dict:
    """What a Workspace came to, in words that do not change from one run to another."""
    base = f"{s.base}/{ws['id']}/data"
    found = (await client.get(f"{base}/findings")).json()["data"]
    flow = (await client.get(phases_url(base))).json()["data"]
    rows = await records(harness, ws["id"])
    return {
        "records": Counter((r.kind, r.object_kind) for r in rows),
        "findings": sorted(
            json.dumps([f["kind"], f.get("columns"), f.get("counts")], sort_keys=True)
            for f in found
        ),
        "phases": [(p["phase"], p["state"]) for p in flow["phases"]],
        "published": (published["output_sha256"], published["row_count"]),
    }


async def _numbered_without_gaps(harness, *spaces: dict) -> None:
    for ws in spaces:
        seqs = [r.seq for r in await records(harness, ws["id"])]
        assert seqs == list(range(1, len(seqs) + 1)), ws["name"]


async def _deadlocks(harness) -> int:
    async with harness.factory() as db:
        await db.execute(text("SELECT pg_stat_clear_snapshot()"))
        return await db.scalar(
            text("SELECT deadlocks FROM pg_stat_database WHERE datname = current_database()")
        )


async def _clean(harness, client, before: int, watched) -> None:
    assert client.errors == []
    assert "deadlock" not in watched.text.lower()
    await asyncio.sleep(1)  # Postgres reports its counters with a delay
    assert await _deadlocks(harness) == before


async def _three(harness, client, s, *, together: bool) -> dict[str, dict]:
    """The three Workspaces of a new project of ``s``, each on its own table."""
    here = _in_project(s, await create_project(client, s.session))
    s.router.scripts.clear()
    made = []
    for seed, name in enumerate(NAMES, start=3):
        _, intake = await _version(client, here, seed, name)
        made.append((name, await workspace(client, here, name=name), intake))

    async def one(name, ws, intake):
        await _open(client, here, ws, intake)
        await _work(harness, client, here, ws, intake, name)
        return await _publish(harness, client, here, ws)

    if together:
        published = await asyncio.gather(*(one(*m) for m in made))
    else:
        published = [await one(*m) for m in made]

    spaces = [ws for _, ws, _ in made]
    await _numbered_without_gaps(harness, *spaces)
    for _, ws, intake in made:
        mine = json.dumps(
            [[str(r.workspace_id), r.payload, r.refs] for r in await records(harness, ws["id"])]
        )
        others = [v for _, o, other in made if o is not ws for v in (o["id"], other)]
        assert intake in mine
        assert [v for v in others if v in mine] == []
    return {
        name: await _outcome(harness, client, here, ws, version)
        for (name, ws, _), version in zip(made, published, strict=True)
    }


async def test_three_workspaces_at_once_end_as_they_do_one_by_one(
    postgres_harness: Harness,  # noqa: F811
    watched,
):
    async with await _client(postgres_harness) as client:
        s = await _study(postgres_harness, client)
        client.headers_of = s.headers
        before = await _deadlocks(postgres_harness)
        alone = await _three(postgres_harness, client, s, together=False)
        together = await _three(postgres_harness, client, s, together=True)
        for name in NAMES:
            assert together[name] == alone[name], name
        await _clean(postgres_harness, client, before, watched)


async def _told(harness, ws: dict, kind: str) -> list[str]:
    return [r.payload["dataset_version_id"] for r in await records(harness, ws["id"])
            if r.kind == kind]  # fmt: skip


async def test_workspaces_on_one_version_are_told_when_it_is_superseded_or_withdrawn(
    postgres_harness: Harness,  # noqa: F811
    watched,
):
    harness = postgres_harness
    async with await _client(harness) as client:
        s = await _study(harness, client)
        client.headers_of = s.headers
        before = await _deadlocks(harness)
        dataset, intake = await _version(client, s, 3, "shared")

        # two Workspaces open the same version and publish into the same dataset at once
        a, b = [await workspace(client, s, name=n) for n in ("alpha", "beta")]
        await asyncio.gather(_open(client, s, a, intake), _open(client, s, b, intake))
        await asyncio.gather(
            _work(harness, client, s, a, intake, "alpha"),
            _work(harness, client, s, b, intake, "beta"),
        )
        made = await asyncio.gather(
            _publish(harness, client, s, a), _publish(harness, client, s, b)
        )
        assert sorted(v["version_number"] for v in made) == [1, 2]

        # two others work on the newer one while it is superseded, then withdrawn
        newest = max(made, key=lambda v: v["version_number"])
        c, d = [await workspace(client, s, name=n) for n in ("gamma", "delta")]
        await asyncio.gather(_open(client, s, c, newest["id"]), _open(client, s, d, newest["id"]))
        for ws in (c, d):
            await _job(client, f"{s.base}/{ws['id']}/data", "checks",
                       dataset_version_id=newest["id"], outcome="y", positive="yes")  # fmt: skip
            await _job(client, f"{s.base}/{ws['id']}/data", "seal",
                       method="tail_by_order", fraction=0.2)  # fmt: skip
            await at_phase(harness, ws["id"], "treat")
        again = await workspace(client, s, name="again")
        await _open(client, s, again, newest["id"])
        await _ready(client, s, again, newest["id"])
        _, _, third = await asyncio.gather(
            _turn(harness, client, s, c, "gamma"),
            _turn(harness, client, s, d, "delta"),
            _publish(harness, client, s, again),
        )
        for ws in (c, d):
            assert await _told(harness, ws, "input.stale") == [newest["id"]]

        url = f"{PROJECTS}/{s.project['id']}/datasets/{dataset}/versions/{newest['id']}/withdraw"
        _, _, withdrawn = await asyncio.gather(
            _turn(harness, client, s, c, "gamma"),
            _turn(harness, client, s, d, "delta"),
            client.post(url, json={"reason": "wrong codebook"}, headers=s.headers),
        )
        assert withdrawn.status_code == 200, withdrawn.text
        for ws in (c, d):
            assert await _told(harness, ws, "input.withdrawn") == [newest["id"]]
        assert third["version_number"] == 3
        await _numbered_without_gaps(harness, a, b, c, d, again)
        await _clean(harness, client, before, watched)


async def test_a_withdrawal_while_a_publication_supersedes_the_same_version_holds(
    postgres_harness: Harness,  # noqa: F811
    watched,
    monkeypatch,
):
    """The two writes are held where each is about to tell the Workspaces on the version: the
    withdrawal must neither deadlock with the publication nor be overwritten by it."""
    harness = postgres_harness
    async with await _client(harness) as client:
        s = await _study(harness, client)
        client.headers_of = s.headers
        before = await _deadlocks(harness)
        dataset, intake = await _version(client, s, 3, "raced")
        first = await workspace(client, s, name="first")
        await _open(client, s, first, intake)
        await _ready(client, s, first, intake)
        v1 = await _publish(harness, client, s, first)
        on_it, newer = [await workspace(client, s, name=n) for n in ("on_it", "newer")]
        await _open(client, s, on_it, v1["id"])
        # a sibling of v1, not its child: no foreign key holds v1 while v2 is written
        await _open(client, s, newer, intake)
        await _ready(client, s, newer, intake)

        telling = lifecycle.tell
        arrived: list[asyncio.Event] = [asyncio.Event(), asyncio.Event()]

        async def held(*args, **kwargs):
            mine = 0 if not arrived[0].is_set() else 1
            arrived[mine].set()
            if mine == 0:  # wait for the other one, if the row locks let it get this far
                await asyncio.wait([asyncio.create_task(arrived[1].wait())], timeout=2)
            return await telling(*args, **kwargs)

        monkeypatch.setattr(lifecycle, "tell", held)
        url = f"{PROJECTS}/{s.project['id']}/datasets/{dataset}/versions/{v1['id']}/withdraw"

        async def withdraw_meanwhile():
            await arrived[0].wait()
            return await client.post(url, json={"reason": "wrong codebook"}, headers=s.headers)

        number = max(
            r.version for r in await records(harness, newer["id"]) if r.object_kind == "recipe"
        )
        await verify(harness, client, s, f"{s.base}/{newer['id']}/data")
        published, withdrawn = await asyncio.gather(
            client.post(f"{s.base}/{newer['id']}/data/revisions/{number}/publish",
                        headers=s.headers),
            withdraw_meanwhile(),
        )  # fmt: skip
        monkeypatch.setattr(lifecycle, "tell", telling)
        assert (published.status_code, withdrawn.status_code) == (201, 200), (
            published.text + withdrawn.text
        )
        listed = await client.get(
            f"{PROJECTS}/{s.project['id']}/datasets/{dataset}/versions",
            params={"kind": "published"},
        )
        states = {v["id"]: v["status"] for v in listed.json()["data"]}
        assert states[v1["id"]] == "withdrawn"
        await _numbered_without_gaps(harness, first, on_it, newer)
        await _clean(harness, client, before, watched)
