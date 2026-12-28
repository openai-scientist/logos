"""Project Explore: Data Formulator over the dataset versions of the project's library, outside
every Workspace. Sources, sessions, one or two versions, follow-ups, branches, and the seal."""

import asyncio
import base64
import io
import json
from uuid import UUID

import pandas as pd
import pytest
from sqlalchemy import select

from management.datasets.models import DatasetVersion
from management.explore import explanations, titles
from management.explore.models import ProjectExploreStep
from management.workspace.record import append_record, study_writes
from tests.helpers.datasets import upload_dataset
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project
from tests.integration.workspace.helpers import read_names, records, study, workspace
from tests.integration.workspace.test_workspace_eda_gate import _job, table
from tests.integration.workspace.test_workspace_formulator import (
    ANSWER,
    _explorer,
    _model,  # noqa: F401 - the autouse fixture
)


@pytest.fixture(autouse=True)
async def _explanations_written(harness):
    """An answer's explanation is written in the background: it ends before the database."""
    yield
    await asyncio.gather(*explanations.running.values(), return_exceptions=True)


@pytest.fixture(autouse=True)
def _titles(monkeypatch):
    """A session is named in the background: here without the look-up of a model that is not
    there, whose thread the end of each test waited for."""

    async def named(_state, question, _names):
        return titles.fallback(question)

    monkeypatch.setattr(titles, "generate", named)


DIALOG = [
    {"role": "system", "content": "SECRET-SYSTEM"},
    {"role": "user", "content": "SECRET-DIALOG-1"},
]
REPLY = {**ANSWER, "dialog": DIALOG, "explanation": "Admin jobs lead."}


async def _upload(client, s, name="Bank", content=None, project=None, read=True):
    project = project or s.project
    done = await upload_dataset(
        client, s.session, project["id"], name=name, content=content or table(), filename="b.csv"
    )
    assert done.status_code in (200, 201), done.text
    if read and project is s.project:
        await read_names(client, s, done.json()["data"]["id"])
    return done.json()["data"]["latest_version"]["id"]


async def _seal(harness, client, s, version_id, name="Workspace"):
    ws = await workspace(client, s, name=name)
    base = f"{s.base}/{ws['id']}/data"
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
    return ws


def _url(s, path=""):
    return f"{PROJECTS}/{s.project['id']}/explore{path}"


async def _ask(client, s, session, question="q?", parent=None):
    body = {"question": question, **({"parent_step_id": parent} if parent else {})}
    return await client.post(
        _url(s, f"/sessions/{session['id']}/ask"), json=body, headers=s.headers
    )


def _frame(item: dict) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(base64.b64decode(item["table"])))


async def _looks(harness, ws) -> list:
    return [r for r in await records(harness, ws["id"]) if r.object_kind == "data.look"]


async def _session(client, s, versions=(), title=None):
    settings = client._transport.app.state.settings
    settings.explore_data_project_ids += f",{s.project['id']}"
    body = {"dataset_version_ids": list(versions), **({"title": title} if title else {})}
    made = await client.post(_url(s, "/sessions"), json=body, headers=s.headers)
    assert made.status_code == 201, made.text
    return made.json()["data"]


async def test_session_crud_and_validation(harness):
    _explorer(harness, [], REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        a, b = await _upload(client, s, "Aa"), await _upload(client, s, "Bb", table(seed=2))
        other = await create_project(client, s.session, name="Other")
        foreign = await _upload(client, s, "Foreign", project=other)
        empty = await _session(client, s)
        loaded = await _session(client, s, [a, b], "Mine")
        assert empty["title"] == "New analysis" and loaded["title"] == "Mine"
        assert empty["dataset_version_ids"] == [] and loaded["dataset_version_ids"] == [a, b]
        assert empty["step_count"] == 0 and "thread_count" not in empty
        assert empty["last_activity_at"] and empty["created_by"]
        step = (await _ask(client, s, loaded)).json()["data"]
        no_data = await _ask(client, s, empty)
        assert no_data.status_code == 409, no_data.text
        assert no_data.json()["error"]["code"] == "SESSION_HAS_NO_DATA"
        assert step["session_id"] == loaded["id"] and "thread_id" not in step
        listed = (await client.get(_url(s, "/sessions"))).json()["data"]
        assert [x["id"] for x in listed] == [loaded["id"], empty["id"]]
        assert listed[0]["step_count"] == 1
        got = (await client.get(_url(s, f"/sessions/{loaded['id']}"))).json()["data"]
        assert got["session"]["title"] == "Mine"  # an answer does not rename what a person named
        assert got["session"]["id"] == loaded["id"] and [x["id"] for x in got["steps"]] == [
            step["id"]
        ]
        changed = await client.patch(
            _url(s, f"/sessions/{loaded['id']}"),
            json={"title": "Jobs", "dataset_version_ids": [b]},
            headers=s.headers,
        )
        data = changed.json()["data"]
        assert data["title"] == "Jobs" and data["dataset_version_ids"] == [b]
        assert data["step_count"] == 1  # changing the data keeps the steps
        for ids in ([a] * 2, [a, b, a, b, a, b]):
            bad = await client.post(
                _url(s, "/sessions"), json={"dataset_version_ids": ids}, headers=s.headers
            )
            assert bad.status_code == 422, ids
        outside = await client.post(
            _url(s, "/sessions"), json={"dataset_version_ids": [foreign]}, headers=s.headers
        )
        assert outside.status_code == 404 and outside.json()["error"]["code"] == "NOT_FOUND"
        gone = await client.delete(_url(s, f"/sessions/{loaded['id']}"), headers=s.headers)
        assert gone.status_code == 204
        assert (await client.get(_url(s, f"/sessions/{loaded['id']}"))).status_code == 404
        listed = (await client.get(_url(s, "/sessions"))).json()["data"]
        assert [x["id"] for x in listed] == [empty["id"]]
    async with harness.factory() as db:
        left = await db.scalars(
            select(ProjectExploreStep).where(ProjectExploreStep.session_id == UUID(loaded["id"]))
        )
        assert list(left) == []


async def test_a_version_sealed_in_one_workspace_gives_its_exploration_rows_and_a_look(harness):
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        free = await _upload(client, s, "Free", table(200, seed=5))
        ws = await _seal(harness, client, s, version, "Sealing")
        before = len(await _looks(harness, ws))
        session = await _session(client, s, [version, free])
        answer = await _ask(client, s, session, "y by job?")
        looks = await _looks(harness, ws)
        # the preview is a look too, and hides the outcome
        alone = await _session(client, s, [version])
        path = _url(s, f"/sessions/{alone['id']}/data")
        item = (await client.get(path)).json()["data"][0]
        previewed = await _looks(harness, ws)
        # sealed a second time elsewhere, it is refused: which rows are kept aside is not one
        two = await _seal(harness, client, s, version, "Second lab")
        listed = (await client.get(_url(s, "/sources"))).json()["data"]
        shut = (await client.get(path)).json()["data"][0]
        then = [len(await _looks(harness, w)) for w in (ws, two)]
        refused = await _ask(client, s, alone)
        after = [len(await _looks(harness, w)) for w in (ws, two)]
    assert answer.status_code == 201, answer.text
    step = answer.json()["data"]
    sealed, plain = step["tables"]
    assert sealed["part"] == "exploration" and sealed["with_outcome"] is True
    assert sealed["rows_read"] < 1200 and plain["part"] == "all" and plain["with_outcome"] is False
    first, second = sent[0]["tables"]
    assert "y" in _frame(first).columns and len(_frame(first)) == sealed["rows_read"]
    assert len(_frame(second)) == 200
    assert step["part"] == "exploration" and step["with_outcome"] is True
    assert len(looks) == before + 1
    assert json.loads(looks[-1].payload["core"])["object"]["check"] == "explore_project"
    assert item["part"] == "exploration" and item["row_count"] < 1200
    assert next(c for c in item["columns"] if c["name"] == "y")["hidden"]
    assert all("y" not in row for row in item["preview"])
    assert len(previewed) == len(looks) + 1
    held = next(x for x in listed if x["version_id"] == version)
    assert {w["workspace_name"] for w in held["sealed_in"]} == {"Sealing", "Second lab"}
    assert shut["error"] == refused.json()["error"]["code"] == "SEALED_IN_SEVERAL"
    assert refused.status_code == 409
    assert "Sealing" in refused.text and "Second lab" in refused.text
    assert len(sent) == 1 and after == then


async def test_the_raw_file_of_a_sealed_intake_is_read_as_the_intake_is(harness):
    """Its exploration rows until the rows kept aside may be read, then every row; an answer made
    from every row before the seal is not sent again meanwhile."""
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        raw = await _upload(client, s)
        async with harness.factory() as db:
            intake = str(await db.scalar(
                select(DatasetVersion.id).where(DatasetVersion.parent_version_id == UUID(raw))
            ))  # fmt: skip
        sessions = [await _session(client, s, [v]) for v in (raw, intake)]
        early = [(await _ask(client, s, x)).json()["data"] for x in sessions]
        ws = await _seal(harness, client, s, intake)
        insights = [
            await client.post(
                _url(s, f"/sessions/{x['id']}/steps/{step['id']}/insight"), json={},
                headers=s.headers,
            )
            for x, step in zip(sessions, early, strict=True)
        ]  # fmt: skip
        sealed = [(await _ask(client, s, x)).json()["data"]["tables"][0] for x in sessions]
        (seal,) = [r for r in await records(harness, ws["id"]) if r.object_kind == "data.seal"]
        seal_id = json.loads(seal.payload["core"])["object"]["id"]
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            await append_record(
                db, UUID(ws["id"]), kind="explore.confirmation_opened", actor_kind="system",
                actor_user_id=None, payload={"summary": "", "seal_id": seal_id},
            )  # fmt: skip
        whole = [(await _ask(client, s, x)).json()["data"]["tables"][0] for x in sessions]
    assert [x["tables"][0]["part"] for x in early] == ["all", "all"]
    for answer in insights:
        assert answer.status_code == 422 and "kept aside" in answer.json()["message"]
    assert [(x["part"], x["rows_read"] < 1200) for x in sealed] == [("exploration", True)] * 2
    assert [(x["part"], x["rows_read"], x["with_outcome"]) for x in whole] == [
        ("all", 1200, True)
    ] * 2


async def test_an_unsealed_outcome_is_left_out_of_the_table(harness):
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        ws = await workspace(client, s, name="Checking")
        base = f"{s.base}/{ws['id']}/data"
        await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/checks",
                json={"dataset_version_id": version, "outcome": "y", "positive": "yes"},
                headers=s.headers,
            ),
        )
        session = await _session(client, s, [version])
        answer = await _ask(client, s, session)
    assert answer.status_code == 201, answer.text
    assert "y" not in _frame(sent[0]).columns and len(_frame(sent[0])) == 1200
    assert answer.json()["data"]["with_outcome"] is False


async def test_a_stranger_gets_404_on_every_route(harness):
    _explorer(harness, [], REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        session = await _session(client, s, [await _upload(client, s)])
    async with harness.client() as stranger:
        login_session = await login(harness, stranger, uid="nobody", email="nobody@example.com")
        headers = mutation_headers(login_session["csrf_token"])
        for path in ("/sources", "/sessions", f"/sessions/{session['id']}"):
            assert (await stranger.get(_url(s, path))).status_code == 404, path
        asked = await stranger.post(
            _url(s, f"/sessions/{session['id']}/ask"), json={"question": "q"}, headers=headers
        )
        assert asked.status_code == 404


async def test_numeric_verification_blocks_wrong_answer_and_keeps_evidence(harness):
    sent = []
    result = {**REPLY, "rows": [{"average": 20}], "columns": ["average"], "row_count": 1}
    _explorer(harness, sent, result)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s, content=b"value_usd\n10\n20\n30\n")
        session = await _session(client, s, [version])
        correct = await _ask(client, s, session, "What is the average value_usd?")
        assert correct.status_code == 201, correct.text
        item = correct.json()["data"]
        assert item["rows"] == [{"average": 20}]
        assert item["verification"]["status"] == "unverified"
        assert any(
            c["status"] == "pass" and c["code"] == "output" for c in item["verification"]["checks"]
        )
        assert item["provenance"]["used_sources"] is None
        assert sent[-1]["question"] == "What is the average value_usd?"
        result["rows"] = [{"average": 10}]
        wrong = await _ask(client, s, session, "What is the average value_usd?")
        assert wrong.status_code == 201, wrong.text
        assert wrong.json()["data"]["outcome"] == "insufficient_evidence"
        assert wrong.json()["data"]["rows"] == []
        history = await client.get(_url(s, f"/sessions/{session['id']}"))
        assert history.json()["data"]["steps"][-1]["verification"]["status"] == "blocked"
