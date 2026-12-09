"""Project Explore: Data Formulator over the dataset versions of the project's library, outside
every Workspace. Sources, threads, one or two versions, follow-ups, branches, and the seal."""

import base64
import io
import json
from uuid import UUID

import pandas as pd
from sqlalchemy import select

from management.datasets.models import DatasetVersion
from management.explore.models import ProjectExploreStep
from tests.helpers.datasets import upload_dataset
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project
from tests.integration.workspace.helpers import records, study, workspace
from tests.integration.workspace.test_workspace_eda import table
from tests.integration.workspace.test_workspace_eda_gate import _job
from tests.integration.workspace.test_workspace_formulator import (
    ANSWER,
    KEY,
    _explorer,
    _model,  # noqa: F401 - the autouse fixture
)

DIALOG = [
    {"role": "system", "content": "SECRET-SYSTEM"},
    {"role": "user", "content": "SECRET-DIALOG-1"},
]
REPLY = {**ANSWER, "dialog": DIALOG, "explanation": "Admin jobs lead."}


async def _upload(client, s, name="Bank", content=None, project=None):
    project = project or s.project
    done = await upload_dataset(
        client, s.session, project["id"], name=name, content=content or table(), filename="b.csv"
    )
    assert done.status_code in (200, 201), done.text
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


async def _thread(client, s, versions, title=None):
    body = {"dataset_version_ids": versions, **({"title": title} if title else {})}
    made = await client.post(_url(s, "/threads"), json=body, headers=s.headers)
    assert made.status_code == 201, made.text
    return made.json()["data"]


async def _ask(client, s, thread, question="q?", parent=None):
    body = {"question": question, **({"parent_step_id": parent} if parent else {})}
    return await client.post(_url(s, f"/threads/{thread['id']}/ask"), json=body, headers=s.headers)


def _frame(item: dict) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(base64.b64decode(item["table"])))


async def _looks(harness, ws) -> list:
    return [r for r in await records(harness, ws["id"]) if r.object_kind == "data.look"]


async def test_sources_readable_missing_and_sealed_in(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        free = await _upload(client, s, "Free")
        sealed = await _upload(client, s, "Sealed", table(seed=3))
        gone = await _upload(client, s, "Gone", table(seed=4))
        ws = await _seal(harness, client, s, sealed, "Sealing")
        async with harness.factory() as db:
            key = (await db.get(DatasetVersion, UUID(gone))).storage_key
        await harness.app.state.file_store.delete(key)
        listed = await client.get(_url(s, "/sources"))
    assert listed.status_code == 200, listed.text
    by = {x["version_id"]: x for x in listed.json()["data"]}
    assert by[free]["readable"] is True and by[free]["reason"] is None
    assert by[free]["sealed_in"] == [] and by[free]["rows"] == 1200 and by[free]["columns"] == 9
    assert by[free]["dataset_name"] == "Free" and by[free]["source_kind"] == "raw"
    assert by[sealed]["sealed_in"] == [{"workspace_id": ws["id"], "workspace_name": "Sealing"}]
    assert by[gone]["readable"] is False and by[gone]["reason"] == "DATASET_FILE_MISSING"


async def test_thread_crud_and_validation(harness):
    _explorer(harness, [], REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        a, b = await _upload(client, s, "Aa"), await _upload(client, s, "Bb", table(seed=2))
        other = await create_project(client, s.session, name="Other")
        foreign = await _upload(client, s, "Foreign", project=other)
        first = await _thread(client, s, [a])
        second = await _thread(client, s, [a, b], "Mine")
        assert first["title"] == "Thread 1" and second["title"] == "Mine"
        assert first["dataset_version_ids"] == [a] and second["dataset_version_ids"] == [a, b]
        assert first["step_count"] == 0 and first["last_step_at"] is None
        await _ask(client, s, first)
        listed = (await client.get(_url(s, "/threads"))).json()["data"]
        assert [t["id"] for t in listed] == [second["id"], first["id"]]
        assert listed[1]["step_count"] == 1 and listed[1]["last_step_at"]
        got = (await client.get(_url(s, f"/threads/{first['id']}"))).json()["data"]
        assert got["thread"]["id"] == first["id"] and len(got["steps"]) == 1
        changed = await client.patch(
            _url(s, f"/threads/{first['id']}"),
            json={"title": "Jobs", "dataset_version_ids": [b, a]},
            headers=s.headers,
        )
        assert changed.json()["data"]["title"] == "Jobs"
        assert changed.json()["data"]["dataset_version_ids"] == [b, a]
        for ids in ([], [a] * 2, [a, b, a, b, a, b]):
            bad = await client.post(
                _url(s, "/threads"), json={"dataset_version_ids": ids}, headers=s.headers
            )
            assert bad.status_code == 422, ids
        too_many = [await _upload(client, s, f"D{i}", table(seed=10 + i)) for i in range(5)]
        six = await client.post(
            _url(s, "/threads"), json={"dataset_version_ids": [*too_many, a]}, headers=s.headers
        )
        assert six.status_code == 422
        outside = await client.post(
            _url(s, "/threads"), json={"dataset_version_ids": [foreign]}, headers=s.headers
        )
        assert outside.status_code == 404 and outside.json()["error"]["code"] == "NOT_FOUND"
        gone = await client.delete(_url(s, f"/threads/{first['id']}"), headers=s.headers)
        assert gone.status_code == 204
        again = await client.get(_url(s, f"/threads/{first['id']}"))
        assert again.status_code == 404
        listed = (await client.get(_url(s, "/threads"))).json()["data"]
        assert [t["id"] for t in listed] == [second["id"]]
    async with harness.factory() as db:
        left = await db.scalars(
            select(ProjectExploreStep).where(ProjectExploreStep.thread_id == UUID(first["id"]))
        )
        assert list(left) == []


async def test_ask_one_version_reads_every_row_with_no_look(harness):
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s, "Bank")
        thread = await _thread(client, s, [version])
        answer = await _ask(client, s, thread, "jobs?")
    assert answer.status_code == 201, answer.text
    step = answer.json()["data"]
    assert step["status"] == "ok" and step["rows"] == ANSWER["rows"]
    assert step["explanation"] == "Admin jobs lead." and step["rows_hidden"] is False
    assert step["part"] == "all" and step["with_outcome"] is False and step["rows_read"] == 1200
    assert step["tables"] == [
        {
            "dataset_version_id": version,
            "name": "bank",
            "part": "all",
            "rows_read": 1200,
            "with_outcome": False,
        }
    ]
    assert len(_frame(sent[0])) == 1200 and "y" in _frame(sent[0]).columns
    assert sent[0]["table_name"] == "bank" and "tables" not in sent[0]
    assert "dialog" not in step and "SECRET" not in answer.text and KEY not in answer.text


async def test_ask_two_versions_passes_two_named_tables(harness):
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        a = await _upload(client, s, "Bank")
        b = await _upload(client, s, "Bank 2", table(300, seed=2))
        thread = await _thread(client, s, [a, b])
        answer = await _ask(client, s, thread, "compare")
    assert answer.status_code == 201, answer.text
    step = answer.json()["data"]
    assert [t["name"] for t in step["tables"]] == ["bank", "bank_2"]
    assert [t["rows_read"] for t in step["tables"]] == [1200, 300]
    assert step["rows_read"] == 1500
    body = sent[0]
    assert "table" not in body and [t["name"] for t in body["tables"]] == ["bank", "bank_2"]
    assert [len(_frame(t)) for t in body["tables"]] == [1200, 300]


async def test_follow_up_sends_the_parents_dialog_and_branches_share_a_parent(harness):
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        thread = await _thread(client, s, [await _upload(client, s)])
        root = (await _ask(client, s, thread, "root")).json()["data"]
        a = await _ask(client, s, thread, "a", root["id"])
        b = await _ask(client, s, thread, "b", root["id"])
        got = (await client.get(_url(s, f"/threads/{thread['id']}"))).json()["data"]
        missing = await _ask(client, s, thread, "x", "00000000-0000-0000-0000-000000000000")
    assert "dialog" not in sent[0]
    assert sent[1]["dialog"] == DIALOG and sent[1]["data_sample"] == ANSWER["rows"]
    assert sent[1]["question"] == "a" and sent[1]["lease"] == KEY
    assert a.json()["data"]["parent_step_id"] == b.json()["data"]["parent_step_id"] == root["id"]
    assert [x["question"] for x in got["steps"]] == ["root", "a", "b"]
    assert "SECRET" not in json.dumps(got) and "dialog" not in json.dumps(got)
    assert missing.status_code == 404


async def test_an_error_step_cannot_be_followed_up(harness):
    _explorer(harness, [], {"status": "error", "message": f"401 for key {KEY}"})
    async with harness.client() as client:
        s = await study(harness, client)
        thread = await _thread(client, s, [await _upload(client, s)])
        failed = await _ask(client, s, thread)
        follow = await _ask(client, s, thread, "more", failed.json()["data"]["id"])
    step = failed.json()["data"]
    assert failed.status_code == 201 and step["status"] == "error" and KEY not in failed.text
    assert follow.status_code == 409 and follow.json()["error"]["code"] == "PARENT_NOT_ANSWERED"


async def test_a_pass_through_answer_hides_its_rows(harness):
    echo = {
        "status": "ok",
        "rows": [{"age": 1}],
        "row_count": 1200,
        "columns": ["age", "job"],
        "explanation": "Rows read aloud.",
        "dialog": DIALOG,
    }
    _explorer(harness, [], echo)
    async with harness.client() as client:
        s = await study(harness, client)
        thread = await _thread(client, s, [await _upload(client, s)])
        answer = await _ask(client, s, thread)
        got = (await client.get(_url(s, f"/threads/{thread['id']}"))).json()["data"]
    step = answer.json()["data"]
    assert step["rows"] == [] and step["rows_hidden"] is True and step["explanation"] is None
    assert got["steps"][0]["rows_hidden"] is True and "Rows read aloud" not in answer.text


async def test_a_version_sealed_in_one_workspace_gives_its_exploration_rows_and_a_look(harness):
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        free = await _upload(client, s, "Free", table(200, seed=5))
        ws = await _seal(harness, client, s, version, "Sealing")
        before = len(await _looks(harness, ws))
        thread = await _thread(client, s, [version, free])
        answer = await _ask(client, s, thread, "y by job?")
        looks = await _looks(harness, ws)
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
        thread = await _thread(client, s, [version])
        answer = await _ask(client, s, thread)
    assert answer.status_code == 201, answer.text
    assert "y" not in _frame(sent[0]).columns and len(_frame(sent[0])) == 1200
    assert answer.json()["data"]["with_outcome"] is False


async def test_a_version_sealed_in_two_workspaces_is_refused(harness):
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        one = await _seal(harness, client, s, version, "First lab")
        two = await _seal(harness, client, s, version, "Second lab")
        listed = (await client.get(_url(s, "/sources"))).json()["data"]
        thread = await _thread(client, s, [version])
        answer = await _ask(client, s, thread)
        looks = [len(await _looks(harness, w)) for w in (one, two)]
    held = next(x for x in listed if x["version_id"] == version)
    assert {w["workspace_name"] for w in held["sealed_in"]} == {"First lab", "Second lab"}
    assert answer.status_code == 409 and answer.json()["error"]["code"] == "SEALED_IN_SEVERAL"
    assert "First lab" in answer.text and "Second lab" in answer.text
    assert sent == [] and looks == [
        len([r for r in await records(harness, w["id"]) if r.object_kind == "data.look"])
        for w in (one, two)
    ]


async def test_a_missing_file_and_another_projects_thread(harness):
    _explorer(harness, [], REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        thread = await _thread(client, s, [version])
        other = await create_project(client, s.session, name="Other")
        foreign = await client.get(f"{PROJECTS}/{other['id']}/explore/threads/{thread['id']}")
        foreign_ask = await client.post(
            f"{PROJECTS}/{other['id']}/explore/threads/{thread['id']}/ask",
            json={"question": "q"},
            headers=s.headers,
        )
        async with harness.factory() as db:
            key = (await db.get(DatasetVersion, UUID(version))).storage_key
        await harness.app.state.file_store.delete(key)
        gone = await _ask(client, s, thread)
        harness.app.state.settings.explorer_url = ""
        off = await _ask(client, s, thread)
    assert foreign.status_code == foreign_ask.status_code == 404
    assert gone.status_code == 409 and gone.json()["error"]["code"] == "DATASET_FILE_MISSING"
    assert off.status_code == 503 and off.json()["error"]["code"] == "FORMULATOR_OFF"


async def test_a_stranger_gets_404_on_every_route(harness):
    _explorer(harness, [], REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        thread = await _thread(client, s, [await _upload(client, s)])
    async with harness.client() as stranger:
        session = await login(harness, stranger, uid="nobody", email="nobody@example.com")
        headers = mutation_headers(session["csrf_token"])
        for path in ("/sources", "/threads", f"/threads/{thread['id']}"):
            assert (await stranger.get(_url(s, path))).status_code == 404, path
        asked = await stranger.post(
            _url(s, f"/threads/{thread['id']}/ask"), json={"question": "q"}, headers=headers
        )
        assert asked.status_code in (403, 404)
