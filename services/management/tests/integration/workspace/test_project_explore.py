"""Project Explore: Data Formulator over the dataset versions of the project's library, outside
every Workspace. Sources, sessions, one or two versions, follow-ups, branches, and the seal."""

import asyncio
import base64
import io
import json
from uuid import UUID, uuid4

import httpx
import pandas as pd
import pytest
from sqlalchemy import select

from management.datasets.models import DatasetVersion
from management.explore import explanations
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
from tests.integration.workspace.test_workspace_run_contract import _done, _fresh, _runs


@pytest.fixture(autouse=True)
async def _explanations_written(harness):
    """An answer's explanation is written in the background: it ends before the database."""
    yield
    await asyncio.gather(*explanations.running.values(), return_exceptions=True)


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


async def test_data_reference_selection_is_passed_to_formulator_and_revalidated(
    harness, monkeypatch
):
    from management.explore import reference_documents

    document_id = uuid4()
    snapshot = [{"project_file_id": str(document_id), "sha256": "hash", "pipeline_version": "v1"}]
    seen = []

    async def retrieve(_state, _db, _project, ids, _question):
        seen.append(ids)
        return (snapshot, '[{"content":"age means years"}]', []) if ids else ([], "", [])

    monkeypatch.setattr(reference_documents, "retrieve", retrieve)
    harness.app.state.settings.explorer_url = "http://explorer.test"
    requests = []

    async def explorer(request):
        if request.url.path == "/explore":
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=REPLY)
        return httpx.Response(500)

    harness.app.state.explorer_transport = httpx.MockTransport(explorer)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        session = await _session(client, s, [version])
        path = _url(s, f"/sessions/{session['id']}/ask")
        response = await client.post(
            path,
            headers=s.headers,
            json={
                "question": "Show job counts",
                "scope": "data",
                "reference_document_ids": [str(document_id)],
            },
        )
        assert response.status_code == 201, response.text
        item = response.json()["data"]
        assert item["reference_documents"] == snapshot
        assert "age means years" in requests[0]["question"]
        followup = await client.post(
            path,
            headers=s.headers,
            json={
                "question": "Show another summary",
                "scope": "data",
                "parent_step_id": item["id"],
            },
        )
        assert followup.status_code == 409
        assert followup.json()["error"]["code"] == "SOURCE_CHANGED"
        assert seen == [[document_id], []]


async def test_detailed_explanation_background_and_rewrite(harness):
    gate = asyncio.Event()
    requests = []
    fail = False
    detail = {
        "language": "en",
        "result": "result",
        "method": [],
        "why": "why",
        "meaning": "meaning",
        "caveats": [],
    }
    harness.app.state.settings.explorer_url = "http://explorer.test"

    async def explorer(request):
        nonlocal fail
        if request.url.path == "/explore":
            return httpx.Response(200, json=REPLY)
        requests.append(json.loads(request.content))
        await gate.wait()
        return httpx.Response(500 if fail else 200, json={"explanation_detail": detail})

    harness.app.state.explorer_transport = httpx.MockTransport(explorer)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        session = await _session(client, s, [version])
        answer = (await _ask(client, s, session)).json()["data"]
        assert answer["explanation_status"] == "pending"
        path = _url(s, f"/sessions/{session['id']}/steps/{answer['id']}")
        conflict = await client.post(path + "/explain", headers=s.headers)
        assert (
            conflict.status_code == 409
            and conflict.json()["error"]["code"] == "EXPLANATION_RUNNING"
        )
        task = explanations.running[UUID(answer["id"])]
        gate.set()
        await task
        ready = (await client.get(path)).json()["data"]
        assert ready["explanation_status"] == "ready" and ready["explanation_detail"] == detail
        assert requests[0]["facts"]["rows_read"] == 1200
        assert requests[0]["rows"] == answer["rows"]
        fail = True
        rewritten = await client.post(path + "/explain", headers=s.headers)
        assert (
            rewritten.status_code == 202
            and rewritten.json()["data"]["explanation_status"] == "pending"
        )
        await explanations.running[UUID(answer["id"])]
        failed = (await client.get(path)).json()["data"]
        assert failed["explanation_status"] == "failed" and failed["rows"] == answer["rows"]


def test_explanation_facts_use_only_saved_result_and_table_metadata():
    from types import SimpleNamespace

    from management.explore.explanations import payload

    step = SimpleNamespace(
        question="Why?",
        code="x",
        refined_goal={},
        rows=[{"x": 2}],
        row_count=1,
        columns=["x"],
        rows_read=8,
        part="exploration",
        tables=[{"name": "data", "rows_read": 8, "hidden_columns": ["outcome"]}],
    )
    model = SimpleNamespace(base_url="http://gateway", api_key="secret", model="model")
    request = payload(step, model)
    assert request["facts"] == {
        "rows_read": 8,
        "part": "exploration",
        "hidden_columns": ["outcome"],
        "tables": [{"name": "data", "rows": 8}],
    }
    assert request["rows"] == [{"x": 2}]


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
        assert step["session_id"] == loaded["id"] and "thread_id" not in step
        listed = (await client.get(_url(s, "/sessions"))).json()["data"]
        assert [x["id"] for x in listed] == [loaded["id"], empty["id"]]
        assert listed[0]["step_count"] == 1
        got = (await client.get(_url(s, f"/sessions/{loaded['id']}"))).json()["data"]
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
        for path in ("/threads", "/threads/x", f"/sessions/{empty['id']}/threads"):
            assert (await client.get(_url(s, path))).status_code in (404, 405), path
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


async def test_an_empty_session_cannot_be_asked_until_data_is_loaded(harness):
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        session = await _session(client, s)
        refused = await _ask(client, s, session)
        await client.patch(
            _url(s, f"/sessions/{session['id']}"),
            json={"dataset_version_ids": [version]},
            headers=s.headers,
        )
        asked = await _ask(client, s, session)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "SESSION_HAS_NO_DATA"
    assert asked.status_code == 201 and len(sent) == 1


async def test_a_session_asks_over_its_current_data_and_keeps_what_each_step_read(harness):
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        a = await _upload(client, s, "Bank")
        b = await _upload(client, s, "Bank 2", table(300, seed=2))
        session = await _session(client, s, [a, b])
        first = await _ask(client, s, session, "q1")
        c = await _upload(client, s, "Later", table(100, seed=3))
        await client.patch(
            _url(s, f"/sessions/{session['id']}"),
            json={"dataset_version_ids": [c]},
            headers=s.headers,
        )
        second = await _ask(client, s, session, "q2")
        got = (await client.get(_url(s, f"/sessions/{session['id']}"))).json()["data"]
    assert [x.status_code for x in (first, second)] == [201, 201]
    assert [t["dataset_version_id"] for t in first.json()["data"]["tables"]] == [a, b]
    assert [t["dataset_version_id"] for t in second.json()["data"]["tables"]] == [c]
    assert [len(sent[0]["tables"]), "tables" in sent[1]] == [2, False]
    assert [x["question"] for x in got["steps"]] == ["q1", "q2"]
    assert [x["tables"][0]["dataset_version_id"] for x in got["steps"]] == [a, c]


async def test_a_parent_step_of_another_session_is_not_found(harness):
    _explorer(harness, [], REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        one, two = await _session(client, s, [version]), await _session(client, s, [version])
        step = (await _ask(client, s, one)).json()["data"]
        across = await _ask(client, s, two, "x", step["id"])
    assert across.status_code == 404 and across.json()["error"]["code"] == "NOT_FOUND"


async def test_ask_one_version_reads_every_row_with_no_look(harness):
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s, "Bank")
        session = await _session(client, s, [version])
        answer = await _ask(client, s, session, "jobs?")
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
        session = await _session(client, s, [a, b])
        answer = await _ask(client, s, session, "compare")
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
        session = await _session(client, s, [await _upload(client, s)])
        root = (await _ask(client, s, session, "root")).json()["data"]
        a = await _ask(client, s, session, "a", root["id"])
        b = await _ask(client, s, session, "b", root["id"])
        got = (await client.get(_url(s, f"/sessions/{session['id']}"))).json()["data"]
        missing = await _ask(client, s, session, "x", "00000000-0000-0000-0000-000000000000")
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
        session = await _session(client, s, [await _upload(client, s)])
        failed = await _ask(client, s, session)
        follow = await _ask(client, s, session, "more", failed.json()["data"]["id"])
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
        session = await _session(client, s, [await _upload(client, s)])
        answer = await _ask(client, s, session)
        got = (await client.get(_url(s, f"/sessions/{session['id']}"))).json()["data"]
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
        session = await _session(client, s, [version, free])
        answer = await _ask(client, s, session, "y by job?")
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


@pytest.mark.parametrize("archived,second_sealed", [(False, False), (True, False), (False, True)])
async def test_explore_reads_the_seal_owner_with_concurrent_runs(harness, archived, second_sealed):
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s, ws, _, version = await _fresh(harness, client)
        runs = []
        for sealed in (True, second_sealed):
            body = {
                "title": "Explore ownership",
                "inputs": [{"dataset_version_id": version}],
                "aim": "predict_or_test" if sealed else "explore",
            }
            if sealed:
                body.update(outcome="y", split={"method": "tail_by_order", "fraction": 0.2})
            response = await client.post(_runs(s, ws), json=body, headers=s.headers)
            assert response.status_code == 201, response.text
            runs.append(response.json()["data"])
            await _done(harness)
        if archived:
            stopped = await client.post(
                f"{_runs(s, ws)}/{runs[0]['id']}/finish",
                json={"status": "stopped", "reason": "Keep sealed evidence"},
                headers=s.headers,
            )
            assert stopped.status_code == 200, stopped.text

        before = await records(harness, ws["id"])
        session = await _session(client, s, [version])
        response = await client.get(_url(s, f"/sessions/{session['id']}/data"))
        assert response.status_code == 200, response.text
        (preview,) = response.json()["data"]
        answer = await _ask(client, s, session, "Show city counts")
        after = await records(harness, ws["id"])
        added = [row for row in after if row.seq > max(row.seq for row in before)]

        if second_sealed:
            assert preview["error"] == "SEALED_IN_SEVERAL"
            assert "multiple runs" in preview["error_message"]
            assert answer.status_code == 409, answer.text
            assert answer.json()["error"]["code"] == "SEALED_IN_SEVERAL"
            assert not sent and not added
            return

        assert not preview.get("error"), preview
        assert preview["part"] == "exploration"
        assert 0 < preview["row_count"] < 400
        assert all("y" not in row for row in preview["preview"])
        assert answer.status_code == 201, answer.text
        (read,) = answer.json()["data"]["tables"]
        assert read["part"] == "exploration" and read["rows_read"] == preview["row_count"]
        assert len(_frame(sent[0]["tables"][0])) == preview["row_count"]
        if archived:
            assert not added
        else:
            looks = [row for row in added if row.object_kind == "data.look"]
            assert len(looks) == 2
            assert all(row.run_id == runs[0]["id"] for row in added)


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


async def test_a_version_sealed_in_two_workspaces_is_refused(harness):
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        one = await _seal(harness, client, s, version, "First lab")
        two = await _seal(harness, client, s, version, "Second lab")
        listed = (await client.get(_url(s, "/sources"))).json()["data"]
        session = await _session(client, s, [version])
        answer = await _ask(client, s, session)
        looks = [len(await _looks(harness, w)) for w in (one, two)]
    held = next(x for x in listed if x["version_id"] == version)
    assert {w["workspace_name"] for w in held["sealed_in"]} == {"First lab", "Second lab"}
    assert answer.status_code == 409 and answer.json()["error"]["code"] == "SEALED_IN_SEVERAL"
    assert "First lab" in answer.text and "Second lab" in answer.text
    assert sent == [] and looks == [
        len([r for r in await records(harness, w["id"]) if r.object_kind == "data.look"])
        for w in (one, two)
    ]


async def test_a_missing_file_and_another_projects_session(harness):
    _explorer(harness, [], REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        session = await _session(client, s, [version])
        other = await create_project(client, s.session, name="Other")
        foreign = await client.get(f"{PROJECTS}/{other['id']}/explore/sessions/{session['id']}")
        foreign_ask = await client.post(
            f"{PROJECTS}/{other['id']}/explore/sessions/{session['id']}/ask",
            json={"question": "q"},
            headers=s.headers,
        )
        async with harness.factory() as db:
            key = (await db.get(DatasetVersion, UUID(version))).storage_key
        await harness.app.state.file_store.delete(key)
        gone = await _ask(client, s, session)
        preview = (await client.get(_url(s, f"/sessions/{session['id']}/data"))).json()["data"]
        assert preview[0]["error"] == "DATASET_FILE_MISSING"
        harness.app.state.settings.explorer_url = ""
        off = await _ask(client, s, session)
    assert foreign.status_code == foreign_ask.status_code == 404
    assert gone.status_code == 409 and gone.json()["error"]["code"] == "DATASET_FILE_MISSING"
    assert off.status_code == 503 and off.json()["error"]["code"] == "FORMULATOR_OFF"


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


async def test_timing_title_and_preview(harness):
    _explorer(harness, [], REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        session = await _session(client, s, [version])
        preview = (await client.get(_url(s, f"/sessions/{session['id']}/data"))).json()["data"][0]
        assert preview["part"] == "all" and preview["row_count"] == 1200
        assert len(preview["preview"]) == 50 and preview["columns"]
        answer = await _ask(client, s, session, "What are the jobs?")
        step = answer.json()["data"]
        assert step["started_at"] and step["duration_ms"] >= 0
        got = (await client.get(_url(s, f"/sessions/{session['id']}"))).json()["data"]
        assert got["session"]["title"] in ("Bank", "What are the jobs")
        named = await _session(client, s, [version], "My title")
        await _ask(client, s, named, "Another question")
        got = (await client.get(_url(s, f"/sessions/{named['id']}"))).json()["data"]
        assert got["session"]["title"] == "My title"


async def test_cancel_running_ask(harness):
    entered = asyncio.Event()

    async def block(request):
        entered.set()
        await asyncio.Event().wait()
        return httpx.Response(200, json=REPLY)

    harness.app.state.settings.explorer_url = "http://explorer.test"
    harness.app.state.explorer_transport = httpx.MockTransport(block)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        session = await _session(client, s, [version])
        rid = str(uuid4())
        path = _url(s, f"/sessions/{session['id']}/ask")
        ask = asyncio.create_task(
            client.post(path, json={"question": "q", "request_id": rid}, headers=s.headers)
        )
        await asyncio.wait_for(entered.wait(), 10)
        cancelled = await client.post(f"{path}/{rid}/cancel", headers=s.headers)
        answer = await ask
        assert cancelled.status_code == 202 and cancelled.json()["data"] == {"cancelled": True}
        assert answer.status_code == 409 and answer.json()["error"]["code"] == "ASK_CANCELLED"
        assert (await client.get(_url(s, f"/sessions/{session['id']}"))).json()["data"][
            "steps"
        ] == []
        missing = await client.post(f"{path}/{rid}/cancel", headers=s.headers)
        assert missing.status_code == 404 and missing.json()["error"]["code"] == "ASK_NOT_RUNNING"


async def test_streamed_data_ask_reports_only_observed_work_and_sources(harness):
    _explorer(harness, [], REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        session = await _session(client, s, [version])
        response = await client.post(
            _url(s, f"/sessions/{session['id']}/ask/stream"),
            json={"question": "What are the jobs?"},
            headers=s.headers,
        )
        assert response.status_code == 200
        frames = [frame.splitlines() for frame in response.text.strip().split("\n\n")]
        events = [(frame[0].removeprefix("event: "), json.loads(frame[1][6:])) for frame in frames]
        progress = [event for name, event in events if name == "progress"]
        assert [event["type"] for event in progress] == [
            "route",
            "retrieve",
            "synthesize",
            "code",
            "summary",
        ]
        assert progress[1]["sources"] == [{"id": version, "label": "Bank", "kind": "dataset"}]
        assert events[-1][0] == "result" and events[-1][1]["status"] == "ok"
        assert events[-1][1]["progress"] == progress[:-1]


async def test_preview_sealed_and_multiple_seals(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        ws = await _seal(harness, client, s, version)
        session = await _session(client, s, [version])
        before = len(await _looks(harness, ws))
        path = _url(s, f"/sessions/{session['id']}/data")
        item = (await client.get(path)).json()["data"][0]
        assert item["part"] == "exploration" and item["row_count"] < 1200
        assert next(c for c in item["columns"] if c["name"] == "y")["hidden"]
        assert all("y" not in row for row in item["preview"])
        assert len(await _looks(harness, ws)) == before + 1
        await _seal(harness, client, s, version, "Second")
        assert (await client.get(path)).json()["data"][0]["error"] == "SEALED_IN_SEVERAL"


async def test_package_sources_preview_ask_missing_and_seal(harness, monkeypatch):
    from management.datasets.models import DatasetVersionResource
    from management.explore import service

    sent = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s)
        async with harness.app.state.session_factory() as db:
            original = await db.get(DatasetVersion, UUID(version))
            dataset_id = original.dataset_id
        url = f"{PROJECTS}/{s.project['id']}/datasets/{dataset_id}/versions/package"
        uploaded = await client.post(
            url,
            files=[
                ("files", ("one.csv", b"id,x\n1,2\n", "text/csv")),
                ("files", ("two.csv", b"id,y\n1,3\n", "text/csv")),
                ("files", ("notes.txt", b"notes", "text/plain")),
            ],
            headers=s.headers,
        )
        assert uploaded.status_code == 201, uploaded.text
        package = uploaded.json()["data"]["id"]
        ws = await workspace(client, s)
        data_base = f"{s.base}/{ws['id']}/data"
        schema = await client.get(f"{data_base}/schema", params={"dataset_version_id": package})
        assert (
            schema.status_code == 409
            and schema.json()["error"]["code"] == "PACKAGE_RESOURCE_REQUIRED"
        )
        checks = await client.post(
            f"{data_base}/checks", json={"dataset_version_id": package}, headers=s.headers
        )
        assert (
            checks.status_code == 409
            and checks.json()["error"]["code"] == "PACKAGE_RESOURCE_REQUIRED"
        )
        confirmed = await client.patch(
            f"{PROJECTS}/{s.project['id']}/datasets/{dataset_id}/versions/{package}/package",
            headers=s.headers,
            json={"resources": [{"name": "one", "role": "primary"}]},
        )
        assert confirmed.status_code == 200, confirmed.text
        sources = (await client.get(_url(s, "/sources"))).json()["data"]
        source = next(item for item in sources if item["version_id"] == package)
        assert source["layout"] == "package" and source["resource_count"] == 3
        assert source["readable"] is True
        assert [(r["name"], r["row_count"]) for r in source["resources"]] == [
            ("one", 1),
            ("two", 1),
            ("notes", None),
        ]
        session = await _session(client, s, [package])
        data_url = _url(s, f"/sessions/{session['id']}/data")
        data = (await client.get(data_url)).json()["data"]
        assert [item["table"] for item in data] == ["one", "two"]
        assert [item["preview"] for item in data] == [[{"id": 1, "x": 2}], [{"id": 1, "y": 3}]]
        answer = await _ask(client, s, session)
        assert answer.status_code == 201, answer.text
        assert [item["name"] for item in sent[0]["tables"]] == ["one", "two"]
        async with harness.app.state.session_factory() as db:
            resource = await db.scalar(
                select(DatasetVersionResource).where(
                    DatasetVersionResource.version_id == UUID(package),
                    DatasetVersionResource.name == "two",
                )
            )
            await harness.app.state.file_store.delete(resource.storage_key)
        source = next(
            item
            for item in (await client.get(_url(s, "/sources"))).json()["data"]
            if item["version_id"] == package
        )
        assert source["readable"] is False and source["reason"] == "DATASET_FILE_MISSING"

        real_resources = service.package_resources

        async def many_resources(db, version_id):
            resources = await real_resources(db, version_id)
            return resources[:1] * 11

        monkeypatch.setattr(service, "package_resources", many_resources)
        too_many = await client.get(data_url)
        assert too_many.status_code == 409 and too_many.json()["error"]["code"] == "TOO_MANY_TABLES"
        too_many_ask = await _ask(client, s, session)
        assert (
            too_many_ask.status_code == 409
            and too_many_ask.json()["error"]["code"] == "TOO_MANY_TABLES"
        )
        monkeypatch.setattr(service, "package_resources", real_resources)

        async def sealed(*args):
            return {package: service.Holding(sealed={uuid4(): "Workspace"})}

        monkeypatch.setattr(service, "holdings", sealed)
        refusal = await client.get(data_url)
        assert (
            refusal.status_code == 409
            and refusal.json()["error"]["code"] == "PACKAGE_SEALED_UNSUPPORTED"
        )


async def test_title_lifecycle_and_regeneration(harness, monkeypatch):
    from management.explore import titles

    async def generated(state, question, names):
        return "Tỉ lệ đăng ký theo nghề nghiệp"

    monkeypatch.setattr(titles, "generate", generated)
    _explorer(harness, [], REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        a = await _upload(client, s, "Bank")
        session = await _session(client, s, [a])
        url = _url(s, f"/sessions/{session['id']}")
        assert session["title"] == "Bank" and session["title_source"] == "data"
        assert session["dataset_names"] == ["Bank"] and session["first_question"] is None
        asked = await _ask(client, s, session, "Tỉ lệ đăng ký theo nghề nghiệp?")
        assert asked.json()["data"]["status"] == "ok", asked.json()
        for _ in range(100):
            item = (await client.get(url)).json()["data"]["session"]
            if item["title_source"] == "auto":
                break
            await asyncio.sleep(0.01)
        assert item["title"] == "Tỉ lệ đăng ký theo nghề nghiệp"
        assert item["first_question"] == "Tỉ lệ đăng ký theo nghề nghiệp?"
        changed = await client.patch(url, json={"title": "My title"}, headers=s.headers)
        assert changed.json()["data"]["title_source"] == "user"
        refused = await client.post(url + "/title/regenerate", headers=s.headers)
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "TITLE_IS_USER"
        reset = await client.patch(url, json={"title": ""}, headers=s.headers)
        assert reset.json()["data"]["title_source"] == "data"
        accepted = await client.post(url + "/title/regenerate", headers=s.headers)
        assert accepted.status_code == 202


async def test_collection_selection_is_persisted_and_only_selected_table_is_sent(harness):
    sent = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        created = await upload_dataset(client, s.session, s.project["id"])
        dataset = created.json()["data"]["id"]
        base = f"{PROJECTS}/{s.project['id']}/datasets/{dataset}/versions"
        package = await client.post(
            base + "/package",
            headers=s.headers,
            files=[("files", ("first.csv", table(100))), ("files", ("second.csv", table(200)))],
        )
        assert package.status_code == 201, package.text
        version = package.json()["data"]["id"]
        harness.app.state.settings.explore_data_project_ids += f",{s.project['id']}"
        session = await client.post(
            _url(s, "/sessions"),
            headers=s.headers,
            json={"dataset_version_ids": [version], "dataset_resources": {version: ["second"]}},
        )
        assert session.status_code == 201, session.text
        data = session.json()["data"]
        assert data["dataset_resources"] == {version: ["second"]}
        asked = await _ask(client, s, data, "Summarize this table")
        assert asked.status_code == 201, asked.text
        assert sent[0]["table_name"] == "second" and "tables" not in sent[0]
        assert asked.json()["data"]["tables"][0]["name"] == "second"
        assert asked.json()["data"]["tables"][0]["resource_name"] == "second"
        again = await client.get(_url(s, f"/sessions/{data['id']}"))
        assert again.json()["data"]["session"]["dataset_resources"] == {version: ["second"]}
        other = await _upload(client, s, "Independent", table(300))
        mixed = await client.patch(
            _url(s, f"/sessions/{data['id']}"),
            headers=s.headers,
            json={"dataset_version_ids": [version, other]},
        )
        assert mixed.status_code == 200, mixed.text
        assert mixed.json()["data"]["dataset_resources"] == {version: ["second"]}
        mixed_ask = await _ask(client, s, data, "Compare the sources")
        assert mixed_ask.status_code == 201, mixed_ask.text
        assert len(sent[-1]["tables"]) == 2
        multi = await client.patch(
            _url(s, f"/sessions/{data['id']}"),
            headers=s.headers,
            json={"dataset_resources": {version: ["first", "second"]}},
        )
        assert multi.status_code == 409
        assert multi.json()["error"]["code"] == "PACKAGE_MULTI_TABLE_UNSUPPORTED"


async def test_conservative_intent_routing_requires_explicit_scope(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        project_intent = await client.post(
            _url(s, "/intent"),
            headers=s.headers,
            json={"question": "Create a report", "scope": "data"},
        )
        assert project_intent.status_code == 200
        assert project_intent.json()["data"]["intent"] == "report"
        assert (await client.get(_url(s, "/sessions"))).json()["data"] == []
        session = await _session(client, s)
        url = _url(s, f"/sessions/{session['id']}/intent")
        answer = await client.post(
            url, headers=s.headers, json={"question": "What does the report say?", "scope": "data"}
        )
        assert answer.status_code == 200 and answer.json()["data"]["intent"] == "answer"
        report = await client.post(
            url,
            headers=s.headers,
            json={"question": "Create a detailed report on sales", "scope": "data"},
        )
        assert report.status_code == 200 and report.json()["data"]["intent"] == "report"
        paper = await client.post(
            url,
            headers=s.headers,
            json={"question": "Viết báo cáo về bài báo này", "scope": "papers"},
        )
        assert paper.status_code == 200 and paper.json()["data"]["intent"] == "report_unavailable"
        ambiguous = await client.post(url, headers=s.headers, json={"question": "Create a report"})
        assert (
            ambiguous.status_code == 422 and ambiguous.json()["error"]["code"] == "SCOPE_REQUIRED"
        )


async def test_metric_confirmation_is_bound_to_question_and_source_snapshot(harness):
    sent = []
    _explorer(harness, sent, {**REPLY, "rows": [{"average": 15}], "columns": ["average"]})
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s, content=b"value_usd\n10\n20\n")
        session = await _session(client, s, [version])
        first = await _ask(client, s, session, "What is average profit?")
        assert first.status_code == 201, first.text
        clarification = first.json()["data"]
        assert clarification["outcome"] == "clarification"
        assert clarification["clarification"]["kind"] == "metric_definition"
        assert clarification["rows"] == [] and not sent
        source = clarification["provenance"]["loaded_sources"][0]
        url = _url(s, f"/sessions/{session['id']}/ask")
        body = {
            "question": "Confirmed",
            "parent_step_id": clarification["id"],
            "clarification_confirmation": {
                "source_id": source["source_id"],
                "metric_column": "value_usd",
                "confirmed": True,
            },
        }
        answer = await client.post(url, json=body, headers=s.headers)
        assert answer.status_code == 201, answer.text
        assert answer.json()["data"]["question"] == "What is average profit?"
        assert len(sent) == 1 and "User-confirmed definition" in sent[0]["question"]
        again = await client.get(_url(s, f"/sessions/{session['id']}"))
        assert again.json()["data"]["steps"][0]["outcome"] == "clarification"
        other = await _upload(client, s, name="Other", content=b"value_usd\n5\n")
        changed = await client.patch(
            _url(s, f"/sessions/{session['id']}"),
            json={"dataset_version_ids": [other]},
            headers=s.headers,
        )
        assert changed.status_code == 200
        stale = await client.post(url, json=body, headers=s.headers)
        assert stale.status_code == 409 and stale.json()["error"]["code"] == "SOURCE_CHANGED"
        assert len(sent) == 1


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


async def test_data_rollout_requires_an_explicit_project_id(harness):
    sent = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        session = await _session(client, s, [await _upload(client, s)])
        harness.app.state.settings.explore_data_project_ids = ""
        refused = await _ask(client, s, session, "Summarize")
        assert (
            refused.status_code == 403
            and refused.json()["error"]["code"] == "EXPLORE_DATA_DISABLED"
        )
        report = await client.post(
            _url(s, f"/sessions/{session['id']}/analyze"),
            json={"question": "Summarize"},
            headers=s.headers,
        )
        assert report.status_code == 403 and not sent
        harness.app.state.settings.explore_data_project_ids = str(s.project["id"])
        allowed = await _ask(client, s, session, "Summarize")
        assert allowed.status_code == 201 and len(sent) == 1
        harness.app.state.settings.explore_data_project_ids = "other, *"
        everywhere = await _ask(client, s, session, "Summarize")
        assert everywhere.status_code == 201 and len(sent) == 2


@pytest.mark.parametrize(
    "question",
    ["Compare mean value_usd for each file separately", "Compare mean value_usd by file"],
)
@pytest.mark.parametrize("reverse", [False, True])
async def test_separate_comparison_answer_checks_source_labels_and_history(
    harness, reverse, question
):
    sent = []
    reply = {**REPLY, "columns": ["source", "average"], "rows": [], "row_count": 2}
    _explorer(harness, sent, reply)
    async with harness.client() as client:
        s = await study(harness, client)
        first = await _upload(client, s, "Sales A", b"value_usd\n10\n20\n")
        second = await _upload(client, s, "Sales B", b"value_usd\n100\n200\n")
        versions = [first, second]
        if reverse:
            versions.reverse()
        session = await _session(client, s, versions)
        labels = {f"{first}:": 15, f"{second}:": 150}
        rows = [{"source": label, "average": value} for label, value in labels.items()]
        reply["rows"] = rows
        valid = await _ask(client, s, session, question)
        item = valid.json()["data"]
        assert item["rows"] == rows and item["outcome"] == "answered"
        assert item["verification"]["status"] == "unverified"
        assert any(
            c["code"] == "output" and c["status"] == "pass" for c in item["verification"]["checks"]
        )
        assert item["provenance"]["used_sources"] is None
        assert all(label in sent[-1]["question"] for label in labels)
        for bad_rows, count in [
            (rows[:1], 1),
            ([{"source": "unknown", "average": 15}, rows[1]], 2),
            ([{"average": 15}, {"average": 150}], 2),
            (rows[:1], 2),
            ([{"source": rows[0]["source"], "average": 150}, rows[1]], 2),
        ]:
            reply["rows"], reply["row_count"] = bad_rows, count
            denied = await _ask(client, s, session, question)
            assert denied.json()["data"]["outcome"] == "insufficient_evidence"
            assert denied.json()["data"]["rows"] == []
        history = (await client.get(_url(s, f"/sessions/{session['id']}"))).json()["data"]["steps"]
        assert history[0]["verification"] == item["verification"]
        assert all(step["verification"]["status"] == "blocked" for step in history[1:])
