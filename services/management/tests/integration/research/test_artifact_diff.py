import hashlib
import json
from uuid import UUID, uuid4

import pytest

from management.research.models import RunArtifact
from tests.fakes.engines import engine_overrides, install_fake_engines, seed_models
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

PLAN = "experiment_design.exp_plan/v1"


@pytest.fixture
async def api(tmp_path):
    async with open_harness(tmp_path, **engine_overrides()) as harness:
        install_fake_engines(harness)
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            yield harness, client, session, project


async def begin(client, session, project):
    response = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={
            "problem": "Compare two retrieval methods",
            "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
            "domains": ["ml"],
        },
        headers=mutation_headers(session["csrf_token"]),
    )
    assert response.status_code == 201, response.text
    return response.json()["data"]


async def store(harness, run, body, *, filename, content_type, schema=PLAN):
    key = f"projects/test/runs/{run['id']}/artifacts/{uuid4().hex}/{filename}"
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()

    async def chunks():
        yield raw

    stored = await harness.app.state.file_store.put(key, chunks())
    async with harness.factory() as db:
        artifact = RunArtifact(
            run_id=UUID(run["id"]),
            kind="other",
            filename=filename,
            content_type=content_type,
            schema_id=schema,
            storage_key=key,
            size_bytes=stored.size_bytes,
            sha256=hashlib.sha256(raw).hexdigest(),
        )
        db.add(artifact)
        await db.commit()
        return str(artifact.id)


async def diff(client, project, run, artifact, against):
    return await client.get(
        f"{PROJECTS}/{project['id']}/runs/{run['id']}/artifacts/{artifact}/diff",
        params={"against": against},
    )


async def test_markdown_gives_a_unified_diff_from_the_earlier_file(api):
    harness, client, session, project = api
    run = await begin(client, session, project)
    old = await store(
        harness,
        run,
        b"# Plan\nUse BM25\nReport recall\n",
        filename="a.md",
        content_type="text/markdown",
    )
    new = await store(
        harness,
        run,
        b"# Plan\nUse dense retrieval\nReport recall\n",
        filename="b.md",
        content_type="text/markdown",
    )
    response = await diff(client, project, run, new, old)
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["kind"] == "text" and data["truncated"] is False
    lines = data["unified"].splitlines()
    assert f"--- {old}" in lines and f"+++ {new}" in lines
    assert "-Use BM25" in lines and "+Use dense retrieval" in lines
    assert " # Plan" in lines


async def test_json_gives_changed_pointers_for_a_nested_change_and_an_added_key(api):
    harness, client, session, project = api
    run = await begin(client, session, project)
    old = await store(
        harness,
        run,
        {"hypotheses": [{"id": "H1", "claim": "a"}, {"id": "H2"}], "n": 1, "gone": True},
        filename="a.json",
        content_type="application/json",
    )
    new = await store(
        harness,
        run,
        {"hypotheses": [{"id": "H1", "claim": "b", "extra/x": 1}, {"id": "H2"}], "n": 1},
        filename="b.json",
        content_type="application/json",
    )
    response = await diff(client, project, run, new, old)
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data == {
        "kind": "json",
        "truncated": False,
        "changes": [
            {"path": "/gone", "before": True, "after": None},
            {"path": "/hypotheses/0/claim", "before": "a", "after": "b"},
            {"path": "/hypotheses/0/extra~1x", "before": None, "after": 1},
        ],
    }
    again = await diff(client, project, run, new, old)
    assert again.json()["data"] == data


async def test_json_changes_are_cut_at_200(api):
    harness, client, session, project = api
    run = await begin(client, session, project)
    old = await store(
        harness, run, {"items": []}, filename="a.json", content_type="application/json"
    )
    new = await store(
        harness,
        run,
        {"items": list(range(250))},
        filename="b.json",
        content_type="application/json",
    )
    data = (await diff(client, project, run, new, old)).json()["data"]
    assert len(data["changes"]) == 200 and data["truncated"] is True


async def test_files_of_different_schemas_are_refused(api):
    harness, client, session, project = api
    run = await begin(client, session, project)
    one = await store(harness, run, {"a": 1}, filename="a.json", content_type="application/json")
    other = await store(
        harness,
        run,
        {"a": 2},
        filename="b.json",
        content_type="application/json",
        schema="other/v1",
    )
    response = await diff(client, project, run, one, other)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "ARTIFACT_SCHEMA_MISMATCH"


async def test_a_file_of_another_run_is_not_found(api):
    harness, client, session, project = api
    first = await begin(client, session, project)
    stopped = await client.post(
        f"{PROJECTS}/{project['id']}/runs/{first['id']}/stop",
        json={},
        headers=mutation_headers(session["csrf_token"]),
    )
    assert stopped.status_code == 200, stopped.text
    second = await begin(client, session, project)
    mine = await store(
        harness, second, {"a": 1}, filename="a.json", content_type="application/json"
    )
    theirs = await store(
        harness, first, {"a": 2}, filename="b.json", content_type="application/json"
    )
    response = await diff(client, project, second, mine, theirs)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"
    assert (await diff(client, project, second, mine, str(uuid4()))).status_code == 404
