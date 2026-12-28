"""The dataset lifecycle through the API: an Intake built at receipt with nothing lost, a data
Workspace opened from an intake or a published version, durable working revisions, publication
refused by each integrity error and labelled with each quality limitation, lineage, supersession,
withdrawal, and the seal made optional by purpose."""

import hashlib
import io
from uuid import UUID

import numpy as np
import pandas as pd
import pyreadstat
from agents.testing import ScriptedModel, assistant_message
from httpx import ASGITransport, AsyncClient
from logos_agent import Role
from logos_data.objects import Finding
from logos_dataset.intake import build_intake, reconstructs
from logos_dataset.rebuild import rebuild_table_elsewhere
from sqlalchemy import select

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.main import create_app
from management.workspace import objects, products, runs
from management.workspace.data import critic, lifecycle
from management.workspace.data.jobs import jobs_of
from management.workspace.data.store import WorkspaceRecord, flush
from management.workspace.models import StudyRecord, Workspace, WorkspaceInput
from management.workspace.question import store as question_store
from management.workspace.record import Actor, study_writes
from tests.helpers.audit import audit_events
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import ORIGIN, Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS
from tests.integration.workspace.helpers import RAW_VALUE, records, study, workspace

SCORES = (
    b"id,score,city\n"
    b"1,10,hanoi\n"
    b"2,12,hue\n"
    b"3,007,hanoi\n"
    b'4,"1,5",hue\n'
    b"5,N/A,hanoi\n"
    b"6,15,hue\n"
    b"7,,hanoi\n"
    b"8,20,hue\n"
)


def bank(n: int = 300, seed: int = 5) -> bytes:
    rng = np.random.default_rng(seed)
    city = rng.choice(["hanoi", "hue", "danang"], n).astype(object)
    city[7] = RAW_VALUE  # one row's own value: it must never leave a route
    income = rng.gamma(2.0, 900.0, n).round(0)
    income[rng.choice(n, 20, replace=False)] = np.nan
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 80, n),
            "city": city,
            "income": income,
            "y": np.where(rng.random(n) < 0.3, "yes", "no"),
        }
    )
    out = io.StringIO()
    frame.to_csv(out, index=False)
    return out.getvalue().encode()


async def _upload(client, s, content: bytes, name: str, filename: str = "data.csv") -> dict:
    made = await upload_dataset(
        client, s.session, s.project["id"], name=name, content=content, filename=filename
    )
    assert made.status_code == 201, made.text
    return made.json()["data"]


async def _versions(client, s, dataset_id: str, kind: str) -> list[dict]:
    answer = await client.get(
        f"{PROJECTS}/{s.project['id']}/datasets/{dataset_id}/versions", params={"kind": kind}
    )
    assert answer.status_code == 200, answer.text
    return answer.json()["data"]


async def _intake(client, s, dataset: dict) -> dict:
    (intake,) = await _versions(client, s, dataset["id"], "intake")
    return intake


async def _open(client, s, ws: dict, version_id: str, purpose="explore", outcome=None):
    return await client.post(
        f"{s.base}/{ws['id']}/data/open",
        json={"version_id": version_id, "purpose": purpose, "outcome": outcome},
        headers=s.headers,
    )


async def _opened(client, s, version_id: str, purpose="explore", outcome=None, name="W") -> dict:
    ws = await workspace(client, s, name=name)
    answer = await _open(client, s, ws, version_id, purpose, outcome)
    assert answer.status_code == 201, answer.text
    return ws


async def _step(client, s, ws: dict, number: int, **step) -> dict:
    answer = await client.post(
        f"{s.base}/{ws['id']}/data/revisions/{number}/steps",
        json={"reason": "the codebook says so", **step},
        headers=s.headers,
    )
    assert answer.status_code == 201, answer.text
    return answer.json()["data"]


async def _approve(client, s, ws: dict, revision: dict, index: int = -1) -> dict:
    step = revision["steps"][index]
    answer = await client.post(
        f"{s.base}/{ws['id']}/data/revisions/{revision['number']}/steps/{step['id']}/approve",
        json={"reason": "checked"},
        headers=s.headers,
    )
    assert answer.status_code == 200, answer.text
    return answer.json()["data"]


async def _verified(harness, client, s, ws: dict) -> None:
    """The verification and the critique a publication needs, as a researcher runs them before
    publishing; a verification that cannot run leaves the version unverified, as it is."""
    base = f"{s.base}/{ws['id']}/data"
    answer = await client.post(f"{base}/verify", json={}, headers=s.headers)
    if answer.status_code == 202:
        await jobs_of(harness.app.state).settle()
        await critic.critics_of(harness.app.state).settle()


async def _publish(harness, client, s, ws: dict, number: int):
    await _verified(harness, client, s, ws)
    return await client.post(
        f"{s.base}/{ws['id']}/data/revisions/{number}/publish", headers=s.headers
    )


async def _published(harness, client, s, ws: dict, number: int) -> dict:
    answer = await _publish(harness, client, s, ws, number)
    assert answer.status_code == 201, answer.text
    return answer.json()["data"]


def _blocked(answer) -> set[str]:
    assert answer.status_code == 409, answer.text
    error = answer.json()["error"]
    assert error["code"] == "PUBLISH_BLOCKED"
    return {detail["field"] for detail in error["details"]}


async def _job(harness, client, s, ws: dict, path: str, body: dict) -> dict:
    answer = await client.post(f"{s.base}/{ws['id']}/data/{path}", json=body, headers=s.headers)
    assert answer.status_code == 202, answer.text
    await jobs_of(harness.app.state).settle()
    job = await client.get(f"{s.base}/{ws['id']}/data/jobs/{answer.json()['data']['id']}")
    assert job.json()["data"]["status"] == "finished", job.text
    return job.json()["data"]["result"]


async def _preview(harness, client, s, ws: dict, number: int) -> dict:
    await _verified(harness, client, s, ws)
    answer = await client.get(f"{s.base}/{ws['id']}/data/revisions/{number}/publish-preview")
    assert answer.status_code == 200, answer.text
    return answer.json()["data"]


async def _revisions(harness: Harness, ws: dict) -> list[StudyRecord]:
    """The Workspace's recipe object, version by version, as the Study Record keeps it (and as
    its event stream sends it)."""
    return [
        row
        for row in await records(harness, ws["id"])
        if row.object_kind == "recipe" and row.kind == "object.committed"
    ]


def _as_made(row: StudyRecord) -> dict:
    """A revision as the route answered it, from its Study Record."""
    return {"object_id": row.object_id, "number": row.version, **row.payload["data"]}


async def _notices(harness: Harness, ws: dict) -> list[StudyRecord]:
    return [
        row
        for row in await records(harness, ws["id"])
        if row.kind in (lifecycle.STALE, lifecycle.WITHDRAWN)
    ]


async def _commit_steps(harness: Harness, ws: dict, steps: list[dict]) -> int:
    """The next revision with ``steps``, written as a route would write it."""
    async with study_writes(harness.app.state) as db:
        row = await db.get(Workspace, UUID(ws["id"]))
        latest = await lifecycle.latest_revision(db, row)
        made = lifecycle.Revision(**{**vars(latest), "steps": steps, "output_sha256": None})
        actor = Actor("user", None, None)
        return (await lifecycle.commit_revision(db, row, latest, made, actor, "test")).number


async def _lineage(client, s, version: dict) -> dict:
    answer = await client.get(
        f"{PROJECTS}/{s.project['id']}/datasets/{version['dataset_id']}/versions/"
        f"{version['id']}/lineage"
    )
    assert answer.status_code == 200, answer.text
    return answer.json()["data"]


def _stored(harness: Harness, key: str):
    return harness.app.state.file_store._path(key)


async def _raw_key(harness: Harness, intake: dict) -> str:
    async with harness.factory() as db:
        row = await db.get(DatasetVersion, UUID(intake["parent_version_id"]))
        return row.storage_key


# ---- Intake ---------------------------------------------------------------------------------


async def test_an_upload_gets_an_intake_that_keeps_every_cell_and_gives_back_the_raw_file(
    harness: Harness, tmp_path
):
    async with harness.client() as client:
        s = await study(harness, client)
        dataset = await _upload(client, s, SCORES, "Scores")
        raw = dataset["latest_version"]
        assert raw["kind"] == "original" and raw["version_number"] == 1
        intake = await _intake(client, s, dataset)
        assert intake["parent_version_id"] == raw["id"]
        assert intake["version_number"] == 1 and intake["status"] == "active"
        details = intake["source"]
        assert details["types"]["score"] == "integer"
        # "N/A" is a missing value as files write it; only "1,5" could not be read
        assert details["unreadable_by_column"] == {"score": 1}
        assert details["missing_word_cells"] == 1
        # the same typing again gives the recorded table: it gives back every cell of the file
        built = build_intake(SCORES, "scores.csv")
        assert built.output_sha256 == intake["output_sha256"]
        assert reconstructs(built, SCORES, "scores.csv")
        assert built.missing("score") == 1  # the one empty cell; the two unread texts are not
        assert {e["text"] for e in built.exceptions} == {"007", "1,5", "N/A"}
        # an intake is no file: it is neither downloaded nor previewed
        base = f"{PROJECTS}/{s.project['id']}/datasets/{dataset['id']}/versions/{intake['id']}"
        for path in ("download", "preview"):
            refused = await client.get(f"{base}/{path}")
            assert refused.status_code == 409
            assert refused.json()["error"]["code"] == "DATASET_VERSION_NOT_ORIGINAL"
        lineage = await _lineage(client, s, raw)
        assert [child["id"] for child in lineage["children"]] == [intake["id"]]
        # the same bytes again reuse the Intake already built
        again = await _upload(client, s, SCORES, "Scores again")
        assert (await _intake(client, s, again))["source"]["reused_from"] == intake["id"]
        # a declared missing code keeps its value and is marked
        path = tmp_path / "survey.sav"
        pyreadstat.write_sav(
            pd.DataFrame({"age": [21.0, 34.0, 99.0, 45.0]}), str(path), missing_ranges={"age": [99]}
        )
        survey = await _upload(client, s, path.read_bytes(), "Survey", "survey.sav")
        assert (await _intake(client, s, survey))["source"]["coded_missing"] == {"age": ["99"]}


async def test_a_published_version_downloads_as_its_clean_table_and_the_delivery_is_audited(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        dataset = await _upload(client, s, SCORES, "Scores")
        ws = await _opened(client, s, (await _intake(client, s, dataset))["id"])
        published = await _published(harness, client, s, ws, 1)
        base = f"{PROJECTS}/{s.project['id']}/datasets/{dataset['id']}/versions/{published['id']}"
        answer = await client.get(f"{base}/download")
        assert answer.status_code == 200, answer.text
        assert hashlib.sha256(answer.content).hexdigest() == published["sha256"]
        table = pd.read_parquet(io.BytesIO(answer.content))
        assert table["score"].tolist()[:3] == [10, 12, 7]
        (event,) = [
            e
            for e in await audit_events(harness, "data.delivered")
            if str(e.resource_id) == published["id"]
        ]
        assert event.details["what"] == "dataset_file"
        assert event.details["kind"] == "published"
        # a published table is still not previewed here: it is opened in a data Workspace
        refused = await client.get(f"{base}/preview")
        assert refused.json()["error"]["code"] == "DATASET_VERSION_NOT_ORIGINAL"


async def test_a_version_published_under_an_older_rule_is_published_again_on_request(
    harness: Harness,
):
    """A version whose label was made by an older rule (its level lowered where a missing fact
    is now a condition) keeps it; the researcher publishes the same revision again, and the new
    version carries today's assessment and replaces the old one."""
    async with harness.client() as client:
        s = await study(harness, client)
        dataset = await _upload(client, s, SCORES, "Scores")
        intake = (await _intake(client, s, dataset))["id"]
        ws = await _opened(client, s, intake, "predict_or_test", "score")
        await _job(harness, client, s, ws, "seal", {"method": "random", "fraction": 0.2})
        first = await _published(harness, client, s, ws, 1)
        async with harness.factory() as db:
            old = await db.get(DatasetVersion, UUID(first["id"]))
            old.quality_label = {**old.quality_label, "claim_level": "lowered by an older rule"}
            await db.commit()
        publish = f"{s.base}/{ws['id']}/data/revisions/1/publish"
        again = await client.post(publish, headers=s.headers)
        # what the next stage reads did not change: the version it has is given back
        assert again.status_code == 201 and again.json()["data"]["id"] == first["id"]
        again = await client.post(publish, json={"republish": True}, headers=s.headers)
        assert again.status_code == 201, again.text
        second = again.json()["data"]
        assert second["version_number"] == first["version_number"] + 1
        assert second["output_sha256"] == first["output_sha256"]
        assert second["quality_label"]["claim_level"] == first["quality_label"]["claim_level"]
        async with harness.factory() as db:
            assert (await db.get(DatasetVersion, UUID(first["id"]))).status == "superseded"
        published = await audit_events(harness, "dataset.version_published")
        assert {str(e.resource_id) for e in published} == {first["id"], second["id"]}
        # the same table: it replaces the old one, its rows keep the part they had
        assert "the same table as v1" in again.json()["message"]
        assert second["source"]["republished_from"]["same_table"] is True
        old_part, new_part = first["source"]["seal_part"], second["source"]["seal_part"]
        assert (new_part["sha256"], new_part["seal_id"]) == (
            old_part["sha256"],
            old_part["seal_id"],
        )
        assert new_part["storage_key"] != old_part["storage_key"]

        # a table that came out different is published beside the old one: nothing is
        # superseded and no Workspace is told its input is stale; the answer says what differs
        async with harness.factory() as db:
            kept = await db.get(DatasetVersion, UUID(second["id"]))
            kept.output_sha256 = "0" * 64
            await db.commit()
        stale_before = len(await audit_events(harness, "dataset.version_superseded"))

        async def handoffs():
            async with harness.factory() as db:
                rows = await db.scalars(
                    select(StudyRecord).where(
                        StudyRecord.workspace_id == UUID(ws["id"]),
                        StudyRecord.object_kind == "data.handoff",
                        StudyRecord.kind == "object.committed",
                    )
                )
                made = [(r.object_id, r.version) for r in rows]
                project = UUID(s.project["id"])
                return {m: await objects.status_of(db, project, *m) for m in made}

        before = await handoffs()
        beside = await client.post(publish, json={"republish": True}, headers=s.headers)
        assert beside.status_code == 201, beside.text
        third = beside.json()["data"]
        assert "stays active" in beside.json()["message"] and "differs" in beside.json()["message"]
        differs = third["source"]["republished_from"]
        assert differs["same_table"] is False and differs["version_id"] == second["id"]
        assert differs["output_sha256"] == {"before": "0" * 64, "after": third["output_sha256"]}
        assert differs["rows"] == {"before": second["row_count"], "after": third["row_count"]}
        async with harness.factory() as db:
            assert (await db.get(DatasetVersion, UUID(second["id"]))).status == "active"
        assert len(await audit_events(harness, "dataset.version_superseded")) == stale_before
        # a handoff of its own: the one other Workspaces pinned is not replaced, still approvable
        after = await handoffs()
        current = [m for m, state in before.items() if state == "committed"]
        assert current and all(after[m] == "committed" for m in current), (before, after)
        (made,) = set(after) - set(before)
        assert made[0] not in {m[0] for m in before}


# ---- opening a Workspace --------------------------------------------------------------------


async def test_a_workspace_opens_from_an_intake_or_a_published_version_never_from_a_raw_file(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        dataset = await _upload(client, s, SCORES, "Scores")
        intake = await _intake(client, s, dataset)
        refused = await _open(
            client, s, await workspace(client, s), dataset["latest_version"]["id"]
        )
        assert refused.status_code == 409
        assert refused.json()["error"]["code"] == "VERSION_NOT_OPENABLE"

        ws = await workspace(client, s, name="Predict")
        opened = await _open(client, s, ws, intake["id"], "predict_or_test", "score")
        assert opened.status_code == 201, opened.text
        body = opened.json()["data"]
        assert body["revision"]["number"] == 1 and body["revision"]["steps"] == []
        assert body["seal_suggestion"]["suggested"] is True and body["warnings"] == []
        again = await _open(client, s, ws, intake["id"])
        assert again.json()["error"]["code"] == "WORKSPACE_ALREADY_OPENED"
        # the cell the Intake could not read is empty in its table ("007" is read as 7, "N/A" is a
        # missing value)
        await _job(harness, client, s, ws, "checks", {"dataset_version_id": intake["id"]})
        listed = await client.get(f"{s.base}/{ws['id']}/data/findings", headers=s.headers)
        lost = [f for f in listed.json()["data"] if f["check"] == "intake_cells"]
        assert [(f["columns"], f["counts"]["n_minority"]) for f in lost] == [(["score"], 1)]
        # the seal reads the table again: the same data version, so the finding stands
        await _job(harness, client, s, ws, "seal", {"method": "random", "fraction": 0.2})
        listed = await client.get(f"{s.base}/{ws['id']}/data/findings", headers=s.headers)
        still = [f for f in listed.json()["data"] if f["check"] == "intake_cells"]
        assert [f["id"] for f in still] == [f["id"] for f in lost]

        explore = await _opened(client, s, intake["id"], name="Explore")
        published = await _published(harness, client, s, explore, 1)
        from_published = await _open(client, s, await workspace(client, s), published["id"])
        assert from_published.status_code == 201, from_published.text

        withdrawn = await client.post(
            f"{PROJECTS}/{s.project['id']}/datasets/{dataset['id']}/versions/"
            f"{published['id']}/withdraw",
            json={"reason": "wrong codebook"},
            headers=s.headers,
        )
        assert withdrawn.status_code == 200, withdrawn.text
        late = await _open(client, s, await workspace(client, s), published["id"])
        assert late.status_code == 201, late.text
        (warning,) = late.json()["data"]["warnings"]
        assert warning["code"] == "withdrawn" and warning["reason"] == "wrong codebook"


# ---- working revisions ----------------------------------------------------------------------


async def test_each_change_of_a_step_is_a_new_revision_and_revisions_outlive_the_app(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        intake = await _intake(client, s, await _upload(client, s, SCORES, "Scores"))
        ws = await _opened(client, s, intake["id"])
        two = await _step(
            client,
            s,
            ws,
            1,
            kind="to_missing",
            columns=["score"],
            params={"values": [20], "reason": "not_applicable"},
        )
        three = await _approve(client, s, ws, two)
        removed = await client.delete(
            f"{s.base}/{ws['id']}/data/revisions/3/steps/{three['steps'][0]['id']}",
            headers=s.headers,
        )
        assert removed.status_code == 200, removed.text
        four = removed.json()["data"]
        assert [two["number"], three["number"], four["number"]] == [2, 3, 4]
        assert two["object_id"] == three["object_id"] == four["object_id"]
        # only an approved step enters the table: proposed it changes no cell, approved it does,
        # and removing it gives the parent's table again
        assert two["output_sha256"] == four["output_sha256"] is not None
        assert three["output_sha256"] != two["output_sha256"]
        stale = await client.post(
            f"{s.base}/{ws['id']}/data/revisions/2/steps",
            json={"kind": "clip", "columns": ["score"], "params": {"upper": 3}, "reason": "x"},
            headers=s.headers,
        )
        assert stale.json()["error"]["code"] == "REVISION_NOT_LATEST"
        refused = await client.post(
            f"{s.base}/{ws['id']}/data/revisions/4/steps",
            json={"kind": "no_such_step", "columns": ["score"], "reason": "x"},
            headers=s.headers,
        )
        assert refused.status_code == 422 and refused.json()["error"]["code"] == "STEP_REFUSED"
        cookies = client.cookies

    # each revision is a version of one recipe object; an older one reads back as it was made
    rows = await _revisions(harness, ws)
    assert [r.version for r in rows] == [1, 2, 3, 4]
    # the answer adds the outcomes the Study Record holds (none declared here) to the revision
    assert two["outcomes"] == three["outcomes"] == []
    unsaid = ("outcomes",)
    assert _as_made(rows[1]) == {k: v for k, v in two.items() if k not in unsaid}
    assert _as_made(rows[2]) == {k: v for k, v in three.items() if k not in unsaid}
    assert rows[1].payload["data"]["steps"][0]["state"] == "proposed"
    superseded = [r for r in await records(harness, ws["id"]) if r.kind == "object.superseded"]
    assert sorted(r.version for r in superseded) == [1, 2, 3]

    # the app starts again on the same database: every revision is still there, as it was made
    app = create_app(
        harness.settings, engine=harness.app.state.engine, session_factory=harness.factory
    )
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url=ORIGIN) as client:
        client.cookies = cookies
        for revision in (two, three):
            preview = await _preview(harness, client, s, ws, revision["number"])
            assert preview["revision"] == revision["number"]
            assert preview["output_sha256"] == revision["output_sha256"]
        five = await _step(client, s, ws, 4, kind="clip", columns=["score"], params={"upper": 14})
        assert five["number"] == 5
    assert [_as_made(r) for r in (await _revisions(harness, ws))[:4]] == [_as_made(r) for r in rows]


# ---- publishing -----------------------------------------------------------------------------


async def test_publishing_twice_gives_a_two_level_lineage_and_supersedes_the_older_version(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        dataset = await _upload(client, s, SCORES, "Scores")
        intake = await _intake(client, s, dataset)
        first_ws = await _opened(client, s, intake["id"], "prepare_for_others", name="First")
        revision = await _step(
            client,
            s,
            first_ws,
            1,
            kind="to_missing",
            columns=["score"],
            params={"values": [20], "reason": "not_applicable"},
        )
        revision = await _approve(client, s, first_ws, revision)
        first = await _published(harness, client, s, first_ws, revision["number"])
        assert first["kind"] == "published" and first["version_number"] == 1
        assert first["parent_version_id"] == intake["id"]
        assert first["recipe_sha256"] and first["output_sha256"]
        (publication,) = [
            row
            for row in await records(harness, first_ws["id"])
            if row.object_kind == "data.handoff" and row.kind == "object.committed"
        ]
        manifest = products.verified(publication)
        assert manifest["producer"]["run_id"]
        assert manifest["result"]["dataset_version_id"] == first["id"]
        package = publication.payload["data"]
        assert sorted(package["facts"]["columns"]) == sorted(first["column_names"])
        # who decided each step, why and on what ground go with the published table
        steps = package["facts"]["settled_steps"]
        assert steps and all(x["reason"] and x["approved_by"] and x["basis"] for x in steps)
        assert manifest["constraints"] == package["research_contract"]["constraints"]
        assert first["quality_label"]["text"].startswith(
            "Scores · v1 (published) · parent: intake v1"
        )
        # built again from the parent and the recipe in a new process: the same table
        recipe = [
            {k: step[k] for k in ("kind", "step_class", "columns", "params")}
            for step in first["source"]["recipe"]
        ]
        table = build_intake(SCORES, "scores.csv").table_bytes()
        assert (
            rebuild_table_elsewhere(table, recipe, None)["output_sha256"] == first["output_sha256"]
        )

        second_ws = await _opened(client, s, first["id"], name="Second")
        revision = await _step(
            client, s, second_ws, 1, kind="clip", columns=["score"], params={"upper": 14}
        )
        revision = await _approve(client, s, second_ws, revision)
        second = await _published(harness, client, s, second_ws, revision["number"])
        assert second["parent_version_id"] == first["id"] and second["version_number"] == 2
        question = await workspace(client, s, kind="question", name="Pinned research")
        async with harness.factory() as db:
            target = await db.get(Workspace, UUID(question["id"]))
            source = await db.get(Workspace, UUID(first_ws["id"]))
            db.add(
                WorkspaceInput(
                    workspace_id=target.id,
                    source_workspace_id=source.id,
                    object_id=publication.object_id,
                    version=publication.version,
                )
            )
            await db.flush()
            frozen, loaded = await question_store.package_facts(db, target, source)
            assert loaded
            assert frozen["version"] == package["facts"]["version"]
            assert frozen["readiness"] == package["research_contract"]["readiness"]["level"]
            assert frozen["data_constraints"] == manifest["constraints"]

        # two levels: the second's parent is the first, whose parent is the intake
        lineage = await _lineage(client, s, second)
        assert lineage["parent"]["id"] == first["id"]
        assert lineage["parent"]["parent_version_id"] == intake["id"]
        middle = await _lineage(client, s, first)
        assert [c["id"] for c in middle["children"]] == [second["id"]]
        assert [w["workspace_id"] for w in middle["workspaces"]] == [second_ws["id"]]
        assert middle["version"]["status"] == "superseded"
        # the Workspace standing on the first is told its input is stale, and says so
        (notice,) = await _notices(harness, second_ws)
        assert notice.kind == "input.stale"
        assert notice.payload["dataset_version_id"] == first["id"]
        assert notice.payload["by"] == second["id"]
        limitations = (await _preview(harness, client, s, second_ws, revision["number"]))[
            "limitations"
        ]
        assert "parent_superseded" in {item["code"] for item in limitations}
        assert (await audit_events(harness, "dataset.version_published"))[0].details[
            "output_sha256"
        ] == first["output_sha256"]
        assert len(await audit_events(harness, "dataset.version_superseded")) == 1


async def test_complete_data_run_publishes_and_accepts_the_handoff(harness: Harness, monkeypatch):
    async with harness.client() as client:
        s = await study(harness, client)
        dataset = await _upload(client, s, SCORES, "Scores")
        intake = await _intake(client, s, dataset)
        ws = await _opened(client, s, intake["id"], "prepare_for_others")
        base = f"{s.base}/{ws['id']}/runs"
        started = await client.post(base, json={"title": "Prepare scores"}, headers=s.headers)
        assert started.status_code == 201, started.text
        run_id = started.json()["data"]["id"]
        revision = await _step(
            client, s, ws, 1, kind="clip", columns=["score"], params={"upper": 14}
        )
        revision = await _approve(client, s, ws, revision)
        model = ScriptedModel(
            [
                [assistant_message("Checked independently.")],
                [assistant_message("No differences remain.")],
            ]
        )
        model.model = "independent-dataset-critic"
        harness.app.state.workspace_models = lambda role: model if role == Role.CRITIC else s.model
        harness.app.state.workspace_sandbox = lambda: None
        await _verified(harness, client, s, ws)

        finish = f"{base}/{run_id}/finish"
        body = {"status": "completed", "revision": revision["number"]}
        stale = await client.post(finish, json={**body, "revision": 1}, headers=s.headers)
        assert stale.status_code == 409, stale.text

        async def fail_finish(*args, **kwargs):
            raise APIError(409, "RUN_BUSY", "Simulated failure after publication")

        with monkeypatch.context() as fault:
            fault.setattr(runs, "finish_run", fail_finish)
            failed = await client.post(finish, json=body, headers=s.headers)
        assert failed.status_code == 409 and failed.json()["error"]["code"] == "RUN_BUSY"
        assert await _versions(client, s, dataset["id"], "published") == []

        ended = await client.post(finish, json=body, headers=s.headers)
        assert ended.status_code == 200, ended.text
        run = ended.json()["data"]
        assert run["status"] == "completed"
        (published,) = run["outputs"]["published_datasets"]
        (publication,) = [
            row
            for row in await records(harness, ws["id"])
            if row.object_kind == "data.handoff" and row.kind == "object.committed"
        ]
        manifest = products.verified(publication)
        assert manifest["producer"]["run_id"] == run_id
        assert manifest["result"]["dataset_version_id"] == published["version_id"]

        replayed = await client.post(finish, json=body, headers=s.headers)
        assert replayed.status_code == 200, replayed.text
        assert replayed.json()["data"]["outputs"] == run["outputs"]
        assert len(await _versions(client, s, dataset["id"], "published")) == 1

        # another Run that hands on the same revision unchanged ends as the button does: the
        # version it has stands, and nothing is published again
        other = (await client.post(base, json={"title": "Again"}, headers=s.headers)).json()["data"]
        ended = await client.post(f"{base}/{other['id']}/finish", json=body, headers=s.headers)
        assert ended.status_code == 200 and ended.json()["data"]["status"] == "completed"
        (still,) = await _versions(client, s, dataset["id"], "published")
        assert still["id"] == published["version_id"]

        question = await workspace(client, s, kind="question", name="Use scores")
        project = s.base.removesuffix("/workspaces")
        link = await client.post(
            f"{project}/links",
            json={
                "source_workspace_id": ws["id"],
                "target_workspace_id": question["id"],
                "run_id": run_id,
                "message": "Use the reviewed scores",
            },
            headers=s.headers,
        )
        assert link.status_code == 201, link.text
        link_url = f"{project}/links/{link.json()['data']['id']}"
        approved = await client.post(
            f"{link_url}/decision", json={"version": 1, "decision": "approve"}, headers=s.headers
        )
        assert approved.status_code == 200, approved.text
        accepted = await client.post(
            f"{link_url}/response",
            json={"accept": True, "start_assistant": False},
            headers=s.headers,
        )
        assert accepted.status_code == 200, accepted.text
        target_run = accepted.json()["data"]["response"]["target_run_id"]
        target = await client.get(f"{s.base}/{question['id']}/runs/{target_run}")
        assert target.status_code == 200, target.text  # every Run ends with the review: no flag
        other = await workspace(client, s, kind="data", name="Reference workspace")
        from management.workspace import objects
        from management.workspace.record import study_writes

        async with study_writes(harness.app.state, UUID(other["id"])) as writes:
            source = await writes.get(Workspace, UUID(other["id"]))
            reference = await objects.create_object(
                writes, source, object_kind="data.reference", data={"label": "A separate note"},
                status="committed", actor_kind="user",
                actor_user_id=UUID(s.session["user"]["id"]),
            )  # fmt: skip
        pinned = await client.post(
            f"{s.base}/{question['id']}/inputs",
            json={"object_id": reference.object_id, "version": reference.version},
            headers=s.headers,
        )
        assert pinned.status_code == 201, pinned.text
        async with harness.factory() as db:
            loaded = await question_store.load(db, await db.get(Workspace, UUID(question["id"])))
            assert loaded.data_handoff.object_id == publication.object_id
            assert loaded.facts["data_constraints"] == manifest["constraints"]


async def test_direct_publication_cleans_up_if_its_run_cannot_finish(harness: Harness, monkeypatch):
    async with harness.client() as client:
        s = await study(harness, client)
        dataset = await _upload(client, s, SCORES, "Scores")
        intake = await _intake(client, s, dataset)
        ws = await _opened(client, s, intake["id"])
        await _verified(harness, client, s, ws)

        published_keys = []
        publish = lifecycle.publish

        async def track_publication(*args, **kwargs):
            version = await publish(*args, **kwargs)
            published_keys.append(version.storage_key)
            return version

        async def fail_finish(*args, **kwargs):
            raise APIError(409, "RUN_BUSY", "Simulated failure after publication")

        with monkeypatch.context() as fault:
            fault.setattr(lifecycle, "publish", track_publication)
            fault.setattr(runs, "finish_run", fail_finish)
            failed = await _publish(harness, client, s, ws, 1)

        assert failed.status_code == 409, failed.text
        assert await _versions(client, s, dataset["id"], "published") == []
        (key,) = published_keys
        assert not await harness.app.state.file_store.exists(key)
        assert (await _published(harness, client, s, ws, 1))["status"] == "active"


async def test_a_step_not_approved_or_a_table_rebuilt_to_another_hash_refuses_the_publication(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        intake = await _intake(client, s, await _upload(client, s, SCORES, "Scores"))
        ws = await _opened(client, s, intake["id"])
        waiting = await _step(
            client, s, ws, 1, kind="clip", columns=["score"], params={"upper": 14}
        )
        assert _blocked(await _publish(harness, client, s, ws, waiting["number"])) == {
            "unapproved_steps"
        }
        preview = await client.get(
            f"{s.base}/{ws['id']}/data/revisions/{waiting['number']}/publish-preview"
        )
        assert [e["code"] for e in preview.json()["data"]["integrity_errors"]] == [
            "unapproved_steps"
        ]
        assert (await _versions(client, s, intake["dataset_id"], "published")) == []
        revision = await _approve(client, s, ws, waiting)
        async with harness.factory() as db:
            row = await db.scalar(
                select(StudyRecord).where(
                    StudyRecord.object_kind == "recipe",
                    StudyRecord.version == revision["number"],
                    StudyRecord.kind == "object.committed",
                )
            )
            # what was recorded is not what the recipe builds
            data = {**row.payload["data"], "output_sha256": "0" * 64}
            row.payload = {**row.payload, "data": data}
            await db.commit()
        assert _blocked(await _publish(harness, client, s, ws, revision["number"])) == {
            "rebuild_mismatch"
        }


async def test_a_raw_file_gone_or_changed_since_the_intake_refuses_the_publication(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        intake = await _intake(client, s, await _upload(client, s, SCORES, "Scores"))
        ws = await _opened(client, s, intake["id"])
        path = _stored(harness, await _raw_key(harness, intake))
        path.unlink()
        assert _blocked(await _publish(harness, client, s, ws, 1)) == {"parent_unreadable"}
        path.write_bytes(SCORES.replace(b"hanoi", b"hcm"))
        assert _blocked(await _publish(harness, client, s, ws, 1)) == {"intake_not_reconstructing"}


async def test_a_refused_completion_answers_publish_blocked_with_its_details(harness: Harness):
    """Finishing a Run with a revision that cannot be published answers the same error body as
    the publish route: the integrity codes in ``error.details``."""
    async with harness.client() as client:
        s = await study(harness, client)
        intake = await _intake(client, s, await _upload(client, s, SCORES, "Scores"))
        ws = await _opened(client, s, intake["id"], "prepare_for_others")
        base = f"{s.base}/{ws['id']}/runs"
        started = await client.post(base, json={"title": "Prepare scores"}, headers=s.headers)
        assert started.status_code == 201, started.text
        _stored(harness, await _raw_key(harness, intake)).unlink()
        finish = f"{base}/{started.json()['data']['id']}/finish"
        answer = await client.post(
            finish, json={"status": "completed", "revision": 1}, headers=s.headers
        )
        assert _blocked(answer) == {"parent_unreadable"}
        body = answer.json()
        assert body["error"]["reason"] == "integrity_errors"
        assert "parent_unreadable" in body["message"]


async def test_a_step_learning_from_the_sealed_held_out_part_refuses_the_publication(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        intake = await _intake(client, s, await _upload(client, s, bank(), "Bank"))
        ws = await _opened(client, s, intake["id"], "predict_or_test", "y")
        # sealed before any look at the outcome: checks without it, then the seal
        await _job(harness, client, s, ws, "checks", {"dataset_version_id": intake["id"]})
        await _job(harness, client, s, ws, "seal", {"method": "random", "fraction": 0.2})
        await _job(
            harness, client, s, ws, "checks", {"dataset_version_id": intake["id"], "outcome": "y"}
        )
        state = await _preview(harness, client, s, ws, 1)
        assert state["looks_before_seal"] == 0 and state["seal"]["late"] is False
        # sealed on time, the claim may confirm: an open timing question is a limitation the
        # handoff carries, it does not lower the claim
        assert state["claim_level"] == "confirmatory"
        # every look at the outcome names the seal and read the exploration rows only
        rows = await records(harness, ws["id"])
        (seal,) = [r.payload["data"] for r in rows if r.object_kind == "data.seal"]
        looks = [r.payload["data"] for r in rows if r.object_kind == "data.look"]
        assert looks and all(x["seal"] == seal["id"] and x["rows_read"] <= 240 for x in looks)
        revision = await _step(client, s, ws, 1, kind="fill_mean", columns=["income"])
        # a step that learns is handed on to the fold: it never enters the table
        (fill,) = revision["steps"]
        assert fill["state"] == "in_fold" and fill["learns"] == "data"
        assert (await _preview(harness, client, s, ws, revision["number"]))[
            "integrity_errors"
        ] == []
        # one approved into the table, as an older revision could hold it, refuses publishing
        number = await _commit_steps(
            harness, ws, [{**fill, "state": "approved", "reviewer": "someone"}]
        )
        # the verification of this recipe found the step learns: that refuses it too
        assert _blocked(await _publish(harness, client, s, ws, number)) == {
            "learns_from_holdout",
            "verification_broken",
        }


async def test_a_read_of_the_outcome_with_no_look_refuses_the_publication(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        intake = await _intake(client, s, await _upload(client, s, SCORES, "Scores"))
        ws = await _opened(client, s, intake["id"])
        # a finding that read the outcome, written with no Look beside it
        record = WorkspaceRecord([], {})
        record.append(
            Finding(check="agent:peek", check_version="agent", kind="lead", reads_outcome=True)
        )
        async with study_writes(harness.app.state) as db:
            row = await db.get(Workspace, UUID(ws["id"]))
            await flush(db, row, record, Actor("agent", None, "test"))
        assert _blocked(await _publish(harness, client, s, ws, 1)) == {"outcome_read_without_look"}


async def test_every_quality_limitation_goes_into_the_label_and_refuses_nothing(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        intake = await _intake(client, s, await _upload(client, s, bank(), "Bank"))
        # explore with no seal: reading the outcome still leaves a Look, the claim is exploration
        ws = await _opened(client, s, intake["id"], "explore", "y", name="Explore")
        checked = await _job(
            harness, client, s, ws, "checks", {"dataset_version_id": intake["id"], "outcome": "y"}
        )
        assert checked["seal"] is None and checked["looks"] > 0
        state = await _preview(harness, client, s, ws, 1)
        assert state["looks"] > 0 and state["seal"] is None
        assert state["claim_level"] == "exploratory"
        revision = await _step(client, s, ws, 1, kind="fill_mean", columns=["income"])
        assert revision["steps"][0]["state"] == "in_fold"  # learns: handed on to the fold
        # no step of the catalogue learns from the outcome; this one is written as if one had
        number = await _commit_steps(
            harness,
            ws,
            [
                *revision["steps"],
                {
                    **revision["steps"][0],
                    "id": "fromoutcome1",
                    "kind": "map_values",
                    "step_class": "outcome",
                    "columns": ["y"],
                    "params": {"mapping": {"yes": "1", "no": "0"}},
                    "learns": "outcome",
                    "learned_from": "all",
                },
            ],
        )
        revision = {**revision, "number": number}
        withdrawn = await client.post(
            f"{PROJECTS}/{s.project['id']}/datasets/{intake['dataset_id']}/versions/"
            f"{intake['id']}/withdraw",
            json={"reason": "duplicated rows found upstream"},
            headers=s.headers,
        )
        assert withdrawn.status_code == 200, withdrawn.text
        preview = await _preview(harness, client, s, ws, revision["number"])
        assert preview["integrity_errors"] == []
        published = await _published(harness, client, s, ws, revision["number"])
        label = published["quality_label"]
        assert label["text"] == preview["label"]
        assert {item["code"] for item in label["limitations"]} == {
            "unknown_findings",
            "unchecked_errors",
            "decision_missing",
            "learns_from_data",
            "learns_from_outcome",
            "no_holdout",
            "uncalibrated_exploration",
            "parent_withdrawn",
            "verify_critique",  # no independent model is set here
            "level_held_back",  # the conditions the version does not meet for the next level
        }
        assert label["claim_level"] == "exploratory"

        # a seal made after a look records what was seen; a superseded parent is a limitation
        late_ws = await _opened(client, s, published["id"], "explore", "y", name="Late")
        await _job(
            harness,
            client,
            s,
            late_ws,
            "checks",
            {"dataset_version_id": published["id"], "outcome": "y"},
        )
        await _job(harness, client, s, late_ws, "seal", {"method": "random", "fraction": 0.2})
        state = await _preview(harness, client, s, late_ws, 1)
        assert state["seal"]["late"] is True and state["looks_before_seal"] > 0
        assert state["claim_level"] == "exploratory"
        other = await _opened(client, s, published["id"], name="Other")
        await _published(
            harness, client, s, other, 1
        )  # supersedes the parent of the late Workspace
        late = await _published(harness, client, s, late_ws, 1)
        codes = {item["code"] for item in late["quality_label"]["limitations"]}
        assert {"late_seal", "parent_superseded"} <= codes and "no_holdout" not in codes
        assert "late seal" in late["quality_label"]["text"]
        assert "the parent has a replacement" in late["quality_label"]["text"]


# ---- withdrawal -----------------------------------------------------------------------------


async def test_withdrawing_needs_a_reason_is_audited_and_warns_the_workspaces_on_it(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        dataset = await _upload(client, s, SCORES, "Scores")
        intake = await _intake(client, s, dataset)
        ws = await _opened(client, s, intake["id"])
        url = (
            f"{PROJECTS}/{s.project['id']}/datasets/{dataset['id']}/versions/"
            f"{intake['id']}/withdraw"
        )
        for body in ({}, {"reason": ""}):
            refused = await client.post(url, json=body, headers=s.headers)
            assert refused.status_code == 422, refused.text
        assert await _notices(harness, ws) == []
        done = await client.post(url, json={"reason": "consent withdrawn"}, headers=s.headers)
        assert done.status_code == 200, done.text
        assert done.json()["data"]["status"] == "withdrawn"
        assert done.json()["data"]["status_reason"] == "consent withdrawn"
        twice = await client.post(url, json={"reason": "again"}, headers=s.headers)
        assert twice.status_code == 409
        (event,) = await audit_events(harness, "dataset.version_withdrawn")
        assert event.details["reason"] == "consent withdrawn"
        # the Workspace on it gets the warning in its Study Record, and its label says so
        (notice,) = await _notices(harness, ws)
        assert notice.kind == "input.withdrawn"
        assert notice.payload["reason"] == "consent withdrawn"
        assert notice.payload["dataset_version_id"] == intake["id"]
        limitations = (await _preview(harness, client, s, ws, 1))["limitations"]
        (withdrawn,) = [item for item in limitations if item["code"] == "parent_withdrawn"]
        assert "consent withdrawn" in withdrawn["text"]


# ---- access and data ------------------------------------------------------------------------


async def test_a_person_outside_the_project_is_refused_and_no_route_returns_a_row(
    harness: Harness,
):
    bodies: list[str] = []
    async with harness.client() as client:
        s = await study(harness, client)
        dataset = await _upload(client, s, bank(), "Bank")
        intake = await _intake(client, s, dataset)
        ws = await _opened(client, s, intake["id"], "explore", "y")
        revision = await _step(client, s, ws, 1, kind="fill_mean", columns=["income"])
        bodies.append(str(revision))
        assert revision["steps"][0]["state"] == "in_fold"  # learns: handed on to the fold
        base = f"{s.base}/{ws['id']}/data"
        versions = f"{PROJECTS}/{s.project['id']}/datasets/{dataset['id']}/versions"
        for path in (
            f"{base}/revisions/{revision['number']}/publish-preview",
            f"{versions}/{intake['id']}/lineage",
            f"{versions}?kind=all",
        ):
            answer = await client.get(path)
            assert answer.status_code == 200, (path, answer.text)
            bodies.append(answer.text)
        published = await _publish(harness, client, s, ws, revision["number"])
        bodies.append(published.text)
        bodies.extend(str(row.payload) for row in await records(harness, ws["id"]))
        assert all(RAW_VALUE not in body for body in bodies)

    async with harness.client() as outsider:
        other = await login(harness, outsider, uid="stranger", email="stranger@example.com")
        headers = mutation_headers(other["csrf_token"])
        step = {"kind": "clip", "columns": ["income"], "reason": "x"}
        writes = (
            (f"{base}/open", {"version_id": intake["id"], "purpose": "explore"}),
            (f"{base}/revisions/{revision['number']}/steps", step),
            (f"{base}/revisions/{revision['number']}/steps/x/approve", {}),
            (f"{base}/revisions/{revision['number']}/publish", None),
            (f"{versions}/{intake['id']}/withdraw", {"reason": "mine now"}),
        )
        for path, body in writes:
            answer = await outsider.post(path, json=body, headers=headers)
            assert answer.status_code in (403, 404), (path, answer.text)
        removed = await outsider.delete(
            f"{base}/revisions/{revision['number']}/steps/x", headers=headers
        )
        assert removed.status_code in (403, 404)
        for path in (
            f"{base}/revisions/1/publish-preview",
            f"{versions}/{intake['id']}/lineage",
        ):
            answer = await outsider.get(path)
            assert answer.status_code in (403, 404), (path, answer.text)
