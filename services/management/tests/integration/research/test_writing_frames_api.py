"""The writing frame a researcher picks for a run (logos spec 11, WB-101 to WB-108, WB-201 to
WB-205): only what an admin offers, from a release logos checked, kept with the run, and the
writing waits for it."""

import json
from contextlib import asynccontextmanager
from uuid import UUID

from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_contract.artifacts import HYPOTHESIS_EVIDENCE
from logos_contract.artifacts.writing_bank import (
    FRAME_OPTIONAL,
    PARITY_PASSED,
    PLATFORM_WRITING_BANK_FRAME,
    WritingBankFrame,
)
from sqlalchemy import select

from management.research.models import RunArtifact, StageRun
from management.research.writing_bank import service
from tests.fakes.engines import seed_models
from tests.fakes.fake_engine import FakeEngine
from tests.fakes.writing_bank import FakeWritingBank
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.writing_runs import ENGINES, PIPELINES, install, start_writing

ESWA, CONTEXT = "jr.eswa", "pt.eswa.empirical"
CHECKED = PARITY_PASSED[0]


@asynccontextmanager
async def _env(tmp_path, *, configured=True, checked=True):
    async with open_harness(tmp_path, engines=ENGINES, pipelines=PIPELINES) as h:
        fake = FakeEngine(
            engine_key="writing",
            stage_keys=["writing"],
            input_schemas=[
                PLATFORM_EXPERIMENT_RESULT,
                HYPOTHESIS_EVIDENCE,
                PLATFORM_WRITING_BANK_FRAME,
            ],
            output_schema="writing.manuscript_tree/v1",
            callback_transport=h.transport,
        )
        fakes = install(h, fake)
        bank = FakeWritingBank()
        if checked:
            bank.publish(CHECKED.release, CHECKED.bank_commit)
        h.app.state.writing_bank = bank.client(
            key=None if not configured else "test-only-writing-bank-key"
        )
        async with h.client() as client:
            session = await login(h, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(h, session["user"]["id"])
            h.flow_fakes = fakes
            yield h, client, session, project, fake, bank


async def _start(h, client, session, project):
    return await start_writing(h, client, session, project, h.flow_fakes)


async def _enable(h, session, journal=ESWA):
    async with h.factory() as db:
        await service.set_journal(db, journal, True, UUID(session["user"]["id"]))
        await db.commit()


def _frame_url(project, run):
    return f"{PROJECTS}/{project['id']}/runs/{run['id']}/writing-frame"


async def _confirm(client, session, project, run, **extra):
    return await client.put(
        _frame_url(project, run),
        json={"journal_id": ESWA, "context_id": CONTEXT, **extra},
        headers=mutation_headers(session["csrf_token"]),
    )


async def test_wb106_the_writing_waits_for_a_frame_when_a_bank_is_configured(tmp_path):
    async with _env(tmp_path) as (h, client, session, project, fake, _):
        run = await _start(h, client, session, project)
        assert fake.requests == [], "no engine call before the frame"
        state = (await client.get(_frame_url(project, run))).json()["data"]
        assert state == {"required": True, "awaiting": True, "frame": None, "open_methods": []}
        async with h.factory() as db:
            (row,) = (
                await db.scalars(select(StageRun).where(StageRun.stage_key == "writing"))
            ).all()
            assert row.status == "PENDING" and row.config_snapshot["awaits_frame"] is True


async def test_wb101_a_researcher_sees_only_what_an_admin_enabled(tmp_path):
    async with _env(tmp_path) as (h, client, session, project, _, _):
        listing = (await client.get("/api/v1/writing-bank/journals")).json()["data"]
        assert listing["items"] == []
        await _enable(h, session)
        listing = (await client.get("/api/v1/writing-bank/journals")).json()["data"]
        assert [j["id"] for j in listing["items"]] == [ESWA]
        assert CONTEXT in [c["id"] for c in listing["items"][0]["contexts"]]
        context = await client.get(f"/api/v1/writing-bank/journals/{ESWA}/contexts/{CONTEXT}")
        assert context.status_code == 200 and context.json()["data"]["blueprint"]["sections"]
        other = await client.get(
            "/api/v1/writing-bank/journals/jr.generic-cs-conference/contexts/pt.x"
        )
        assert other.json()["error"]["code"] == "WRITING_BANK_NOT_ENABLED"


async def test_a_context_no_admin_offers_is_refused(tmp_path):
    async with _env(tmp_path) as (h, client, session, project, _, _):
        run = await _start(h, client, session, project)
        response = await _confirm(client, session, project, run)
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "WRITING_BANK_NOT_ENABLED"


async def test_wb106_a_release_logos_has_not_checked_is_refused(tmp_path):
    async with _env(tmp_path, checked=False) as (h, client, session, project, fake, _):
        await _enable(h, session)
        run = await _start(h, client, session, project)
        response = await _confirm(client, session, project, run)
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "WRITING_BANK_RELEASE_UNCHECKED"
        assert fake.requests == []


async def test_wb201_confirming_takes_a_snapshot_and_the_waiting_writing_starts_on_it(tmp_path):
    async with _env(tmp_path) as (h, client, session, project, fake, bank):
        await _enable(h, session)
        run = await _start(h, client, session, project)
        response = await _confirm(
            client,
            session,
            project,
            run,
            designs={
                "observational_evaluation": {
                    "design": "rd.cohort-study",
                    "evidence_type": "evt.cohort",
                }
            },
        )
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["awaiting"] is False and data["started_stage_run_id"]
        frame = data["frame"]
        assert (frame["journal_id"], frame["context_id"]) == (ESWA, CONTEXT)
        assert (frame["bank_release"], frame["bank_commit"]) == (
            CHECKED.release,
            CHECKED.bank_commit,
        )
        assert frame["parity_cases"] == CHECKED.cases
        # The stage got the snapshot beside the results.
        refs = fake.requests[-1].inputs.artifacts
        assert PLATFORM_WRITING_BANK_FRAME in [r.schema_id for r in refs]
        async with h.factory() as db:
            artifact = await db.scalar(
                select(RunArtifact).where(RunArtifact.schema_id == PLATFORM_WRITING_BANK_FRAME)
            )
            stored = h.app.state.file_store
            body = b"".join([chunk async for chunk in stored.open(artifact.storage_key)])
        snapshot = WritingBankFrame.model_validate(json.loads(body))
        assert snapshot.blueprint["inputs"]["template"] == CONTEXT
        assert snapshot.designs["observational_evaluation"].design == "rd.cohort-study"
        # Every collection the stage computes from was read from the bank, once.
        assert bank.asked("/logos/v1/library/rules") == 1
        # A bank released before the metric entries frames the paper all the same, without them.
        assert "metrics" not in snapshot.collections


async def test_the_snapshot_takes_the_banks_metric_entries_where_the_bank_serves_them(tmp_path):
    async with _env(tmp_path) as (h, client, session, project, fake, bank):
        bank.optional = set(FRAME_OPTIONAL)
        await _enable(h, session)
        run = await _start(h, client, session, project)
        response = await _confirm(client, session, project, run)
        assert response.status_code == 200, response.text
        async with h.factory() as db:
            artifact = await db.scalar(
                select(RunArtifact).where(RunArtifact.schema_id == PLATFORM_WRITING_BANK_FRAME)
            )
            stored = h.app.state.file_store
            body = b"".join([chunk async for chunk in stored.open(artifact.storage_key)])
        snapshot = WritingBankFrame.model_validate(json.loads(body))
        assert snapshot.collections["metrics"] == [{"id": "metrics.example", "status": "approved"}]


async def test_wb107_a_run_keeps_the_frame_its_writing_started_on(tmp_path):
    async with _env(tmp_path) as (h, client, session, project, _, _):
        await _enable(h, session)
        run = await _start(h, client, session, project)
        assert (await _confirm(client, session, project, run)).status_code == 200
        again = await _confirm(client, session, project, run)
        assert again.status_code == 409
        assert again.json()["error"]["code"] == "WRITING_FRAME_LOCKED"


async def test_a_stage_that_ran_before_any_frame_leaves_the_frame_open(tmp_path):
    async with _env(tmp_path) as (h, client, session, project, fake, _):
        await _enable(h, session)
        h.flow_fakes["experiment_design"].capabilities.input_schemas.append(
            PLATFORM_WRITING_BANK_FRAME
        )
        run = await _start(h, client, session, project)
        response = await _confirm(client, session, project, run)
        assert response.status_code == 200, response.text
        assert fake.requests, "the waiting writing started"


async def test_without_a_bank_the_writing_starts_at_once_on_the_generic_profile(tmp_path):
    async with _env(tmp_path, configured=False) as (h, client, session, project, fake, _):
        run = await _start(h, client, session, project)
        assert fake.requests, "the stage started"
        refs = fake.requests[-1].inputs.artifacts
        assert PLATFORM_WRITING_BANK_FRAME not in [r.schema_id for r in refs]
        state = (await client.get(_frame_url(project, run))).json()["data"]
        assert state == {"required": False, "awaiting": False, "frame": None, "open_methods": []}


async def test_wb453_a_method_the_record_does_not_fix_is_offered_for_the_researcher(tmp_path):
    async with _env(tmp_path) as (h, client, session, project, _, _):
        run = await _start(h, client, session, project)
        async with h.factory() as db:
            erp = await db.scalar(
                select(RunArtifact).where(RunArtifact.schema_id == PLATFORM_EXPERIMENT_RESULT)
            )
            store = h.app.state.file_store
            doc = json.loads(b"".join([chunk async for chunk in store.open(erp.storage_key)]))
            doc["protocol"]["specification"]["classification"]["methods"] = [
                "observational_evaluation"
            ]
            data = json.dumps(doc).encode()

            async def chunks():
                yield data

            await store.delete(erp.storage_key)
            await store.put(erp.storage_key, chunks())
        state = (await client.get(_frame_url(project, run))).json()["data"]
        (method,) = state["open_methods"]
        assert method["method"] == "observational_evaluation"
        assert [o["design"] for o in method["options"]] == [
            "rd.retrospective-records-study",
            "rd.cohort-study",
            "rd.cross-sectional-study",
        ]


async def test_wb103_a_researcher_reads_the_banks_cards_read_only(tmp_path):
    async with _env(tmp_path) as (_, client, session, project, _, _):
        rules = await client.get("/api/v1/writing-bank/library/rules")
        assert rules.status_code == 200 and rules.json()["data"]["items"]
        entry = await client.get("/api/v1/writing-bank/library/rules/rule.cr.key-concepts-thread")
        assert entry.status_code == 200 and entry.json()["data"]["entry"]["id"]
        admin_only = await client.get("/api/v1/admin/writing-bank/library/rules")
        assert admin_only.status_code == 403
