"""The envelope and unseal routes: results held per lock, released together after one unseal."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from logos_contract import EXPERIMENT_DESIGN_EXP_PLAN, EnvelopeEntry, UnsealRequest, result_sha256
from logos_contract.handoff import HANDOFF_SCHEMAS, Lock
from pydantic import SecretStr
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.infra.file_store import put_json
from management.research.jobs.envelope_models import EnvelopeEntryRow, EnvelopeUnseal
from management.research.models import (
    ProjectRecord,
    RunArtifact,
    RunEvent,
    StageDecision,
    StageRun,
)
from tests.helpers.identity import login
from tests.helpers.projects import PROJECTS
from tests.helpers.research import open_pipeline, open_pipeline_api

KEY = {"X-Service-Key": "execution-test-key"}
SPEC_HASH = "s" * 64
LOCK = Lock(
    id="lock-1",
    version=1,
    spec_hash=SPEC_HASH,
    program_hash="p" * 64,
    golden_outputs_hash="g" * 64,
    snapshot_version=1,
    split_digest="d" * 64,
    locked_by="engine",
    locked_at="2026-11-01T00:00:00.000000Z",
)
#: A value no response or event may show before the unseal.
MARKER = 0.123456789
DESIGN = EXPERIMENT_DESIGN_EXP_PLAN.split(".")[0]
#: The question gate of the execution stage that the researcher answered with approve.
APPROVED_GATE = "ask_user-1"
#: The results the researcher was shown at that gate.
SHOWN = ("H1-main", "H2-main", "H1-fork")


@pytest.fixture
async def envelope(tmp_path):
    """A run with an accepted experiment design stage that holds the lock, and a running
    execution stage run."""
    async with open_pipeline(tmp_path) as (harness, db, run, _first, _):
        harness.app.state.settings.engines["execution"] = EngineSettings(
            base_url="http://execution.test", service_key=SecretStr(KEY["X-Service-Key"])
        )
        design = StageRun(
            research_run_id=run.id, stage_key=DESIGN, engine_key=DESIGN, status="ACCEPTED"
        )
        execution = StageRun(
            research_run_id=run.id, stage_key="execution", engine_key="execution", status="RUNNING"
        )
        db.add_all([design, execution])
        await db.flush()
        # what the researcher and others answered at the stage's question gates
        for gate_id, option_id, actor, user, gate_action in (
            (APPROVED_GATE, "approve", "user", run.created_by_user_id, "execution.unseal"),
            ("ask_user-2", "not_now", "user", run.created_by_user_id, "execution.unseal"),
            ("ask_user-3", "approve", "system", None, "execution.unseal"),
            ("ask_user-4", "approve", "user", run.created_by_user_id, "execution.deviate"),
            ("ask_user-5", "approve", "user", run.created_by_user_id, None),
        ):
            db.add(
                StageDecision(
                    stage_run_id=execution.id,
                    gate_id=gate_id,
                    action="answer_gate",
                    payload={"option_id": option_id}
                    | ({"gate_action": gate_action} if gate_action else {})
                    | {"shown_lock_id": "lock-1", "shown_entry_ids": sorted(SHOWN)},
                    actor=actor,
                    decided_by_user_id=user,
                )
            )
        await store_lock(harness, db, run, design, LOCK)
        await db.commit()
        yield harness, db, run, execution


async def store_lock(harness, db, run, design, lock: Lock) -> None:
    key = f"runs/{run.id}/{uuid4()}.json"
    stored = await put_json(harness.app.state.file_store, key, lock.model_dump(mode="json"))
    db.add(
        RunArtifact(
            run_id=run.id,
            stage_run_id=design.id,
            schema_id=HANDOFF_SCHEMAS[Lock],
            version=1,
            kind="other",
            filename="lock.json",
            content_type="application/json",
            storage_key=key,
            size_bytes=stored.size_bytes,
            sha256=stored.sha256,
        )
    )


def url(stage, word: str) -> str:
    return f"/api/v1/internal/engines/{stage.engine_key}/runs/{stage.id}/{word}"


def entry(entry_id: str, kind: str = "confirmatory", **more) -> dict:
    result = more.pop("result", {"estimate": MARKER, "id": entry_id})
    body = EnvelopeEntry(
        lock_id="lock-1",
        spec_hash=SPEC_HASH,
        entry_id=entry_id,
        kind=kind,
        job_id="job-1",
        finished_at="2026-11-01T00:00:00.000000Z",
        result=result,
        result_sha256=result_sha256(result),
    ).model_dump(mode="json")
    return body | more


def unseal_body(entry_ids=("H1-main", "H2-main", "H1-fork"), **more) -> dict:
    return (
        UnsealRequest(
            lock_id="lock-1",
            spec_hash=SPEC_HASH,
            entry_ids=list(entry_ids),
            approved_by="user",
            approval_gate_id=APPROVED_GATE,
            contract_status={},
        ).model_dump(mode="json")
        | more
    )


async def post(client, stage, body, headers=KEY):
    return await client.post(url(stage, "envelope"), json=body, headers=headers)


async def unseal(client, stage, body=None, headers=KEY):
    return await client.post(url(stage, "unseal"), json=body or unseal_body(), headers=headers)


async def post_all(client, stage) -> list:
    return [
        await post(client, stage, entry("H1-main")),
        await post(client, stage, entry("H2-main")),
        await post(client, stage, entry("H1-fork", kind="robustness")),
    ]


async def test_a_post_is_idempotent_and_another_digest_for_the_entry_is_refused(envelope):
    harness, db, _, stage = envelope
    async with harness.client() as client:
        first = await post(client, stage, entry("H1-main"))
        again = await post(client, stage, entry("H1-main"))
        changed = await post(client, stage, entry("H1-main", result={"estimate": 9}))
    assert first.status_code == 200, first.text
    assert first.json()["entry_id"] == "H1-main" and first.json()["received_at"].endswith("Z")
    assert again.json() == first.json()
    assert changed.status_code == 409 and changed.json()["code"] == "ENVELOPE_ENTRY_CONFLICT"
    (row,) = (await db.scalars(select(EnvelopeEntryRow))).all()
    assert row.result == {"estimate": MARKER, "id": "H1-main"}


async def test_a_post_for_a_lock_the_run_does_not_have_is_refused(envelope):
    harness, _, _, stage = envelope
    async with harness.client() as client:
        other_lock = await post(client, stage, entry("H1-main", lock_id="other"))
        other_spec = await post(client, stage, entry("H1-main", spec_hash="x" * 64))
    for refused in (other_lock, other_spec):
        assert refused.status_code == 409 and refused.json()["code"] == "LOCK_UNKNOWN"


async def test_a_post_for_a_run_without_an_accepted_design_has_no_lock(envelope):
    harness, db, _, stage = envelope
    design = await db.scalar(select(StageRun).where(StageRun.engine_key == DESIGN))
    design.status = "COMPLETED"
    await db.commit()
    async with harness.client() as client:
        refused = await post(client, stage, entry("H1-main"))
    assert refused.status_code == 409 and refused.json()["code"] == "LOCK_UNKNOWN"


async def test_an_unseal_is_refused_without_a_lock_a_matching_spec_or_every_entry(envelope):
    harness, _, _, stage = envelope
    async with harness.client() as client:
        await post_all(client, stage)
        no_lock = await unseal(client, stage, unseal_body(lock_id="other"))
        wrong_spec = await unseal(client, stage, unseal_body(spec_hash="x" * 64))
        missing = await unseal(client, stage, unseal_body(("H1-main", "H2-main", "H1-fork", "H3")))
        subset = await unseal(client, stage, unseal_body(("H1-main", "H2-main")))
    assert [r.status_code for r in (no_lock, wrong_spec, missing, subset)] == [409] * 4
    assert no_lock.json()["code"] == "LOCK_UNKNOWN"
    assert wrong_spec.json()["code"] == "LOCK_UNKNOWN"
    assert missing.json()["code"] == "ENTRIES_MISSING"
    assert "H3" in missing.json()["message"]
    assert subset.json()["code"] == "ENTRIES_LEFT_OUT"
    assert "H1-fork" in subset.json()["message"]


async def test_an_unseal_without_a_confirmatory_entry_is_refused(envelope):
    harness, _, _, stage = envelope
    async with harness.client() as client:
        await post(client, stage, entry("H1-fork", kind="robustness"))
        refused = await unseal(client, stage, unseal_body(("H1-fork",)))
    assert refused.status_code == 409 and refused.json()["code"] == "ENTRIES_MISSING"


async def test_an_unseal_the_user_approves_releases_the_results_and_records_who_approved(envelope):
    harness, db, _, stage = envelope
    marker = repr(MARKER)
    async with harness.client() as client:
        posted = await post_all(client, stage)
        released = await unseal(client, stage, unseal_body(approved_by="user"))
        again = await unseal(client, stage)
    assert released.status_code == 200, released.text
    assert released.json()["approved_by"] == "user"
    # the first answer stands: a later request does not change who approved
    assert again.json() == released.json()
    assert (await db.scalars(select(EnvelopeUnseal))).one().approved_by == "user"
    # nothing showed the value before the approval, and the release does
    assert not any(marker in response.text for response in posted)
    assert marker in released.text


async def test_an_approval_covers_only_the_results_that_were_shown(envelope):
    harness, db, run, stage = envelope
    shown = (*SHOWN, "H3-main")
    db.add(
        StageDecision(
            stage_run_id=stage.id,
            gate_id="ask_user-6",
            action="answer_gate",
            payload={
                "option_id": "approve",
                "gate_action": "execution.unseal",
                "shown_lock_id": "lock-1",
                "shown_entry_ids": sorted(shown),
            },
            actor="user",
            decided_by_user_id=run.created_by_user_id,
        )
    )
    await db.commit()
    async with harness.client() as client:
        await post_all(client, stage)
        await post(client, stage, entry("H3-main"))
        # the researcher saw three results at this gate; the envelope holds a fourth
        refused = await unseal(client, stage, unseal_body(shown))
        # positive control: the gate that showed all four releases them
        released = await unseal(client, stage, unseal_body(shown, approval_gate_id="ask_user-6"))
    assert refused.status_code == 409 and refused.json()["code"] == "UNSEAL_NOT_APPROVED"
    assert released.status_code == 200, released.text


@pytest.mark.parametrize(
    "more",
    [
        {"approved_by": "auto", "approval_gate_id": None},
        {"approved_by": "auto"},  # an automatic approval is refused even with an answered gate
        {"approval_gate_id": None},
        {"approval_gate_id": "ask_user-2"},  # the researcher answered not now
        {"approval_gate_id": "ask_user-3"},  # approve, but the system answered
        {"approval_gate_id": "ask_user-9"},  # no such gate
        {"approval_gate_id": "ask_user-4"},  # the researcher approved another decision
        {"approval_gate_id": "ask_user-5"},  # approve, at a gate that names no decision
    ],
)
async def test_an_unseal_the_researcher_did_not_approve_releases_nothing(envelope, more):
    harness, db, run, stage = envelope
    marker = repr(MARKER)
    async with harness.client() as client:
        await post_all(client, stage)
        refused = await unseal(client, stage, unseal_body(**more))
        # positive control: the same request with the approved gate releases
        released = await unseal(client, stage)
    assert refused.status_code == 409 and refused.json()["code"] == "UNSEAL_NOT_APPROVED"
    assert marker not in refused.text
    events = (await db.scalars(select(RunEvent).where(RunEvent.run_id == run.id))).all()
    assert not any(marker in f"{e.summary} {e.payload} {e.refs}" for e in events)
    assert released.status_code == 200 and marker in released.text
    assert (await db.scalars(select(EnvelopeUnseal))).one().approved_by == "user"


async def test_an_unseal_needs_a_gate_of_its_own_stage_run(envelope):
    harness, db, run, stage = envelope
    other = StageRun(
        research_run_id=run.id, stage_key="execution", engine_key="execution", status="RUNNING"
    )
    db.add(other)
    await db.commit()
    async with harness.client() as client:
        await post_all(client, stage)
        refused = await unseal(client, other, unseal_body())
    assert refused.status_code == 409 and refused.json()["code"] == "UNSEAL_NOT_APPROVED"


async def test_no_response_or_event_shows_a_result_before_the_unseal_and_the_unseal_does(envelope):
    harness, db, run, stage = envelope
    marker = repr(MARKER)
    async with harness.client() as client:
        before = await post_all(client, stage)
        before.append(await unseal(client, stage, unseal_body(("H1-main",))))
        before.append(await post(client, stage, entry("H1-main", result={"other": 1})))
        released = await unseal(client, stage)
    events = (await db.scalars(select(RunEvent).where(RunEvent.run_id == run.id))).all()
    shown = [response.text for response in before] + [
        f"{event.summary} {event.payload} {event.refs}" for event in events
    ]
    assert before and events
    assert not any(marker in text for text in shown)
    # Positive control: the same matcher finds the value where it is released.
    assert marker in released.text
    body = released.json()
    results = {e["entry_id"]: e["result"] for e in body["entries"]}
    assert results["H1-main"] == {"estimate": MARKER, "id": "H1-main"}
    assert set(results) == {"H1-main", "H2-main", "H1-fork"}
    receipts = {r.json()["entry_id"]: r.json()["received_at"] for r in before[:3]}
    assert body["last_confirmatory_at"] == max(receipts["H1-main"], receipts["H2-main"])
    assert body["unsealed_at"] > body["last_confirmatory_at"]
    assert body["approved_by"] == "user" and body["lock_id"] == "lock-1"


async def test_a_second_unseal_returns_the_first_answer_and_a_new_entry_is_closed_out(envelope):
    harness, db, _, stage = envelope
    async with harness.client() as client:
        receipts = await post_all(client, stage)
        first = await unseal(client, stage)
        second = await unseal(client, stage)
        late = await post(client, stage, entry("H2-fork", kind="robustness"))
        retried = await post(client, stage, entry("H1-main"))
    assert first.status_code == 200, first.text
    assert second.json() == first.json()
    assert len((await db.scalars(select(EnvelopeUnseal))).all()) == 1
    assert late.status_code == 409 and late.json()["code"] == "ENVELOPE_CLOSED"
    assert retried.json() == receipts[0].json()


async def test_the_routes_need_the_engines_service_key(envelope):
    harness, db, _, stage = envelope
    async with harness.client() as client:
        for headers in ({}, {"X-Service-Key": "wrong"}):
            assert (await post(client, stage, entry("H1-main"), headers)).status_code == 401
            assert (await unseal(client, stage, None, headers)).status_code == 401
    assert not (await db.scalars(select(EnvelopeEntryRow))).all()


async def test_a_stage_run_that_is_closed_or_unknown_takes_no_result(envelope):
    harness, db, _, stage = envelope
    async with harness.client() as client:
        wrong_engine = await client.post(
            f"/api/v1/internal/engines/hypothesis/runs/{stage.id}/envelope",
            json=entry("H1-main"),
            headers={"X-Service-Key": "test-service-key"},
        )
        stage.status = "STOPPED"
        await db.commit()
        closed = await post(client, stage, entry("H1-main"))
    assert wrong_engine.status_code == 404
    assert closed.status_code == 409 and closed.json()["code"] == "STAGE_CLOSED"


async def test_the_ledger_of_a_run_is_for_its_members_and_keeps_a_claim_sealed_until_the_unseal(
    tmp_path,
):
    async with open_pipeline_api(tmp_path) as (harness, client, _session, project, run, _fakes):
        path = f"{PROJECTS}/{project['id']}/runs/{run['id']}/ledger"
        lines = [
            {"id": "l-claim", "kind": "decision", "subject": "claim:H1", "source": "agent"},
            {"id": "l-fact", "kind": "fact", "subject": "column_type:age", "source": "data"},
        ]
        for line in lines:
            line.update(state="suggested", by="agent")
        key = f"runs/{run['id']}/{uuid4()}.json"
        stored = await put_json(harness.app.state.file_store, key, {"ledger": lines})
        async with harness.factory() as db:
            db.add(
                RunArtifact(
                    run_id=UUID(run["id"]),
                    schema_id=HANDOFF_SCHEMAS[Lock],
                    version=1,
                    kind="other",
                    filename="handoff.json",
                    content_type="application/json",
                    storage_key=key,
                    size_bytes=stored.size_bytes,
                    sha256=stored.sha256,
                )
            )
            await db.commit()
        async with harness.client() as stranger:
            await login(harness, stranger, uid="stranger", email="stranger@example.com")
            outside = await stranger.get(path)
        sealed = await client.get(path)
        async with harness.factory() as db:
            now = datetime.now(UTC)
            db.add(
                EnvelopeUnseal(
                    research_run_id=UUID(run["id"]),
                    lock_id="lock-1",
                    unsealed_at=now,
                    last_confirmatory_at=now,
                    approved_by="user",
                )
            )
            await db.commit()
        opened = await client.get(path)
    assert outside.status_code == 404
    # before the unseal a line that rests on a confirmatory result stays out
    assert [i["id"] for i in sealed.json()["data"]["items"]] == ["l-fact"]
    # positive control: after a valid unseal the same line is listed
    assert [i["id"] for i in opened.json()["data"]["items"]] == ["l-claim", "l-fact"]


async def test_the_live_project_view_holds_no_sealed_result_and_needs_the_service_key(envelope):
    harness, db, run, stage = envelope
    other = StageRun(
        research_run_id=run.id, stage_key="hypothesis", engine_key="hypothesis", status="RUNNING"
    )
    db.add(other)
    await db.flush()
    # a request for the stage that reads, carrying a result number a careless writer stored
    db.add(
        ProjectRecord(
            project_id=run.project_id,
            run_id=run.id,
            stage_run_id=other.id,
            kind="request",
            observed_at=datetime.now(UTC),
            source="model",
            payload={
                "to": "execution",
                "request_kind": "revisit",
                "reasons": ["the outcome is a count"],
                "request_state": "open",
                "estimate": MARKER,
                "p": MARKER,
            },
        )
    )
    await db.commit()
    async with harness.client() as client:
        await post(client, stage, entry("H1-main"))
        live = await client.get(url(stage, "project-view"), headers=KEY)
        anonymous = await client.get(url(stage, "project-view"))
    assert anonymous.status_code == 401
    assert live.status_code == 200, live.text
    assert str(MARKER) not in live.text
    # positive control: the request itself is shown to the scope it is addressed to
    assert [r["reasons"] for r in live.json()["requests"]] == [["the outcome is a count"]]
