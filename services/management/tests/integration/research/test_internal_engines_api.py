import hashlib

import pytest
from logos_contract import ArtifactMeta, EventBatch

from management.research.models import RunArtifact, StageRun
from tests.helpers.research import lifecycle, open_pipeline


@pytest.fixture
async def pipeline(tmp_path):
    async with open_pipeline(tmp_path) as state:
        yield state


KEY = {"X-Service-Key": "test-service-key"}


def path(stage, engine=None):
    return f"/api/v1/internal/engines/{engine or stage.engine_key}/runs/{stage.id}"


async def send(client, stage, events, **kwargs):
    return await client.post(
        path(stage) + "/events",
        json=EventBatch(events=events).model_dump(mode="json", by_alias=True),
        headers=kwargs.pop("headers", KEY),
        **kwargs,
    )


async def upload(client, stage, content=b"{}", version=1, sha=None):
    meta = ArtifactMeta(
        schema="hypothesis.hypotheses/v2",
        version=version,
        primary=True,
        filename="result.json",
        media_type="application/json",
        sha256=sha or hashlib.sha256(content).hexdigest(),
        metadata={"source": "test"},
    )
    return await client.post(
        path(stage) + "/artifacts",
        data={"meta": meta.model_dump_json(by_alias=True)},
        files={"file": ("result.json", content)},
        headers=KEY,
    )


async def test_wrong_key_and_other_engine_cannot_write_stage_run(pipeline):
    harness, _, _, stage, _ = pipeline
    event = lifecycle("run.phase_changed", phase="drafting", payload={"from": None})
    async with harness.client() as client:
        wrong = await send(client, stage, [event], headers={"X-Service-Key": "wrong"})
        assert wrong.status_code == 401 and set(wrong.json()) == {"code", "message"}
        other = await client.post(
            path(stage, "experiment_design") + "/events",
            json=EventBatch(events=[event]).model_dump(mode="json", by_alias=True),
            headers=KEY,
        )
        assert other.status_code == 404


async def test_events_contiguous_gap_duplicates_and_closed_stage(pipeline):
    harness, db, run, stage, _ = pipeline
    event = lifecycle("run.phase_changed", phase="drafting", payload={"from": None})
    async with harness.client() as client:
        first = await send(client, stage, [event])
        assert first.status_code == 200, first.text
        assert first.json() == {"accepted": 1, "skipped": 0}
        assert (await send(client, stage, [event])).json() == {"accepted": 0, "skipped": 1}
        gap = await send(client, stage, [event.model_copy(update={"source_seq": 3})])
        assert gap.status_code == 409 and gap.json()["code"] == "EVENT_GAP"
        assert gap.json()["delivered_seq"] == 1
        changed = event.model_copy(update={"payload": {"from": "reviewing"}})
        conflict = await send(client, stage, [changed])
        assert conflict.status_code == 409 and conflict.json()["code"] == "EVENT_CONFLICT"
        # The stage's record cannot be trusted any more: it fails openly, with the reason named.
        await db.refresh(stage)
        assert (stage.status, stage.failure["code"]) == ("FAILED", "ENGINE_EVENT_CONFLICT")
        closed = await send(client, stage, [event])
        assert closed.status_code == 409 and closed.json()["code"] == "STAGE_CLOSED"
        # The tokens the engine spent before it stopped are still booked; nothing else is taken.
        cost = lifecycle(
            "run.cost",
            seq=2,
            payload={"usage": {"stage": {"input_tokens": 300, "output_tokens": 200}}},
        )
        then = lifecycle(
            "run.phase_changed", phase="reviewing", payload={"from": "drafting"}, seq=3
        )
        late = await send(client, stage, [cost, then])
        assert late.status_code == 409 and late.json()["code"] == "STAGE_CLOSED"
        await db.refresh(stage)
        assert (stage.status, stage.tokens_used, stage.last_source_seq) == ("FAILED", 500, 2)


async def test_artifact_upload_hash_idempotence_and_download_scope(pipeline):
    harness, db, run, stage, _ = pipeline
    async with harness.client() as client:
        bad = await upload(client, stage, sha="0" * 64)
        assert bad.status_code == 422 and bad.json()["code"] == "SHA256_MISMATCH"
        first = await upload(client, stage)
        assert first.status_code == 201, first.text
        artifact_id = first.json()["artifact_id"]
        assert (await upload(client, stage)).json()["artifact_id"] == artifact_id
        assert (await upload(client, stage, content=b"different")).status_code == 409
        assert (await upload(client, stage, content=b"second", version=2)).status_code == 201
        url = f"/api/v1/internal/engines/experiment_design/artifacts/{artifact_id}"
        assert (await client.get(url, headers=KEY)).status_code == 404
        db.add(
            StageRun(
                research_run_id=run.id,
                iteration=1,
                stage_key="experiment_design",
                engine_key="experiment_design",
                status="PENDING",
            )
        )
        await db.commit()
        downloaded = await client.get(url, headers=KEY)
        assert downloaded.status_code == 200 and downloaded.content == b"{}"
        assert "attachment" in downloaded.headers["content-disposition"]
    artifact = await db.get(RunArtifact, __import__("uuid").UUID(artifact_id))
    assert artifact.artifact_metadata == {"source": "test"}


async def test_engine_route_rejects_missing_key_before_body(pipeline):
    harness, _, _, stage, _ = pipeline

    async def unread_body():
        raise AssertionError("Unauthorized body was read")
        yield b"never"

    async with harness.client() as client:
        response = await client.post(path(stage) + "/artifacts", content=unread_body())
        assert response.status_code == 401
        assert response.json()["code"] == "SERVICE_KEY_INVALID"
