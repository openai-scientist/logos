"""A confirm bundle: it runs only for code a commit entry of the envelope names, once per commit,
never unseals, and its result goes into the envelope while the job keeps a receipt."""

import hashlib
import io
from uuid import uuid4

import pytest
from logos_contract import JobResult
from logos_contract.jobs import BundleAsk, input_digest
from pydantic import SecretStr
from sqlalchemy import select

from management.datasets.models import Dataset, DatasetVersion
from management.infra.file_store import iter_file
from management.research.jobs.envelope_models import EnvelopeEntryRow, EnvelopeUnseal
from management.research.jobs.models import RunnerJob
from management.research.models import StageDecision
from tests.integration.jobs.test_envelope import (  # noqa: F401  # the fixture is reused
    KEY,
    MARKER,
    SPEC_HASH,
    entry,
    envelope,
    post,
    unseal,
    unseal_body,
    url,
)

RUNNER_KEY = {"X-Service-Key": "runner-service-key-for-tests"}
CODE = "def analyze(frame):\n    return {}\n"
CODE_SHA256 = hashlib.sha256(CODE.encode()).hexdigest()
COMMIT = {"node_id": "node-1", "code_sha256": CODE_SHA256}
SHA = "a" * 64
CLAIM = "/api/v1/internal/runner/jobs/claim"


@pytest.fixture
async def confirming(envelope):  # noqa: F811
    """The envelope fixture's run, now with a stored dataset version and a runner key."""
    harness, db, run, stage = envelope
    harness.app.state.settings.runner_service_key = SecretStr(RUNNER_KEY["X-Service-Key"])
    harness.app.state.settings.job_long_poll_seconds = 0
    key = f"projects/{run.project_id}/datasets/x/{uuid4()}/original.csv"
    stored = await harness.app.state.file_store.put(key, iter_file(io.BytesIO(b"a,b\n1,2\n")))
    dataset = Dataset(
        project_id=run.project_id, name="d", created_by_user_id=run.created_by_user_id
    )
    db.add(dataset)
    await db.flush()
    version = DatasetVersion(
        dataset_id=dataset.id,
        version_number=1,
        storage_key=key,
        original_filename="d.csv",
        size_bytes=stored.size_bytes,
        sha256=stored.sha256,
        row_count=1,
        column_names=["a", "b"],
        source_type="upload",
        created_by_user_id=run.created_by_user_id,
    )
    db.add(version)
    await db.flush()
    run.dataset_version_id = version.id
    # the researcher's approvals of the result sets these tests unseal, as the gate showed them
    for gate_id, shown in APPROVALS.items():
        db.add(
            StageDecision(
                stage_run_id=stage.id,
                gate_id=gate_id,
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
    yield harness, db, stage, version


#: approval gates of the sets the confirm tests unseal, by gate id
APPROVALS = {
    "ask_user-commit": ("commit-1", "confirm:commit-1"),
    "ask_user-timeout": ("H1-main", "confirm:commit-1"),
}


def bundle_body(version, code: str = CODE, **ask) -> dict:
    return {
        "kind": "bundle",
        "dataset_version_id": str(version.id),
        "snapshot_sha256": SHA,
        "bundle": {
            "filename": "d.csv",
            "code": code,
            "columns": ["a", "b"],
            "split": {"fractions": {"exploration": 0.3}},
            **ask,
        },
    }


async def submit(client, stage, version, **kwargs):
    return await client.post(url(stage, "jobs"), json=bundle_body(version, **kwargs), headers=KEY)


async def commit(client, stage, entry_id="commit-1", **result):
    body = entry(entry_id, kind="commit", result=COMMIT | result)
    return await post(client, stage, body)


async def test_a_confirm_without_a_commit_for_its_code_is_refused(confirming):
    harness, db, stage, version = confirming
    async with harness.client() as client:
        none = await submit(client, stage, version, purpose="confirm")
        await commit(client, stage, code_sha256="0" * 64)
        other_code = await submit(client, stage, version, purpose="confirm")
        # positive control: the commit of exactly this code lets the same ask in
        await commit(client, stage, "commit-2")
        allowed = await submit(client, stage, version, purpose="confirm")
    assert [r.status_code for r in (none, other_code)] == [409, 409]
    assert [r.json()["code"] for r in (none, other_code)] == ["COMMIT_REQUIRED"] * 2
    assert allowed.status_code == 201, allowed.text
    (job,) = (await db.scalars(select(RunnerJob))).all()
    assert job.request["bundle"]["commit_sha256"] == CODE_SHA256


async def test_a_confirm_runs_only_with_the_input_its_commit_names(confirming):
    harness, db, stage, version = confirming
    locked = {"input": {"declared_missing": {"a": ["-99"]}}}
    changed = {"input": {"declared_missing": {"a": ["-1"]}}}
    digest = input_digest(BundleAsk.model_validate(bundle_body(version, **locked)["bundle"]))
    async with harness.client() as client:
        await commit(client, stage)  # code stored before the input specification
        specified = await submit(client, stage, version, purpose="confirm", **locked)
        await commit(client, stage, "commit-2", input_sha256=digest)
        other = await submit(client, stage, version, purpose="confirm", **changed)
        same = await submit(client, stage, version, purpose="confirm", **locked)
        # positive control: the stored code still runs with the columns it was written for
        old = await submit(client, stage, version, purpose="confirm")
    assert [r.status_code for r in (specified, other)] == [409, 409]
    assert [r.json()["code"] for r in (specified, other)] == ["INPUT_MISMATCH"] * 2
    assert same.status_code == 201 and old.status_code == 201, (same.text, old.text)


async def test_the_commit_hash_of_a_job_is_the_platforms_never_the_stages(confirming):
    harness, db, stage, version = confirming
    async with harness.client() as client:
        sent = await submit(client, stage, version, commit_sha256=CODE_SHA256)
    assert sent.status_code == 201, sent.text
    (job,) = (await db.scalars(select(RunnerJob))).all()
    assert job.request["bundle"]["commit_sha256"] is None


async def test_a_commit_is_confirmed_once(confirming):
    harness, db, stage, version = confirming
    async with harness.client() as client:
        assert (await commit(client, stage)).status_code == 200
        first = await submit(client, stage, version, purpose="confirm")
        second = await submit(client, stage, version, purpose="confirm")
        # positive control: a second commit of the same code is a second confirm
        assert (await commit(client, stage, "commit-2")).status_code == 200
        third = await submit(client, stage, version, purpose="confirm")
    assert first.status_code == 201 and third.status_code == 201
    assert second.status_code == 409 and second.json()["code"] == "CONFIRM_SPENT"


async def test_a_confirm_result_goes_into_the_envelope_and_never_unseals(confirming):
    harness, db, stage, version = confirming
    marker = repr(MARKER)
    estimate = {
        "value": MARKER,
        "ci_low": 0.0,
        "ci_high": 1.0,
        "ci90_low": 0.0,
        "ci90_high": 1.0,
        "n_used": 1,
    }
    result = {
        "status": "done",
        "runner_version": "1.0",
        "bundle": {"n_rows": 1, "estimate": estimate},
    }
    async with harness.client() as client:
        await commit(client, stage)
        job_id = (await submit(client, stage, version, purpose="confirm")).json()["job_id"]
        assert (await client.post(CLAIM, headers=RUNNER_KEY)).status_code == 200
        done = await client.post(
            f"/api/v1/internal/runner/jobs/{job_id}/result", json=result, headers=RUNNER_KEY
        )
        polled = await client.get(url(stage, f"jobs/{job_id}"), headers=KEY)
        late = await submit(client, stage, version, purpose="confirm")
        released = await unseal(
            client,
            stage,
            unseal_body(("commit-1", "confirm:commit-1"), approval_gate_id="ask_user-commit"),
        )
        after = await submit(client, stage, version, purpose="confirm")
    assert done.status_code == 200, done.text
    state = polled.json()
    assert state["state"] == "finished"
    kept = JobResult.model_validate(state["result"])
    assert kept.bundle is None and kept.receipt.entry_id == "confirm:commit-1"
    assert (kept.status, kept.confirm_failure) == ("done", None)
    (job,) = (await db.scalars(select(RunnerJob))).all()
    assert JobResult.model_validate(job.result).bundle is None
    # nothing the engine or the job table shows holds the value; the unseal releases it
    assert (
        marker not in polled.text
        and marker not in str(job.result)
        and marker not in str(job.request)
    )
    assert late.status_code == 409 and late.json()["code"] == "CONFIRM_SPENT"
    rows = {r.entry_id: r for r in (await db.scalars(select(EnvelopeEntryRow))).all()}
    assert rows["confirm:commit-1"].kind == "confirmatory"
    assert rows["confirm:commit-1"].result["bundle"]["estimate"]["value"] == MARKER
    assert rows["confirm:commit-1"].spec_hash == SPEC_HASH
    # the unseal happened only because the engine asked for it, after the confirm
    assert released.status_code == 200 and marker in released.text
    assert len((await db.scalars(select(EnvelopeUnseal))).all()) == 1
    assert after.status_code == 409 and after.json()["code"] in ("ENVELOPE_CLOSED", "CONFIRM_SPENT")


async def test_a_confirm_whose_code_raises_shows_a_closed_word_and_spends_its_commit(confirming):
    harness, db, stage, version = confirming
    failed = {
        "status": "not_computed",
        "not_computed": "error",
        "runner_version": "1.0",
        "bundle": {"n_rows": 7, "error": {"type": "ValueError", "line": 2, "phase": "analyze"}},
    }
    async with harness.client() as client:
        await commit(client, stage)
        job_id = (await submit(client, stage, version, purpose="confirm")).json()["job_id"]
        await client.post(CLAIM, headers=RUNNER_KEY)
        await client.post(
            f"/api/v1/internal/runner/jobs/{job_id}/result", json=failed, headers=RUNNER_KEY
        )
        polled = await client.get(url(stage, f"jobs/{job_id}"), headers=KEY)
        retry = await submit(client, stage, version, purpose="confirm")
        await commit(client, stage, "commit-2")  # a retry needs a new commit; the hash may repeat
        again = await submit(client, stage, version, purpose="confirm")
    shown = JobResult.model_validate(polled.json()["result"])
    assert (shown.status, shown.confirm_failure) == ("not_computed", "code_error")
    assert shown.bundle is None and shown.error is None and shown.not_computed is None
    assert "ValueError" not in polled.text and '"n_rows"' not in polled.text
    assert retry.status_code == 409 and retry.json()["code"] == "CONFIRM_SPENT"
    assert again.status_code == 201, again.text
    # the full failure waits in the envelope until the unseal
    held = await db.scalar(
        select(EnvelopeEntryRow).where(EnvelopeEntryRow.entry_id == "confirm:commit-1")
    )
    assert held.result["bundle"]["error"]["type"] == "ValueError"


async def test_a_commit_past_the_cap_of_the_lock_is_refused(confirming):
    harness, _, stage, _ = confirming
    cap = harness.app.state.settings.envelope_max_commits
    async with harness.client() as client:
        under = [await commit(client, stage, f"commit-{i}") for i in range(cap)]
        over = await commit(client, stage, "commit-over")
    assert [r.status_code for r in under] == [200] * cap
    assert over.status_code == 409 and over.json()["code"] == "COMMIT_CAP"


async def test_an_unseal_need_not_name_a_commit_but_must_name_every_confirm_result(confirming):
    harness, _, stage, version = confirming
    timed_out = {"status": "not_computed", "not_computed": "timeout", "runner_version": "1.0"}
    async with harness.client() as client:
        await post(client, stage, entry("H1-main"))
        await commit(client, stage)
        job_id = (await submit(client, stage, version, purpose="confirm")).json()["job_id"]
        await client.post(CLAIM, headers=RUNNER_KEY)
        await client.post(
            f"/api/v1/internal/runner/jobs/{job_id}/result", json=timed_out, headers=RUNNER_KEY
        )
        without_confirm = await unseal(client, stage, unseal_body(("H1-main",)))
        released = await unseal(
            client,
            stage,
            unseal_body(("H1-main", "confirm:commit-1"), approval_gate_id="ask_user-timeout"),
        )
    assert without_confirm.status_code == 409
    assert without_confirm.json()["code"] == "ENTRIES_LEFT_OUT"
    assert "confirm:commit-1" in without_confirm.json()["message"]
    assert released.status_code == 200, released.text
    assert {e["entry_id"] for e in released.json()["entries"]} == {
        "H1-main",
        "commit-1",
        "confirm:commit-1",
    }


async def test_a_commit_is_no_confirmatory_result_and_holds_no_number_but_a_hash(confirming):
    harness, db, stage, _ = confirming
    async with harness.client() as client:
        malformed = await post(
            client, stage, entry("commit-x", kind="commit", result={"estimate": MARKER})
        )
        await commit(client, stage)
        refused = await unseal(client, stage, unseal_body(("commit-1",)))
    assert malformed.status_code == 422 and malformed.json()["code"] == "COMMIT_INVALID"
    assert refused.status_code == 409 and refused.json()["code"] == "ENTRIES_MISSING"
    assert not (await db.scalars(select(EnvelopeUnseal))).all()
