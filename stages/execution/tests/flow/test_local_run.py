"""Gate G3: a run on a dataset that stays on the researcher's machine goes all the way to the
evidence records with a fake Local Node, and its records equal the upload run's on the same table
but for the counts the Node rounds down to 10."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from logos_contract.artifacts.evidence import EvidenceRecords
from logos_engine.testing import EngineHarness

from logos_execution import names
from logos_execution.engine import build_spec
from tests.flow.test_engine import POLICY, ScriptedModel, uploaded
from tests.support import world
from tests.support.node import STORAGE_LOCAL, FakeNode

#: The programs both runs compute: the stage's own functions on the same rows.
PROGRAMS = {"H1-main", "H2-main", "H1-fork-1", "H2-fork-1"}
#: The negative control widens its card by one column, which the Node does not release: a gap.
NOT_LOCAL = {"H1-negative-control"}


def inputs(h: EngineHarness, made: world.World, *, local: bool) -> dict[str, Any]:
    add = h.platform.add_input
    refs = [
        add(names.SNAPSHOT, json.dumps(made.snapshot).encode(), "in-snapshot"),
        add(names.PLAN, json.dumps(made.plan).encode(), "in-plan"),
        add(names.LOCK, json.dumps(made.lock).encode(), "in-lock"),
    ]
    if not local:
        refs += [
            add(names.DATASET_FILE, made.primary_csv, "in-primary"),
            add(names.DATASET_FILE, made.validation_csv, "in-validation"),
        ]
    return {"params": STORAGE_LOCAL if local else {}, "artifacts": refs}


async def run(tmp_path: Path, made: world.World, *, local: bool):
    node = FakeNode(made)
    h = EngineHarness(
        build_spec(),
        tmp_path / ("local" if local else "upload"),
        client_factory=lambda role, _config, _usage, _settings: ScriptedModel(),
        settings=world.FAST,
    )
    await h.start()
    h.platform.job_handler = lambda request: node.run_job_blocking(request)
    async with h:
        run = await h.create("light", inputs=inputs(h, made, local=local), permission_policy=POLICY)
        state = await drive_run(h, run)
        assert state["phase"] == "published", state["failure"]["message"]
        files = uploaded(h)
        records = EvidenceRecords.model_validate(json.loads(files["records.json"][1]))
        envelope = dict(h.platform.envelope)
    return state, node, records, envelope


async def drive_run(h: EngineHarness, run: Any) -> dict[str, Any]:
    import asyncio

    for _ in range(900):
        state = await h.state(run)
        if state["phase"] in ("published", "failed", "cancelled"):
            break
        if state["phase"] == "awaiting_researcher":
            gate = state["open_gate"]
            reply = await h.answer(run, gate["gate_id"], action="answer", option_id="approve")
            assert reply.status_code == 200, reply.text
        await asyncio.sleep(0.02)
    else:
        raise AssertionError("the run did not end")
    if state["phase"] == "published":
        await h.wait_delivered(run)
    return state


def comparable(record) -> dict[str, Any]:
    """A record with the fields that hold the run's own identity or the Node's rounded count
    left out."""
    body = record.model_dump(mode="json")
    # the grade moves only by the one gap this fake run has (the missing-data sensitivity)
    for key in ("record_id", "n", "grade", "grade_reasons"):
        body.pop(key, None)
    return body


async def test_a_local_run_reaches_the_evidence_records_and_equals_the_upload_run(tmp_path):
    made = world.build(tmp_path / "world")
    state, node, records, envelope = await run(tmp_path, made, local=True)
    assert state["phase"] == "published", state
    # the table never left: nothing but execution jobs reached the Node
    assert {r.kind for r in node.requests} == {"execution"}
    assert node.ops().count("prelude") == 1
    assert set(envelope) >= PROGRAMS and not NOT_LOCAL & set(envelope)
    # an analysis that needs the rows is posted as a named gap, never as a failure
    gap = envelope["H1-sensitivity"].result["sensitivity"]["gap"]
    assert gap == "Not computed on the Local Node: sensitivity"
    upload_state, _, upload_records, upload_envelope = await run(tmp_path, made, local=False)
    assert upload_state["phase"] == "published", upload_state
    local = {r.analysis_id: r for r in records.records}
    cloud = {r.analysis_id: r for r in upload_records.records}
    assert set(local) >= PROGRAMS and set(cloud) >= PROGRAMS
    for analysis_id in sorted(PROGRAMS):
        assert comparable(local[analysis_id]) == comparable(cloud[analysis_id]), analysis_id
        assert local[analysis_id].n == cloud[analysis_id].n // 10 * 10, analysis_id
        lost = [
            r for r in local[analysis_id].grade_reasons if r not in cloud[analysis_id].grade_reasons
        ]
        assert all("Not computed on the Local Node: sensitivity" in r for r in lost), lost
