"""A run on the researcher's machine reaches the evidence records with a fake Local Node.
The released estimates match the upload run, with counts rounded down to 10 and the missing
independent computation recorded in the claim assessment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from logos_contract.artifacts.evidence import EvidenceRecords
from logos_engine.testing import EngineHarness

from logos_execution import names
from logos_execution.engine import build_spec
from tests.flow.test_engine import ScriptedModel, drive, uploaded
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
        state = await drive(h, made, inputs=inputs(h, made, local=local))
        assert state["phase"] == "published", state
        files = uploaded(h)
        records = EvidenceRecords.model_validate(json.loads(files["records.json"][1]))
        envelope = dict(h.platform.envelope)
    return state, node, records, envelope


def comparable(record) -> dict[str, Any]:
    """Compare the shared evidence fields; check rounded counts and assessment below."""
    body = record.model_dump(mode="json")
    for key in (
        "record_id",
        "n",
        "grade",
        "grade_reasons",
        "second_path",
        "second_path_reason",
        "assessment",
    ):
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
    upload_state, _, upload_records, _ = await run(tmp_path, made, local=False)
    assert upload_state["phase"] == "published", upload_state
    local = {r.analysis_id: r for r in records.records}
    cloud = {r.analysis_id: r for r in upload_records.records}
    assert set(local) >= PROGRAMS and set(cloud) >= PROGRAMS
    for analysis_id in sorted(PROGRAMS):
        assert comparable(local[analysis_id]) == comparable(cloud[analysis_id]), analysis_id
        assert local[analysis_id].n == cloud[analysis_id].n // 10 * 10, analysis_id
        main = analysis_id.endswith("-main")
        if main:
            assert cloud[analysis_id].second_path == "equal", analysis_id
            assert local[analysis_id].second_path == "unproven", analysis_id
            assert local[analysis_id].second_path_reason == (
                "Not computed on the Local Node: independent recomputation"
            )
            assert local[analysis_id].assessment is not None
            assert local[analysis_id].assessment.value == "inconclusive", analysis_id
            assert "not_computed" in local[analysis_id].assessment.codes, analysis_id
        else:
            assert local[analysis_id].assessment == cloud[analysis_id].assessment, analysis_id
        added = set(local[analysis_id].grade_reasons) - set(cloud[analysis_id].grade_reasons)
        if main:
            assert "computed once: the second, independent computation did not run" in added
            added.remove("computed once: the second, independent computation did not run")
        assert added <= {"missing-data sensitivity: Not computed on the Local Node: sensitivity"}
