"""The additive ``execution`` job kind: a Local Node computes a stage's prelude or a program."""

import pytest
from pydantic import ValidationError

from logos_contract import (
    AnalysisPlan,
    DatasetSnapshot,
    ExecutionAsk,
    JobRequest,
    JobResult,
    Lock,
)
from logos_contract.artifacts.dataset import DataCard
from logos_contract.artifacts.experiment_design import IndexedExperiment

SNAPSHOT = DatasetSnapshot(id="s1", version=1)
PLAN = AnalysisPlan(id="p1", version=1)
SHA = "a" * 64


def ask(**changes):
    return {
        "op": "prelude",
        "filename": "data.csv",
        "snapshot": SNAPSHOT,
        "plan": PLAN,
        "min_cell": 5,
    } | changes


def request(**changes):
    return {
        "kind": "execution",
        "dataset_version_id": "dv1",
        "snapshot_sha256": SHA,
    } | changes


def test_an_execution_job_carries_its_ask():
    with pytest.raises(ValidationError):
        JobRequest(**request(execution=None))
    JobRequest(**request(execution=ExecutionAsk(**ask())))


def test_a_program_op_needs_its_program_and_card():
    with pytest.raises(ValidationError):
        ExecutionAsk(**ask(op="program"))
    program = IndexedExperiment(
        experiment_id="E1",
        plan_section="s",
        type="analysis",
        hypothesis_ids=["H1"],
        datasets=["D1"],
        baselines=[],
        metrics=[],
        controls=[],
    )
    card = DataCard.model_validate(
        {
            "title": "t",
            "n_rows": 1,
            "n_columns": 1,
            "source": {"filename": "data.csv", "format": "csv", "sha256": SHA},
            "variables": [
                {
                    "name": "x",
                    "position": 0,
                    "type": "numeric",
                    "measure": "scale",
                    "measure_source": "file",
                    "summary": {"n_valid": 1, "n_missing": 0},
                }
            ],
        }
    )
    lock = Lock(
        id="l1",
        version=1,
        spec_hash="h",
        program_hash="h",
        golden_outputs_hash="h",
        snapshot_version=1,
        split_digest="h",
        locked_by="u",
        locked_at="t",
    )
    value = ExecutionAsk(**ask(op="program", program=program, card=card, lock=lock))
    assert value.permutation_k == 0 and value.kind == "main"


def test_an_execution_result_round_trips():
    result = JobResult(
        status="done", runner_version="x", execution={"estimate": None, "n_used": 0}
    )
    assert JobResult.model_validate(result.model_dump(mode="json")) == result


def test_older_kinds_are_unchanged():
    with pytest.raises(ValidationError):
        JobRequest(kind="table", dataset_version_id="dv1", snapshot_sha256=SHA)
    value = JobRequest(**request(kind="describe"))
    assert value.execution is None
