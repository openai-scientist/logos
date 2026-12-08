"""A version published from a data Workspace hands its research contract to the run that reads
it: the snapshot carries it whole, and a column the Workspace forbids is a leakage flag, the one
the hypothesis stage reads. The Workspace states the fact; the hypothesis stage decides."""

from logos_contract.handoff import DatasetSnapshot
from logos_hypothesis.snapshot_view import leaking

from logos_dataset.handoff import build_snapshot
from tests.support import prepared

CONTRACT = {
    "schema_version": "1.3",
    "outcome": "y",
    "constraints": [
        {"kind": "forbidden_column", "columns": ["Pay"], "value": None, "binding": True,
         "rule": "known only after the outcome: never a predictor", "based_on": ["v1"]},
        {"kind": "learn_in_fold", "columns": ["Age"], "value": {"step": "fill_mean"},
         "binding": True, "rule": "fit this step inside each fold", "based_on": ["v1"]},
    ],
    "candidate_questions": [{"text": "Why do half of them sit in one group?"}],
    "limitations": [{"id": "l1", "kind": "kept_as_is", "text": "999 kept", "columns": ["Pay"]}],
    "dictionary": [{"column": "Pay", "meaning": "the pay", "role": "measure", "sourced": True}],
}  # fmt: skip


def test_the_contract_reaches_the_snapshot_and_the_hypothesis_stage_sees_the_forbidden_column(
    tmp_path,
):
    _, ws = prepared(tmp_path, dataset={"research_contract": CONTRACT})
    snapshot = build_snapshot(ws)
    assert snapshot.research_contract == CONTRACT
    dumped = snapshot.model_dump(mode="json")
    assert "Pay" in leaking(dumped)  # what the hypothesis stage reads to refuse a predictor
    flag = next(c for c in dumped["data_checks"] if c["id"] == "leakage:Pay")
    assert flag["flag"] == "forbidden_by_data_workspace" and "after the outcome" in flag["rule"]
    assert DatasetSnapshot.model_validate(dumped).research_contract == CONTRACT


def test_a_run_on_a_table_from_no_workspace_has_no_contract_and_keeps_its_hash(tmp_path):
    _, ws = prepared(tmp_path)
    snapshot = build_snapshot(ws)
    assert snapshot.research_contract == {}
    assert "research_contract" not in snapshot.model_dump(mode="json")
