import math
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from logos_contract import (
    CONTRACT_VERSION,
    Attempt,
    Estimate,
    EvidenceRecord,
    EvidenceRecords,
    JobLimits,
    JobRequest,
    JobResult,
    JobState,
    LocalDatasetRegistered,
    LocalDatasetRegistration,
    NextStep,
    ProfileResult,
    Seal,
)
from logos_contract.paths import (
    CALLBACK_JOB,
    CALLBACK_JOBS,
    RUNNER_CLAIM,
    RUNNER_DATASET,
    RUNNER_DATASETS,
    RUNNER_RESULT,
)

SHA = "a" * 64
ESTIMATE = dict(
    metric="mean_difference",
    value=0.4,
    ci_low=0.1,
    ci_high=0.7,
    ci90_low=0.15,
    ci90_high=0.65,
    p_value=0.01,
    n_used=120,
)
BASE = dict(dataset_version_id="d1", snapshot_sha256=SHA)
TABLE_ASK = {"filename": "d.csv", "calls": [{"op": "hash"}]}
REQUEST = BASE | dict(kind="table", table=TABLE_ASK)
CARD = {
    "title": "Survey",
    "n_rows": 12,
    "n_columns": 1,
    "source": {"filename": "d.csv", "format": "csv", "sha256": SHA},
    "variables": [
        {
            "name": "x",
            "position": 0,
            "type": "numeric",
            "measure": "scale",
            "measure_source": "code",
            "summary": {"n_valid": 12, "n_missing": 0},
        }
    ],
}


def _roundtrip(model, value):
    first = model.model_validate(value)
    dumped = first.model_dump(mode="json", by_alias=True)
    assert model.model_validate(dumped).model_dump(mode="json", by_alias=True) == dumped
    return first


def test_job_request_round_trips_with_default_limits():
    request = _roundtrip(JobRequest, REQUEST)
    assert request.limits == JobLimits(max_seconds=1800)
    assert request.table.calls[0].op == "hash"


def test_job_result_and_state_round_trip():
    result = _roundtrip(JobResult, dict(status="done", table=[{"hash": SHA}], runner_version="1"))
    state = _roundtrip(JobState, dict(job_id="j1", state="finished", result=result.model_dump()))
    assert state.result is not None and state.result.table == [{"hash": SHA}]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_estimate_rejects_non_finite_numbers(bad):
    with pytest.raises(ValidationError):
        Estimate.model_validate(ESTIMATE | dict(value=bad))
    with pytest.raises(ValidationError):
        Estimate.model_validate(ESTIMATE | dict(p_value=bad))


def test_seal_round_trips_and_needs_a_datetime():
    seal = dict(
        seal_id="s1",
        research_run_id="r1",
        plan_sha256=SHA,
        spec_sha256=SHA,
        case_version=2,
        dataset_version_id="d1",
        snapshot_sha256=SHA,
        card_sha256=SHA,
        split_mask_sha256=None,
        confirmatory=False,
        created_at=datetime(2026, 10, 25, tzinfo=UTC),
    )
    assert _roundtrip(Seal, seal).created_at.year == 2026
    with pytest.raises(ValidationError):
        Seal.model_validate(seal | dict(created_at="not a time"))


def test_job_paths_name_their_parameters():
    assert CALLBACK_JOBS == "/jobs"
    assert CALLBACK_JOB.format(job_id="j1") == "/jobs/j1"
    assert RUNNER_CLAIM == "/internal/runner/jobs/claim"
    assert RUNNER_RESULT.format(job_id="j1") == "/internal/runner/jobs/j1/result"
    assert RUNNER_DATASET.format(job_id="j1") == "/internal/runner/jobs/j1/dataset"


def _record(**over):
    data = dict(
        record_id="run1/E1",
        analysis_id="E1",
        hypothesis_ids=["H1"],
        role="primary",
        verdict="supported",
        reason="p_and_direction",
        confirmatory=True,
        grade="A",
        seal_id="seal1",
        spec_sha256=SHA,
        snapshot_sha256=SHA,
    )
    data.update(over)
    return data


def test_an_evidence_records_artifact_round_trips():
    records = EvidenceRecords(
        engine_run_id="run1",
        records=[EvidenceRecord(**_record())],
        attempts=[
            Attempt(attempt_id="run1/job-1", number=1, status="done", record_ids=["run1/E1"])
        ],
    )
    assert EvidenceRecords.model_validate_json(records.model_dump_json(by_alias=True)) == records
    assert records.model_dump(by_alias=True)["schema"] == "evidence.records/v1"


def test_the_contract_version_is_1_0_0():
    assert CONTRACT_VERSION == "1.0.0"


def test_next_step_round_trips():
    step = NextStep(
        suggestion="pivot",
        action="send_back",
        target_stage_key="hypothesis",
        rule="a primary hypothesis is not supported",
        record_ids=["run1/E1"],
    )
    records = EvidenceRecords(engine_run_id="run1", next_step=step)
    assert EvidenceRecords.model_validate_json(records.model_dump_json(by_alias=True)) == records
    with pytest.raises(ValidationError):
        NextStep(suggestion="stop", action="accept", rule="x")


def test_a_profile_result_round_trips_in_a_job_result_and_a_disclosure_is_checked():
    source = dict(filename="survey.csv", format="csv", sha256=SHA)
    result = _roundtrip(
        JobResult,
        dict(
            status="done",
            runner_version="1",
            profile=dict(
                report=dict(source=source, measures={"a": "scale"}, codebook_match={"matched": 1}),
                variables=[CARD["variables"][0]],
                n_rows=12,
                split=dict(seed=1, exploration_fraction=0.5, n_exploration=6, n_confirmation=6),
                disclosure="strict",
            ),
            recomputed=[dict(name="a", summary=dict(n_valid=3, n_missing=0), absent_codes=["-9"])],
        ),
    )
    assert isinstance(result.profile, ProfileResult) and result.recomputed[0].name == "a"
    with pytest.raises(ValidationError):
        ProfileResult.model_validate(result.profile.model_dump() | dict(disclosure="loose"))


def test_runner_registration_models_and_path():
    assert RUNNER_DATASETS == "/internal/runner/datasets"
    registration = dict(
        name="Survey",
        original_filename="survey.csv",
        sha256=SHA,
        size_bytes=10,
        row_count=3,
        column_names=["a"],
        disclosure="strict",
    )
    assert LocalDatasetRegistration.model_validate(registration).dataset_id is None
    manifest = {
        "name": "snapshot",
        "resources": [
            {
                "name": "snapshot",
                "path": "snapshot.csv",
                "format": "csv",
                "bytes": 10,
                "hash": f"sha256:{SHA}",
            }
        ],
        "source_kind": "database",
        "checksum_state": "unverifiable",
        "as_of": "2026-11-17T00:00:00Z",
    }
    assert LocalDatasetRegistration.model_validate(registration | {"manifest": manifest}).manifest
    with pytest.raises(ValidationError):
        LocalDatasetRegistration.model_validate(
            registration | {"manifest": manifest | {"query": "private text"}}
        )
    with pytest.raises(ValidationError):
        LocalDatasetRegistration.model_validate(registration | dict(disclosure="loose"))
    assert (
        LocalDatasetRegistered(
            dataset_id="d", dataset_version_id="v", version_number=2
        ).version_number
        == 2
    )


def test_claim_key_sorts_lowercases_and_normalises_the_direction():
    from logos_contract.artifacts import claim_key

    assert claim_key(["B  x", "a"], ["Y"], "≠ 0") == "a+b x|y|!=0"
    assert claim_key(["a"], ["y"], "> 0") == "a|y|>0"


def test_claim_scope_is_stable_under_order_and_differs_by_estimand_and_population():
    from logos_contract.artifacts import EvidenceRecord, claim_scope

    adults = {"variable": "Age", "min": 18, "max": 65}
    eu = {"variable": "region", "levels": ["B", "a"]}
    base = claim_scope("Mean  Difference", "the mean", [adults, eu])
    assert base == claim_scope("mean difference", "The Mean", [eu, adults])
    assert base == claim_scope(
        "mean difference",
        "the mean",
        [{"max": 65.0, "min": 18, "variable": "age"}, {**eu, "levels": ["a", "B"]}],
    )
    assert len(base) == 12
    assert base != claim_scope("mean difference", "the mean", [adults])
    assert base != claim_scope("mean difference", "the mean", [{**adults, "max": 64}, eu])
    assert base != claim_scope("risk ratio", "the mean", [adults, eu])
    assert base != claim_scope("mean difference", "the median", [adults, eu])
    assert EvidenceRecord.model_fields["claim_scope"].default is None
