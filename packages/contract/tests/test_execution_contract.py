import hashlib
import math
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from logos_contract import (
    CONTRACT_VERSION,
    Attempt,
    Bundle,
    BundleSeal,
    BundleSealed,
    Calibration,
    CaseDataset,
    Estimate,
    EvidenceRecord,
    EvidenceRecords,
    ExecutionRun,
    JobLimits,
    JobRequest,
    JobResult,
    JobState,
    JudgedRow,
    LocalDatasetRegistered,
    LocalDatasetRegistration,
    NextStep,
    PauseReason,
    Plant,
    ProfileResult,
    ResearchCase,
    RowResult,
    RunCreateRequest,
    Seal,
)
from logos_contract.artifacts import SURVEY_FAMILIES, AnalysisFamily, DataCard, Split, SurveyDesign
from logos_contract.base import EXECUTION_RESULTS, EXECUTION_RUN
from logos_contract.paths import (
    CALLBACK_BUNDLE_SEAL,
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
ROW = dict(experiment_id="E1", status="computed", family="mean_difference", estimate=ESTIMATE)
SPEC = {
    "plan_sha256": SHA,
    "experiments": [
        {
            "experiment_id": "E1",
            "type": "analysis",
            "hypothesis_ids": ["H1"],
            "datasets": ["D1"],
            "baselines": [],
            "metrics": [],
            "controls": [],
            "plan_section": "## Experiment E1",
            "family": "mean_difference",
            "reference_level": "control",
            "event_level": "yes",
        }
    ],
}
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
REQUEST = dict(
    kind="execute",
    dataset_version_id="d1",
    snapshot_sha256=SHA,
    seal_id="s1",
    spec_sha256=SHA,
    spec=SPEC,
    card=CARD,
    seed=7,
)


def _roundtrip(model, value):
    first = model.model_validate(value)
    dumped = first.model_dump(mode="json", by_alias=True)
    assert model.model_validate(dumped).model_dump(mode="json", by_alias=True) == dumped
    return first


def test_job_request_round_trips_with_default_limits():
    request = _roundtrip(JobRequest, REQUEST)
    assert request.limits == JobLimits(min_residual_df=10, negative_control_k=20, max_seconds=1800)
    assert request.spec.experiments[0].reference_level == "control"


def test_job_request_rejects_unknown_kind():
    with pytest.raises(ValidationError):
        JobRequest.model_validate(REQUEST | dict(kind="reindex"))


def test_job_result_and_state_round_trip():
    result = _roundtrip(
        JobResult,
        dict(
            status="done",
            rows=[
                ROW
                | dict(
                    diagnostics=[{"check": "vif_above_10", "value": 2.0, "bad": False}],
                    variants=[
                        {"variant": "winsorized", "status": "computed", "estimate": ESTIMATE}
                    ],
                    negative_control={"k": 20, "n_significant": 1},
                )
            ],
            runner_version="1",
            split_mask_sha256=SHA,
        ),
    )
    state = _roundtrip(JobState, dict(job_id="j1", state="finished", result=result.model_dump()))
    assert state.result is not None and state.result.rows[0].estimate.n_used == 120


def test_job_result_rejects_unknown_status():
    with pytest.raises(ValidationError):
        JobResult.model_validate(dict(status="succeeded", runner_version="1"))


def test_row_result_rejects_unknown_reason_and_family():
    with pytest.raises(ValidationError):
        RowResult.model_validate(ROW | dict(status="not_computed", reason="gave_up"))
    with pytest.raises(ValidationError):
        RowResult.model_validate(ROW | dict(family="t_test"))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_estimate_rejects_non_finite_numbers(bad):
    with pytest.raises(ValidationError):
        Estimate.model_validate(ESTIMATE | dict(value=bad))
    with pytest.raises(ValidationError):
        Estimate.model_validate(ESTIMATE | dict(p_value=bad))


def test_diagnostic_rejects_non_finite_value():
    with pytest.raises(ValidationError):
        RowResult.model_validate(
            ROW | dict(diagnostics=[{"check": "vif_above_10", "value": math.inf, "bad": True}])
        )


def test_execution_run_round_trips_with_schema_alias():
    run = _roundtrip(
        ExecutionRun,
        dict(
            seal_id="s1",
            spec_sha256=SHA,
            confirmatory=True,
            rows=[
                dict(
                    experiment_id="E1",
                    hypothesis_ids=["H1"],
                    role="primary",
                    verdict="supported",
                    reason="p_and_direction",
                    p_adjusted=0.02,
                    flags=["no_sesoi"],
                    result=ROW,
                )
            ],
            attempts=1,
        ),
    )
    assert run.schema_id == EXECUTION_RUN == "execution.run/v1"
    assert EXECUTION_RESULTS == "execution.results/v1"
    assert run.model_dump(by_alias=True)["schema"] == EXECUTION_RUN
    assert run.rule == "verdict/2"


def test_judged_row_rejects_unknown_verdict_and_flag():
    row = dict(
        experiment_id="E1",
        hypothesis_ids=["H1"],
        role="primary",
        verdict="supported",
        reason="x",
        result=ROW,
    )
    with pytest.raises(ValidationError):
        JudgedRow.model_validate(row | dict(verdict="proven"))
    with pytest.raises(ValidationError):
        JudgedRow.model_validate(row | dict(flags=["weird"]))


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


def test_case_dataset_block_is_optional_and_platform_only():
    block = dict(dataset_version_id="d1", snapshot_sha256=SHA, card_sha256=SHA, storage="platform")
    case = dict(
        intent={"kind": "compare", "text": "Choose a retrieval method for the lab"},
        problem={"text": "Does method A beat method B on long documents?", "source": "researcher"},
    )
    assert ResearchCase.model_validate(case).dataset is None
    assert ResearchCase.model_validate(case | dict(dataset=block)).dataset == CaseDataset(**block)
    with pytest.raises(ValidationError):
        CaseDataset.model_validate(block | dict(storage="s3"))


def test_case_dataset_may_be_local():
    block = dict(dataset_version_id="d1", snapshot_sha256=SHA, card_sha256=SHA, storage="local")
    assert CaseDataset.model_validate(block).storage == "local"


def test_split_mask_digest_is_optional():
    split = dict(seed=1, exploration_fraction=0.5, n_exploration=6, n_confirmation=6)
    assert Split.model_validate(split).mask_sha256 is None
    assert Split.model_validate(split | dict(mask_sha256=SHA)).mask_sha256 == SHA
    assert DataCard.model_validate(CARD | dict(split=split | dict(mask_sha256=SHA))).split


def test_job_paths_name_their_parameters():
    assert CALLBACK_JOBS == "/jobs"
    assert CALLBACK_JOB.format(job_id="j1") == "/jobs/j1"
    assert RUNNER_CLAIM == "/internal/runner/jobs/claim"
    assert RUNNER_RESULT.format(job_id="j1") == "/internal/runner/jobs/j1/result"
    assert RUNNER_DATASET.format(job_id="j1") == "/internal/runner/jobs/j1/dataset"


def test_an_execute_job_needs_its_seal_and_spec_digest():
    for missing in ("seal_id", "spec_sha256"):
        with pytest.raises(ValidationError):
            JobRequest.model_validate({k: v for k, v in REQUEST.items() if k != missing})


def test_a_dry_run_job_needs_no_seal():
    request = _roundtrip(
        JobRequest,
        {k: v for k, v in REQUEST.items() if k not in ("seal_id", "spec_sha256")}
        | dict(kind="dry_run"),
    )
    assert request.seal_id is None and request.spec_sha256 is None


def test_survey_families_are_the_four_with_a_design_based_estimator():
    assert SURVEY_FAMILIES == {
        AnalysisFamily.mean_difference,
        AnalysisFamily.two_proportion,
        AnalysisFamily.linear_regression,
        AnalysisFamily.logistic_regression,
    }


def test_a_card_without_design_assumes_no_survey_design():
    assert DataCard.model_validate(CARD).design is None


def test_a_card_design_names_card_variables():
    card = DataCard.model_validate(CARD | {"design": {"weight": "x"}})
    assert card.design == SurveyDesign(weight="x")
    with pytest.raises(ValidationError):
        DataCard.model_validate(CARD | {"design": {"cluster": "school"}})


def test_an_execution_run_assumes_simple_random_sampling_by_default():
    run = ExecutionRun(seal_id="s1", spec_sha256=SHA, confirmatory=True, rows=[], attempts=1)
    assert run.sampling == "simple_random"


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


def test_a_record_rejects_an_unknown_grade():
    with pytest.raises(ValidationError):
        EvidenceRecord(**_record(grade="E"))


def test_the_contract_version_is_6_16_0():
    assert CONTRACT_VERSION == "6.20.0"


def test_a_record_defaults_to_round_one():
    assert EvidenceRecord(**_record()).round == 1
    with pytest.raises(ValidationError):
        EvidenceRecord(**_record(round=0))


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


def test_a_run_request_carries_its_round():
    fields = RunCreateRequest.model_fields
    assert fields["round"].default == 1
    assert any(getattr(m, "ge", None) == 1 for m in fields["round"].metadata)


_NO_EXECUTE_INPUTS = {k: v for k, v in REQUEST.items() if k not in ("spec", "card", "seed")}
PROFILE_ASK = dict(options={}, filename="survey.csv")


@pytest.mark.parametrize("kind", ["execute", "dry_run"])
@pytest.mark.parametrize("missing", ["spec", "card"])
def test_execute_and_dry_run_need_spec_and_card(kind, missing):
    with pytest.raises(ValidationError):
        JobRequest.model_validate(
            {k: v for k, v in REQUEST.items() if k != missing} | dict(kind=kind)
        )


def test_a_profile_job_needs_its_ask_and_no_spec():
    request = _roundtrip(JobRequest, _NO_EXECUTE_INPUTS | dict(kind="profile", profile=PROFILE_ASK))
    assert request.spec is None and request.card is None and request.seed == 0
    assert request.disclosure == "standard"
    assert request.profile.options.min_cell == 5 and request.profile.variables == []
    with pytest.raises(ValidationError):
        JobRequest.model_validate(_NO_EXECUTE_INPUTS | dict(kind="profile"))


def test_a_table_job_needs_its_ask_with_at_least_one_call():
    from logos_contract import TableAsk, TableCall

    ask = TableAsk(filename="t.csv", calls=[TableCall(op="hash")])
    request = _roundtrip(JobRequest, _NO_EXECUTE_INPUTS | dict(kind="table", table=ask))
    assert request.table.calls[0].op == "hash" and request.table.recipe is None
    with pytest.raises(ValidationError):
        JobRequest.model_validate(_NO_EXECUTE_INPUTS | dict(kind="table"))
    with pytest.raises(ValidationError):
        TableAsk(filename="t.csv", calls=[])
    with pytest.raises(ValidationError):
        TableCall(op="rows")  # only the operations of the table package


def test_a_count_job_needs_a_card_and_a_non_empty_count():
    base = _NO_EXECUTE_INPUTS | dict(kind="count", disclosure="strict")
    request = _roundtrip(JobRequest, base | dict(card=CARD, count=[["a"], ["a", "b"]]))
    assert request.count == [["a"], ["a", "b"]] and request.disclosure == "strict"
    for bad in (dict(count=[["a"]]), dict(card=CARD), dict(card=CARD, count=[])):
        with pytest.raises(ValidationError):
            JobRequest.model_validate(base | bad)


def test_an_explore_job_needs_a_card_and_its_ask():
    base = _NO_EXECUTE_INPUTS | dict(kind="explore")
    request = _roundtrip(JobRequest, base | dict(card=CARD, explore={}))
    assert request.explore.max_pairs == 40 and request.explore.alpha == 0.05
    for bad in (dict(card=CARD), dict(explore={}), dict(card=CARD, explore=dict(max_pairs=0))):
        with pytest.raises(ValidationError):
            JobRequest.model_validate(base | bad)


def test_phase_six_fields_default_to_the_literature_origin_and_no_evalue():
    from logos_contract.artifacts.hypothesis import Hypothesis
    from logos_contract.pi import Claim

    hypothesis = Hypothesis(
        id="H1", statement="s", prediction="> 0", falsify=dict(text="t", zone=[0, None], unit="u")
    )
    assert hypothesis.origin == "literature" and hypothesis.pattern_ids == []
    assert hypothesis.novelty_log is None and hypothesis.rank is None and hypothesis.rank_keys == {}
    assert EvidenceRecord(**_record()).e_value is None
    claim = Claim(claim_id="c", text="t", kind="empirical", status="sourced")
    assert claim.e_product is None and claim.promoted is False


def test_profile_options_keep_the_bounds_of_the_dataset_settings():
    from logos_contract import ProfileOptions

    for field, value in dict(
        min_cell=0, high_missing=0, max_levels=1, exploration_fraction=1
    ).items():
        with pytest.raises(ValidationError):
            ProfileOptions.model_validate({field: value})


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
            counts=[10, 8],
        ),
    )
    assert isinstance(result.profile, ProfileResult) and result.counts == [10, 8]
    with pytest.raises(ValidationError):
        ProfileResult.model_validate(result.profile.model_dump() | dict(disclosure="loose"))


def test_a_job_state_may_wait_for_a_runner():
    state = JobState.model_validate(dict(job_id="j1", state="queued", waiting="runner_offline"))
    assert state.waiting == "runner_offline"
    with pytest.raises(ValidationError):
        JobState.model_validate(dict(job_id="j1", state="queued", waiting="elsewhere"))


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
    with pytest.raises(ValidationError):
        LocalDatasetRegistration.model_validate(registration | dict(disclosure="loose"))
    assert (
        LocalDatasetRegistered(
            dataset_id="d", dataset_version_id="v", version_number=2
        ).version_number
        == 2
    )


def test_a_run_may_pause_for_an_offline_runner():
    assert PauseReason.runner_offline == "runner_offline"


def test_a_card_discloses_only_for_a_local_file():
    assert DataCard.model_validate(CARD).disclosure is None
    assert DataCard.model_validate(CARD | dict(disclosure="strict")).disclosure == "strict"


CODE = "print('hello')"
BUNDLE = dict(experiment_id="E1", code=CODE, sha256=hashlib.sha256(CODE.encode()).hexdigest())
TRIAL = REQUEST | dict(kind="agent_trial", bundles=[BUNDLE])


def test_a_bundle_digest_must_match_its_code():
    assert _roundtrip(Bundle, BUNDLE).code == CODE
    with pytest.raises(ValidationError, match="sha256"):
        Bundle.model_validate(BUNDLE | dict(sha256=SHA))


def test_a_bundle_digest_is_over_the_utf8_bytes():
    code = "label = 'café'"
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
    Bundle.model_validate(dict(experiment_id="E1", code=code, sha256=digest))


def test_an_agent_trial_needs_spec_card_and_a_bundle():
    request = _roundtrip(JobRequest, TRIAL | dict(plant=dict(direction=-1, seed=3)))
    assert request.plant == Plant(direction=-1, seed=3)
    for bad in (dict(spec=None), dict(card=None), dict(bundles=[])):
        with pytest.raises(ValidationError):
            JobRequest.model_validate(TRIAL | bad)


def test_a_plant_belongs_to_an_agent_trial_and_has_a_known_direction():
    with pytest.raises(ValidationError, match="plants"):
        JobRequest.model_validate(REQUEST | dict(plant=dict(direction=1, seed=0)))
    with pytest.raises(ValidationError):
        Plant.model_validate(dict(direction=2, seed=0))


def test_other_jobs_carry_no_bundles_by_default():
    request = JobRequest.model_validate(REQUEST)
    assert request.bundles == []
    assert request.plant is None


def test_a_row_is_computed_by_the_registry_unless_sealed_code_ran():
    assert RowResult.model_validate(ROW).computed_by == "registry"
    assert RowResult.model_validate(ROW | dict(computed_by="sealed_agent_code"))
    with pytest.raises(ValidationError):
        RowResult.model_validate(ROW | dict(computed_by="model"))


@pytest.mark.parametrize(
    "reason", ["undeclared_column", "sandbox_unavailable", "calibration_failed", "bundle_mismatch"]
)
def test_a_row_may_be_not_computed_for_a_sandbox_reason(reason):
    row = dict(experiment_id="E1", status="not_computed", family="mean_difference", reason=reason)
    assert RowResult.model_validate(row).reason == reason


def test_a_bundle_seal_round_trips_and_checks_calibration_names():
    check = dict(name="planted", passed=True, estimate=0.4, p_value=0.01)
    calibration = dict(experiment_id="E1", passed=True, checks=[check])
    seal = _roundtrip(
        BundleSeal, dict(bundles=[dict(experiment_id="E1", sha256=SHA)], calibrations=[calibration])
    )
    assert seal.calibrations[0].checks[0].detail is None
    assert _roundtrip(BundleSealed, dict(bundle_seal_ids=["b1"])).bundle_seal_ids == ["b1"]
    with pytest.raises(ValidationError):
        Calibration.model_validate(calibration | dict(checks=[check | dict(name="other")]))
    assert CALLBACK_BUNDLE_SEAL == "/bundle-seal"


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
