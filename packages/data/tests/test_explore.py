"""Features, patterns and the cleaning multiverse on a table shaped like Bank: a feature makes a
new column and is labelled by how it learns, one learnt from the outcome waits for the seal and
looks once on the exploration rows, a pattern needs its run, "đã hiệu chỉnh" needs a run that
reports its correction, and every result carries the runs and looks the record holds."""

import pytest

from logos_data.cleaning import Cleaning
from logos_data.explore import (
    AFTER_LOOKING,
    CLEANING_STEP,
    LEARNS_OUTCOME,
    LOCAL,
    Exploration,
    ExploreRefused,
    shown,
)
from logos_data.multiverse import multiverse
from logos_data.objects import (
    Constraint,
    DatasetVersion,
    Evidence,
    Feature,
    Look,
    Pattern,
    Run,
    Seal,
)
from logos_data.record import MemoryRecord
from logos_data.seal import NotSealed
from logos_data.steps import OutcomeUsed
from logos_data.study import check
from tests.bank_like import bank_like, checked_bank


def _unsealed(tmp_path):
    path = tmp_path / "bank.csv"
    bank_like().to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", positive="yes")
    return record, next(iter(record.items(DatasetVersion)))


def _run(record, version_id, output=None, status="ok", based_on=()):
    """A run of the sandbox as the data Workspace records it."""
    return record.append(
        Run(
            command="python -c 'print(1)'",
            image="logos-sandbox:test",
            status=status,
            output=output or {"n": 1},
            sequence=record.count(Run),
            based_on=[version_id, *based_on],
        )
    )


def _finding(cleaning, kind, column):
    return next(f.id for f in cleaning.findings() if f.kind == kind and f.columns[0] == column)


def test_a_ratio_of_two_columns_passes_the_locality_test_with_every_field(tmp_path):
    record, version = checked_bank(tmp_path)
    explore = Exploration(Cleaning(record, version))
    _run(record, version.id)

    feature = explore.propose_feature(
        "ratio",
        "duration_per_call",
        ["duration", "campaign"],
        reason="time spent per contact",
        by="agent:assistant",
    )
    assert feature.learning == "local" and feature.label == LOCAL
    assert feature.locality["local"] is True
    assert feature.formula == "duration / campaign"
    assert feature.columns == ["duration", "campaign"] and feature.reason
    assert feature.learned_from is None and feature.look is None
    assert feature.claim == "exploratory_uncorrected"
    # the checks with the seal looked at the outcome before: the feature says it came after
    assert feature.after_outcome is True
    assert feature.runs == record.count(Run) == 1
    assert feature.looks == record.count(Look)
    view = shown(feature)
    assert view["claim_label"] == "khám phá, chưa hiệu chỉnh"
    assert view["attempts"] == {"runs": 1, "looks": record.count(Look)}

    approved, constraint = explore.approve_feature(feature.id, "binh")
    assert approved.state == "approved" and constraint is None


def test_a_frequency_feature_learns_from_the_data_and_hands_on_learn_in_fold(tmp_path):
    record, version = checked_bank(tmp_path)
    explore = Exploration(Cleaning(record, version))
    feature = explore.propose_feature(
        "frequency", "job_share", ["job"], reason="rare jobs", by="agent:assistant"
    )
    assert feature.learning == "data" and feature.label == "học từ dữ liệu"
    assert feature.locality["local"] is False and feature.learned_from == "all"
    approved, constraint = explore.approve_feature(feature.id, "binh", "ok")
    assert constraint is not None and constraint.kind == "learn_in_fold"
    assert constraint.value["binding"] is False and approved.id in constraint.based_on


def test_a_label_encoding_waits_for_the_seal_then_looks_once_on_the_exploration_rows(tmp_path):
    record, version = _unsealed(tmp_path)
    explore = Exploration(Cleaning(record, version))
    looks = record.count(Look)
    with pytest.raises(NotSealed, match="seal"):
        explore.propose_feature("target_mean", "job_rate", ["job"], reason="r", by="agent")
    assert record.count(Look) == looks and record.count(Feature) == 0

    record, version = checked_bank(tmp_path)
    explore = Exploration(Cleaning(record, version))
    seal = next(iter(record.items(Seal)))
    looks = record.count(Look)
    feature = explore.propose_feature(
        "target_mean", "job_rate", ["job"], reason="job level by outcome", by="agent"
    )
    assert record.count(Look) == looks + 1
    look = list(record.items(Look))[-1]
    assert feature.look == look.id and look.id in feature.based_on
    assert feature.rows_digest == seal.exploration_digest == look.rows_digest
    assert look.rows_read == seal.exploration_rows
    assert feature.learning == "outcome" and feature.label == LEARNS_OUTCOME
    assert feature.learned_from == "exploration" and feature.after_outcome
    _, constraint = explore.approve_feature(feature.id, "binh")
    assert constraint.kind == "learn_in_fold" and constraint.value["learned_from"] == "exploration"


def test_changing_a_column_that_exists_from_the_outcome_is_refused_as_cleaning(tmp_path):
    record, version = checked_bank(tmp_path)
    explore = Exploration(Cleaning(record, version))
    looks = record.count(Look)
    with pytest.raises(ExploreRefused, match=CLEANING_STEP) as refused:
        explore.propose_feature("target_mean", "job", ["job"], reason="r", by="agent")
    assert refused.value.reason == "cleaning_step"
    assert record.count(Look) == looks  # refused before any look
    with pytest.raises(ExploreRefused) as named:
        explore.propose_feature("ratio", "r", ["y", "age"], reason="r", by="agent")
    assert named.value.reason == "reads_outcome"


def test_a_pattern_needs_its_run_and_correction_needs_a_run_that_reports_it(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    explore = Exploration(cleaning)
    asked = {"description": "older clients answer more", "columns": ["age"], "size": 80}
    with pytest.raises(ExploreRefused) as none:
        explore.add_pattern(run=None, by="agent", **asked)
    assert none.value.reason == "no_run"
    elsewhere = _run(record, "other")
    with pytest.raises(ExploreRefused) as other:
        explore.add_pattern(run=elsewhere.id, by="agent", **asked)
    assert other.value.reason == "run_on_other_version"
    assert record.count(Pattern) == 0

    failed = _run(record, version.id, status="failed")
    with pytest.raises(ExploreRefused) as not_ok:
        explore.add_pattern(run=failed.id, by="agent", **asked)
    assert not_ok.value.reason == "run_not_ok"
    plain = _run(record, version.id, {"n": 80})
    pattern = explore.add_pattern(
        run=plain.id, by="agent", question="Do older clients answer more often?", **asked
    )
    assert pattern.claim == "exploratory_uncorrected" and pattern.run == plain.id
    assert (pattern.runs, pattern.looks) == (record.count(Run), record.count(Look))
    with pytest.raises(ExploreRefused) as uncorrected:
        explore.correct(pattern.id, plain.id)
    assert uncorrected.value.reason == "no_correction"
    reported = _run(
        record, version.id, {"correction": {"method": "fdr_bh", "m": 12}, "p_value": 0.001}
    )
    corrected = explore.correct(pattern.id, reported.id)
    # the correction is computed here over every test counted since the seal; what the run
    # prints is information only
    counted = sum(k.comparisons for k in record.items(Look) if k.seal == cleaning.seal.id)
    assert corrected.claim == "corrected" and corrected.correction["m"] == counted
    assert corrected.correction["reported"] == {"method": "fdr_bh", "m": 12}
    assert pattern.id in corrected.based_on and reported.id in corrected.based_on
    assert [p.claim for p in explore.patterns()] == ["corrected"]

    (question,) = explore.questions()
    assert question["source"] == corrected.id and question["label"] == AFTER_LOOKING
    assert question["text"].endswith("?")
    with pytest.raises(ExploreRefused):
        explore.add_pattern(
            run=plain.id, by="agent", question="Older clients answer more.", **asked
        )


def test_an_agent_cleaning_step_whose_evidence_read_the_outcome_is_refused(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    look = next(iter(record.items(Look)))
    on_look = record.append(
        Evidence(code="c", result={"n": 1}, author="a", based_on=[version.id, look.id])
    )
    read = next(f for f in cleaning.findings() if f.reads_outcome)
    outcome_run = _run(record, version.id, based_on=[look.id])
    for evidence in (look.id, on_look.id, read.id, outcome_run.id):
        with pytest.raises(OutcomeUsed) as refused:
            cleaning.propose(
                "to_missing",
                ["pdays"],
                {"values": [999], "reason": "not_applicable"},
                reason="r",
                by="agent",
                findings=[evidence],
                outcome_free_evidence=True,
            )
        assert refused.value.reason == "evidence_reads_outcome"
    clean = cleaning.propose(
        "to_missing",
        ["pdays"],
        {"values": [999], "reason": "not_applicable"},
        reason="r",
        by="agent",
        findings=[_finding(cleaning, "end_code", "pdays")],
        outcome_free_evidence=True,
    )
    assert clean.state == "proposed"


def test_the_multiverse_of_two_branches_for_999_reports_every_combination(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    nines = _finding(cleaning, "end_code", "pdays")
    for name, kind, params in (
        ("missing", "to_missing", {"values": [999], "reason": "not_applicable"}),
        ("never", "flag_value", {"value": 999, "flag": "never_contacted"}),
    ):
        cleaning.branch(name, reason="999 has two readings", by="ana", finding=nines)
        step = cleaning.propose(
            kind, ["pdays"], params, reason=name, by="ana", findings=[nines], branch=name
        )
        cleaning.approve(step.id, "binh")
    looks = record.count(Look)

    made = multiverse(cleaning)
    assert record.count(Look) == looks  # the outcome is never read
    assert made.combinations == 3 and len(made.universes) == 3
    assert [u["choice"][nines] for u in made.universes] == ["main", "missing", "never"]
    medians = [u["numbers"]["columns"]["pdays"]["median"] for u in made.universes]
    assert medians[0] == 999 and medians[1] < 999
    moved = {(x["number"], x.get("column")) for x in made.limitations}
    assert ("median", "pdays") in moved and ("missing_share", "pdays") in moved
    assert "y" not in made.universes[0]["numbers"]["columns"]
    assert any(isinstance(item, type(made)) for item in record.items())


def test_the_multiverse_with_no_branch_is_one_universe_and_no_limitation(tmp_path):
    record, version = checked_bank(tmp_path)
    made = multiverse(Cleaning(record, version))
    assert made.combinations == 1 and len(made.universes) == 1 and made.limitations == []


def test_more_combinations_than_the_cap_are_a_limitation(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    for i in range(3):
        cleaning.branch(f"b{i}", reason="another reading", by="ana")
    made = multiverse(cleaning, cap=4)
    assert made.combinations == 8 and len(made.universes) == 4
    assert {"kind": "multiverse_capped", "combinations": 8, "computed": 4} in made.limitations


def test_constraints_of_features_name_the_feature(tmp_path):
    record, version = checked_bank(tmp_path)
    explore = Exploration(Cleaning(record, version))
    feature = explore.propose_feature("frequency", "edu_share", ["education"], reason="r", by="a")
    explore.approve_feature(feature.id, "binh")
    folds = [c for c in record.items(Constraint) if c.kind == "learn_in_fold"]
    assert folds[-1].value["feature"] == "edu_share"


def test_a_candidate_question_from_a_pattern_is_in_the_handoff_with_its_source(tmp_path):
    from logos_data.handoff import handoff, schema_errors

    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    run = _run(record, version.id, {"n": 4})
    pattern = Exploration(cleaning).add_pattern(
        description="blue-collar clients answer less",
        run=run.id,
        columns=["job"],
        size=300,
        by="agent",
        question="Why would the job relate to the answer?",
    )
    document = handoff(cleaning)
    assert schema_errors(document) == []
    (question,) = document["candidate_questions"]
    assert question["source"] == pattern.id and question["run"] == run.id
    assert question["label"] == AFTER_LOOKING and question["claim"] == "khám phá, chưa hiệu chỉnh"
    assert (question["runs"], question["looks"]) == (pattern.runs, pattern.looks)
