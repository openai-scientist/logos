"""Features, patterns and the cleaning multiverse on a table shaped like Bank: a feature makes a
new column and is labelled by how it learns, one learnt from the outcome waits for the seal and
looks once on the exploration rows, a pattern needs its run, "corrected" needs a run that
reports its correction, and every result carries the runs and looks the record holds."""

import pytest

from logos_data.objects import (
    DatasetVersion,
    Evidence,
    Feature,
    Look,
    Pattern,
    Run,
    Seal,
)
from logos_data.record import MemoryRecord
from logos_dataset.cleaning import Cleaning
from logos_dataset.explore import (
    AFTER_LOOKING,
    LEARNS_OUTCOME,
    Exploration,
    ExploreRefused,
)
from logos_dataset.multiverse import MULTIVERSE_CAPPED, multiverse
from logos_dataset.runs import add_run
from logos_dataset.seal import NotSealed
from logos_dataset.steps import OutcomeUsed
from logos_dataset.study import check
from tests.bank_like import bank_like, checked_bank


def _unsealed(tmp_path):
    path = tmp_path / "bank.csv"
    bank_like().to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", positive="yes")
    return record, next(iter(record.items(DatasetVersion)))


def _run(record, version_id, output=None, status="ok", based_on=(), reads_outcome=False):
    """A run of the sandbox as the data Workspace records it."""
    return record.append(
        Run(
            command="python -c 'print(1)'",
            image="logos-sandbox:test",
            status=status,
            output=output or {"n": 1},
            sequence=record.count(Run),
            based_on=[version_id, *based_on],
            reads_outcome=reads_outcome,
        )
    )


def _finding(cleaning, kind, column):
    return next(f.id for f in cleaning.findings() if f.kind == kind and f.columns[0] == column)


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
    # the line it asks for carries the rows behind each test, or the sandbox holds it back
    assert '"n":' in str(uncorrected.value)
    reported = _run(
        record,
        version.id,
        {"correction": {"method": "fdr_bh", "m": 12}, "p_value": 0.001},
        reads_outcome=True,
    )
    corrected = explore.correct(pattern.id, reported.id)
    # a run that read the outcome is corrected over every look counted since the seal; what the
    # run prints is information only
    counted = sum(k.comparisons for k in record.items(Look) if k.seal == cleaning.seal.id)
    assert corrected.claim == "corrected" and corrected.correction["m"] == counted
    assert corrected.correction["reported"] == {"method": "fdr_bh", "m": 12}
    assert pattern.id in corrected.based_on and reported.id in corrected.based_on
    assert [p.claim for p in explore.patterns()] == ["corrected"]

    (question,) = explore.questions()
    assert question["source"] == corrected.id and question["label"] == AFTER_LOOKING
    assert question["text"].endswith("?")


def test_a_pattern_the_registry_sets_aside_raises_no_question_downstream(tmp_path):
    from logos_data.facts import facts

    record, version = checked_bank(tmp_path)
    explore = Exploration(Cleaning(record, version))
    found = _run(record, version.id, {"n": 80})
    pattern = explore.add_pattern(
        description="older clients answer more", columns=["age"], size=80, run=found.id,
        by="agent", question="Do older clients answer more?",
    )  # fmt: skip
    assert [c["source"] for c in facts(record)["candidates"]] == [pattern.id]
    rejected = explore.assess_pattern(pattern.id, "rejected", "an artefact of the file order",
                                      [found.id])  # fmt: skip
    handed = facts(record)
    assert handed["candidates"] == []
    (kept,) = handed["patterns"]  # the pattern and its run stay
    assert kept["id"] == rejected.id and kept["status"] == "rejected" and kept["run"] == found.id


def test_a_pattern_about_the_outcome_is_tested_against_another_explanation(tmp_path):
    from tests.phasing import progress

    def state():
        explored = next(p for p in progress(cleaning) if p["key"] == "explore")
        return next(c["state"] for c in explored["exit"] if c["key"] == "patterns_challenged")

    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    explore = Exploration(cleaning)
    found = add_run(
        record, command="subgroups", image="logos_dataset", status="ok", version_id=version.id,
        output={"tests": []}, reads_outcome=True,
    )  # fmt: skip
    asked = {"description": "older clients answer more", "columns": ["age"], "size": 80,
             "run": found.id, "by": "agent", "question": "Do they answer more?"}  # fmt: skip
    assert state() == "unknown"  # looked at, and nothing handed on
    plain = explore.add_pattern(**asked)
    assert state() == "unknown"
    assert explore.questions()[0]["claim"].endswith("no other explanation tried")

    blind = _run(record, version.id, {"n": 80})
    for run, said, reason in (
        (found.id, "the job explains it", "not_a_challenge"),
        (blind.id, "the job explains it", "challenge_without_outcome"),
    ):
        with pytest.raises(ExploreRefused) as refused:
            explore.add_pattern(**asked, challenge=said, challenge_run=run, stands="holds")
        assert refused.value.reason == reason
    mine = add_run(
        record, command="c", image="sandbox", status="ok", version_id=version.id,
        output={"n": 80}, reads_outcome=True,
    )  # fmt: skip
    tested = explore.add_pattern(
        **asked, challenge="within each job the gap is gone", challenge_run=mine.id,
        stands="falls",
    )  # fmt: skip
    # the pattern recorded before is the one tested, not a second one left open
    assert [p.id for p in explore.patterns()] == [tested.id] and plain.id in tested.based_on
    assert state() == "pass"
    claim = explore.questions()[0]["claim"]
    assert "it falls" in claim and "within each job the gap is gone" in claim
    again = add_run(
        record, command="c2", image="sandbox", status="ok", version_id=version.id,
        output={"n": 80}, reads_outcome=True,
    )  # fmt: skip
    explore.add_pattern(
        **asked, challenge="the jobs overlap in age", challenge_run=again.id, stands="cannot_tell"
    )
    (last,) = explore.patterns()  # a further test is a new version of the same pattern
    assert last.stands == "cannot_tell" and tested.id in last.based_on
    # a challenge with a part missing is no challenge: the pattern is kept, and says so
    half = explore.add_pattern(
        **{**asked, "columns": ["job"]}, challenge="the job explains it", stands="holds"
    )  # fmt: skip
    assert half.challenge_run is None and half.stands is None and state() == "unknown"
    # called relevant with no check against chance, its label still says so
    called = explore.assess_pattern(half.id, "relevant", "worth a look", [found.id])
    assert called.status == "relevant" and called.claim == "exploratory_uncorrected"


def test_an_agent_cleaning_step_whose_evidence_read_the_outcome_is_refused(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    look = next(iter(record.items(Look)))
    on_look = record.append(
        Evidence(code="c", result={"n": 1}, author="a", based_on=[version.id, look.id])
    )
    read = next(f for f in cleaning.findings() if f.reads_outcome)
    outcome_run = _run(record, version.id, based_on=[look.id])
    for evidence in (look.id, on_look.id, read.id):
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
    # beside a finding that did not read it, or as a run that only had the outcome loaded, the
    # tainted object is no evidence, and the step says so
    code = _finding(cleaning, "end_code", "pdays")
    for findings, evidence, basis in (
        ([code, read.id], [outcome_run.id], [code]),
        ([], [outcome_run.id], []),
    ):
        made = cleaning.propose(
            "to_missing",
            ["pdays"],
            {"values": [999], "reason": "not_applicable"},
            reason="999 is the code for never contacted",
            by="agent",
            findings=findings,
            evidence=evidence,
            outcome_free_evidence=True,
        )
        assert made.findings == basis and made.basis == "assumption"
        assert outcome_run.id in made.reason
        assert ("decided after the outcome was open" in made.reason) == (not basis)


def test_the_handoff_states_how_many_cleaning_combinations_were_not_explored(tmp_path):
    """data-handoff-does-not-state-the-cleaning-cap: possible, computed, kept and the rest."""
    from logos_dataset.handoff import handoff, schema_errors

    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)

    def said():
        document = handoff(cleaning)
        assert schema_errors(document) == []
        return [x["text"] for x in document["limitations"] if x["kind"] == MULTIVERSE_CAPPED]

    whole = multiverse(cleaning)
    assert said() == []  # every combination was computed: nothing is left out
    n = whole.combinations
    multiverse(cleaning, cap=n - 1)
    multiverse(cleaning, cap=n - 1)  # the same counts again are said once
    (text,) = said()
    assert f"{n - 1} of {n} possible cleaning combinations were computed and {n - 1} kept" in text
    assert "the other 1 were not explored" in text
