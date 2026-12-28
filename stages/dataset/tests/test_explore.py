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
    Multiverse,
    Pattern,
    Run,
    Seal,
)
from logos_data.record import MemoryRecord
from logos_dataset.cleaning import Cleaning
from logos_dataset.explore import (
    AFTER_LOOKING,
    CLEANING_STEP,
    LEARNS_OUTCOME,
    LOCAL,
    Exploration,
    ExploreRefused,
    shown,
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
    assert view["claim_label"] == "exploratory, not corrected"
    assert view["attempts"] == {"runs": 1, "looks": record.count(Look)}

    approved, constraint = explore.approve_feature(feature.id, "binh")
    assert approved.state == "approved" and constraint is None


def test_a_frequency_feature_learns_from_the_data_and_hands_on_learn_in_fold(tmp_path):
    record, version = checked_bank(tmp_path)
    explore = Exploration(Cleaning(record, version))
    feature = explore.propose_feature(
        "frequency", "job_share", ["job"], reason="rare jobs", by="agent:assistant"
    )
    assert feature.learning == "data" and feature.label == "learns from the data"
    assert feature.locality["local"] is False and feature.learned_from == "all"
    approved, constraint = explore.approve_feature(feature.id, "binh", "ok")
    assert constraint is not None and constraint.kind == "learn_in_fold"
    assert constraint.value["binding"] is False and approved.id in constraint.based_on
    assert constraint.value["feature"] == "job_share"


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
    with pytest.raises(ExploreRefused):
        explore.add_pattern(
            run=plain.id, by="agent", question="Older clients answer more.", **asked
        )


def test_a_pattern_takes_its_place_in_the_registry_with_evidence_and_keeps_its_run(tmp_path):
    record, version = checked_bank(tmp_path)
    explore = Exploration(Cleaning(record, version))
    found = _run(record, version.id, {"n": 80})
    asked = {"columns": ["age"], "size": 80, "run": found.id, "by": "agent"}
    first = explore.add_pattern(description="older clients answer more", **asked)
    second = explore.add_pattern(description="older clients, again", **{**asked, "size": 81})
    assert first.status == "pending"
    with pytest.raises(ExploreRefused) as bare:
        explore.assess_pattern(first.id, "not_relevant", "", [])
    assert bare.value.reason == "no_evidence"
    with pytest.raises(ExploreRefused) as unchecked:
        explore.assess_pattern(first.id, "opportunity", "a lever for the bank", [found.id])
    assert unchecked.value.reason == "unchecked"  # not yet checked against chance
    with pytest.raises(ExploreRefused) as alone:
        explore.assess_pattern(second.id, "duplicate", "the same rows", [found.id])
    assert alone.value.reason == "no_original"
    repeated = explore.assess_pattern(
        second.id, "duplicate", "the same rows", [found.id], duplicate_of=first.id
    )
    assert repeated.status == "duplicate" and repeated.duplicate_of == first.id
    drawn = _run(record, version.id, {"stability": 0.41})
    unstable = explore.assess_pattern(first.id, "unstable", "it holds in 41% of draws", [drawn.id])
    assert unstable.status == "unstable" and unstable.status_evidence == [drawn.id]
    # the run and the first version stay in the record
    assert first.id in unstable.based_on and unstable.run == found.id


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
        (None, "the job explains it", "challenge_incomplete"),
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


def test_an_unknown_code_is_a_branch_and_the_numbers_it_moves_are_a_limitation(tmp_path):
    """999 in pdays left unknown: kept, or made missing. The two universes disagree on the
    median and the missing share of pdays, and that disagreement is the limitation."""
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    made = multiverse(cleaning)
    (pdays,) = [c for c in made.choices if c["options"].get("to_missing", {}).get("add", [{}])[0]
                .get("columns") == ["pdays"]]  # fmt: skip
    assert set(pdays["options"]) == {"kept", "to_missing"}
    assert made.combinations == len(made.universes) >= 2
    moved = [x for x in made.limitations if x.get("column") == "pdays"]
    assert moved, made.limitations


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


def test_the_handoff_tells_computed_cleaning_combinations_from_those_kept(tmp_path):
    from logos_dataset.handoff import cleaning_capped

    record, version = checked_bank(tmp_path)
    numbers = {"rows": 1, "missing_share": 0.0, "columns": {}}
    record.append(
        Multiverse(
            dataset_version=version.id, choices=[], combinations=384, cap=32, columns=[],
            universes=[{"choice": {"f": str(i)}, "numbers": numbers} for i in range(31)],
            limitations=[{"kind": MULTIVERSE_CAPPED, "combinations": 384, "computed": 32}],
            based_on=[version.id],
        )
    )  # fmt: skip
    (limit,) = cleaning_capped(Cleaning(record, version))
    assert "32 of 384 possible cleaning combinations were computed and 31 kept" in limit["text"]
    assert "the other 352 were not explored" in limit["text"]


def test_an_approved_step_is_weighed_against_leaving_it_out_and_its_rejected_rival(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    code = next(f for f in cleaning.findings() if f.kind == "end_code" and f.columns == ["pdays"])
    code = cleaning.classify(code.id, "error", "the codebook says 999 is never contacted", "a")
    kept = cleaning.propose("to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"},
                            findings=[code.id], reason="never contacted", by="agent:a")  # fmt: skip
    rival = cleaning.propose("clip", ["pdays"], {"upper": 30}, findings=[code.id],
                             reason="cap the code", by="agent:a")  # fmt: skip
    cleaning.approve(kept.id, "ana", "the codebook")
    cleaning.reject(rival.id, "ana", "a clip keeps a false number")
    made = multiverse(cleaning)
    (choice,) = [c for c in made.choices if c["step"] == kept.id]
    assert set(choice["options"]) == {"as approved", "without it", f"clip instead ({rival.id})"}
    assert {tuple(u["steps"]) for u in made.universes} >= {(kept.id,), (rival.id,), ()}


def test_a_candidate_question_from_a_pattern_is_in_the_handoff_with_its_source(tmp_path):
    from logos_dataset.handoff import handoff, schema_errors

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
    assert question["label"] == AFTER_LOOKING and question["claim"] == "exploratory, not corrected"
    assert (question["runs"], question["looks"]) == (pattern.runs, pattern.looks)


def test_spellings_that_differ_only_by_case_or_spaces_map_to_the_common_one():
    """Only the variants change: a rare real level stays, and the mapping is written out, so the
    step reads no other row when it runs."""
    import pandas as pd

    from logos_dataset.multiverse import spelling_variants

    cells = pd.Series(["Old Town"] * 50 + ["OLD TOWN"] * 5 + ["old  town "] * 2 + ["Riverside"] * 3)
    assert spelling_variants(cells) == {"OLD TOWN": "Old Town", "old  town ": "Old Town"}
    assert spelling_variants(pd.Series([1, 2, 3])) == {}
    assert spelling_variants(pd.Series(["a", "b"])) == {}


def test_a_step_that_changes_the_rows_touches_every_column_and_one_on_values_only_its_own():
    from logos_dataset.explore import EVERY_COLUMN, changed_columns

    value = {"id": "s1", "state": "approved", "kind": "to_missing", "params": {},
             "columns": ["age"], "step_class": "value"}  # fmt: skip
    rows = {"id": "s2", "state": "approved", "kind": "drop_duplicates", "params": {},
            "columns": ["id"], "step_class": "rows"}  # fmt: skip
    assert changed_columns([], [value]) == {"age"}
    # dropping duplicate ids changes the rows every pattern was read on
    assert changed_columns([value], [value, rows]) == {EVERY_COLUMN}
    assert changed_columns([value, rows], [value]) == {EVERY_COLUMN}
    assert changed_columns([value], [value]) == set()
