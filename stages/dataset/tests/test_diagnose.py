"""The agent's part of the diagnosis in the core: a finding of the agent and a rejection need
evidence on the same data version (a run that ended ok, a finding of the library), carry the
counts of runs and looks, a rejection is taken back with both opinions in the history, a rejected
finding backs no step, the dictionary checks its quotes, and numbers the evidence does not give
are refused."""

import pytest

from logos_data.objects import Finding, Look, NumberWarning, Run
from logos_dataset.cleaning import Cleaning, CleaningError
from logos_dataset.dictionary import UNSOURCED, add_document, label, meanings, propose_meaning
from logos_dataset.numbers import unknown
from logos_dataset.quotes import quoted
from logos_dataset.runs import add_run
from tests.bank_like import checked_bank, copy_of


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    return checked_bank(tmp_path_factory.mktemp("bank"))


def _work(bank):
    record, version = bank
    copy = copy_of(record)
    return copy, Cleaning(copy, version)


def _library(cleaning, kind="zero_inflation"):
    return next(f for f in cleaning.findings() if f.kind == kind and f.source == "library")


def _run(record, version_id, status="ok", output=None):
    return add_run(
        record,
        command="python3 -c '...'",
        image="logos-data-sandbox:test",
        status=status,
        version_id=version_id,
        tables={"features.csv": "ab" * 32},
        output=output if output is not None else {"share": 0.25, "n": 1200},
    )


def test_a_finding_of_the_agent_needs_evidence_on_its_own_data_version(bank):
    record, cleaning = _work(bank)
    with pytest.raises(CleaningError, match="needs evidence"):
        cleaning.add_finding(name="x", kind="x", columns=["age"], evidence_id=[])
    other = _run(record, "datasetversion-other")
    with pytest.raises(CleaningError, match="another data version"):
        cleaning.add_finding(name="x", kind="x", columns=["age"], evidence_id=other.id)
    failed = _run(record, cleaning.version.id, status="failed", output={})
    with pytest.raises(CleaningError, match="did not end ok"):
        cleaning.add_finding(name="x", kind="x", columns=["age"], evidence_id=failed.id)
    good = _run(record, cleaning.version.id)
    added = cleaning.add_finding(
        name="post_call",
        kind="post_event",
        columns=["duration"],
        evidence_id=[good.id],
        statistics={"share": 0.25},
        reason="A share of 25% of the 1200 rows.",
    )
    assert added.source == "agent" and good.id in added.based_on
    assert added.attempts == {"runs": record.count(Run), "looks": record.count(Look)}
    assert added.attempts["runs"] == 3
    library = _library(cleaning)
    backed = cleaning.add_finding(
        name="zeros", kind="zeros_meaningful", columns=library.columns, evidence_id=library.id
    )
    assert library.id in backed.based_on
    signal = cleaning.classify(library.id, "signal", "0 means no earlier contact", "ana")
    assert signal.status == "signal" and signal.version == 2


def test_numbers_no_evidence_gives_are_warned_about_and_the_same_text_from_a_run_is_not(bank):
    record, cleaning = _work(bank)
    good = _run(record, cleaning.version.id, output={"share": 0.4137, "n": 1200})

    def warned():
        return [(w.about, w.numbers) for w in record.items(NumberWarning)]

    said = cleaning.add_finding(
        name="x", kind="x", columns=["age"], evidence_id=good.id, reason="Share 0.73."
    )
    assert said.reason == "Share 0.73." and warned() == [(said.id, ["0.73"])]
    stated = cleaning.add_finding(
        name="y", kind="y", columns=["age"], evidence_id=good.id, statistics={"share": 0.73}
    )
    assert warned()[-1] == (stated.id, ["0.73"])
    assert good.id in list(record.items(NumberWarning))[-1].based_on  # points to the run
    fine = cleaning.add_finding(
        name="z", kind="z", columns=["age"], evidence_id=good.id, reason="Share 0.41 (41.4%)."
    )
    assert fine.reason == "Share 0.41 (41.4%)." and len(warned()) == 2
    zeros = _library(cleaning)
    rejected = cleaning.reject_finding(
        zeros.id, good.id, "Only 0.73 agree.", "agent", check_numbers=True
    )
    assert rejected.source == "rejected" and warned()[-1] == (rejected.id, ["0.73"])


def test_a_rejection_is_kept_at_once_restored_with_both_opinions_and_backs_no_step(bank):
    record, cleaning = _work(bank)
    zeros = _library(cleaning)
    with pytest.raises(CleaningError, match="needs evidence"):
        cleaning.reject_finding(zeros.id, [], "no", "agent")
    run = _run(record, cleaning.version.id)
    rejected = cleaning.reject_finding(zeros.id, [run.id], "zeros are real", "agent:assistant")
    assert rejected.source == "rejected" and run.id in rejected.based_on
    assert rejected.attempts["runs"] == record.count(Run)
    assert any(f.id == zeros.id and f.source == "library" for f in record.items(Finding))
    with pytest.raises(CleaningError, match="was rejected"):
        cleaning.propose(
            "to_missing",
            ["previous"],
            {"values": [0], "reason": "not_applicable"},
            reason="r",
            by="ana",
            findings=[zeros.id],
        )
    restored = cleaning.restore_finding(zeros.id, "zeros mean no contact", "user:ana")
    assert restored.source == "library" and rejected.id in restored.based_on
    history = cleaning.history(zeros.id)
    assert [f.source for f in history] == ["library", "rejected", "library"]
    assert "zeros are real" in history[1].reason and "no contact" in history[2].reason
    assert restored in cleaning.findings()


def test_a_limitation_goes_on_the_quality_card(bank):
    record, cleaning = _work(bank)
    made = cleaning.add_limitation("no_code", "code cannot settle it")
    assert cleaning.limitations() == [made]


def test_quotes_pass_only_when_found_word_for_word_up_to_spaces_and_case(bank):
    record, cleaning = _work(bank)
    text = "pdays: number of days that passed after the client was last contacted\n(999 means "
    text += "client was not previously contacted)"
    doc = add_document(record, "bank-names.txt", text, "uci")
    assert quoted("NUMBER of days  that passed", doc.text)
    assert not quoted("number of weeks that passed", doc.text)
    good = propose_meaning(
        cleaning,
        column="pdays",
        meaning="Days since the last contact; 999 means never contacted",
        role="measure",
        by="agent",
        document_sha256=doc.sha256,
        quote="999 MEANS client   was not previously contacted",
    )
    assert good.sourced and label(good) != UNSOURCED
    bad = propose_meaning(
        cleaning,
        column="age",
        meaning="Age of the client",
        unit="years",
        role="measure",
        by="agent",
        document_sha256=doc.sha256,
        quote="age of the client in years",
    )
    assert not bad.sourced and label(bad) == UNSOURCED
    ranged = propose_meaning(
        cleaning, column="age", meaning="Age, 18 to 77", role="measure", by="agent"
    )
    warnings = {w.about: w.numbers for w in cleaning.record.items(NumberWarning)}
    assert set(warnings[ranged.id]) <= {"18", "77"} and warnings[ranged.id]
    assert {m.column for m in meanings(cleaning)} == {"pdays", "age"}


def test_numbers_inside_names_are_no_numbers_and_rounding_is_reasonable():
    assert unknown("euribor3m and x2 rose", {}) == []
    assert unknown("mean 53.16, or 53,2", {"mean": 53.157}) == []
    assert unknown("mean 53.2", {"mean": 53.3}) == ["53.2"]
    assert unknown("12% of rows", {"share": 0.12}) == []


def test_a_finding_judged_an_error_then_rejected_is_no_problem_left(bank):
    from logos_dataset.worklist import _problems

    record, cleaning = _work(bank)
    zeros = _library(cleaning)
    cleaning.classify(zeros.id, "error", "zeros look wrong", "agent")
    run = _run(record, cleaning.version.id)
    rejected = cleaning.reject_finding(zeros.id, [run.id], "none beyond the threshold", "agent")
    assert rejected.status == "error"  # the rejection keeps what was said before it
    assert rejected.id not in {f.id for f in _problems(cleaning)}


def test_a_number_written_with_a_dot_for_thousands_is_the_number_the_run_gave():
    run = {"rows": 32950, "share": 0.375}
    # Vietnamese writes 32950 as 32.950 and 37.5% as 37,5%
    assert unknown("In 32.950 rows, 37,5% are yes", run) == []
    assert unknown("In 32.951 rows", run) == ["32.951"]


def test_a_number_with_several_thousands_marks_is_read_whole_in_either_style():
    run = {"rows": 1917000, "money": 32950000, "mean": 1917.5}
    # English marks thousands with commas, Vietnamese with dots; the last mark of a different
    # kind is the decimal one
    assert unknown("1,917,000 rows, 32.950.000 dong, mean 1.917,5 or 1,917.5", run) == []
    assert unknown("1,917,001 rows", run) == ["1,917,001"]
    assert unknown("32.950.001 dong", run) == ["32.950.001"]
    # 1.917,5 is no 1917: written as a mean of 1917 it is named
    assert unknown("mean 1.917,5", {"mean": 1917}) == ["1.917,5"]


def test_a_whole_number_is_no_rounding_of_a_value_below_one():
    # "1 column" or "0 pairs" is a count: a strength of 0.71 or 0.03 never gives it
    assert unknown("1 column, 0 pairs", {"strength": [0.71, 0.03]}) == ["1", "0"]
    assert unknown("1 column, 0 pairs, 3 parts", {"n": [1, 0], "mean": 2.8}) == []
    assert unknown("71% and 3%", {"strength": [0.71, 0.03]}) == []
