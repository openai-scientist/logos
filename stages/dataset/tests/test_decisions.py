"""What the data calls for is decided, with why, or says it waits."""

import pytest

from logos_data.objects import DocumentExtract
from logos_dataset.cleaning import CleaningError
from logos_dataset.decisions import CLASS_METRIC, decisions, settle_metric
from logos_dataset.handoff import answer_timing, handoff, schema_errors
from tests.bank_like import bank_like
from tests.test_phase_contract import _states, _study


def _owed(cleaning, key: str) -> list[dict]:
    return [d for d in decisions(cleaning) if d["key"] == key]


def test_a_seal_says_whether_it_keeps_the_order_of_rows_that_drift(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    shuffled = _study(tmp_path / "a", bank_like(n=400), outcome="y", seal="random:0.2")
    (order,) = _owed(shuffled, "row_order")
    assert order["state"] == "open" and "euribor3m" in order["columns"]
    assert _states(shuffled, "intake")["order_read"] == "unknown"
    kept = _study(tmp_path / "b", bank_like(n=400), outcome="y", seal="tail_by_order:0.2")
    assert _owed(kept, "row_order")[0]["how"] == "seal tail_by_order"
    assert _states(kept, "intake")["order_read"] == "pass"


def test_a_code_waits_until_a_step_takes_that_value_or_someone_keeps_it(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")

    def open_on(column: str) -> bool:
        return any(
            d["state"] == "open" for d in _owed(cleaning, "code") if d["columns"] == [column]
        )

    # a step on the column that takes another value out decides nothing about 999
    for value, reason in ((-7, "invalid"), (999, "not_applicable")):
        assert open_on("pdays")
        step = cleaning.propose("to_missing", ["pdays"], {"values": [value], "reason": reason},
                                reason="the codebook", by="agent:a")  # fmt: skip
        cleaning.approve(step.id, "ana", "the codebook")
    assert not open_on("pdays")
    (pdays,) = [d for d in _owed(cleaning, "code") if d["columns"] == ["pdays"]]
    assert pdays["how"] == "to_missing as not_applicable"
    word = next(f for f in cleaning.findings() if f.kind == "missing_word" and f.columns == ["job"])
    cleaning.keep_as_is(word.id, "a group of its own", "ana")
    assert not open_on("job")


def test_repeated_rows_and_a_class_outcome_wait_for_a_decision(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    (repeats,) = _owed(cleaning, "duplicates")
    assert repeats["state"] == "open"
    cleaning.keep_as_is(repeats["findings"][0], "two clients may be alike", "ana")
    assert _owed(cleaning, "duplicates")[0]["how"] == "kept as it is"

    assert _states(cleaning, "explore")["metric_settled"] == "unknown"
    with pytest.raises(CleaningError, match="metric, the baseline and the reason"):
        settle_metric(cleaning, "PR-AUC", " ", "rare", "agent:a")
    made = settle_metric(cleaning, "PR-AUC", "the share of yes", "yes is rare", "agent:a")
    assert made.kind == CLASS_METRIC and "yes, is" in made.text
    assert _states(cleaning, "explore")["metric_settled"] == "pass"


def test_a_column_a_document_times_waits_for_its_answer_and_the_handoff_lists_it_all(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    assert _states(cleaning, "understand")["timing_read"] == "na"
    cleaning.record.append(DocumentExtract(
        kind="timing", columns=["duration"], content="known after the call", document="0" * 64,
        quote="the duration is not known before a call is performed", by="agent:a",
        based_on=[cleaning.version.id]))  # fmt: skip
    assert _states(cleaning, "understand")["timing_read"] == "unknown"
    answer_timing(cleaning, "duration", False, "the codebook says so", "agent:a")
    assert _states(cleaning, "understand")["timing_read"] == "pass"
    document = handoff(cleaning, gated=False)
    assert not schema_errors(document)
    said = {(d["key"], d["state"]) for d in document["decisions"]}
    assert ("timing", "decided") in said and ("code", "open") in said
