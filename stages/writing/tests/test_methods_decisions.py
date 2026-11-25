"""The Methods justify each procedural choice from the record of the decisions: who made it, and
the reason the record gives. A choice with no reason on record is never given one."""

from __future__ import annotations

from types import SimpleNamespace

from logos_writing.verbalize import decision_sentences


def _premise(kind, value, by, reason, state="confirmed"):
    return {"kind": kind, "value": value, "by": by, "reason": reason, "state": state}


def _pkg(*findings):
    return SimpleNamespace(results=SimpleNamespace(findings=list(findings)))


def _finding(hid, *premises):
    return SimpleNamespace(hypothesis_id=hid, premises=list(premises))


ADJUST = _premise("adjustment_set", ["Age", "Course"], "researcher", "known at enrolment")
FAMILY = _premise("family", "logistic_regression", "agent", "", "proposed")
FORM = _premise("exposure_form", "linear", "code", "code's default for the exposure", "proposed")


def test_a_choice_made_with_a_reason_is_said_with_the_records_words():
    (said, _) = decision_sentences(_pkg(_finding("H1", ADJUST, FAMILY, FORM)))
    assert said.startswith("For H1, the researcher approved the adjustment set (Age and Course)")
    assert "“known at enrolment”" in said


def test_a_default_and_a_choice_with_no_reason_are_said_as_such():
    (_, rest) = decision_sentences(_pkg(_finding("H1", ADJUST, FAMILY, FORM)))
    assert "the platform's defaults set the form in which the exposure entered the model" in rest
    assert "the assistant proposed the model family (logistic regression)" in rest
    assert "with no reason on record" in rest


def test_choices_alike_for_two_hypotheses_are_said_once():
    out = decision_sentences(_pkg(_finding("H1", FAMILY, FORM), _finding("H2", FAMILY, FORM)))
    assert out == [
        "For H1 and H2, the platform's defaults set the form in which the exposure entered the "
        "model (linear); the assistant proposed the model family (logistic regression), with no "
        "reason on record"
    ]


def test_a_package_with_no_decision_record_adds_nothing():
    assert decision_sentences(_pkg()) == []
