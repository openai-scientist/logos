import pytest

from management.explore.intent import classify


@pytest.mark.parametrize(
    "question",
    [
        "What does the report say?",
        "Why are report rates high?",
        "reporting trends",
        "Make a chart of report counts",
    ],
)
def test_ordinary_questions_are_answers(question):
    assert classify(question, "data")["intent"] == "answer"


@pytest.mark.parametrize(
    "question",
    [
        "Create a detailed report on sales",
        "write a report",
        "Write a short report comparing reaction time between the offices",
        "Give me a one-page summary report",
    ],
)
def test_explicit_report_commands(question):
    assert classify(question, "data")["intent"] == "report"
    assert classify(question, "papers")["intent"] == "report_unavailable"


def test_indirect_report_intent_requests_clarification():
    assert classify("I would like a report on sales", "data")["intent"] == "clarify"
