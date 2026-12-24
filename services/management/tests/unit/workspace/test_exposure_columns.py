"""The exposure ledger lists the columns of a call by what reached the model."""

from management.workspace.exposure import columns_read

NAMES = ["age", "income", "region"]


def test_a_call_that_ran_names_its_columns_from_the_call_and_its_result():
    event = {"status": "succeeded", "reads_outcome": True, "sent_text": '{"income": 3}'}
    assert columns_read(event, {"by": "age"}, NAMES)["columns"] == ["age", "income"]


def test_a_refused_call_names_only_what_its_refusal_said():
    """The blind critic's call is refused: the assistant's work never reached the model."""
    event = {"status": "refused", "reads_outcome": True, "sent_text": "refused: not here"}
    assert columns_read(event, {"by": "age", "of": "income"}, NAMES)["columns"] == []
