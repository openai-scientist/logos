"""A code among a column's values that no approved step re-encodes is a limitation of the
published version, whatever its class: documented as real information or not, 999 read as a
number is 999 days."""

from types import SimpleNamespace
from uuid import uuid4

from logos_data.objects import Finding

from management.workspace.data.lifecycle import _limitations, sealing


def _code(status: str) -> Finding:
    return Finding(
        check="end_codes", check_version="1", kind="end_code", columns=["pdays"],
        counts={"n_rows": 300}, statistics={"value": 999}, status=status, based_on=["v"],
    )  # fmt: skip


def _parent():
    return SimpleNamespace(id=uuid4(), column_names=["pdays", "age"], status="active")


def test_a_documented_code_left_among_the_values_is_a_limitation():
    items = [_code("signal")]
    found = _limitations(items, [], sealing(items), _parent(), None)
    (codes,) = [x for x in found if x["code"] == "codes_among_values"]
    assert codes["columns"] == ["pdays"]
    assert codes["text"] == "1 possible codes classified as real information and kept in pdays"


def test_a_code_not_yet_classified_is_said_to_be_among_the_values():
    items = [_code("unknown")]
    found = _limitations(items, [], sealing(items), _parent(), None)
    (codes,) = [x for x in found if x["code"] == "codes_among_values"]
    assert codes["text"] == "1 codes still among the values of pdays"


def test_an_approved_step_on_the_column_answers_it():
    items = [_code("signal")]
    step = {
        "state": "approved", "kind": "to_missing", "step_class": "value", "columns": ["pdays"],
        "params": {"values": [999]}, "findings": [],
        "reason": "999 marks no earlier contact", "proposed_by": "agent",
    }  # fmt: skip
    found = _limitations(items, [step], sealing(items), _parent(), None)
    assert not [x for x in found if x["code"] == "codes_among_values"]
