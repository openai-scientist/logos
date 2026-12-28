"""A code among a column's values that no approved step re-encodes is a limitation of the
published version, whatever its class: documented as real information or not, 999 read as a
number is 999 days."""

from types import SimpleNamespace
from uuid import uuid4

import pandas as pd
from logos_data.objects import Finding
from logos_dataset.verify import verify

from management.workspace.data import service
from management.workspace.data.lifecycle import _limitations, sealing
from management.workspace.data.store import WorkspaceRecord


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


def test_the_label_carries_the_limitations_of_the_handoff_with_the_errors_left():
    table = pd.DataFrame({"age": [*range(20, 80)] * 5, "y": ["yes", "no", "no"] * 100})
    record = WorkspaceRecord([], {}, opened_from="v1")
    record.outcome, record.purpose = "y", "predict_or_test"
    service.run_checks(
        record, table.to_csv(index=False).encode(), "t.csv", "v1", outcome="y", positive=None,
        allow_unsealed=True,
    )  # fmt: skip
    work = service.cleaning(record)
    record.append(Finding(
        check="extreme_values", check_version="1", kind="extreme_values", columns=["age"],
        counts={"n_beyond": 3, "n_apart": 3}, status="error", based_on=[work.version.id],
    ))  # fmt: skip
    verify(work, work.head())
    _, handed = service.readiness_of(record)
    assert [x["text"] for x in handed] == [
        x["text"] for x in service.handoff(record)["limitations"]
    ]
    assert any("judged an error and left as it is in age" in x["text"] for x in handed)
    assert {x["code"] for x in handed} == {"recorded_limitation"}
