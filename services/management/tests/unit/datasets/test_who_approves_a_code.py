"""What a number stands for is a person's to say: a step that empties one whose meaning nobody
knows waits for them on any column, also with a measurement cited."""

import pandas as pd
import pytest
from logos_data.objects import Finding

from management.workspace.data import service
from management.workspace.data.store import WorkspaceRecord


@pytest.mark.parametrize(
    ("column", "values", "means", "waits"),
    [
        ("dose", [-1], "unknown", True),
        ("dose", ["-1"], "unknown", True),
        ("dose", [-1], "not_measured", False),  # what was cited says what it means
        ("ward", ["NA"], "unknown", False),  # the word says itself that it is missing
    ],
)
def test_an_unexplained_number_is_emptied_by_the_researcher_alone(column, values, means, waits):
    table = pd.DataFrame({
        "dose": [-1, *range(2, 31)] * 10, "ward": ["NA", *["a", "b", "c"] * 3] * 30,
        "y": range(300),
    })  # fmt: skip
    record = WorkspaceRecord([], {}, opened_from="v1")
    record.outcome, record.purpose = "y", "predict_or_test"
    service.run_checks(
        record, table.to_csv(index=False).encode(), "t.csv", "v1", outcome="y", positive=None,
        allow_unsealed=True,
    )  # fmt: skip
    work = service.cleaning(record)
    seen = next(iter(work.record.items(Finding))).id  # any measurement of the record
    step = work.propose(
        "to_missing", [column], {"values": values, "reason": means}, reason="measured: a gap",
        by="agent", evidence=[seen],
    )  # fmt: skip
    assert step.basis == "evidence"
    assert service.researcher_approves(record, step.id) is waits
