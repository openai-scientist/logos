"""A code among a column's values that no approved step re-encodes is a limitation of the
published version, whatever its class: documented as real information or not, 999 read as a
number is 999 days."""

import pandas as pd
from logos_data.kinds import DOUBT
from logos_data.objects import Finding
from logos_dataset.verify import verify

from management.workspace.data import service
from management.workspace.data.store import WorkspaceRecord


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
        x["text"]
        for x in service.handoff(record)["limitations"]
        if x["kind"] != DOUBT  # the label counts what nobody settled on its own
    ]
    assert any("judged an error and left as it is in age" in x["text"] for x in handed)
    assert {x["code"] for x in handed} == {"recorded_limitation"}
