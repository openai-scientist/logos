import numpy as np
import pandas as pd

from logos_tables.screening import screening
from logos_tables.split import CONFIRMATION, EXPLORATION, split_labels
from tests.screening_args import build

SHA = "0123456789abcdef" * 4
FRACTIONS = {"exploration": 0.4, "confirmation": 0.6}
READ_OUTCOME = ("leakage", "order_unconfirmed")


def table_related_only_in_confirmation() -> tuple[pd.DataFrame, np.ndarray]:
    """y and x are independent among the exploration rows and tied together among the rows that
    confirm: x copies y there."""
    rng = np.random.default_rng(5)
    n = 1200
    labels = split_labels(n, SHA, FRACTIONS)
    y = rng.normal(size=n)
    x = rng.normal(size=n)
    confirming = labels == CONFIRMATION
    x[confirming] = y[confirming]
    return pd.DataFrame({"x": x, "y": y}), labels


def flagged(frame: pd.DataFrame, **more) -> set[str]:
    call = build(numeric=["x", "y"], outcomes=["y"], **more)
    answer = screening(frame, call)["screening"]
    return {f["check_id"] for f in answer["findings"] if f["check_id"] in READ_OUTCOME}


def test_a_relation_that_only_the_rows_that_confirm_hold_is_not_seen():
    frame, labels = table_related_only_in_confirmation()
    assert (labels == EXPLORATION).any() and (labels == CONFIRMATION).any()
    rows = {"seed_sha256": SHA, "fractions": FRACTIONS, "outcomes": ["y"], "parts": ["exploration"]}
    assert flagged(frame, rows=rows) == set()


def test_without_the_mask_the_same_relation_is_seen():
    # the positive control: the check does find the relation when it reads the rows that confirm
    frame, _ = table_related_only_in_confirmation()
    assert flagged(frame) != set()


def test_a_relation_among_the_exploration_rows_is_seen_with_the_mask():
    rng = np.random.default_rng(6)
    n = 1200
    labels = split_labels(n, SHA, FRACTIONS)
    y = rng.normal(size=n)
    x = y.copy()
    x[labels == CONFIRMATION] = rng.normal(size=int((labels == CONFIRMATION).sum()))
    rows = {"seed_sha256": SHA, "fractions": FRACTIONS, "outcomes": ["y"], "parts": ["exploration"]}
    assert flagged(pd.DataFrame({"x": x, "y": y}), rows=rows) != set()


ROWS = {"seed_sha256": SHA, "fractions": FRACTIONS, "outcomes": ["y"], "parts": ["exploration"]}


def floor_in(part: int) -> tuple[pd.DataFrame, np.ndarray]:
    """An outcome y on a scale of 2 to 20 with thirty 1s, its lowest value, all in ``part`` of the
    split."""
    rng = np.random.default_rng(7)
    n = 600
    frame = pd.DataFrame({"x": rng.normal(size=n), "y": rng.integers(2, 21, n).astype(float)})
    labels = split_labels(n, SHA, FRACTIONS, frame=frame, outcomes=["y"])
    frame.loc[np.flatnonzero(labels == part)[:30], "y"] = 1.0
    return frame, labels


def screened(frame: pd.DataFrame, **more) -> dict:
    from logos_contract import TableCall

    from logos_tables import ops

    args = build(numeric=["x", "y"], outcomes=["y"], **more)
    return ops.answer_calls(frame, [TableCall(op="screening", args=args)])[0]


def test_the_outcome_on_the_rows_that_confirm_changes_no_answer_of_the_screening():
    frame, labels = floor_in(CONFIRMATION)
    other = frame.copy()
    other.loc[labels == CONFIRMATION, "y"] = 10.0
    assert screened(frame, rows=ROWS) == screened(other, rows=ROWS)
    # the positive control: without the mask the floor of the rows that confirm is read
    assert screened(frame) != screened(other)


def test_the_floor_of_an_outcome_is_counted_on_the_exploration_rows():
    frame, labels = floor_in(EXPLORATION)
    [floor] = [
        f
        for f in screened(frame, rows=ROWS)["screening"]["findings"]
        if f["statistic"] and f["statistic"]["name"] == "floor_share"
    ]
    assert floor["columns"] == ["y"]
    assert floor["counts"] == {"n_rows": int((labels == EXPLORATION).sum()), "n_at_end": 30}


def test_the_leakage_operation_reads_the_exploration_rows_only():
    from logos_contract import TableCall

    from logos_tables import ops

    frame, _ = table_related_only_in_confirmation()
    rows = {"seed_sha256": SHA, "fractions": FRACTIONS, "outcomes": ["y"], "parts": ["exploration"]}

    def flags(**more) -> list[str]:
        call = TableCall(op="leakage", args={"outcome": "y", "threshold": 0.5, **more})
        return [f["column"] for f in ops.answer_calls(frame, [call])[0]["flags"]]

    assert flags() == ["x"]  # positive control: the rows that confirm carry the relation
    assert flags(rows=rows) == []
