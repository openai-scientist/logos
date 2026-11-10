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
    split = {"seed_sha256": SHA, "fractions": FRACTIONS, "outcomes": ["y"]}
    assert flagged(frame, split=split) == set()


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
    split = {"seed_sha256": SHA, "fractions": FRACTIONS, "outcomes": ["y"]}
    assert flagged(pd.DataFrame({"x": x, "y": y}), split=split) != set()


def test_a_split_with_no_exploration_rows_leaves_the_checks_nothing_to_read():
    frame, _ = table_related_only_in_confirmation()
    split = {"seed_sha256": SHA, "fractions": {"confirmation": 1.0}, "outcomes": ["y"]}
    assert flagged(frame, split=split) == set()


def test_a_split_by_a_column_the_table_lacks_is_refused():
    frame, _ = table_related_only_in_confirmation()
    split = {"seed_sha256": SHA, "fractions": FRACTIONS, "unit_column": "nope"}
    answer = screening(frame, build(numeric=["x", "y"], outcomes=["y"], split=split))
    assert "error" in answer


def test_the_leakage_operation_reads_the_exploration_rows_only():
    from logos_contract import TableCall

    from logos_tables import ops

    frame, _ = table_related_only_in_confirmation()
    split = {"seed_sha256": SHA, "fractions": FRACTIONS, "outcomes": ["y"]}

    def flags(**more) -> list[str]:
        call = TableCall(op="leakage", args={"outcome": "y", "threshold": 0.5, **more})
        return [f["column"] for f in ops.answer_calls(frame, [call])[0]["flags"]]

    assert flags() == ["x"]  # positive control: the rows that confirm carry the relation
    assert flags(split=split) == []
