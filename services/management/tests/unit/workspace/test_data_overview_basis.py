"""The cells a takeaway of the overview rests on: narrow enough that a wrong number is named."""

from management.workspace.data import overview


def test_a_takeaway_on_one_group_rests_on_that_groups_row_and_not_its_whole_column():
    row = {"column": "job", "group": "student", "class": "yes", "value": 0.173, "n": 347,
           "low": 0.137, "high": 0.216, "rest": 0.063, "difference": 0.11,
           "difference_low": 0.074, "difference_high": 0.154}  # fmt: skip
    made = overview._takeaway(
        4, "finding", "eda", "explore", "Where job is student, ...", columns=["job"],
        basis=overview._group_cells("y", row, []),
        figure=overview._shown("outcome_by_group", "y", column="job"),
    )  # fmt: skip
    whole = [b for b in made["basis"] if b.get("field") is None and not b.get("count")]
    wheres = [b.get("where") for b in whole]
    # the whole rows of job hold the rate of every other job: a wrong rate would find its match
    assert {"column": "job"} not in wheres
    fields = {b["field"] for b in made["basis"] if (b.get("where") or {}).get("group") == "student"}
    assert {"value", "n", "low", "high", "rest", "difference_low", "difference_high"} <= fields
