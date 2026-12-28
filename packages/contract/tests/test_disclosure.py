"""The one rule of disclosure: a released count of rows, or a statistic on fewer than
min_cell rows, is refused, and the refusal names where, the column and the level."""


import pytest

from logos_contract.disclosure import small_cells

MIN_CELL = 5
ESTIMATE = {"value": 0.4, "ci_low": 0.1, "ci_high": 0.7, "p_value": 0.01}
@pytest.mark.parametrize(
    ("body", "found"),
    [
        ({"group": {"count": 3}}, [("group.count", None)]),
        ({"estimate": {**ESTIMATE, "n_used": 3}}, [("estimate.n_used", None)]),
        ({"estimate": {**ESTIMATE, "n_used": 400}}, []),  # positive control
        (
            {"column": "pregnancies", "counts": {"17": 3, "2": 140}},
            [("counts.*", "pregnancies")],  # the level is never in the finding
        ),
        ({"cells": [[3, 40], [38, 52]]}, [("cells[0][0]", None)]),
        ({"permutations": 3, "null": {"bins": [{"permutations": 2}]}}, []),
        # tallies of studies and nodes, not of table rows: the shapes saved runs publish
        ({"counts": {"chosen": 3, "dropped": 2}}, []),
        ({"evidence_map": {"cells": [{"study_count": 2, "sources_answered": 3}]}}, []),
    ],
    ids=[
        "count",
        "n_used",
        "estimate_over_400",
        "frequency_table",
        "cell_table",
        "own_tally",
        "node_tally",
        "literature_cells",
    ],
)
def test_the_rule_decides_by_what_a_value_is(body, found):
    assert [(f.path, f.column) for f in small_cells(body, MIN_CELL)] == found
