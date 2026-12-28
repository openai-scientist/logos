"""An estimator that gives no standard error is not one whose interval misses."""

from __future__ import annotations

import numpy as np

from logos_design import check


def _rehearse(answer, **plan):
    source = check.sandbox_files()["harness.py"].decode()
    start = source.index("def rehearse(")
    text = "import time\nimport numpy as np\nclass NoAnswer(Exception): pass\n"
    space = {"PLAN": {"question_type": "compare_groups", "kind": "continuous", **plan}}
    exec(text + source[start : source.index("\n#: how many ways", start)], space)  # noqa: S102
    values, side = np.arange(60.0), np.tile([0.0, 1.0], 30)
    return space["rehearse"](answer, values, side, None, draws=60)


def test_a_standard_error_that_is_not_there_is_no_miss():
    found = _rehearse(lambda values, side: (0.0, float("nan"), 58))
    seen = found["no_difference"]
    assert seen == {"draws": 0, "missed": None, "half_width": None, "no_error": 60}
    (note,) = [n for n in check.calibration_notes({"own": found}) if "standard error" in n.message]
    assert not note.blocking and "100%" not in note.message
    # an interval of no width that is wrong still misses
    assert _rehearse(lambda values, side: (1.0, 0.0, 58))["no_difference"]["missed"] == 1.0
