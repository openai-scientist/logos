import json
from pathlib import Path

import pandas as pd
import pytest

from logos_tables.ops import OPS

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "partial_association_reference.json").read_text(
        encoding="utf-8"
    )
)
#: Every row of the table is read as exploration: the whole split is that part.
ROWS = {"seed_sha256": "0" * 64, "fractions": {"exploration": 1.0}, "parts": ["exploration"]}


@pytest.mark.parametrize(
    "case", REFERENCE["cases"], ids=lambda c: f"{c['column']}-{c['anchor']}-{len(c['given'])}"
)
def test_each_test_matches_statsmodels(case):
    frame = pd.DataFrame(REFERENCE["table"]).astype(str)
    args = {
        "column": case["column"],
        "anchors": [case["anchor"]],
        "given": case["given"],
        "rows": ROWS,
        "against": {case["anchor"]: case["against"]},
    }
    (found,) = OPS["partial_association"](frame, args)["partial_association"]["tests"]
    assert (found["n"], found["df"], found["df_resid"]) == (
        case["n"],
        case["df"],
        case["df_resid"],
    )
    for key in ("statistic", "p_value", "partial_r2", "power"):
        assert found[key] == pytest.approx(case[key], rel=1e-6, abs=1e-12), key
