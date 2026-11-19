import json
from pathlib import Path

import pytest

from logos_analysis.confounding import confounding_evalue, smd_confounding_evalue

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "confounding_evalue_reference.json").read_text())
CASES = REFERENCE["cases"]
RARE = {"rr": None, "or_rare": True, "or_common": False, "hr_rare": True, "hr_common": False}


def _run(case):
    if case["measure"] == "smd":
        return smd_confounding_evalue(case["estimate"], case["se"])
    measure = case["measure"].split("_")[0]
    return confounding_evalue(
        measure, case["estimate"], case["lower"], case["upper"], RARE[case["measure"]]
    )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_the_e_values_match_the_evalue_package(case):
    got = _run(case)
    assert got.point == pytest.approx(case["e_point"], abs=1e-6)
    expected = case["e_lower"] if case["e_lower"] is not None else case["e_upper"]
    assert got.limit == pytest.approx(expected, abs=1e-6)
