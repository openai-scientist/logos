import hashlib
import json
from collections import Counter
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


def test_reference_generator_identity():
    sha = hashlib.sha256((FIXTURES / "confounding_evalue_reference.R").read_bytes()).hexdigest()
    assert REFERENCE["provenance"]["generator_sha256"] == sha


def test_every_measure_has_at_least_ten_cases_with_names_that_differ():
    counts = Counter(case["measure"] for case in CASES)
    assert set(counts) == {*RARE, "smd"}
    assert min(counts.values()) >= 10
    assert len({case["name"] for case in CASES}) == len(CASES)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_the_e_values_match_the_evalue_package(case):
    got = _run(case)
    assert got.point == pytest.approx(case["e_point"], abs=1e-6)
    expected = case["e_lower"] if case["e_lower"] is not None else case["e_upper"]
    assert got.limit == pytest.approx(expected, abs=1e-6)


def test_the_reference_holds_an_estimate_below_one_and_an_interval_that_crosses_the_null():
    below = [c for c in CASES if c["measure"] == "rr" and c["estimate"] < 1 and c["upper"] < 1]
    crossing = [c for c in CASES if c["measure"] == "rr" and c["lower"] < 1 < c["upper"]]
    assert below
    assert crossing
    assert all(_run(c).limit == 1.0 for c in crossing)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("rr", 0.0, 0.0, 2.0), "positive"),
        (("rr", 3.0, 1.2, 2.0), "inside"),
        (("rr", 1.5, 2.0, 1.2), "exceed"),
        (("or", 1.5, 1.2, 2.0), "rare"),
    ],
)
def test_a_degenerate_input_is_refused(args, message):
    with pytest.raises(ValueError, match=message):
        confounding_evalue(*args)
