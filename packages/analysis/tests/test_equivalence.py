import hashlib
import json
from pathlib import Path

import pytest

from logos_analysis.equivalence import tost_p

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "equivalence_reference.json").read_text())


def test_reference_generator_identity():
    sha = hashlib.sha256((FIXTURES / "equivalence_reference.R").read_bytes()).hexdigest()
    assert REFERENCE["provenance"]["generator_sha256"] == sha


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda case: case["name"])
def test_the_p_value_matches_toster(case):
    got = tost_p(case["estimate"], case["se"], case["margin"], case["df"])
    assert got == pytest.approx(case["p_equivalence"], rel=1e-9, abs=1e-15)


def test_the_p_value_is_below_alpha_exactly_when_the_interval_of_level_1_minus_2_alpha_fits():
    # 0.08 with standard error 0.012 has a 90% normal interval [0.0603, 0.0997]; 0.0125 does not.
    assert tost_p(0.08, 0.012, 0.1) < 0.05
    assert tost_p(0.08, 0.0125, 0.1) > 0.05


def test_the_p_value_is_symmetric_in_the_sign_of_the_estimate():
    assert tost_p(-0.03, 0.02, 0.1, df=25) == tost_p(0.03, 0.02, 0.1, df=25)


@pytest.mark.parametrize(("se", "margin"), [(0.0, 0.1), (-1.0, 0.1), (0.1, 0.0)])
def test_a_degenerate_standard_error_or_margin_is_refused(se, margin):
    with pytest.raises(ValueError, match="positive"):
        tost_p(0.0, se, margin)
