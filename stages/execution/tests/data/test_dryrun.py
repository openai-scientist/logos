import numpy as np
import pandas as pd
import pytest

from logos_execution.blind import BlindBreach, require_blind
from logos_execution.data.dryrun import dry_run
from tests.data.builders import program, survey, survey_card

FORBIDDEN = {"value", "ci_low", "ci_high", "p_value", "estimate", "coefficient"}


def _keys(node) -> set[str]:
    if isinstance(node, dict):
        return set(node) | {k for v in node.values() for k in _keys(v)}
    if isinstance(node, list):
        return {k for v in node for k in _keys(v)}
    return set()


def _frame() -> pd.DataFrame:
    frame = survey(n=1000, effect=0.5)
    frame.loc[:99, "age"] = np.nan
    return frame


def test_the_report_holds_no_estimate_anywhere():
    report = dry_run(
        program(covariates=["age"]), survey_card(), _frame(), np.ones(1000, dtype=bool), 1, 5, 800
    )
    assert not _keys(report) & FORBIDDEN
    assert report["flags"] == {"not_computed": None}
    assert "diagnostics" not in report


def test_a_count_under_min_cell_is_shown_as_a_bound():
    this = program(population=[{"variable": "site", "levels": ["n"]}])
    frame = survey(n=1000)
    frame["site"] = "s"
    frame.loc[:2, "site"] = "n"
    report = dry_run(this, survey_card(), frame, np.ones(1000, dtype=bool), 1, 5, 800)
    assert report["steps"][1]["rows"] == "<5"


def test_a_report_with_a_reading_of_the_outcome_and_exposure_together_is_refused():
    clean = dry_run(
        program(covariates=["age"]), survey_card(), _frame(), np.ones(1000, dtype=bool), 1, 5, 800
    )
    assert require_blind(clean) is clean  # the matcher accepts what the dry run reports
    for breach in (
        {**clean, "diagnostics": [{"check": "heteroscedasticity", "bad": False}]},
        {**clean, "flags": {**clean["flags"], "fallback": "rank_family"}},
        {**clean, "steps": [{"step": "part", "rows": 9, "cell_counts": {"a": 1}}]},
        {**clean, "signals": {**clean["signals"], "xyz_effect": 0.42}},
    ):
        with pytest.raises(BlindBreach, match="outcome together with the exposure"):
            require_blind(breach)
