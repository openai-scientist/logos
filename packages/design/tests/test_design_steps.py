"""The outputs of the design steps: each is built by code from the inputs and decisions."""

from __future__ import annotations

import math

from fixtures import (
    bank_data,
    bank_decisions,
    bank_question,
    gpa_data,
    gpa_decisions,
    gpa_question,
)

from logos_design import fill
from logos_design.fill import Aggregates
from logos_design.model import DataLimit, ForkOff

AGG = Aggregates(n_a=120, n_b=300, sd=0.6)


def _gpa(**changes):
    return fill(gpa_question(), gpa_data(), gpa_decisions(**changes), aggregates=AGG)


def test_the_estimand_names_population_contrast_summary_and_the_outcome_event():
    e = _gpa(population="Students in their first year, 2024").protocol.estimand
    assert e is not None
    assert e.claim == "associational"
    # the groups leave out the rows between them (above 0, up to 15 h): the population says so
    assert e.population.startswith("Students in their first year, 2024, only those in")
    assert "rows between the two groups are left out" in e.population
    assert e.contrast == "Working more than 15 h minus Not working"
    assert "mean of gpa_cuoi_nam" in e.summary
    # a missing outcome is missing data (the missing-data part), not an intercurrent event
    assert not any("outcome" in x.event.lower() for x in e.intercurrent)
    assert e.level == "confirmation"


def test_a_prediction_excludes_forbidden_columns_and_uses_the_rest():
    rows = {
        v.column: v for v in fill(bank_question(), bank_data(), bank_decisions()).protocol.variables
    }
    assert rows["duration"].use == "excluded" and rows["duration"].by == "data_stage"
    assert rows["age"].use == "feature" and rows["age"].timing == "before"


def test_the_analytic_diagnosis_matches_the_normal_formula():
    d = _gpa().protocol.diagnosis
    assert d is not None and d.method == "analytic"
    assert (d.inputs["n_a"], d.inputs["n_b"], d.inputs["sd"]) == (120, 300, 0.6)
    se = 0.6 * math.sqrt(1 / 120 + 1 / 300)
    assert math.isclose(d.se or 0, se, rel_tol=1e-4)
    z = 1.959963984540054
    expected = 0.5 * math.erfc(-(0.15 / se - z) / math.sqrt(2))
    assert math.isclose(d.power_at_sesoi or 0, expected, abs_tol=1e-3)
    assert d.curve[0].margin == 0 and math.isclose(d.curve[0].power, 0.05, abs_tol=1e-3)


def test_forks_come_from_the_standard_and_a_limit_of_the_data_makes_none():
    data = gpa_data(
        limitations=[
            DataLimit(
                id="L1", kind="finding", text="Outliers in income kept", columns=["thu_nhap_gd"]
            )
        ]
    )
    filled = fill(
        gpa_question(),
        data,
        gpa_decisions(
            forks_off=[ForkOff(id="robust_standard_errors", reason="Equal spread checked")]
        ),
        aggregates=AGG,
    )
    forks = {f.id: f for f in filled.protocol.forks}
    assert not [i for i in forks if i.startswith("limit:")]
    assert forks["robust_standard_errors"].kept is False
    assert (
        filled.protocol.strategy is not None and filled.protocol.strategy.limitations[0].id == "L1"
    )
