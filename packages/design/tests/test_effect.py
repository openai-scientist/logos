"""Every decision that was made and does not reach the main number, or nothing at all, is told."""

import pytest

from logos_design import fill
from logos_design.brief import brief
from tests.fixtures import (
    bank_data,
    bank_decisions,
    bank_question,
    gpa_data,
    gpa_decisions,
    gpa_question,
)

ANSWERS = gpa_decisions().model_dump(mode="json")["variables"]
HOLDS = {"rival": "Richer homes", "kind": "adjust_for", "column": "thu_nhap_gd"}


def _groups(**changes):
    made = gpa_decisions().model_dump(mode="json") | changes
    return fill(gpa_question(), gpa_data(), gpa_decisions().model_validate(made)).protocol


def _bank(kind, **changes):
    data = bank_data(outcome_kind="continuous", positive_class=None) if kind == "describe" else None
    made = bank_decisions(arms=[], sesoi=None, sesoi_unknown=True, **changes)
    return fill(bank_question(question_type=kind), data or bank_data(), made).protocol


@pytest.mark.parametrize(
    ("changes", "nothing", "beside"),
    [
        ({}, [], []),
        ({"features": ["nganh"]}, ["Columns the models read: nganh"], []),
        ({"arms": ["model:logistic"]}, ["Methods compared: model:logistic"], []),
        ({"horizon": 3}, ["How far ahead it looks: 3"], []),
        ({"forks_off": [{"id": "no_such", "reason": "No use"}]},
         ["Extra checks left out: no_such"], []),
        ({"variables": ANSWERS[1:], "rival_checks": [HOLDS]}, [], ["thu_nhap_gd"]),
        ({"variables": [{**ANSWERS[0], "changed_by_exposure": "yes"}, *ANSWERS[1:]],
          "rival_checks": [HOLDS]}, [], ["thu_nhap_gd"]),
        ({"variables": ANSWERS[1:], "subgroups": [{"column": "thu_nhap_gd", "reason": "Poorer"}]},
         [], ["thu_nhap_gd"]),
    ],
)  # fmt: skip
def test_a_comparison_of_groups(changes, nothing, beside):
    p = _groups(**changes)
    assert (p.no_effect, p.only_beside) == (nothing, beside)
    does = str(next(s for s in brief(p)["sections"] if s["id"] == "does"))
    assert all(x in does for x in [*nothing, *beside])
    assert ("Chosen, but not used" in does) == bool(nothing)


def test_a_choice_given_twice_and_a_forecast_are_not_called_unused():
    twice = _bank("predict", features=["age", "age", "contact_date"], forecast=0.6)
    assert twice.no_effect == []
    p = _groups(variables=[*ANSWERS, ANSWERS[0]], forecast=0.6)
    assert (p.no_effect, p.only_beside) == ([], [])


def test_other_kinds_of_question():
    # the baseline is compared whether or not it is named: naming it is no mistake
    assert _bank("predict").no_effect == []
    assert _bank("predict", target=0.03).no_effect == ["How precise the answer must be: 0.03"]
    described = _bank("describe", primary_metric="mean", target=0.5, features=["age"])
    assert described.no_effect == ["Columns the models read: age"]
