"""Cards: the quote and number checks, the extraction tool with a repaired answer, the check."""

from typing import Any

from logos_hypothesis.evidence.cards import (
    card_problems,
)
from logos_hypothesis.evidence.models import (
    Card,
    Effect,
    Quoted,
)

ABSTRACT = (
    "We surveyed 1,234 developers in remote and office settings. Remote work was associated "
    "with higher job satisfaction (odds ratio 1.42, 95% CI 1.10-1.83). Pay decreased by 0.3 "
    "standard deviations, and the share of remote staff was 25%."
)
EXPOSURES, OUTCOMES = {"remote"}, {"satisfaction", "pay"}
#: What an effect says it is about; each text is in the abstract.
MEANING: dict[str, str] = {
    "exposure_text": "Remote work",
    "outcome_text": "job satisfaction",
    "kind": "association",
    "outcome_good": "up",
}


def _effect(**kw: Any) -> Effect:
    base: dict[str, Any] = {
        "exposure": "remote",
        "outcome": "satisfaction",
        "measure": "odds ratio",
        "value": 1.42,
        "ci_low": 1.10,
        "ci_high": 1.83,
        "direction": "positive",
        "quote": "higher job satisfaction (odds ratio 1.42, 95% CI 1.10-1.83)",
        **MEANING,
    }
    return Effect(**{**base, **kw})


def _card(**kw: Any) -> Card:
    base: dict[str, Any] = {
        "card_id": "card-r1",
        "record_id": "r1",
        "population": Quoted(value="developers", quote="We surveyed 1,234 developers"),
        "effects": [_effect()],
    }
    return Card(**{**base, **kw})


# -- card_problems --------------------------------------------------------------------------------


def test_a_backed_card_has_no_problems():
    assert card_problems(_card(), ABSTRACT, EXPOSURES, OUTCOMES) == []


def test_a_field_quote_not_in_the_abstract_is_a_problem():
    card = _card(design=Quoted(value="cohort", quote="a prospective cohort of developers"))
    [problem] = card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES)
    assert problem.startswith("design quote") and "not in the abstract" in problem


def test_an_effect_quote_not_in_the_abstract_is_a_problem():
    card = _card(effects=[_effect(quote="odds ratio 3.0 for satisfaction")])
    [problem] = card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES)
    assert problem.startswith("effect 1: quote") and "not in the abstract" in problem


def test_a_value_missing_from_its_quote_names_the_number():
    card = _card(effects=[_effect(value=0.42)])
    assert card_problems(card, ABSTRACT, EXPOSURES, OUTCOMES) == [
        "effect 1: value 0.42 is not in its quote"
    ]


def test_a_theory_the_study_states_is_kept_only_in_the_abstracts_own_words():
    stated = _card(
        theory=Quoted(value="remote work and satisfaction", quote="Remote work was associated")
    )
    assert card_problems(stated, ABSTRACT, EXPOSURES, OUTCOMES) == []
    made_up = _card(theory=Quoted(value="self-determination", quote="by self-determination theory"))
    [problem] = card_problems(made_up, ABSTRACT, EXPOSURES, OUTCOMES)
    assert problem.startswith("theory quote") and "not in the abstract" in problem
