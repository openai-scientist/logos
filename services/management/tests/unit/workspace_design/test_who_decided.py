"""Whose a decision is, read from the records of a design: what the platform filled in or lowered
is never the person's, and a decision that carries a field unchanged gives it no new author."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from management.workspace.design import researcher, service
from management.workspace.design.service import Design, _decided

START = {"level": "exploration", "outcome": "y", "primary_metric": "risk_difference"}


def _replayed(*events) -> Design:
    design = Design("d", "w", "t", None, None, None, "dw")  # type: ignore[arg-type]
    for actor, decisions, extra in events:
        payload = {"decisions": {**START, **decisions}, **extra}
        _decided(design, SimpleNamespace(actor_kind=actor, payload=payload))
    return design


#: bench run 1221-223814-f358, record 262: lowered to the ceiling, written under the person's name
LOWERED = ("user", {}, {"prefilled": True, "accepted": [], "level_asked": "confirmation"})


def test_a_level_the_platform_lowered_is_not_the_persons_until_they_choose_it():
    design = _replayed(LOWERED)
    assert (design.level_asked, design.level_by) == ("confirmation", "platform")
    # another decision, by the assistant or on the screen, carries the level and does not choose it
    agent = ("agent", {"population": "Calls"}, {"field": "population", "accepted": ["population"]})
    screen = ("user", {"population": "Calls in 2010"}, {"accepted": []})
    assert _replayed(LOWERED, agent, screen).level_by == "platform"
    # the researcher answers the question about the level: the same level is now theirs
    answer = ("user", {}, {"field": "level", "accepted": []})
    chosen = _replayed(LOWERED, agent, answer)
    assert (chosen.level_asked, chosen.level_by) == ("confirmation", "researcher")
    # so is a level they change on the screen
    assert _replayed(LOWERED, ("user", {"level": "confirmation"}, {})).level_by == "researcher"


@pytest.mark.parametrize(("after", "whose"), [
    ({"population": "Calls"}, True),  # the margin is carried, still the assistant's
    ({"sesoi": 0.03}, False),  # the person changed it
])  # fmt: skip
def test_a_margin_the_assistant_proposed_stays_its_own_until_the_person_changes_it(after, whose):
    size = {"sesoi": 0.02, "sesoi_basis": "practical", "sesoi_source": "The brief"}
    proposed = ("agent", size, {"field": "sesoi", "accepted": []})
    design = _replayed(LOWERED, proposed, ("user", {**size, **after}, {"accepted": []}))
    assert ("sesoi" in design.accepted) is whose
    # asked for the margin, the person answers with the same one: it is theirs
    same = ("user", size, {"field": "sesoi", "accepted": ["sesoi"]})
    asked = _replayed(LOWERED, proposed, same)
    assert asked.accepted == []


def test_what_the_assistant_chose_with_nobody_asked_is_its_own_until_the_person_changes_it():
    size = {"sesoi": 0.02, "sesoi_basis": "practical", "sesoi_source": "The question"}
    chose = ("agent", size, {"field": "sesoi", "accepted": [], "approved_by": None})
    design = _replayed(LOWERED, chose)
    assert "sesoi" in design.alone and design.accepted == []
    carried = _replayed(LOWERED, chose, ("user", {**size, "population": "Calls"}, {"accepted": []}))
    assert "sesoi" in carried.alone
    approved = ("agent", size, {"field": "sesoi", "accepted": ["sesoi"], "approved_by": "u"})
    then_approved = _replayed(LOWERED, chose, approved)
    assert "sesoi" in then_approved.accepted and "sesoi" not in then_approved.alone
    person = ("user", size, {"field": "sesoi", "accepted": []})
    assert "sesoi" not in _replayed(LOWERED, person, chose).alone  # said again, still theirs
    theirs = _replayed(LOWERED, chose, ("user", {**size, "sesoi": 0.03}, {"accepted": []}))
    assert "sesoi" not in [*theirs.alone, *theirs.accepted]


def test_a_size_handed_on_is_the_researchers_only_when_the_package_says_so():
    size = {"sesoi": 0.02, "sesoi_basis": "practical", "sesoi_source": "The question"}
    design = _replayed(LOWERED, ("agent", size, {"field": "sesoi", "accepted": [],
                                                 "approved_by": None}))  # fmt: skip
    design.handoff = {"link_id": "l"}
    for said, words in (
        ({}, "from the question you handed on"),
        ({"sesoi_given_by": "researcher"}, "your own amount"),
    ):
        design.question = SimpleNamespace(hypothesis={"asked": {"sesoi": 0.02, **said}})
        assert "sesoi" not in design.unasked and service.size_from(design) == words


def test_a_size_quoted_from_the_researchers_answer_is_not_called_the_assistants_choice():
    """1230-091149-13f3: they answered 800 dollars, and the first page said nobody confirmed it."""
    said = ["Pay differs a lot. 800 dollars a month per person. The agency takes a fee."]
    quote = 'The researcher said: "800 dollars a month per person."'
    assert researcher.gave(800.0, quote, said)
    assert researcher.gave(0.05, "They said: 5 more in every 100.", ["5 more in every 100."])
    assert not researcher.gave(500.0, quote, said)  # another amount
    assert not researcher.gave(8.0, quote, said)  # eight hundred dollars are no eight
    assert not researcher.gave(800.0, "800 dollars is a usual fee.", said)  # not their words
