"""Whose a decision is, read from the records of a design: what the platform filled in or lowered
is never the person's, and a decision that carries a field unchanged gives it no new author."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from management.workspace.design.researcher import _margin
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


def test_a_design_recorded_before_the_level_asked_was_kept_names_no_person():
    design = _replayed(("user", {}, {"prefilled": True, "accepted": []}))
    assert (design.level_asked, design.level_by) == (None, "platform")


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


def test_a_level_the_assistant_chose_alone_is_not_the_persons():
    chose = ("agent", {"level": "confirmation"},
             {"field": "level", "accepted": [], "approved_by": None})  # fmt: skip
    assert _replayed(LOWERED, chose).level_by == "platform"


def test_the_assistants_reason_stays_with_its_value_and_goes_when_the_person_changes_it():
    chose = ("agent", {"population": "Calls"},
             {"field": "population", "accepted": [], "approved_by": None,
              "why": "The file"})  # fmt: skip
    assert _replayed(LOWERED, chose).whys == {"population": "The file"}
    theirs = ("user", {"population": "Calls in 2010"}, {"accepted": []})
    assert _replayed(LOWERED, chose, theirs).whys == {}


@pytest.mark.parametrize(
    ("said", "value"),
    [("250 USD", 250), ("0.02: worth a new campaign", 0.02), ("about 14.5 seconds", 14.5),
     ("2%", None), ("50-100 USD", None), ("50 - 100 USD", None),
     ("0.05: 5 points more", 0.05), ("I don't know, maybe 5", None), ("1,000 USD", None),
     ("250k", None), ("2 million", None), ("not sure", None)],
)  # fmt: skip
def test_an_amount_alone_is_the_persons_own_and_an_unclear_one_is_never_guessed(said, value):
    """A newcomer who taps "250 USD" was refused for giving no source."""
    read = _margin(said)
    assert (read and read["sesoi"]) == value
    assert read is None or read["sesoi_source"]


def test_the_questions_size_taken_after_a_dont_know_is_the_assistants():
    """The page said "yes, you agreed" to someone who had just said they did not know."""
    size = {"sesoi": 0.02, "sesoi_basis": "practical", "sesoi_source": "The question"}
    design = _replayed(LOWERED, ("agent", size, {"field": "sesoi", "accepted": [],
                                                 "approved_by": None}))  # fmt: skip
    told = {"sesoi_suggestion": {"value": 0.02}}
    design.question = SimpleNamespace(hypothesis=told)
    assert design.keeps_size and "sesoi" not in design.unasked
    design.size_left = True
    assert not design.keeps_size and "sesoi" in design.unasked


def test_a_size_the_assistant_wrote_into_the_input_is_not_the_questions():
    """The question handed on no size; the assistant filled one in when it made the plan."""
    size = {"sesoi": 0.02, "sesoi_basis": "practical", "sesoi_source": "The question"}
    design = _replayed(LOWERED, ("agent", size, {"field": "sesoi", "accepted": [],
                                                 "approved_by": None}))  # fmt: skip
    for size, kept in ((None, False), (0.02, True), (0.03, False)):
        design.question = SimpleNamespace(
            hypothesis={"sesoi_suggestion": {"value": 0.02}, "asked": {"sesoi": size}}
        )
        assert design.keeps_size is kept and ("sesoi" in design.unasked) is not kept
    design.size_said = 0.02  # they answered it there, though no hypothesis carried it
    assert design.keeps_size and design.size_given
