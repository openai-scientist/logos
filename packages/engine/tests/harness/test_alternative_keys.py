"""``approve`` is the agent's own pick, so which choice it is changes with the pick. With the key
of each choice on its option, a client reads what a choice is the same way whichever one is
recommended."""

from logos_engine.harness.actions import APPROVE
from logos_engine.harness.alternatives import options_of

CHOICES = {"narrow": "Only my question", "wide": "Add subgroups", "free": "Try every direction"}


def _options(pick: str):
    rest = [(k, label, f"does {k}") for k, label in CHOICES.items() if k != pick]
    return options_of(CHOICES[pick], f"does {pick}", rest, pick_key=pick)


def test_each_option_names_its_choice_whichever_one_is_recommended():
    for pick in CHOICES:
        options = _options(pick)
        assert options[0].id == APPROVE and options[0].strategy == pick
        assert {o.strategy for o in options} == set(CHOICES)
        assert all(o.label.startswith(CHOICES[o.strategy]) for o in options)


def test_options_without_a_pick_key_stay_as_they_were():
    options = options_of("Keep it", "does keep", [("drop", "Drop it", "does drop")])
    assert [o.strategy for o in options] == ["", ""]
