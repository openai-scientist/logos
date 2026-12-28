"""An exploration leaves open the confirmation the study kept sealed rows for: the report keeps
the goal, the level reached and what is still missing apart (bench runs 1221-135055-9ca5 and
1221-160327-5f49 packaged an exploration with the brief's confirmation never made)."""

from __future__ import annotations

from logos_design.model import Choice, LookFact, Received, Sealed, Unmet
from test_family_run import _protocols

from logos_execution.label import label


def _explored(sealed: Sealed | None, unmet: list[Unmet] = ()):  # type: ignore[assignment]
    p = _protocols()["D-H1"]
    data = p.data.model_copy(update={"sealed": sealed, "unmet": list(unmet)})
    return p.model_copy(update={"level": "exploration", "data": data})


def test_an_exploration_says_the_confirmation_it_kept_rows_for_is_still_open():
    why = "rows of one unit are on both sides"
    sealed = Sealed(method="tail_by_order", rows=8238)
    found = label(_explored(sealed, [Unmet(name="units_kept_together", why=why)]), "development")
    assert found.level == "exploration"
    (still,) = [r for r in found.reasons if "still open" in r]
    assert "8238 sealed rows" in still and f"units_kept_together: {why}" in still


def _goal(protocol) -> list[str]:
    return [r for r in label(protocol, "development").reasons if r.startswith("The confirmation")]


def test_no_goal_is_said_without_sealed_rows():
    assert _goal(_explored(None)) == []


def test_a_confirmation_asked_for_stays_open_with_no_sealed_rows():
    asked = Received(kind="rows", asked="a confirmation", state="limit", plan="an exploration")
    (said,) = _goal(_explored(None).model_copy(update={"received": [asked]}))
    assert "still open: no rows were kept unseen for it" in said


def test_sealed_rows_already_read_need_new_rows_for_the_confirmation():
    p = _explored(Sealed(method="random", rows=100, spent=True))
    look = LookFact(columns=["y", "x1"], part="all", check="outcome_view")
    seen = p.data.model_copy(update={"looks": [look]})
    for protocol, how in ((p, "already opened"), (p.model_copy(update={"data": seen}),
                                                  "outcome_view (y, x1)")):  # fmt: skip
        (said,) = _goal(protocol)
        assert "can no longer be made on this data, and needs new rows" in said and how in said
        assert "still open" not in said


def test_a_hypothesis_stated_after_looking_and_confirmed_on_unseen_rows_says_both():
    p = _explored(Sealed(method="random", rows=100))
    ceiling = p.ceiling.model_copy(update={"level": "confirmation", "basis": "sealed_part"})
    asked = p.question.model_copy(update={"looked": "after"})
    p = p.model_copy(update={"level": "confirmation", "ceiling": ceiling, "question": asked})
    assert "tested on rows nobody had read" in label(p, "sealed").reasons[-1]


def test_the_goal_the_question_set_is_told_apart_from_one_changed_since():
    p = _explored(Sealed(method="random", rows=100))
    changed = Received(kind="rows", asked="unseen rows", state="changed", plan="an exploration")
    (said,) = _goal(p.model_copy(update={"received": [changed]}))
    assert "The confirmation the question asked for is still open" in said
    assert "by choice, which changed the goal the question set" in said
    # the data did not allow it: nothing was chosen
    below = p.ceiling.model_copy(update={"level": "exploration", "basis": None})
    (said,) = _goal(p.model_copy(update={"received": [changed], "ceiling": below}))
    assert "still open" in said and "by choice" not in said
    # the data allow it and nobody chose the exploration
    level = Choice(field="level", value="exploration", set_by="platform", why="")
    (said,) = _goal(p.model_copy(update={"received": [changed], "choices": [level]}))
    assert "nobody chose the exploration" in said and "by choice" not in said
    # the question asked for an exploration: rows kept aside owe it no confirmation
    kept = Received(kind="rows", asked="an exploration", state="kept", plan="exploration")
    assert _goal(p.model_copy(update={"received": [kept]})) == []


def test_a_blind_plan_over_rows_that_were_sealed_confirms_nothing():
    """A Protocol locked before the ceiling refused this basis."""
    p = _protocols()["D-H1"]
    blind = p.ceiling.model_copy(update={"basis": "blind_all_rows"})
    p = p.model_copy(update={"ceiling": blind})
    assert label(p, "development").level == "exploration"
    unsealed = p.model_copy(update={"data": p.data.model_copy(update={"sealed": None})})
    assert label(unsealed, "development").level == "confirmation"
