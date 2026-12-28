"""The plan on one page says what the assistant chose alone and counts everything left unsure."""

from __future__ import annotations

from logos_design import fill
from logos_design.brief import brief, final_check
from logos_design.model import (
    Critique,
    CritiqueItem,
    ForkOff,
    OwnMethod,
    Received,
    Rival,
    RivalCheck,
)
from tests.fixtures import bank_data, bank_decisions, bank_question


def _protocol(**changes):
    made = fill(bank_question(), bank_data(), bank_decisions(level="exploration")).protocol
    return made.model_copy(update=changes)


def _body(page, key):
    found = [s for s in page["sections"] if s["id"] == key]
    if not found:
        return []
    (block,) = found[0]["blocks"]
    return block.get("rows") or block.get("items") or block.get("text")


def test_what_nobody_was_asked_about_comes_first_with_its_reason():
    page = brief(_protocol(), alone=["population"], accepted=["primary_metric"],
                 whys={"population": "The rows of the file."})  # fmt: skip
    chosen = _body(page, "chosen")
    assert chosen[0][0] == "Who the result speaks for"
    assert chosen[0][2:] == ["no", "The rows of the file."]
    assert [r[2] for r in chosen if r[0] == "What is measured"] == ["yes, you agreed"]


def test_a_choice_is_read_by_its_title_and_a_column_by_its_own_name():
    """The live pages showed shared_cells, a rival check as code, and SSLfinal State."""
    p = _protocol(rivals=[Rival(id="threat-1", statement="Newer rows differ.", testable=True,
                                how="-")])  # fmt: skip
    decisions = p.decisions.model_copy(update={
        "own_methods": [OwnMethod(id="shared_cells", kind="estimator", learns=False, why="-- -",
                                  label="Only groups of stones alike")],
        "rival_checks": [RivalCheck(rival="threat-1", kind="adjust_for", column="SSL_State")],
        "forks_off": [ForkOff(id=p.forks[0].id, reason="It says nothing here.")],
        "features": ["SSL_State"], "assignment": "By the page_media they chose",
    })  # fmt: skip
    fields = ["own_methods", "rival_checks", "forks_off", "features", "assignment", "level"]
    page = brief(p.model_copy(update={"decisions": decisions}), alone=fields)
    shown = " | ".join(r[1] for r in _body(page, "chosen"))
    assert "Only groups of stones alike" in shown and "shared_cells" not in shown
    assert "“Newer rows differ”: compare again with SSL_State held equal" in shown
    assert f"{p.forks[0].name}: It says" in shown and "page_media" in shown
    assert "A lead, not a proof" in shown


def test_a_changed_question_and_an_unknown_column_are_said_on_the_page():
    p = _protocol(received=[Received(kind="size", asked="0.01", state="changed", plan="0.02")])
    unsure = _body(brief(p.model_copy(update={"roles": {"age": "unclear"}})), "unsure")
    assert "0.01" in unsure[0] and "0.02" in unsure[0]
    assert any("age" in line for line in unsure)


def test_the_long_lists_are_counted_and_given_whole():
    rivals = [Rival(statement=f"Rival {i}", testable=i == 0, how="-") for i in range(9)]
    remarks = [
        CritiqueItem(id=f"c{i}", source="critic", ref="r", text=f"Remark {i}", verdict="fix",
                     resolution="fixed" if i == 0 else None)
        for i in range(5)
    ]  # fmt: skip
    page = brief(_protocol(rivals=rivals, critique=Critique(plan_hash="h", items=remarks)))
    assert _body(page, "rivals") == [f"Rival {i}" for i in range(1, 9)]
    assert _body(page, "remarks") == [f"Remark {i}" for i in range(1, 5)]
    unsure = " ".join(_body(page, "unsure"))
    assert "cannot rule out: 8." in unsure and "no answer yet: 4." in unsure
    assert all(s["folded"] for s in page["sections"] if s["id"] in ("rivals", "remarks"))
    # at most three weak points on the page, the rest folded and none lost
    assert len(_body(page, "unsure")) == 3 and _body(page, "unsure_more")


def test_the_size_of_the_question_is_shown_with_who_gave_it_and_is_no_choice_of_the_assistant():
    page = brief(_protocol(), alone=["population"], size_from="your own amount")
    shown = dict(_body(page, "does"))
    assert "your own amount" in shown["Smallest difference that matters"]
    assert [r[0] for r in _body(page, "chosen")] == ["Who the result speaks for"]
    assert "1 thing without asking you" in page["sections"][3]["blocks"][0]["text"]


def test_the_size_of_the_question_is_shown_in_its_unit():
    p = _protocol()
    asked = {"asked": {"sesoi": p.decisions.sesoi, "sesoi_unit": "USD per stone"}}
    p = p.model_copy(update={"question": p.question.model_copy(update={"hypothesis": asked})})
    shown = dict(_body(brief(p), "does"))["Smallest difference that matters"]
    assert shown.startswith(f"{p.decisions.sesoi:g} USD per stone")


def test_a_level_the_data_cannot_reach_is_shown_once_as_the_plan_holds_it():
    """The page said one level above and another in the list of choices, of one plan."""
    p = _protocol()
    p = p.model_copy(update={"decisions": p.decisions.model_copy(update={"level": "confirmation"})})
    page = brief(p, whys={"level": "asked"}, alone=["level"])
    (row,) = [r for r in _body(page, "chosen") if r[0] == "How sure the answer can be"]
    assert row[1] == dict(_body(page, "rows"))["How sure the answer can be"] and row[3] != "asked"


def test_approving_the_plan_approves_its_final_check_in_one_sentence():
    p = _protocol()
    said = _body(brief(p), "lock")
    assert final_check(p) is None and "not checked on data it has not seen" in said
    p = p.model_copy(update={"strategy": p.strategy.model_copy(update={
        "part": "sealed_part", "rows_used": 1821})})  # fmt: skip
    page = brief(p)
    assert final_check(p) in _body(page, "lock")
    assert "checks the answer once more on 1,821 rows it has not used" in _body(page, "lock")
    front = str([s for s in page["sections"] if not s.get("folded")])
    assert "How sure the answer can be" not in front and _body(page, "rows")


def test_a_number_not_settled_yet_is_said_with_what_it_is():
    asked = Received(kind="size", asked="0.05", state="undecided", plan=None)
    p = _protocol(received=[asked], question_type="compare_groups")
    p = p.model_copy(update={"decisions": p.decisions.model_copy(update={"sesoi": None})})
    said = _body(brief(p), "unsure")
    assert any("smallest difference that matters" in x and "0.05" in x for x in said)
    assert not any("No smallest difference" in x for x in said)


def test_a_metric_left_out_is_filled_in_as_the_assistants_choice_and_stops_nothing():
    made = fill(bank_question(), bank_data(), bank_decisions(primary_metric=None))
    assert made.protocol.analysis.primary_metric == "average_precision"
    assert not [x for x in made.problems if x.field == "primary_metric"]
    (row,) = [r for r in _body(brief(made.protocol), "chosen") if r[0] == "What is measured"]
    assert row[2] == "no" and "roc auc" in row[3]
