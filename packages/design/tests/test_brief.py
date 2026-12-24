"""The plan on one page says what the assistant chose alone and counts everything left unsure."""

from __future__ import annotations

from logos_design import fill
from logos_design.brief import brief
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
    return block.get("rows") or block.get("items")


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
    assert "Explore: the result is a lead" in shown


def test_a_changed_question_and_an_unknown_column_are_said_on_the_page():
    p = _protocol(received=[Received(kind="size", asked="0.01", state="changed", plan="0.02")])
    column = {"column": "age", "before": "unknown", "changed_by_exposure": "no"}
    decisions = type(p.decisions).model_validate(
        {**p.decisions.model_dump(mode="json"), "variables": [column]}
    )
    unsure = _body(brief(p.model_copy(update={"decisions": decisions})), "unsure")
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
