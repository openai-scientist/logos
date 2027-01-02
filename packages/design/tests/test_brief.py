"""The plan on one page says what the assistant chose alone and counts everything left unsure."""

from __future__ import annotations

from logos_design import fill
from logos_design.brief import brief, final_check
from logos_design.model import PriorEffect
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
    assert "which assumption does it change" in front  # a learner's question, where they lock
    assert "How sure the answer can be" not in front and _body(page, "rows")


def test_what_nobody_was_asked_about_comes_first_with_its_reason():
    page = brief(_protocol(), alone=["population"], accepted=["primary_metric"],
                 whys={"population": "The rows of the file."})  # fmt: skip
    chosen = _body(page, "chosen")
    assert chosen[0][0] == "Who the result speaks for"
    assert chosen[0][2:] == ["no", "The rows of the file."]
    assert [r[2] for r in chosen if r[0] == "What is measured"] == ["yes, you agreed"]


def test_the_page_names_the_earlier_studies_and_a_published_size_too_small_to_matter():
    """A live plan said "published studies found: none" beside one that had found 1.85%."""
    p = _protocol()
    asked = {"asked": {"earlier_studies": ["An earlier study (Tokyo): kitchens go with rent."]}}
    p = p.model_copy(update={
        "question": p.question.model_copy(update={"hypothesis": asked}),
        "decisions": p.decisions.model_copy(update={"sesoi": 500.0, "prior_evidence": [
            PriorEffect(source="Tokyo 2020", metric="mean_difference", low=98, high=98,
                        note="1.85% of the mean here, from another market")]}),
    })  # fmt: skip
    page = brief(p)
    assert _body(page, "earlier") == ["An earlier study (Tokyo): kitchens go with rent."]
    (said,) = [x for key in ("unsure", "unsure_more") for x in _body(page, key) if "Tokyo" in x]
    assert "about 98 (Tokyo 2020): 1.85% of the mean here" in said
    assert "less than the smallest difference that matters, 500" in said
    assert _body(brief(_protocol()), "earlier") == []
