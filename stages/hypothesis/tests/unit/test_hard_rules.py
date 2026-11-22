"""Hard rules owned by code: invented numbers, falsification rule, novelty and 'later' findings."""

from __future__ import annotations

from logos_contract.artifacts import EvidenceArtifact, HypothesesArtifact

from logos_hypothesis.documents import evidence_document, hypotheses_document
from logos_hypothesis.pipeline.contracts import (
    check_hypotheses,
    hypothesis_quantities,
    hypothesis_unsupported_numbers,
    names_observable_and_direction,
)
from logos_hypothesis.science.hypothesis_gen import code_findings, may_wait
from tests.unit.test_stage_helpers import hypothesis

SOURCE = "card-p-1 reports a 12% drop in error rate"


def test_a_sourced_number_passes() -> None:
    h = hypothesis(1, statement="error rate falls by 12% with the change")
    assert hypothesis_unsupported_numbers([h], SOURCE) == {}


def test_an_undeclared_invented_effect_size_is_flagged() -> None:
    h = hypothesis(1, statement="the change cuts error rate by 37%")
    bad = hypothesis_unsupported_numbers([h], SOURCE)
    assert bad["H1"]["numbers"] == ["37%"] and bad["H1"]["field"] == "statement"


def test_a_threshold_declared_as_chosen_passes() -> None:
    crit = "Wrong if the 95% CI of the error rate difference lies above 0.2"
    h = hypothesis(1, falsification_criteria=crit)
    assert hypothesis_unsupported_numbers([h], SOURCE)["H1"]["numbers"] == ["0.2"]
    chosen = [
        {
            "field": "falsification_criteria",
            "value": "0.2",
            "why": "smallest useful gap worth testing",
        }
    ]
    declared = hypothesis(1, falsification_criteria=crit, chosen_values=chosen)
    assert hypothesis_unsupported_numbers([declared], SOURCE) == {}


def test_a_malformed_chosen_value_is_rejected() -> None:
    bad = hypothesis(2, chosen_values=[{"field": "outcome", "value": "0.2"}])  # no 'why'
    result = check_hypotheses({"hypotheses": [hypothesis(1), bad]}, {"G1"}, {"card-p-1"})
    assert any("chosen_values" in e for e in result.soft) and not result.errors
    # A why under four words is refused here, as the contract's Quantity refuses it.
    short = hypothesis(2, chosen_values=[{"field": "outcome", "value": "0.2", "why": "too small"}])
    result = check_hypotheses({"hypotheses": [hypothesis(1), short]}, {"G1"}, {"card-p-1"})
    assert any("four words" in e for e in result.soft) and not result.errors


def test_falsification_criteria_need_an_observable_and_a_direction() -> None:
    h = {"outcome": "retrieval accuracy", "estimand": "", "exposure": ""}
    assert names_observable_and_direction("Wrong if the 95% CI of the difference includes zero", h)
    assert names_observable_and_direction("Wrong if retrieval accuracy is below the baseline", h)
    assert not names_observable_and_direction("results differ from what was expected here", h)
    assert not names_observable_and_direction("Wrong if the 3 trials are run twice over", h)
    assert not names_observable_and_direction("below", h)


def test_a_surviving_invented_number_and_a_tested_verdict_become_blocking_findings() -> None:
    doc = {"hypotheses": [{"id": "H1"}, {"id": "H2"}]}
    numbers = {"H1": {"field": "statement", "numbers": ["37%"]}}
    novelty = {"per_hypothesis": [
        {"hypothesis_id": "H2", "verdict": "tested", "paper_ids": ["p-1"], "reason": "same test"},
        {"hypothesis_id": "H1", "verdict": "related", "paper_ids": [], "reason": "r"},
    ]}  # fmt: skip
    found = code_findings(doc, numbers, novelty)
    assert [(f["hypothesis_id"], f["severity"]) for f in found] == [
        ("H1", "blocking"),
        ("H2", "blocking"),
    ]
    assert code_findings(doc, {}, {"per_hypothesis": [
        {"hypothesis_id": "H1", "verdict": "new", "paper_ids": [], "reason": "r"}
    ]}) == []  # fmt: skip


def test_due_later_cannot_demote_evidence_falsifiability_or_novelty_findings() -> None:
    def finding(**kw: str) -> dict:
        return {"category": "statistics", "kind": "fix", "field": "method"} | kw

    assert may_wait(finding())
    assert not may_wait(finding(category="evidence"))
    assert not may_wait(finding(field="falsification_criteria"))
    assert not may_wait(finding(field="novelty", category="other"))
    assert not may_wait(finding(kind="needs_evidence"))


async def test_the_debate_judge_never_uses_the_review_model(monkeypatch) -> None:
    from types import SimpleNamespace

    from logos_hypothesis.science import hypothesis_debate as debate_mod

    seen: dict = {}

    async def fake_request_json(ctx, prompt, *, label, validate=None, llm=None, max_tokens=None):
        seen["llm"] = llm
        return {"rankings": [{"role": "a", "score": 7, "reason": "r"}]}, ()

    monkeypatch.setattr(debate_mod, "request_json", fake_request_json)
    ctx = SimpleNamespace(
        llm="stage-model", reviewer="review-model",
        prompts=SimpleNamespace(render=lambda *a, **k: "prompt"),
    )  # fmt: skip
    debate = SimpleNamespace(
        candidates=lambda: {}, positions={}, record={}, assessment=""
    )  # fmt: skip
    text = await debate_mod._judge(ctx, debate, [])
    assert seen["llm"] is None  # None = the stage model (ctx.llm), not ctx.reviewer
    assert "review" not in text.lower().split(":")[0]


CARDS = [
    {
        "card_id": "card-p-1",
        "title": "RRF",
        "findings": "A rank constant of 60 gave 12% fewer errors",
    },
    {"card_id": "card-p-2", "title": "Other", "findings": "Margin 30,000 and 0.2 were reported"},
]


def test_quantities_list_chosen_values_and_card_matched_numbers() -> None:
    chosen = [
        {
            "field": "falsification_criteria",
            "value": "0.2",
            "why": "smallest useful gap worth testing",
        }
    ]
    h = hypothesis(
        1,
        statement="a rank constant of 60 cuts errors by 12%",
        falsification_criteria="Wrong if the 95% CI of the difference lies above 0.2",
        chosen_values=chosen,
    )
    quantities = hypothesis_quantities(h, CARDS)
    assert {q["value"]: q for q in quantities} == {
        "0.2": {
            "name": "falsification_criteria",
            "value": "0.2",
            "provenance": "chosen",
            "why": "smallest useful gap worth testing",
        },
        "60": {
            "name": "statement figure",
            "value": "60",
            "provenance": "source",
            "ref": "card-p-1",
        },
        "12%": {
            "name": "statement figure",
            "value": "12%",
            "provenance": "source",
            "ref": "card-p-1",
        },
    }
    # The 95% level is conventional: it is not listed even though no card states it.
    assert all(q["value"] != "95%" for q in quantities)


def test_quantities_skip_numbers_no_card_states_and_conventional_levels() -> None:
    h = hypothesis(
        1,
        statement="error falls by 37%",
        falsification_criteria="Wrong if the 99% CI of the error difference includes 0.05",
    )
    assert hypothesis_quantities(h, CARDS) == []


def test_published_hypotheses_carry_quantities_and_match_the_contract() -> None:
    h = hypothesis(
        1,
        statement="a rank constant of 60 helps",
        chosen_values=[
            {"field": "prediction", "value": "20%", "why": "smallest useful gap worth testing"}
        ],
    )
    doc = hypotheses_document({"hypotheses": [h, hypothesis(2)]}, None, CARDS)
    parsed = HypothesesArtifact.model_validate(doc)
    first, second = parsed.hypotheses
    assert [(q.provenance, q.value, q.ref) for q in first.quantities] == [
        ("chosen", "20%", None),
        ("source", "60", "card-p-1"),
    ]
    assert second.quantities == []
    assert "quantities" not in h  # the stage's own record is untouched


def test_a_chosen_value_with_a_short_why_is_left_out_of_the_contract() -> None:
    h = hypothesis(1, chosen_values=[{"field": "prediction", "value": "20%", "why": "guess"}])
    assert hypothesis_quantities(h, CARDS) == []
    HypothesesArtifact.model_validate(hypotheses_document({"hypotheses": [h]}, None, CARDS))


def test_a_source_quantity_comes_only_from_a_cited_cards_content() -> None:
    """Live: every hypothesis listed "2025" (the survey year) as a source figure of a card it did
    not cite, matched in that card's venue "2025 IEEE/ACM 47th ..."."""
    cards = [
        {"card_id": "card-p-1", "title": "A", "findings": "nothing numeric"},
        {"card_id": "card-p-9", "venue": "2025 IEEE/ACM ICSE", "findings": "rose by 37%"},
    ]
    h = hypothesis(
        1, statement="in the 2025 survey, scores rise by 37%", evidence_refs=["card-p-1"]
    )
    assert hypothesis_quantities(h, cards) == []
    cited = hypothesis(
        1, statement="in the 2025 survey, scores rise by 37%", evidence_refs=["card-p-9"]
    )
    assert [q["value"] for q in hypothesis_quantities(cited, cards)] == ["37%"]


def test_local_finding_categories_are_contract_categories() -> None:
    from logos_contract import FindingCategory

    from logos_hypothesis.pipeline.contracts import FINDING_CATEGORIES

    assert set(FINDING_CATEGORIES) <= set(FindingCategory)


def test_published_evidence_carries_the_gaps_the_hypotheses_narrow_with_their_cards() -> None:
    gaps = [
        {"id": "G1", "text": "No study compares the two settings.", "card_ids": ["card-p-2"]},
        {"id": "G2", "text": "Nothing narrows this one.", "card_ids": ["card-p-1"]},
    ]
    doc = evidence_document([hypothesis(1), hypothesis(2, gap_id="")], CARDS, gaps)
    parsed = EvidenceArtifact.model_validate(doc)
    assert [(g.gap_id, g.card_ids, g.hypothesis_ids) for g in parsed.gaps] == [
        ("G1", ["card-p-2"], ["H1"])
    ]
    # The gap's own card is published although no hypothesis cites it, so the gap resolves.
    assert {c.card_id for c in parsed.cards} == {"card-p-1", "card-p-2"}
    assert next(c for c in parsed.cards if c.card_id == "card-p-2").hypothesis_ids == []


def test_published_evidence_without_a_synthesis_has_no_gaps() -> None:
    doc = evidence_document([hypothesis(1)], CARDS)
    assert EvidenceArtifact.model_validate(doc).gaps == []
