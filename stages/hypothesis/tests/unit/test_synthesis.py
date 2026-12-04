"""The synthesis of effect sizes and the research ideas, at the boundaries others read: what the
tool stores and refuses, and what reaches the published literature base and hypothesis set."""

from __future__ import annotations

import math
from typing import Any

import pytest
from logos_contract.handoff import HypothesisSet
from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis import gaps
from logos_hypothesis.evidence import synthesis
from logos_hypothesis.evidence.evidence_map import build_map
from logos_hypothesis.evidence.models import Appraisal, Card, Design, Effect
from logos_hypothesis.handoff import build_hypothesis_set, build_literature_base
from logos_hypothesis.ideas import IdeaArgs, RecordIdeasArgs, _record
from tests.unit.test_handoff import PROTOCOL, SNAPSHOT, selected, with_hypotheses, workspace

_Z = 1.959963984540054
REASON = "Same exposure and outcome in similar groups of developers, read the same way."


def _effect(card: str, value: float | None, ci: tuple[float, float] | None, outcome="satisfaction"):
    return Effect(
        exposure="remote",
        outcome=outcome,
        measure="odds ratio",
        value=value,
        ci_low=ci[0] if ci else None,
        ci_high=ci[1] if ci else None,
        direction="positive",
        quote="were related",
        exposure_column="RemoteWork",
    )


def _cards() -> list[Card]:
    return [
        Card(card_id="card-p-1", record_id="p-1", effects=[_effect("a", 1.5, (1.2, 1.88))]),
        Card(card_id="card-p-2", record_id="p-2", effects=[_effect("b", 1.8, (1.3, 2.49))]),
        Card(card_id="card-p-3", record_id="p-3", effects=[_effect("c", 1.4, None)]),
        Card(card_id="card-p-4", record_id="p-3", effects=[_effect("d", 2.0, (1.1, 3.6), "pay")]),
    ]


def sized() -> Workspace:
    """A review whose cards give odds ratios: two with an interval on the pair, one with a value
    only, one on another pair."""
    ws = workspace()
    cards = _cards()
    appraisals = [
        Appraisal(
            card_id=c.card_id,
            design=Design.cohort,
            risk_of_bias="low",
            population_match=True,
            reason="x",
        )
        for c in cards
    ]
    ws.put("cards", [c.model_dump(mode="json") for c in cards], Actor.code)
    ws.put("appraisals", [a.model_dump(mode="json") for a in appraisals], Actor.code)
    built = build_map(PROTOCOL, cards, appraisals, SNAPSHOT)
    ws.put("evidence_map", built.model_dump(mode="json"), Actor.code)
    return ws


def call(ws: Workspace, **over: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "exposure": "remote",
        "outcome": "satisfaction",
        "decision": "pool",
        "reason": REASON,
        "scale": "log_ratio",
        "studies": [{"card_id": "card-p-1", "effect": 1}, {"card_id": "card-p-2", "effect": 1}],
    }
    with bound_workspace(ws):
        return synthesis._synthesise(None, synthesis.SynthesiseArgs.model_validate(fields | over))  # type: ignore[arg-type]


def _closed_form(rows: list[tuple[float, float, float]]) -> float:
    """The DerSimonian-Laird pool of odds ratios (value, low, high), by the textbook formulas."""
    y = [math.log(v) for v, _, _ in rows]
    se = [(math.log(h) - math.log(lo)) / (2 * _Z) for _, lo, h in rows]
    w = [1 / s**2 for s in se]
    fixed = sum(a * b for a, b in zip(w, y, strict=True)) / sum(w)
    q = sum(a * (b - fixed) ** 2 for a, b in zip(w, y, strict=True))
    tau2 = max(0.0, (q - (len(y) - 1)) / (sum(w) - sum(a * a for a in w) / sum(w)))
    wr = [1 / (s**2 + tau2) for s in se]
    return math.exp(sum(a * b for a, b in zip(wr, y, strict=True)) / sum(wr))


def test_a_pool_is_computed_from_the_cards_and_always_carries_its_heterogeneity():
    ws = sized()
    got = call(ws)
    assert got["decision"] == "pooled" and got["pooled"]["k"] == 2
    assert got["pooled"]["estimate"] == pytest.approx(
        _closed_form([(1.5, 1.2, 1.88), (1.8, 1.3, 2.49)]), abs=5e-6
    )
    assert {"tau2", "i2", "q", "q_df", "q_p"} <= got["pooled"].keys()
    assert [s["card_id"] for s in got["studies"]] == ["card-p-1", "card-p-2"]
    assert ws.get(synthesis.OBJECT) == [{k: v for k, v in got.items() if k != "ok"}]


def test_a_result_code_cannot_scale_is_named_with_its_reason_and_the_rest_is_pooled():
    studies = [{"card_id": f"card-p-{n}", "effect": 1} for n in (1, 2, 3)]
    got = call(sized(), studies=studies)
    assert got["decision"] == "pooled" and got["pooled"]["k"] == 2
    assert [(e["card_id"], bool(e["reason"])) for e in got["excluded"]] == [("card-p-3", True)]


def test_fewer_than_two_scalable_results_is_recorded_as_not_pooled_with_code_as_the_source():
    got = call(sized(), studies=[{"card_id": "card-p-1", "effect": 1},
                                 {"card_id": "card-p-3", "effect": 1}])  # fmt: skip
    assert got["decision"] == "not_pooled" and got["pooled"] is None
    assert got["not_pooled_because"].startswith("code:")


def test_the_agents_decision_not_to_pool_is_recorded_with_its_reason():
    ws = sized()
    got = call(ws, decision="not_pool", scale=None, studies=[])
    assert (got["decision"], got["pooled"]) == ("not_pooled", None)
    assert got["not_pooled_because"].startswith("agent:") and REASON in got["not_pooled_because"]
    assert len(ws.get(synthesis.OBJECT)) == 1
    call(ws, decision="not_pool", scale=None, studies=[], reason=REASON + " Again.")
    assert len(ws.get(synthesis.OBJECT)) == 1  # a cell written again replaces its entry


@pytest.mark.parametrize(
    "over",
    [
        {"studies": [{"card_id": "card-p-1", "effect": 1}, {"card_id": "card-p-4", "effect": 1}]},
        {"studies": [{"card_id": "card-p-1", "effect": 1}, {"card_id": "card-p-1", "effect": 1}]},
        {"studies": [{"card_id": "card-p-1", "effect": 1}, {"card_id": "card-p-2", "effect": 2}]},
        {"studies": [{"card_id": "card-p-1", "effect": 1}]},
        {"scale": None},
        {"outcome": "nothing"},
        {"reason": "In 1999 all of them found 45 percent more."},
    ],
    ids=["other_pair", "one_card_twice", "no_such_result", "one_study", "no_scale", "no_cell",
         "number_in_reason"],
)  # fmt: skip
def test_a_call_that_pools_nothing_real_is_refused_and_stores_nothing(over):
    ws = sized()
    assert "error" in call(ws, **over)
    assert ws.get(synthesis.OBJECT) is None
    assert "error" not in call(ws)  # positive control: the same call without the fault passes


def test_two_cards_of_one_paper_are_refused_as_one_study_counted_twice():
    ws = sized()
    cards = [
        {**c, "record_id": "p-1"} if c["card_id"] == "card-p-2" else c for c in ws.get("cards")
    ]
    ws.put("cards", cards, Actor.code)
    assert "error" in call(ws)


def test_the_entry_carries_the_levels_the_differences_and_the_small_k_as_data():
    ws = sized()
    cards = [
        {**c, "effects": [{**c["effects"][0], "measure": "hazard ratio", "unit": "per year"}]}
        if c["card_id"] == "card-p-2"
        else c
        for c in ws.get("cards")
    ]
    ws.put("cards", cards, Actor.code)
    studies = [{"card_id": "card-p-1", "effect": 1, "ci_level": 0.9},
               {"card_id": "card-p-2", "effect": 1}]  # fmt: skip
    got = call(ws, studies=studies)
    by_card = {s["card_id"]: (s["ci_level"], s["ci_level_assumed"]) for s in got["studies"]}
    assert by_card == {"card-p-1": (0.9, False), "card-p-2": (0.95, True)}
    kinds = {w["kind"]: w for w in got["warnings"]}
    assert kinds["mixed_measure"]["values"] == ["hazard ratio", "odds ratio"]
    assert kinds["ci_level_assumed_95"]["card_ids"] == ["card-p-2"]
    assert kinds["small_k"]["k"] == 2 and got["pooled"] is not None
    wide = call(sized())  # a 90% interval is narrower, so its result weighs more than at 95%
    assert got["pooled"]["estimate"] != wide["pooled"]["estimate"]


def test_cells_with_two_sized_results_and_no_decision_are_a_gap_until_decided():
    ws = sized()
    assert synthesis.synthesis_gaps(ws) == [
        "synthesis: remote x satisfaction hold two or more results with an interval and no "
        "decision to pool or not"
    ]
    call(ws)
    assert synthesis.synthesis_gaps(ws) == []


def test_the_syntheses_and_the_ideas_reach_the_published_objects():
    ws = selected(with_hypotheses(sized()), ["H1", "H2"], "H1")
    assert build_literature_base(ws).syntheses == []
    assert build_hypothesis_set(ws).research_ideas == []
    call(ws)
    ws.put(gaps.CANDIDATES, {"ranked": [{"id": "G1"}, {"id": "G2"}]}, Actor.code)
    ws.put(gaps.SELECTED, {"ids": [], "by": "code", "confirmed": False}, Actor.code)
    ok = {"idea": "Test the effect among people changing jobs.", "source": "gap", "refs": ["G2"],
          "why": "The set studies only people who stayed in one job.",
          "would_change": {"target": "H1", "reason": "A null would weaken the claim."}}  # fmt: skip
    with bound_workspace(ws):
        stored = _record(None, RecordIdeasArgs(ideas=[IdeaArgs(**ok)]))  # type: ignore[arg-type]
    assert stored["ok"] and stored["ideas"][0]["id"] == "R1"
    base, published = build_literature_base(ws), build_hypothesis_set(ws)
    assert [s["decision"] for s in base.syntheses] == ["pooled"]
    first = published.hypotheses[0].literature_summary
    assert first is not None and first["synthesis"]["decision"] == "pooled"
    HypothesisSet.model_validate(published.model_dump(mode="json"))
    assert [(i.id, i.source, i.refs) for i in published.research_ideas] == [("R1", "gap", ["G2"])]
    assert published.research_ideas[0].would_change.target == "H1"  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "idea",
    [
        {"source": "gap", "refs": ["G9"]},
        {"source": "rival", "refs": ["H1#99"]},
        {"source": "conflict", "refs": ["card-p-1"]},
        {"source": "conflict", "refs": ["card-p-1", "card-gone"]},
        {"source": "gap", "refs": ["G2"], "why": "It was found in 2019 by 12 teams."},
        {
            "source": "gap",
            "refs": ["G2"],
            "would_change": {"target": "H9", "reason": "Moves it up."},
        },
    ],
    ids=["no_gap", "no_rival", "one_card", "no_card", "number", "no_target"],
)
def test_an_idea_must_name_a_source_the_run_holds_and_state_no_number_of_its_own(idea):
    ws = with_hypotheses(sized())
    ws.put(gaps.CANDIDATES, {"ranked": [{"id": "G2"}]}, Actor.code)
    base = {"idea": "Compare remote and on site work over a year.",
            "why": "No study followed the same people over time."}  # fmt: skip

    def record(**fields: Any) -> dict[str, Any]:
        with bound_workspace(ws):
            return _record(None, RecordIdeasArgs(ideas=[IdeaArgs(**{**base, **fields})]))  # type: ignore[arg-type]

    assert "error" in record(**idea)
    assert ws.get("research_ideas") is None
    assert "error" not in record(source="rival", refs=["H1#1"])  # positive control
    assert "error" not in record(  # a target the run holds, or none, is allowed
        source="gap", refs=["G2"], would_change={"target": "none", "reason": "Moves no claim."}
    )
    assert "error" not in record(source="conflict", refs=["card-p-1", "card-p-2"])
