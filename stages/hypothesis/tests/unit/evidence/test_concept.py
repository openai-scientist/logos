"""The concept check: one review call per card asks whether each effect measures the concepts its
card files it under; an effect about another construct places no study in a cell."""

import json
import threading
from typing import Any

from logos_engine import UsageMeter
from logos_engine.budget import TokenBudget
from logos_engine.host import claim
from logos_engine.testing import tool_reply

from logos_hypothesis.evidence import evidence_map
from logos_hypothesis.evidence.concept import check_card
from logos_hypothesis.evidence.models import Card, Concept, Effect, Peco, Protocol, Quoted
from logos_hypothesis.settings import HypothesisSettings

QUOTE = "women reported lower job satisfaction (beta -0.21)"
PROTOCOL = Protocol(
    version=1,
    question="Does experience change satisfaction?",
    peco=Peco(population="developers", exposure="years", comparator="fewer", outcome="mood"),
    exposures=[Concept(key="experience", label="Work experience", terms=["tenure"])],
    outcomes=[Concept(key="satisfaction", label="Job satisfaction")],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["experience"],
    locked=True,
)


def _effect(exposure_text: str) -> Effect:
    return Effect(
        exposure="experience",
        outcome="satisfaction",
        measure="beta",
        value=-0.21,
        direction="negative",
        quote=QUOTE,
        exposure_text=exposure_text,
        outcome_text="job satisfaction",
    )


def _card() -> Card:
    return Card(
        card_id="card-r1",
        record_id="r1",
        population=Quoted(value="developers", quote="developers"),
        effects=[_effect("gender"), _effect("years of professional coding")],
    )


class _LLM:
    max_tokens = 1

    def __init__(self, reply: Any):
        self.reply = reply
        self.calls = 0
        self.sent: list[Any] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.sent.append(json.loads(json.dumps(messages, default=str)))
        self.calls += 1
        return self.reply


class _Ctx:
    engine_key = "hypothesis"
    language = "en"

    def __init__(self, reply: Any, settings: HypothesisSettings | None = None):
        self.llm = _LLM(reply)
        self.roles: list[str] = []
        self.budget = TokenBudget(1_000_000, name="stage")
        self.usage = UsageMeter(budget=self.budget)
        self.settings = settings or HypothesisSettings()
        self._keys: dict[str, int] = {}
        self._lock = threading.Lock()

    def llm_tools(self, role: str) -> _LLM:
        self.roles.append(role)
        return self.llm

    def claim_key(self, key: str) -> str:
        return claim(self._keys, self._lock, key)

    def agent_logs(self) -> None:
        return None

    def checkpoint(self) -> None:
        return None

    def write(self, name: str, value: Any) -> None:
        return None

    def emit(self, *_: Any, **__: Any) -> None:
        return None


def _answer(*verdicts: str) -> Any:
    judgments = [
        {"id": str(n), "verdict": v, "reason": "It decides."} for n, v in enumerate(verdicts, 1)
    ]
    return tool_reply(("finish", {"judgments": judgments}))


async def test_a_wrong_answer_or_a_check_turned_off_is_a_gap_and_the_effects_stay_placed():
    card = _card()
    wrong = await check_card(_Ctx(_answer("same")), card, PROTOCOL)  # one judgment for two
    assert wrong is not None and not wrong.checked and "no valid answer" in wrong.gap
    off = _Ctx(_answer("different", "different"), HypothesisSettings(check_concept_match=False))
    skipped = await check_card(off, card, PROTOCOL)
    assert skipped is not None and "turned off" in skipped.gap and off.llm.calls == 0
    for gap in (wrong, skipped):
        stored = [gap.model_dump(mode="json")]
        assert len(evidence_map.placed_effects([card], None, stored)[0].effects) == 2


async def test_an_indirect_prediction_keeps_its_evidence_without_lending_its_size():
    card = _card()
    card = card.model_copy(
        update={"effects": [e.model_copy(update={"measure": "cohen d"}) for e in card.effects]}
    )
    reply = tool_reply(
        (
            "finish",
            {
                "judgments": [
                    {"id": "1", "verdict": "different", "reason": "It measures gender."},
                    {
                        "id": "2",
                        "verdict": "indirect",
                        "size_transferable": False,
                        "reason": "Coding tenure informs experience on a different scale.",
                    },
                ]
            },
        )
    )
    found = await check_card(_Ctx(reply), card, PROTOCOL)
    assert found is not None and found.checked
    stored = [found.model_dump(mode="json")]
    assert len(evidence_map.placed_effects([card], None, stored)[0].effects) == 1
    cards = [card.model_dump(mode="json")]
    args = (cards, [card.card_id], "experience", "satisfaction")
    # control: without the size exclusion the indirect effect would lend its number
    refuted = evidence_map.refuted_effects(None, stored)
    lent = evidence_map.prior_effect_range(*args, excluded=refuted)
    assert lent is not None and lent["smallest"]["value"] == -0.21
    excluded = refuted | evidence_map.size_exclusions(stored)
    assert evidence_map.prior_effect_range(*args, excluded=excluded) is None
