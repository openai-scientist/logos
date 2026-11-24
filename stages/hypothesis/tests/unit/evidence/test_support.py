"""The support check: one call per card, its result stored beside the card, a gap when it cannot
run, and the original abstract still the only source of the quote check."""

import json
import threading
from typing import Any

from logos_engine import UsageMeter
from logos_engine.agent import Reply
from logos_engine.budget import TokenBudget
from logos_engine.host import claim

from logos_hypothesis.evidence.models import (
    Card,
    Concept,
    Effect,
    Peco,
    Protocol,
    Quoted,
)
from logos_hypothesis.evidence.support import (
    check_card,
)
from logos_hypothesis.settings import HypothesisSettings

QUOTE = "higher job satisfaction (odds ratio 1.42, 95% CI 1.10-1.83)"
PROTOCOL = Protocol(
    version=1,
    question="Does remote work change satisfaction?",
    peco=Peco(population="developers", exposure="remote", comparator="office", outcome="mood"),
    exposures=[Concept(key="remote", label="Remote work")],
    outcomes=[Concept(key="satisfaction", label="Job satisfaction")],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["remote work"],
    locked=True,
)


def _effect(**kw: Any) -> Effect:
    base: dict[str, Any] = {
        "exposure": "remote",
        "outcome": "satisfaction",
        "measure": "odds ratio",
        "value": 1.42,
        "ci_low": 1.10,
        "ci_high": 1.83,
        "direction": "positive",
        "quote": QUOTE,
        "exposure_text": "Remote work",
        "outcome_text": "job satisfaction",
        "kind": "association",
        "outcome_good": "up",
    }
    return Effect(**{**base, **kw})


def _card(**kw: Any) -> Card:
    base: dict[str, Any] = {
        "card_id": "card-r1",
        "record_id": "r1",
        "population": Quoted(value="developers", quote="We surveyed 1,234 developers"),
        "effects": [_effect()],
    }
    return Card(**{**base, **kw})


class _LLM:
    max_tokens = 1

    def __init__(self, replies: list[Reply]):
        self.replies = replies
        self.calls = 0
        self.sent: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.sent.append(json.loads(json.dumps(messages, default=str)))
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


class _Ctx:
    engine_key = "hypothesis"
    language = "en"

    def __init__(self, replies: list[Reply], settings: HypothesisSettings | None = None):
        self.llm = _LLM(replies)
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


# -- the call -------------------------------------------------------------------------------------


async def test_a_refusal_in_plain_text_is_a_gap_and_does_not_raise():
    ctx = _Ctx([Reply(content="I cannot help with that.", usage=None)])
    stored = await check_card(ctx, _card(), PROTOCOL)
    assert stored is not None and not stored.checked
    assert stored.gap.startswith("the support check gave no valid answer")
