"""``--set`` parsing and the novelty probe path of ``run_novelty``; no network."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from logos_engine import Reply, ToolCall, Usage
from logos_hypothesis.literature.models import Paper, SearchReport

import logos_eval.run as run
from logos_eval.cases import Case, Datasets, Target
from logos_eval.env import ModelEnv, RunEnv
from logos_eval.run import Plan, parse_settings, run_novelty, settings_suffix


def test_parse_settings_reads_bool_int_float_and_string() -> None:
    values = parse_settings(
        [
            "novelty_probe=true",
            "literature_scout=False",
            "literature_scout_max_add=12",
            "min_relevance=0.8",
            "literature_expand=snowball",
        ]
    )
    assert values == {
        "novelty_probe": True,
        "literature_scout": False,
        "literature_scout_max_add": 12,
        "min_relevance": 0.8,
        "literature_expand": "snowball",
    }
    assert settings_suffix(values).startswith("novelty_probe=true,literature_scout=false")
    assert parse_settings([]) == {}


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ("novelty_probe", "key=value"),
        ("=true", "key=value"),
        ("no_such_setting=1", "unknown setting"),
        ("literature_published_before=2020-01-01", "fixed by the bench"),
        ("literature_expand=bogus", "invalid value for literature_expand"),
        ("literature_scout_max_add=0", "invalid value for literature_scout_max_add"),
    ],
)
def test_parse_settings_rejects_bad_pairs(item: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_settings([item])


def test_case_settings_merge_extras_and_keep_the_bench_keys() -> None:
    case = _case()
    merged = run._case_settings(case, Path("c"), 1000, ("arxiv",), {"literature_scout": True})
    assert merged["literature_scout"] is True
    assert merged["literature_sources"] == ["arxiv"] and merged["stage_max_tokens"] == 1000
    assert "literature_scout" not in run._case_settings(case, Path("c"), 1000, ("arxiv",))


# -- run_novelty --------------------------------------------------------------------------------


def _case() -> Case:
    target = Target(
        openalex_id="W9",
        doi="10.1/abc",
        title="A long enough title of the target paper",
        date=date(2026, 7, 10),
    )
    return Case(
        id="ml-W9",
        area="ml",
        topic="A topic",
        published_before=date(2026, 7, 9),
        gold_references=[],
        target=target,
        novelty_claim="Method X improves accuracy on benchmark Y.",
        datasets=Datasets(names=[]),
    )


class FakeLLM:
    """Records the one-shot judge calls; answers tool-calling turns from a script."""

    def __init__(self, chat_text: str, script: list[Reply]) -> None:
        self.chat_text = chat_text
        self.script = script
        self.chats = 0
        self.turns = 0

    async def chat(self, messages: Any, **kwargs: Any) -> Any:
        from logos_hypothesis.llm.models import LLMResponse

        self.chats += 1
        return LLMResponse(text=self.chat_text, model="fake")

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        reply = self.script[min(self.turns, len(self.script) - 1)]
        self.turns += 1
        return reply


class FakeLiterature:
    def __init__(self, case: Case) -> None:
        self.paper = Paper(
            paper_id="p1",
            title=case.target.title,
            abstract="It tests the claim.",
            doi="10.1/abc",
            year=2026,
        )

    async def search(self, queries: list[str], *, limit: int, year_min: int = 0) -> SearchReport:
        return SearchReport(papers=[self.paper])


def _finish(verdict: str, ids: list[str]) -> Reply:
    args = {"verdict": verdict, "paper_ids": ids, "reason": "r"}
    return Reply(tool_calls=(ToolCall("c1", "finish", args),), usage=Usage(5, 3))


def _env() -> RunEnv:
    model = ModelEnv("openai_compatible", "m", "http://x", "k")
    return RunEnv(stage=model, review=model, integrations={})


def _plan(extra: dict[str, Any]) -> Plan:
    return Plan(frozenset({"verify"}), Path("."), ("arxiv",), extra)


def _patch(monkeypatch: pytest.MonkeyPatch, case: Case, llm: FakeLLM) -> None:
    monkeypatch.setattr(run, "build_llm", lambda **_: llm)
    monkeypatch.setattr(run, "build_literature", lambda *_a, **_k: FakeLiterature(case))


async def test_run_novelty_uses_the_probe_agent_when_the_setting_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case()
    # The one-shot judge would say "new"; the probe's finish says "tested" and names the target.
    llm = FakeLLM('{"verdict": "new", "paper_ids": []}', [_finish("tested", ["p1"])])
    _patch(monkeypatch, case, llm)
    result = await run_novelty(case, _env(), _plan({"novelty_probe": True}))
    scored = result["novelty"]
    assert scored["method"] == "probe" and scored["score"] == 1.0
    assert llm.chats == 0 and llm.turns == 1
    assert scored["probe"]["claim"]["stopped"] == "finished"
    assert result["usage"]["stage"] == {"input_tokens": 5, "output_tokens": 3, "cached_tokens": 0}


async def test_run_novelty_keeps_the_one_shot_judge_when_the_setting_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case()
    llm = FakeLLM('{"verdict": "related", "paper_ids": []}', [_finish("tested", ["p1"])])
    _patch(monkeypatch, case, llm)
    result = await run_novelty(case, _env(), _plan({}))
    scored = result["novelty"]
    assert scored["method"] == "one_shot" and scored["score"] == 0.0
    assert "probe" not in scored and llm.chats == 1 and llm.turns == 0


async def test_a_probe_that_never_finishes_falls_back_to_the_one_shot_judge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _case()
    plain = Reply(content="thinking", usage=Usage(1, 1))
    llm = FakeLLM('{"verdict": "tested", "paper_ids": ["p1"]}', [plain])
    _patch(monkeypatch, case, llm)
    result = await run_novelty(case, _env(), _plan({"novelty_probe": True}))
    scored = result["novelty"]
    assert scored["probe"]["claim"]["fallback"] is True
    assert llm.chats == 1 and scored["score"] == 1.0
