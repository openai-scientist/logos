from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import logos_eval.run as run
from logos_eval.cases import build_case
from logos_eval.env import ModelEnv, RunEnv
from logos_eval.run import format_table, load_cases, summarise

WORK = {
    "id": "https://openalex.org/W1",
    "title": "T",
    "publication_date": "2026-07-10",
    "abstract_inverted_index": {"One.": [0], "Two.": [1]},
}


def rows() -> list[dict[str, Any]]:
    scored = {"recall_corpus": 0.5, "recall_shortlist": 0.25, "precision_shortlist": None}
    other = {"recall_corpus": 0.1, "recall_shortlist": 0.05, "precision_shortlist": 0.2}
    return [
        {"id": "a", "search": scored, "novelty": None, "tokens": 100, "wall_sec": 10.0},
        {
            "id": "b", "search": other, "novelty": None, "tokens": 200, "wall_sec": 20.0,
            "error": "boom",
        },
        {"id": "c", "search": None, "novelty": None, "tokens": 0, "wall_sec": 1.0},
    ]  # fmt: skip


def test_summary_skips_missing_values_and_table_lists_every_case() -> None:
    summary = summarise(rows())
    assert summary["recall_corpus"]["mean"] == pytest.approx(0.3)
    assert summary["recall_corpus"]["n"] == 2
    assert summary["precision_shortlist"]["n"] == 1
    assert "novelty" not in summary
    table = format_table(rows(), summary)
    assert all(case in table for case in ("a ", "b ", "c "))
    assert "boom" in table and "95% CI" in table


async def test_run_all_stops_before_a_case_when_the_cap_is_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budgets: list[int] = []

    async def fake_case(case, env, plan, budget):  # type: ignore[no-untyped-def]
        budgets.append(budget)
        return {"id": case.id, "wall_sec": 0.0, "tokens": 1500}

    monkeypatch.setattr(run, "run_case", fake_case)
    cases = [build_case({**WORK, "id": f"https://openalex.org/W{i}"}, [], "ml") for i in range(4)]
    model = ModelEnv("openai_compatible", "m", "http://x", "k")
    env = RunEnv(stage=model, review=model, integrations={})
    plan = run.Plan(frozenset({"search"}), Path("."), ("arxiv",))
    out, stopped = await run.run_all(cases, env, plan, max_tokens=3000)
    assert stopped and len(out) == 2 and budgets == [3000, 1500]


def test_load_cases_reads_the_committed_format(tmp_path: Path) -> None:
    case = build_case(WORK, [], "se")
    (tmp_path / f"{case.id}.json").write_text(case.model_dump_json(), encoding="utf-8")
    assert load_cases(tmp_path) == [case]
