"""The explore step sends one screen job on a card with a split and stores what it found."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from logos_contract import JobResult
from logos_contract.artifacts import DATASET_BRIEF, DATASET_DATA_CARD
from logos_contract.jobs import Pattern
from logos_engine.publish import PlatformError

from logos_hypothesis.dataset_inputs import read_dataset
from logos_hypothesis.kit import Kit
from logos_hypothesis.settings import HypothesisSettings
from logos_hypothesis.steps import explore
from tests.fixtures.dataset import FakeRun, brief_dict, card_dict, pattern_dict

SPLIT = {"seed": 7, "exploration_fraction": 0.3, "n_exploration": 60, "n_confirmation": 140}


class JobRun(FakeRun):
    """A run whose ``run_job`` answers with a result, or raises, and keeps the requests."""

    def __init__(self, tmp: Path, answer: Any, *, split: bool = True) -> None:
        card = json.dumps({**card_dict(), **({"split": SPLIT} if split else {})}).encode()
        brief = json.dumps(brief_dict(card)).encode()
        super().__init__(tmp, {DATASET_DATA_CARD: card, DATASET_BRIEF: brief})
        self.settings = HypothesisSettings(explore_max_pairs=12, explore_timeout_seconds=30)
        self.answer, self.requests, self.timeouts = answer, [], []

    async def run_job(self, request, *, timeout_seconds: float, **_):
        self.requests.append(request)
        self.timeouts.append(timeout_seconds)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def done(*patterns: dict) -> JobResult:
    return JobResult(
        status="done", runner_version="1", patterns=[Pattern.model_validate(p) for p in patterns]
    )


async def test_a_done_job_stores_the_patterns_and_asks_with_the_settings(tmp_path: Path) -> None:
    run = JobRun(tmp_path, done(pattern_dict("P1", "remote", "satisfaction")))
    result = await explore.run(run, Kit())
    (request,) = run.requests
    assert request.kind == "explore" and request.explore.max_pairs == 12
    assert request.snapshot_sha256 == "a" * 64 and request.card.split.seed == 7
    assert run.timeouts == [30] and result.gaps == []
    stored = result.outputs["patterns.json"]
    assert [p["pattern_id"] for p in stored["patterns"]] == ["P1"]
    run.stored[("explore", "patterns.json")] = stored
    assert "P1 | remote | satisfaction" in read_dataset(run).exploration_block


@pytest.mark.parametrize(
    "answer",
    [
        JobResult(status="failed_technical", error="timeout in poll", runner_version=""),
        JobResult(status="snapshot_changed", runner_version="1"),
        JobResult(status="done", runner_version="1"),  # a runner that sent no patterns field
        PlatformError("the Platform is down"),
    ],
)
async def test_a_job_that_did_not_finish_leaves_a_gap_and_no_patterns(
    tmp_path: Path, answer: Any
) -> None:
    run = JobRun(tmp_path, answer)
    result = await explore.run(run, Kit())
    assert result.outputs == {} and len(result.gaps) == 1
    assert "exploration screen" in result.gaps[0]
    assert "No pattern from the exploration rows" in read_dataset(run).exploration_block


async def test_a_card_without_a_split_sends_no_job(tmp_path: Path) -> None:
    run = JobRun(tmp_path, done(), split=False)
    result = await explore.run(run, Kit())
    assert run.requests == [] and result.outputs == {} and result.gaps == []
