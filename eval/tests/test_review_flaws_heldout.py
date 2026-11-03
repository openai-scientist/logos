"""The held-out flaw set of the review bench: it loads, every edit applies to the saved survey chain
and changes what the reviewer reads, a scripted reviewer that names each flaw scores 1.0, and one
that finds nothing does not."""

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from logos_engine import TokenBudget, UsageMeter
from logos_engine.agent import Reply, ToolCall
from logos_engine.harness import flatten
from logos_engine.host import StandaloneHost

from logos_eval.review_flaws import (
    DEFAULT_CONTROLS,
    STAGES,
    apply_edits,
    base_object,
    load_flaws,
    reviewed_parts,
    run_bench,
    score,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
HELDOUT = FIXTURES / "review_flaws" / "heldout" / "flaws.json"
CHAIN = {
    "hypothesis_set.json": "hypothesis.set.v1.json",
    "literature_base.json": "hypothesis.literature_base.v1.json",
    "dataset_snapshot.json": "dataset.snapshot.v1.json",
    "analysis_plan.json": "experiment_design.plan.v1.json",
    "evidence_bundle.json": "execution.bundle.v1.json",
}
STAGE_KEYS = ("hypothesis", "experiment-design", "execution")


@pytest.fixture(scope="module")
def chain(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("chain")
    for saved, name in CHAIN.items():
        shutil.copy(FIXTURES / "so2025" / saved, directory / name)
    return directory


@pytest.fixture(scope="module")
def objects(chain) -> dict[str, dict[str, Any]]:
    return {k: base_object(STAGES[k], chain) for k in STAGE_KEYS}


@pytest.fixture(scope="module")
def flaws():
    return load_flaws(HELDOUT)


def _changed_lines(flaw, objects) -> dict[str, str]:
    clean = flatten(objects[flaw.stage])
    edited = flatten(apply_edits(objects[flaw.stage], flaw))
    return {p: t for p, t in edited.items() if clean.get(p) != t}


def _lines(task: str) -> dict[str, str]:
    found = {}
    for line in task.splitlines():
        if line.startswith("[") and "] " in line:
            path, _, text = line[1:].partition("] ")
            found[path] = text
    return found


class ScriptedReviewer:
    """Names a flaw when the object it is shown holds that flaw's edited lines; says nothing about
    an object that holds none of them. ``blind`` makes it say nothing at all."""

    max_tokens = 1

    def __init__(self, flaws, objects, *, blind=False):
        self.blind = blind
        self.signatures = {f.id: (f, next(iter(_changed_lines(f, objects).items()))) for f in flaws}

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        lines = {}
        for message in messages:
            if isinstance(message.get("content"), str):
                lines |= _lines(message["content"])
        findings = []
        for flaw, (path, text) in self.signatures.values():
            if self.blind or lines.get(path) != text:
                continue
            category = sorted(reviewed_parts(STAGES[flaw.stage]).taxonomy)[0]
            findings.append(
                {
                    "category": category,
                    "severity": "major",
                    "anchor": path,
                    "evidence": text,
                    "failure_scenario": "A reader trusts a result that does not hold.",
                    "fix": "Correct the field.",
                }
            )
        names = [t.get("function", t).get("name", "") for t in tools or []]
        if "finish" in names:
            return Reply(tool_calls=(ToolCall("f", "finish", {"findings": findings}),), usage=None)
        return Reply(content=json.dumps({"findings": findings}), usage=None)


async def _bench(reviewer, flaws, objects, chain):
    budget = TokenBudget(10_000_000, name="review")
    host = StandaloneHost(
        reviewer, budget=budget, usage=UsageMeter(budget=budget), engine_key="hypothesis"
    )
    cases, stopped = await run_bench(
        host,
        flaws,
        objects,
        {k: reviewed_parts(STAGES[k], chain) for k in STAGE_KEYS},
        passes=1,
        controls=DEFAULT_CONTROLS,
    )
    return cases, stopped, score(cases, 1)


def test_the_set_loads_and_covers_hypothesis_design_and_results(flaws):
    by_stage = Counter(f.stage for f in flaws)
    assert set(by_stage) == set(STAGE_KEYS)
    assert all(count >= 6 for count in by_stage.values())
    assert all(f.id.startswith("ho-") and "Source:" in f.description for f in flaws)


def test_every_flaw_applies_changes_the_object_and_is_shown_to_the_reviewer(flaws, objects):
    for flaw in flaws:
        assert _changed_lines(flaw, objects), f"{flaw.id} changes nothing the reviewer reads"
    assert all(isinstance(f.edits[0]["path"], str) for f in flaws)


async def test_a_reviewer_that_names_each_flaw_scores_one(flaws, objects, chain):
    cases, stopped, report = await _bench(ScriptedReviewer(flaws, objects), flaws, objects, chain)
    row = report["stages"]["all"]
    assert stopped == ""
    assert row["flaws"] == len(flaws) and row["flaws_visible"] == len(flaws)
    assert row["recall_pass1"] == 1.0 and row["recall_visible_pass1"] == 1.0
    assert row["precision_pass1"] == 1.0
    assert row["noise_per_flaw_pass1"] == 0 and row["findings_per_control_pass1"] == 0
    assert row["unanswered"] == 0
    controls = Counter(c.stage for c in cases if c.kind == "clean")
    assert controls == {k: DEFAULT_CONTROLS for k in STAGE_KEYS}


async def test_a_reviewer_that_finds_nothing_scores_below_one(flaws, objects, chain):
    _, _, report = await _bench(ScriptedReviewer(flaws, objects, blind=True), flaws, objects, chain)
    row = report["stages"]["all"]
    assert row["recall_pass1"] == 0 and row["caught_pass1"] == 0
    assert row["recall_pass1"] < 1.0
