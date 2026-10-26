"""Soft rules: content-quality problems are retried, then accepted and recorded; hard rules fail."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from logos_engine import Reply, Usage

from logos_hypothesis.pipeline.contracts import Findings
from logos_hypothesis.pipeline.models import StageContext, Step
from logos_hypothesis.prompts import PromptLoader
from logos_hypothesis.prompts.loader import RenderedPrompt
from logos_hypothesis.science.base import StageFailure, request_json
from logos_hypothesis.science.hypothesis_gen import Candidate, check_merge, unresolved_findings
from logos_hypothesis.settings import HypothesisSettings
from logos_hypothesis.storage.artifacts import ArtifactStore
from tests.fixtures import FixtureLiterature
from tests.fixtures.standalone import standalone_call


class Scripted:
    """A model that answers with the given texts in order (the last repeats)."""

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.calls: list[list[dict[str, Any]]] = []
        self.options: list[dict[str, Any]] = []

    def complete(self, messages, tools, **options: Any) -> Reply:
        self.calls.append([dict(m) for m in messages])
        self.options.append(options)
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        return Reply(content=text, usage=Usage(1, 1), finish_reason="stop")


def ctx_for(tmp_path: Path, llm: Scripted, retries: int = 2) -> StageContext:
    return StageContext(
        run_id="r", attempt=1, stage=Step.HYPOTHESIS_GEN, topic="t", domains=(), constraints=(),
        settings=HypothesisSettings(repair_rounds=retries), llm=llm,
        literature=FixtureLiterature(), prompts=PromptLoader(),
        artifacts=ArtifactStore(tmp_path / "run"), call=standalone_call(llm),
    )  # fmt: skip


PROMPT = RenderedPrompt(system="", user="go", json_mode=True)


def validator(data: dict) -> Findings:
    f = Findings()
    f.require(data.get("shape") == "ok", "shape is wrong")
    f.expect(data.get("quality") == "ok", "quality is poor")
    f.warn("advice")
    return f


async def test_soft_only_problems_are_accepted_as_warnings_on_the_last_attempt(tmp_path):
    llm = Scripted('{"shape": "ok", "quality": "bad"}')
    data, warnings = await request_json(
        ctx_for(tmp_path, llm), PROMPT, label="x", validate=validator
    )
    assert data["quality"] == "bad" and len(llm.calls) == 3  # retried until the last attempt
    assert warnings == ("advice", "quality is poor")
    # an empty system prompt is not sent
    assert [m["role"] for m in llm.calls[1]] == ["user", "assistant", "user"]
    assert "quality is poor" in llm.calls[1][-1]["content"]  # the retry message lists it


async def test_soft_problems_are_repaired_on_an_earlier_attempt(tmp_path):
    llm = Scripted('{"shape": "ok", "quality": "bad"}', '{"shape": "ok", "quality": "ok"}')
    data, warnings = await request_json(
        ctx_for(tmp_path, llm), PROMPT, label="x", validate=validator
    )
    assert data["quality"] == "ok" and len(llm.calls) == 2 and warnings == ("advice",)


async def test_a_hard_error_still_fails_on_the_last_attempt(tmp_path):
    llm = Scripted('{"shape": "bad", "quality": "bad"}')
    with pytest.raises(StageFailure) as caught:
        await request_json(ctx_for(tmp_path, llm), PROMPT, label="x", validate=validator)
    assert caught.value.code == "LLM_OUTPUT_INVALID" and "shape is wrong" in caught.value.message
    assert len(llm.calls) == 3


def test_a_soft_problem_is_not_ok_and_extend_keeps_it():
    f = Findings()
    f.soft_error("a")
    assert not f.ok and not f.errors and f.expect(True, "no") is True
    assert f.expect(0, "b") is False and f.soft == ["a", "b"]
    g = Findings()
    g.extend(f)
    assert g.soft == ["a", "b"]


def _candidates() -> dict[str, Candidate]:
    return {
        "a-1": Candidate("a-1", "a", 1, {"prediction": "> 0"}),
        "a-2": Candidate("a-2", "a", 2, {"prediction": "< 0"}),
        "b-1": Candidate("b-1", "b", 1, {"prediction": "> 0"}),
        "b-2": Candidate("b-2", "b", 2, {"prediction": "> 0"}),
    }


def _set(*items: dict) -> dict:
    return {"hypotheses": list(items)}


def _h(n: int, *sources: str, **extra: Any) -> dict:
    return {"id": f"H{n}", "from": list(sources), **extra}


@pytest.mark.parametrize(
    ("data", "needle", "hard"),
    [
        (_set(_h(1, "a-1")), "write between", False),  # too few, but one exists
        (_set(), "at least one hypothesis", True),
        (_set(_h(1, "a-1", "a-2", merge_note="n"), _h(2, "b-2")), "different effects", False),
        (_set(_h(1, "a-1", "b-2", merge_note=" "), _h(2, "a-2")), "say in merge_note", False),
        (_set(_h(1, "ghost-1"), _h(2, "a-2")), "are not candidates", True),
        (_set(_h(1), _h(2, "a-2")), "must list the candidate ids", True),
    ],
)
def test_each_merge_rule_is_hard_or_soft(data: dict, needle: str, hard: bool) -> None:
    found = check_merge(data, _candidates(), 2, 6)
    bucket, other = (found.errors, found.soft) if hard else (found.soft, found.errors)
    assert any(needle in p for p in bucket), (needle, found)
    assert not any(needle in p for p in other)
    assert not found.ok


def test_unresolved_findings_are_major_and_name_the_hypothesis_when_they_can() -> None:
    doc = {"hypotheses": [{"id": "H1"}, {"id": "H2"}]}
    out = unresolved_findings(
        doc, ["hypothesis H2: limitations are required", "hypotheses H1 and H2 repeat the text"]
    )
    assert [f["hypothesis_id"] for f in out] == ["H2", None]
    assert all(
        f["severity"] == "major" and f["category"] == "other" and f["kind"] == "fix" for f in out
    )
    assert out[0]["issue"] == (
        "The generator left this unresolved: hypothesis H2: limitations are required"
    )


def test_a_review_model_below_its_minimum_precision_has_blocking_and_major_written_as_minor():
    from logos_hypothesis.science.hypothesis_gen import REVIEWER, downgrade_unreliable

    def rows():
        return [{"severity": s, "issue": f"i-{s}"} for s in ("blocking", "major", "minor")]

    minimum = {REVIEWER: 0.5}
    for measured, downgraded in ((0.4, True), (0.5, False), (0.9, False)):
        found = rows()
        downgrade_unreliable(found, minimum, {REVIEWER: measured})
        assert [f["severity"] for f in found] == (
            ["minor"] * 3 if downgraded else ["blocking", "major", "minor"]
        )
    found = rows()
    downgrade_unreliable(found, minimum, {REVIEWER: 0.4})
    reason = f"[downgraded: reviewer {REVIEWER} precision 0.4 below 0.5] "
    assert found[0]["issue"] == reason + "i-blocking"
    assert found[2]["issue"] == "i-minor"
    for off in (({}, {REVIEWER: 0.1}), ({REVIEWER: 0.5}, {})):
        found = rows()
        downgrade_unreliable(found, *off)
        assert found[0]["severity"] == "blocking"
