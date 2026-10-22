"""The automatic review loop, and how a run ends when its input or evidence is unusable."""

from __future__ import annotations

import json

import pytest
from logos_contract import REVIEW_FINDINGS, REVISION_DIFF, REVISION_RESPONSE
from logos_contract.paths import ENGINE_RUNS

from logos_hypothesis import names
from logos_hypothesis.llm.models import LLMError
from tests.conftest import params
from tests.fixtures import FixtureLiterature, FixtureLLM
from tests.support import choose, open_gate, published

pytestmark = pytest.mark.slow


def _blocking(hypothesis_id: str = "H1") -> dict:
    return {"findings": [{
        "hypothesis_id": hypothesis_id, "field": "prediction", "severity": "blocking",
        "category": "baseline", "kind": "fix", "due": "now",
        "issue": "the comparison condition is missing", "suggestion": "state the baseline",
    }]}  # fmt: skip


def _resolved() -> dict:
    return {"findings": [], "resolutions": [
        {"finding_id": "F1-1", "status": "resolved", "reason": "the baseline is now stated"}
    ]}  # fmt: skip


async def _failed(h, run_id) -> dict:
    state = await h.wait_phase(run_id, "failed", timeout=60)
    await h.wait_delivered(run_id)
    return state["failure"]


async def test_a_blocking_finding_revises_the_set_once_and_is_reported(make):
    llm = FixtureLLM(overrides={"hypothesis_review": [_blocking(), _resolved()]})
    h = await make(llm=llm)
    run_id = await h.create("auto")
    await published(h, run_id)
    reviews = [c for c in llm.calls if c.key == "hypothesis_review"]
    assert len(reviews) == 2
    revisions = [c for c in llm.calls if c.key == "hypothesis_gen"]
    assert len(revisions) == 2 and "the comparison condition is missing" in revisions[1].user
    assert h.platform.of_type(names.REVIEW_FINDING)
    # a revision round uploads its diff and response
    findings = _uploaded(h, REVIEW_FINDINGS)
    assert [doc["round"] for _, doc in findings] == [1, 2]
    (_, diff), (_, answer) = _uploaded(h, REVISION_DIFF)[0], _uploaded(h, REVISION_RESPONSE)[0]
    first, second = (doc["reviewed_artifact_id"] for _, doc in findings)
    for doc in (diff, answer):
        assert doc["round"] == 1
        assert doc["artifact_before"] == first and doc["artifact_after"] == second
    assert answer["items"] and answer["items"][0]["finding_id"] == "F1-1"


async def test_a_problem_that_is_too_short_fails_with_invalid_params(make):
    h = await make()
    body = h.create_body("auto", inputs={"params": params(topic="sleep")})
    response = await h.client.post(ENGINE_RUNS, json=body, headers=h.headers)
    run_id = response.json()["engine_run_id"]
    failure = await _failed(h, run_id)
    assert failure["code"] == "INVALID_PARAMS" and "inputs.params.case" in failure["message"]


async def test_no_literature_fails_the_run_with_a_named_code(make):
    h = await make(literature=FixtureLiterature(papers=[]))
    run_id = await h.create("auto")
    assert (await _failed(h, run_id))["code"] == "NO_LITERATURE"


async def test_a_low_prior_topic_score_warns_and_the_run_continues(make):
    h = await make(min_topic_score=9.0)  # the fixture topic scores 7.3
    run_id = await h.create("auto")
    await published(h, run_id)  # the prior score does not end the run before literature is seen
    texts = [str(e.payload.get("text")) for e in h.platform.of_type(names.WARNING)]
    assert any("below 9.0" in t and "before any literature" in t for t in texts)


async def test_dropping_every_paper_fails_the_run(make):
    h = await make()
    run_id = await h.create("light")
    gate = await open_gate(h, run_id, "shortlist")
    shortlist = [ln.split(":")[0] for ln in gate["prompt"].splitlines()[1:] if ": " in ln]
    await choose(h, run_id, gate, "drop", params={"dropped": shortlist})
    assert (await _failed(h, run_id))["code"] == "EMPTY_SHORTLIST"


def _uploaded(h, schema: str) -> list[tuple[str, dict]]:
    return [
        (artifact_id, json.loads(content))
        for artifact_id, (meta, content) in h.platform.artifacts.items()
        if meta.schema_id == schema
    ]


async def test_a_review_model_outage_publishes_the_set_with_the_review_incomplete(make):
    # Live run 4: the review model answered HTTP 503 and the whole run failed.
    def outage(_info):
        raise LLMError("review-model: HTTP 503")

    h = await make(llm=FixtureLLM(overrides={"hypothesis_review": outage}))
    run_id = await h.create("auto")
    await published(h, run_id)
    meta = next(m for m, _ in h.platform.artifacts.values() if m.primary)
    assert meta.metadata["review_complete"] is False
    assert any("review model unavailable" in gap for gap in meta.metadata["gaps"])


async def test_a_review_that_never_passes_still_publishes_the_set(make):
    h = await make(llm=FixtureLLM(overrides={"hypothesis_review": _blocking()}))
    run_id = await h.create("auto")
    await published(h, run_id)  # R1: an exhausted loop continues with the current set
    meta = next(m for m, _ in h.platform.artifacts.values() if m.primary)
    assert meta.metadata["review_complete"] is False and meta.metadata["gaps"]
    # its findings name an uploaded draft and review.completed points at them
    drafts = {i for i, (m, _) in h.platform.artifacts.items() if m.schema_id == names.HYPOTHESES}
    findings = _uploaded(h, REVIEW_FINDINGS)
    assert findings and all(doc["reviewed_artifact_id"] in drafts for _, doc in findings)
    reviewed = {doc["reviewed_artifact_id"] for _, doc in findings}
    assert not any(h.platform.artifacts[i][0].primary for i in reviewed)
    completed = h.platform.of_type("review.completed")
    assert [e.payload["artifact_id"] for e in completed] == [i for i, _ in findings]
    assert [e.payload["round"] for e in completed] == [doc["round"] for _, doc in findings]
    assert not any(e.payload["passed"] for e in completed)


async def test_a_revision_that_never_validates_keeps_the_reviewed_set(make):
    # Live run 8: every revision attempt merged opposite predictions and the whole run failed.
    llm = FixtureLLM()

    def gen(info):
        default = llm._default_hypothesis_gen(info)
        return default if info.index == 0 else {"hypotheses": []}

    llm.overrides = {"hypothesis_review": _blocking(), "hypothesis_gen": gen}
    h = await make(llm=llm)
    run_id = await h.create("auto")
    await published(h, run_id)
    meta = next(m for m, _ in h.platform.artifacts.values() if m.primary)
    assert meta.metadata["review_complete"] is False
    assert any("revision could not produce a valid set" in g for g in meta.metadata["gaps"])
    # the kept set is reviewed once more and no further revision is tried
    assert [doc["round"] for _, doc in _uploaded(h, REVIEW_FINDINGS)] == [1, 2]


async def test_soft_problems_in_every_attempt_publish_the_set_with_findings(make):
    """Missing limitations and a merge without merge_note are soft: the run does not fail, and
    the review lists each as a major "left unresolved" finding."""
    llm = FixtureLLM()

    def soft_only(info):
        data = llm._default_hypothesis_gen(info)
        first, second = data["hypotheses"][0], data["hypotheses"][1]
        first.pop("limitations", None)
        # merge the second hypothesis's source with a left-out candidate, and give no merge_note
        extra = next((u["candidate"] for u in data["not_used"]), None)
        if extra:
            second["from"].append(extra)
            data["not_used"] = [u for u in data["not_used"] if u["candidate"] != extra]
        second.pop("merge_note", None)
        return data

    llm.overrides["hypothesis_gen"] = soft_only
    h = await make(llm=llm)
    run_id = await h.create("auto")
    await published(h, run_id)
    assert llm.count("hypothesis_gen") >= 2  # soft problems were retried before being accepted
    issues = [
        e.payload
        for e in h.platform.of_type(names.REVIEW_FINDING)
        if e.payload["issue"].startswith("The generator left this unresolved: ")
    ]
    assert any("limitations are required" in f["issue"] for f in issues)
    assert any(f["hypothesis_id"] == "H1" for f in issues)
    assert issues and all(
        f["severity"] == "major" and f["category"] == "other" and f["kind"] == "fix" for f in issues
    )
    published_sets = _uploaded(h, names.HYPOTHESES)
    assert published_sets and all(
        isinstance(doc["hypotheses"][0]["limitations"], list) for _, doc in published_sets
    )
