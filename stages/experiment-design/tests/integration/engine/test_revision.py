"""A researcher revision (``inputs.revision``) reopens the plan the prior run locked."""

import json

import pytest
from logos_contract import HYPOTHESIS_HYPOTHESES, REVISION_RESPONSE

from logos_experiment_design.engine import ENGINE_KEY
from tests.integration.engine.conftest import hypotheses_document, workspace

pytestmark = pytest.mark.slow

FINDINGS = [
    {
        "finding_id": "R1",
        "anchor": {"locator": "exp_plan.md#design"},
        "severity": "major",
        "issue": "Describe the control arm",
        "suggestion": "Name the comparator",
        "author": "researcher",
    },
    {
        "finding_id": "R2",
        "anchor": {"locator": "exp_plan.md#metrics"},
        "severity": "minor",
        "issue": "State the primary metric",
        "author": "pi",
    },
]


async def _first(h) -> tuple[str, dict]:
    ref = h.platform.add_input(HYPOTHESIS_HYPOTHESES, hypotheses_document())
    first = await h.create("auto", stage_key=ENGINE_KEY, inputs={"artifacts": [ref]})
    await h.wait_phase(first, "published", timeout=60)
    await h.wait_delivered(first)
    return first, ref


async def _revise(h, first: str, ref: dict, phase="published") -> str:
    inputs = {
        "artifacts": [ref],
        "prior_engine_run_id": first,
        "revision": True,
        "feedback": [
            {"source_stage_key": ENGINE_KEY, "note": "tighten the design", "findings": FINDINGS}
        ],
    }
    second = await h.create("auto", stage_run_id="sr-2", stage_key=ENGINE_KEY, inputs=inputs)
    await h.wait_phase(second, phase, timeout=60)
    return second


def _events(ws, kind):
    lines = (ws / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [e["data"] for e in map(json.loads, lines) if e["kind"] == kind]


def _steps(events) -> list[str]:
    return [e["step_key"] for e in events if e["type"] == "run.step_changed"]


def _lock(h, run_id) -> dict:
    return json.loads((h.runs_root / run_id / "steps" / "06-lock" / "lock.json").read_bytes())


def _answered(ws) -> dict[str, str]:
    (stage,) = [p for p in (ws / "stage-04").glob("revised_plan.json")]
    return {r["finding_id"]: r["outcome"] for r in json.loads(stage.read_text())["responses"]}


async def test_a_revision_reopens_the_locked_plan_and_answers_each_researcher_finding(make):
    h = await make()
    first, ref = await _first(h)
    locked = (workspace(h, first) / "stage-07" / "exp_plan.md").read_bytes()
    second = await _revise(h, first, ref)
    await h.wait_delivered(second)
    events = await h.events(second)
    assert _steps(events) == ["critique", "verify", "lock"]
    revising = [e for e in events if e["type"] == "experiment_design.run_revising"]
    assert revising[0]["payload"]["steps"] == ["understand", "ground", "design"]
    ws = workspace(h, second)
    (request,) = [
        r for r in _events(ws, "researcher.response") if r["revision"] == 1 and "R1" in r["text"]
    ]
    assert request["action"] == "REQUEST_CHANGES" and request["researcher"] == "pi"
    assert "tighten the design" in request["text"]
    assert (
        "R1 [major] exp_plan.md#design: Describe the control arm (suggestion: Name the"
        in (request["text"])
    )
    # the critics and the reviser worked on exactly the locked plan
    assert (ws / "attempts" / "1" / "stage-04" / "revised_plan.md").read_bytes() == locked
    assert _events(ws, "revision.pending")[-1]["plan"] == locked.decode()
    assert {"R1", "R2"} <= set(_answered(ws))
    (_, answer) = [
        (m, json.loads(c))
        for m, c in h.platform.artifacts.values()
        if m.schema_id == REVISION_RESPONSE
    ][-1]
    assert {"R1", "R2"} <= {item["finding_id"] for item in answer["items"]}
    # a new plan is locked
    assert (ws / "stage-07" / "exp_plan.md").read_bytes() != locked
    assert _lock(h, second) != _lock(h, first)
    assert _lock(h, second)["plan_sha256"] != _lock(h, first)["plan_sha256"]


async def test_a_tampered_locked_plan_fails_with_a_provenance_error(make):
    h = await make()
    first, ref = await _first(h)
    lock = h.runs_root / first / "steps" / "06-lock" / "lock.json"
    lock.write_text(json.dumps({**_lock(h, first), "plan_sha256": "0" * 64}), encoding="utf-8")
    second = await _revise(h, first, ref, phase="failed")
    failure = (await h.state(second))["failure"]
    assert failure["code"] == "PLAN_PROVENANCE"
    assert "locked" in failure["message"]


async def test_a_revision_that_reused_nothing_still_answers_each_finding(make):
    h = await make()
    first, ref = await _first(h)
    h.manager.build = "code-after-the-fix"  # nothing of the prior run is reused
    second = await _revise(h, first, ref)
    steps = _steps(await h.events(second))
    assert steps[0] == "understand" and "critique" in steps
    ws = workspace(h, second)
    assert {"R1", "R2"} <= set(_answered(ws))
    (request,) = [r for r in _events(ws, "researcher.response") if "R2" in r["text"]]
    assert request["action"] == "REQUEST_CHANGES" and request["revision"] == 1  # nothing archived
