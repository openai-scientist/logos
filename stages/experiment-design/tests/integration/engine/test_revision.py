"""A researcher revision (``inputs.revision``) reopens the plan the prior run locked."""

import asyncio
import hashlib
import json
import threading

import pytest
from logos_contract import HYPOTHESIS_HYPOTHESES, REVISION_RESPONSE
from logos_engine.testing.harness import keys

from logos_experiment_design.engine import ENGINE_KEY
from logos_experiment_design.persistence.store import RunStore
from tests.integration.engine.conftest import MAJOR, hypotheses_document, workspace
from tests.support.case import PARAMS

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
    first = await h.create(
        "auto", stage_key=ENGINE_KEY, inputs={"artifacts": [ref], "params": PARAMS}
    )
    await h.wait_phase(first, "published", timeout=60)
    await h.wait_delivered(first)
    return first, ref


async def _revise(h, first: str, ref: dict, phase="published") -> str:
    inputs = {
        "artifacts": [ref],
        "params": PARAMS,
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
    assert _steps(events) == ["critique", "verify", "lock", "suggest"]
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


async def test_a_revision_reopens_an_incomplete_locked_plan(make):
    # Live run 2026-10-21: an incomplete plan is published with its open findings appended, so
    # lock.json plan_sha256 (the published bytes) differs from the plan the review saw.
    h = await make()
    first, ref = await _first(h)
    step = h.runs_root / first / "steps" / "06-lock"
    published = (workspace(h, first) / "stage-07" / "exp_plan.md").read_bytes()
    disclosed = published + b"\n## Open findings\n\n- MAJOR: left open\n"
    for path in (workspace(h, first) / "stage-07" / "exp_plan.md", step / "exp_plan.md"):
        path.write_bytes(disclosed)
    lock = {
        **_lock(h, first),
        "plan_sha256": hashlib.sha256(disclosed).hexdigest(),
        "reviewed_plan_sha256": hashlib.sha256(published).hexdigest(),
        "review_complete": False,
    }
    (step / "lock.json").write_text(json.dumps(lock), encoding="utf-8")
    manifest = json.loads((step / "manifest.json").read_text(encoding="utf-8"))
    for name in ("exp_plan.md", "lock.json"):
        manifest["outputs"][name] = hashlib.sha256((step / name).read_bytes()).hexdigest()
    (step / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    second = await _revise(h, first, ref)
    ws = workspace(h, second)
    # the reviser worked on the reviewed plan, not on the published copy with its disclosure
    assert (ws / "attempts" / "1" / "stage-04" / "revised_plan.md").read_bytes() == published
    assert {"R1", "R2"} <= set(_answered(ws))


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


def _final_check_always_has_a_major(role, body):
    if role == "final_check":
        body["findings"] = [MAJOR]
    return body


async def test_a_prior_run_that_used_every_refinement_still_revises_the_researcher_findings(make):
    h = await make(_final_check_always_has_a_major)
    first, ref = await _first(h)
    assert json.loads((workspace(h, first) / "checkpoint.json").read_text())["refinements"] == 2
    second = await _revise(h, first, ref)
    ws = workspace(h, second)
    assert not _events(ws, "workflow.stop")
    assert {"R1", "R2"} <= set(_answered(ws))


async def test_a_crash_between_the_archive_and_the_reopen_event_resumes_on_the_reviewed_plan(
    make, monkeypatch
):
    h = await make()
    first, ref = await _first(h)
    locked = (workspace(h, first) / "stage-07" / "exp_plan.md").read_bytes()
    hit, release = threading.Event(), threading.Event()
    real = RunStore.event

    def dying(self, kind, *args, **kwargs):
        if kind == "revision.reopened" and not hit.is_set():
            hit.set()  # the plan is archived; the process dies before the event is written
            release.wait(10)
            raise ConnectionError("process died")
        return real(self, kind, *args, **kwargs)

    monkeypatch.setattr(RunStore, "event", dying)
    inputs = {
        "artifacts": [ref],
        "params": PARAMS,
        "prior_engine_run_id": first,
        "revision": True,
        "feedback": [
            {"source_stage_key": ENGINE_KEY, "note": "tighten the design", "findings": FINDINGS}
        ],
    }
    second = await h.create("auto", stage_run_id="sr-2", stage_key=ENGINE_KEY, inputs=inputs)
    async with asyncio.timeout(30):
        while not hit.is_set():
            await asyncio.sleep(0.01)
    release.set()
    await h.restart()
    assert (await h.state(second))["phase"] == "paused"
    assert (await h.resume(second, keys())).status_code == 200
    await h.wait_phase(second, "published", timeout=60)
    ws = workspace(h, second)
    assert (ws / "attempts" / "1" / "stage-04" / "revised_plan.md").read_bytes() == locked
    assert _events(ws, "revision.pending")[-1]["plan"] == locked.decode()
    requests = [r for r in _events(ws, "researcher.response") if "R1" in r["text"]]
    assert len(requests) == 1
    assert sorted(_answered(ws)).count("R1") == 1 and {"R1", "R2"} <= set(_answered(ws))


async def test_feedback_without_a_finding_or_a_note_revises_nothing(make):
    h = await make()
    first, ref = await _first(h)
    locked = (workspace(h, first) / "stage-07" / "exp_plan.md").read_bytes()
    inputs = {
        "artifacts": [ref],
        "params": PARAMS,
        "prior_engine_run_id": first,
        "revision": True,
        "feedback": [{"source_stage_key": ENGINE_KEY, "note": " ", "findings": []}],
    }
    second = await h.create("auto", stage_run_id="sr-2", stage_key=ENGINE_KEY, inputs=inputs)
    await h.wait_phase(second, "published", timeout=60)
    ws = workspace(h, second)
    assert _events(ws, "researcher.response") == _events(workspace(h, first), "researcher.response")
    assert not _events(ws, "revision.reopened") and not (ws / "attempts").exists()
    assert (ws / "stage-07" / "exp_plan.md").read_bytes() == locked
