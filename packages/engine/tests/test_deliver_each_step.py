"""An engine that delivers each step: the declared outputs of a step go up as soon as the step is
done, once per content of each name; the primary goes up at the end, as the primary."""

import asyncio
import json
import threading
from dataclasses import replace

import httpx
import pytest
from logos_contract import Phase

from logos_engine import EngineSpec, Step, StepResult
from logos_engine.testing import EngineHarness, FakeLLMFactory, SampleHooks, sample_spec
from logos_engine.testing.harness import keys
from logos_engine.testing.sample import NOTES, REPORT

PAPER, OUTLINE, STABLE = "paper.md", "outline.json", "stable.json"
VERDICT, SCORES = "verdict.json", "scores.json"
DRAFT = "outline-draft.json"


def _spec(outlines: list[str], *, deliver: bool = True) -> EngineSpec:
    """draft -> check. ``check`` sends the draft back until each of ``outlines`` was written once;
    every pass of ``draft`` writes the next outline, an unchanged file, a file it also uploads
    itself with the same bytes, and the primary."""

    def draft(ctx):
        outline = outlines[ctx.attempt - 1]
        ctx.upload_blocking(SCORES, "demo.scores/v1", {"score": 1})
        return StepResult(
            outputs={
                OUTLINE: {"outline": outline},
                STABLE: {"same": True},
                SCORES: {"score": 1},
                PAPER: f"paper {outline}",
            }
        )

    def check(ctx):
        back = ctx.attempt < len(outlines)
        return StepResult(
            outputs={VERDICT: {"back": back}},
            next="draft" if back else None,
            review_complete=not back,
        )

    return EngineSpec(
        engine_key="demo",
        version="1",
        steps=[
            Step("draft", "Draft", Phase.drafting, draft),
            Step("check", "Check", Phase.reviewing, check),
        ],
        edges={"check": ["draft"]},
        max_loops={("check", "draft"): 2},
        primary_artifact=PAPER,
        output_schemas={
            PAPER: "demo.paper/v1",
            OUTLINE: "demo.outline/v1",
            STABLE: "demo.stable/v1",
            VERDICT: "demo.verdict/v1",
            SCORES: "demo.scores/v1",
        },
        deliver_each_step=deliver,
    )


async def _run(tmp_path, spec, mode="auto"):
    h = EngineHarness(spec, tmp_path / "runs", client_factory=FakeLLMFactory({}))
    await h.start()
    run_id = await h.create(mode)
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)
    return h


def _uploads(h, name):
    return [(meta, body) for meta, body in h.platform.artifacts.values() if meta.filename == name]


def _outlines(h):
    return [json.loads(body)["outline"] for _, body in _uploads(h, OUTLINE)]


async def test_a_rerun_uploads_what_it_changed_and_nothing_it_left_alone(tmp_path):
    h = await _run(tmp_path, _spec(["A", "B"]))
    try:
        assert _outlines(h) == ["A", "B"]
        assert [meta.version for meta, _ in _uploads(h, OUTLINE)] == [1, 2]
        assert [json.loads(b)["back"] for _, b in _uploads(h, VERDICT)] == [True, False]
        assert len(_uploads(h, STABLE)) == 1  # the rerun wrote the same bytes
        assert len(_uploads(h, SCORES)) == 1  # the step's own upload had the same bytes
        papers = _uploads(h, PAPER)
        assert len(papers) == 1 and papers[0][1] == b"paper B"
        assert papers[0][0].primary and papers[0][0].metadata["review_complete"] is True
        assert list(h.platform.artifacts.values())[-1] == papers[0]  # the primary went up last
        assert [meta.primary for meta, _ in h.platform.artifacts.values()].count(True) == 1
        assert h.platform.types().count("artifact.delivered") == len(h.platform.artifacts)
        # The first outline went up after its step and before the next step started.
        types = h.platform.types()
        first_outline = next(
            i
            for i, e in enumerate(h.platform.events)
            if e.type == "artifact.delivered" and e.payload["schema"] == "demo.outline/v1"
        )
        assert h.platform.events[first_outline].step_key == "draft"
        assert first_outline < types.index("run.step_changed", types.index("run.step_changed") + 1)
    finally:
        await h.stop()


async def test_content_that_returns_to_an_earlier_version_goes_up_as_the_newest(tmp_path):
    h = await _run(tmp_path, _spec(["A", "B", "A"]))
    try:
        assert _outlines(h) == ["A", "B", "A"]
        assert [meta.version for meta, _ in _uploads(h, OUTLINE)] == [1, 2, 3]
    finally:
        await h.stop()


async def test_off_the_outputs_go_up_once_when_the_run_publishes(tmp_path):
    h = await _run(tmp_path, _spec(["A", "B"], deliver=False))
    try:
        assert _outlines(h) == ["B"]
        assert [json.loads(b)["back"] for _, b in _uploads(h, VERDICT)] == [False]
        assert len(_uploads(h, STABLE)) == 1 and len(_uploads(h, SCORES)) == 1
        assert [meta.primary for meta, _ in _uploads(h, PAPER)] == [True]
    finally:
        await h.stop()


@pytest.mark.parametrize("deliver", [True, False])
async def test_an_output_is_on_the_platform_while_the_next_step_runs_only_when_on(
    tmp_path, deliver
):
    hooks = SampleHooks(block=asyncio.Event())  # `write` waits until released
    spec = replace(sample_spec(hooks), deliver_each_step=deliver)
    h = EngineHarness(spec, tmp_path / "runs", client_factory=FakeLLMFactory({"review": ["PASS"]}))
    await h.start()
    try:
        run_id = await h.create("auto")
        await h.platform.wait_for(lambda: hooks.calls["write"] == 1)
        held = [meta.filename for meta, _ in h.platform.artifacts.values()]
        assert held == ([NOTES] if deliver else [])
        hooks.block.set()
        await h.wait_phase(run_id, "published")
        uploaded = [(meta.filename, meta.primary) for meta, _ in h.platform.artifacts.values()]
        assert uploaded == [(NOTES, False), (REPORT, True)]  # nothing twice at the end
    finally:
        await h.stop()


async def test_a_resumed_run_does_not_upload_again_what_went_up(tmp_path):
    hooks = SampleHooks(block=asyncio.Event())  # `write` never finishes in the first process
    spec = replace(sample_spec(hooks), deliver_each_step=True)
    h = EngineHarness(spec, tmp_path / "runs", client_factory=FakeLLMFactory({"review": ["PASS"]}))
    await h.start()
    try:
        run_id = await h.create("auto")
        await h.platform.wait_for(lambda: hooks.calls["write"] == 1)
        assert [meta.filename for meta, _ in h.platform.artifacts.values()] == [NOTES]
        h.spec = replace(sample_spec(SampleHooks()), deliver_each_step=True)
        await h.restart()
        assert (await h.resume(run_id, keys())).status_code == 200
        await h.wait_phase(run_id, "published")
        uploaded = [(meta.filename, meta.primary) for meta, _ in h.platform.artifacts.values()]
        assert uploaded == [(NOTES, False), (REPORT, True)]
    finally:
        await h.stop()


async def test_an_upload_the_platform_refuses_mid_run_goes_up_at_the_end(tmp_path):
    spec = replace(sample_spec(SampleHooks()), deliver_each_step=True)
    h = EngineHarness(
        spec,
        tmp_path / "runs",
        client_factory=FakeLLMFactory({"review": ["PASS"]}),
        delivery_attempts=1,
    )
    take = h.platform._artifact
    refused = []

    def flaky(request):
        if not refused:
            refused.append(request)
            return httpx.Response(503, json={})
        return take(request)

    h.platform._artifact = flaky
    await h.start()
    try:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")
        assert len(refused) == 1
        uploaded = [(meta.filename, meta.primary) for meta, _ in h.platform.artifacts.values()]
        assert uploaded == [(NOTES, False), (REPORT, True)]
    finally:
        await h.stop()


def _drafting(draft) -> EngineSpec:
    return EngineSpec(
        engine_key="demo",
        version="1",
        steps=[Step("draft", "Draft", Phase.drafting, draft)],
        primary_artifact=PAPER,
        output_schemas={PAPER: "demo.paper/v1", DRAFT: "demo.outline_draft/v1"},
        deliver_each_step=True,
    )


async def test_an_output_delivered_while_its_step_runs_goes_up_once_per_new_content(tmp_path):
    release = threading.Event()

    def draft(ctx):
        for planned in ["A", "B", "B", "A"]:
            ctx.write(DRAFT, {"planned": planned})
            ctx.deliver_blocking(DRAFT)
        release.wait(5)
        return StepResult(outputs={PAPER: "paper"})

    h = EngineHarness(_drafting(draft), tmp_path / "runs", client_factory=FakeLLMFactory({}))
    await h.start()
    try:
        run_id = await h.create("auto")
        # On the Platform while the step still runs: the same bytes twice in a row go up once,
        # and content that comes back goes up again, as the newest version.
        await h.platform.wait_for(lambda: len(_uploads(h, DRAFT)) == 3)
        assert (await h.state(run_id))["phase"] == "drafting"
        release.set()
        await h.wait_phase(run_id, "published")
        await h.wait_delivered(run_id)
        uploads = _uploads(h, DRAFT)  # nothing more when the step ended or the run published
        assert [json.loads(body)["planned"] for _, body in uploads] == ["A", "B", "A"]
        assert [meta.version for meta, _ in uploads] == [1, 2, 3]
        assert not any(meta.primary for meta, _ in uploads)
        delivered = [
            e
            for e in h.platform.events
            if e.type == "artifact.delivered" and e.payload["schema"] == "demo.outline_draft/v1"
        ]
        assert [e.step_key for e in delivered] == ["draft"] * 3
    finally:
        release.set()
        await h.stop()


async def test_the_primary_is_never_delivered_before_the_run_publishes(tmp_path):
    def draft(ctx):
        ctx.write(PAPER, "paper")
        ctx.deliver_blocking(PAPER)
        return StepResult()

    async with EngineHarness(_drafting(draft), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        state = await h.wait_phase(run_id, "failed")
        assert state["failure"]["code"] == "DELIVER_PRIMARY"
        assert not h.platform.artifacts
