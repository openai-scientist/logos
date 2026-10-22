"""ctx.content: content events that never pause or fail a run, sent once per payload."""

from typing import Any, ClassVar

from logos_contract import Phase
from logos_contract.activity import ContentPayload, register

from logos_engine import EngineSpec, Step, StepResult
from logos_engine.testing import EngineHarness, FakeLLMFactory

PLAN = "plan.md"


class Note(ContentPayload):
    KIND: ClassVar[str] = "note.added"
    EXAMPLE: ClassVar[dict[str, Any]] = {"key": "n1", "scope": "s1", "text": "hello"}

    text: str


register("demo", [Note])


def _spec(first, second, **kw):
    return EngineSpec(
        engine_key="demo",
        version="1",
        steps=[
            Step("first", "First", Phase.drafting, first),
            Step("second", "Second", Phase.drafting, second),
        ],
        primary_artifact=PLAN,
        output_schemas={PLAN: "demo.plan/v1"},
        **kw,
    )


def _done(ctx):
    return StepResult(outputs={PLAN: "the plan"})


async def _run(tmp_path, spec):
    harness = EngineHarness(spec, tmp_path / "runs", client_factory=FakeLLMFactory({}))
    await harness.start()
    run_id = await harness.create("auto")
    return harness, run_id


def _content(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e["type"] in ("demo.note.added", "demo.content.reset")]


async def test_content_is_sent_once_per_payload_and_reset_withdraws_a_scope(tmp_path):
    def first(ctx):
        ctx.content(Note(key="n1", scope="s1", text="hello"))
        ctx.content(Note(key="n1", scope="s1", text="hello"))  # the same: not sent again
        ctx.content(Note(key="n1", scope="s1", text="hello again"))  # changed: replaces it
        ctx.content_reset("s2")  # nothing of s2 was sent: no reset
        ctx.content_reset("s1")
        ctx.content(Note(key="n1", scope="s1", text="hello again"))  # sent again after a reset
        return StepResult()

    h, run_id = await _run(tmp_path, _spec(first, _done))
    try:
        await h.wait_phase(run_id, "published")
        sent = _content(await h.events(run_id))
        assert [(e["type"], e["payload"].get("text")) for e in sent] == [
            ("demo.note.added", "hello"),
            ("demo.note.added", "hello again"),
            ("demo.content.reset", None),
            ("demo.note.added", "hello again"),
        ]
        assert all(e["step_key"] == "first" and e["class"] == "activity" for e in sent)
        assert sent[2]["payload"]["scope"] == "s1"
    finally:
        await h.stop()


async def test_content_does_not_pause_a_run_that_was_asked_to_pause(tmp_path):
    seen: list[str] = []

    def first(ctx):
        ctx._control.request_pause()
        ctx.content(Note(key="n1", scope="s1", text="still sent"))
        seen.append("after content")
        ctx._control.clear_pause()
        return StepResult()

    h, run_id = await _run(tmp_path, _spec(first, _done))
    try:
        await h.wait_phase(run_id, "published")
        assert seen == ["after content"]
        assert len(_content(await h.events(run_id))) == 1
    finally:
        await h.stop()


async def test_a_content_event_that_cannot_be_sent_does_not_fail_the_run(tmp_path):
    class Broken(Note):
        def model_dump(self, *args, **kwargs):
            raise RuntimeError("cannot serialise")

    def first(ctx):
        ctx.content(Broken(key="n1", scope="s1", text="x"))
        return StepResult()

    h, run_id = await _run(tmp_path, _spec(first, _done))
    try:
        await h.wait_phase(run_id, "published")
        assert _content(await h.events(run_id)) == []
    finally:
        await h.stop()


async def test_a_skipped_step_is_replayed_without_sending_its_items_twice(tmp_path):
    calls = {"second": 0}
    replayed: list[str] = []

    def first(ctx):
        ctx.content(Note(key="n1", scope="s1", text="hello"))
        return StepResult(outputs={"first.txt": "done"})

    def second(ctx):
        calls["second"] += 1
        if calls["second"] == 1:
            ctx._control.request_pause()
            ctx.checkpoint()
        return _done(ctx)

    async def replay(ctx, step_key):
        replayed.append(step_key)
        ctx.content(Note(key="n1", scope="s1", text="hello"), step_key=step_key)
        if step_key == "first":
            raise RuntimeError("a broken replay does not fail the run")

    h, run_id = await _run(tmp_path, _spec(first, second, replay=replay))
    try:
        await h.wait_phase(run_id, "paused")
        await h.resume(run_id)
        await h.wait_phase(run_id, "published")
        assert replayed == ["first"]
        assert len(_content(await h.events(run_id))) == 1
    finally:
        await h.stop()
