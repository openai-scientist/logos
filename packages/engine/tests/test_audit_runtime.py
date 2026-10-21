"""Audit of live6: engine runtime defects (E1-E5, E8, E9), each asserting the correct behaviour."""

import asyncio

import pytest
from logos_contract import Phase

from logos_engine import EngineSpec, ServiceUnavailable, Step, StepResult, runner
from logos_engine.budget import TokenBudget
from logos_engine.runner import MAX_PROVIDER_PAUSES, PROVIDER_WAITS
from logos_engine.testing import EngineHarness
from logos_engine.testing.harness import keys


@pytest.fixture(autouse=True)
def no_waits(monkeypatch):
    monkeypatch.setattr(runner, "PROVIDER_WAITS", tuple(0 for _ in PROVIDER_WAITS))


def _spec(*runs, gates=()):
    steps = [Step(f"s{i}", f"S{i}", Phase.drafting, run) for i, run in enumerate(runs)]
    return EngineSpec(
        engine_key="pp",
        version="1",
        steps=steps,
        primary_artifact="out.md",
        output_schemas={"out.md": "pp.out/v1", "hits.md": "pp.hits/v1"},
        activity_types=["pp.provider_unavailable", "pp.step_retry"],
        gates=gates,
    )


# --- E1: a typo in ServiceUnavailable.rerun_from kills the runner and strands the run ---------


async def test_E1_rerun_from_unknown_step_leaves_run_stranded(tmp_path):
    """Audit of live6: an unknown rerun_from is ignored; the run pauses as a plain outage."""

    def s0(ctx):
        return StepResult(outputs={"hits.md": "x"})

    def s1(ctx):
        raise ServiceUnavailable("down", rerun_from="search")  # no such step key

    async with EngineHarness(_spec(s0, s1), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        await asyncio.sleep(0.5)  # plenty for the runner to finish handling the error
        state = await h.state(run_id)
        handle = h.manager.runs[run_id]
        # Correct behaviour: the run ends in a recorded phase (paused or failed), never stranded.
        assert state["phase"] in ("paused", "failed"), (
            f"stranded: phase={state['phase']} runner_alive={handle.alive} "
            f"task_exc={handle.task.exception()!r}"
        )


# --- E2: a resumed task budget loses allowance (TokenBudget.child) ------------------------------


def test_E2_resumed_child_budget_ignores_parent_room():
    """A task that spent 100k before a pause, cap 120k, stage root has 50k left: it may spend
    min(120k-100k, 50k) = 20k more. The ancestors already hold the child's 100k (docstring)."""
    stage = TokenBudget(1_000_000, name="stage")
    stage.charge(950_000)  # includes the 100k the task spent before the pause
    assert stage.remaining == 50_000
    child = stage.child("task", 120_000, used=100_000)
    assert child.remaining == 20_000, child.remaining


def test_E2b_resumed_child_budget_exhausted_while_stage_has_room():
    """After a budget raise the stage has 50k left and the interrupted task 20k of its cap."""
    stage = TokenBudget(1_000_000, name="stage")
    stage.charge(990_000)  # stage has only 10k left; the task had spent 100k of its 120k cap
    child = stage.child("task", 120_000, used=100_000)
    assert stage.exhausted is False
    assert child.exhausted is False  # 10k of room exists at every level


# --- E3: archive of a repeated rerun_from pause overwrites the earlier archive ----------------


async def test_E3_second_provider_pause_overwrites_first_archive(tmp_path):
    """Audit of live6: a second rerun_from pause archives under its own attempt."""
    searches = []

    def s0(ctx):
        searches.append(1)
        return StepResult(outputs={"hits.md": f"search {len(searches)}"})

    def s1(ctx):
        if len(searches) < 3:
            raise ServiceUnavailable("down", rerun_from="s0")
        return StepResult(outputs={"out.md": "done"})

    async with EngineHarness(_spec(s0, s1), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        for n in (1, 2):
            async with asyncio.timeout(5):
                while True:
                    ev = [
                        e for e in await h.events(run_id) if e["type"] == "pp.provider_unavailable"
                    ]
                    st = await h.state(run_id)
                    if st["phase"] == "paused" and len(ev) == n:
                        break
                    await asyncio.sleep(0.01)
            await h.resume(run_id, keys())
        await h.wait_phase(run_id, "published")
        archived = sorted((tmp_path / "runs" / run_id / "attempts").rglob("hits.md"))
        texts = [p.read_text() for p in archived]
        # Two superseded searches ("search 1", "search 2") should both be kept.
        assert sorted(texts) == ["search 1", "search 2"], texts


# --- E4: an earlier step completing resets the consecutive-pause counter of the failing step ---


async def test_E4_counter_reset_by_rerun_step_allows_endless_pauses(tmp_path):
    """s1 (screen) always fails with rerun_from=s0; s0 (search) itself fails once on every second
    rerun. Each time s0 completes it resets the counter that s1's failures built, so the run is
    never failed with PROVIDER_UNAVAILABLE even after 3 x MAX pauses."""
    state = {"s0_calls": 0, "s1_calls": 0}

    def s0(ctx):
        state["s0_calls"] += 1
        if state["s0_calls"] % 2 == 0:  # fails on every second call, then succeeds on the retry
            raise ServiceUnavailable("search source down")
        return StepResult(outputs={"hits.md": "x"})

    def s1(ctx):
        state["s1_calls"] += 1
        raise ServiceUnavailable("screen model down", rerun_from="s0")

    async with EngineHarness(_spec(s0, s1), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        total = 3 * MAX_PROVIDER_PAUSES
        for n in range(1, total + 1):
            async with asyncio.timeout(10):
                while True:
                    ev = [
                        e for e in await h.events(run_id) if e["type"] == "pp.provider_unavailable"
                    ]
                    st = await h.state(run_id)
                    if st["phase"] in ("failed",):
                        break
                    if st["phase"] == "paused" and len(ev) == n:
                        break
                    await asyncio.sleep(0.005)
            st = await h.state(run_id)
            if st["phase"] == "failed":
                break
            await h.resume(run_id, keys())
        st = await h.state(run_id)
        assert st["phase"] == "failed", f"never failed after {n} provider pauses: {st['phase']}"


# --- E5: a stage cap hit outside a step (gate apply that calls the model) fails the run --------


async def test_E5_stage_cap_reached_in_gate_apply_fails_run_instead_of_ending_incomplete(tmp_path):
    """Audit of live6: a stage cap hit in a gate apply ends the run incomplete (R1)."""
    from logos_contract import GateKind, InteractionMode

    from logos_engine import GateSpec

    def s0(ctx):
        ctx.usage.add("stage", 150, 0)  # the stage cap (100) is used up by the step itself
        return StepResult(outputs={"out.md": "draft"})

    def apply(ctx, answer):
        ctx.llm("review").complete("revise?")  # BudgetGuard -> StageCapReached
        return None

    gate = GateSpec(
        key="g",
        kind=GateKind.artifact_review,
        after_step="s0",
        modes=frozenset({InteractionMode.light}),
        payload=lambda ctx: ("ok?", ["out.md"]),
        apply=apply,
    )
    async with EngineHarness(_spec(s0, gates=[gate]), tmp_path / "runs", token_cap=100) as h:
        run_id = await h.create("light")
        async with asyncio.timeout(5):
            while not (await h.state(run_id))["open_gate"]:
                await asyncio.sleep(0.01)
        gate_id = (await h.state(run_id))["open_gate"]["gate_id"]
        resp = await h.answer(
            run_id,
            gate_id,
            action="comment",
            findings=[
                {
                    "finding_id": "R1",
                    "anchor": {"locator": "out.md#x"},
                    "severity": "major",
                    "issue": "change it",
                    "author": "researcher",
                }
            ],
        )
        assert resp.status_code == 200, resp.text
        await asyncio.sleep(0.5)
        st = await h.state(run_id)
        # R1 (runner.py module docstring): a limit never fails a run; it ends early, incomplete.
        assert st["phase"] == "published", (st["phase"], st["failure"])


# --- E8: resume while a pause is still settling is ignored but answered 200 --------------------


async def test_E8_resume_before_the_pause_lands_is_lost(tmp_path):
    """Audit of live6: a resume before the pause lands cancels the pause."""
    import time

    def s0(ctx):
        time.sleep(0.6)  # a long model call in the worker thread
        ctx.checkpoint()  # the pause request is seen here
        return StepResult(outputs={"out.md": "ok"})

    async with EngineHarness(_spec(s0), tmp_path / "runs") as h:
        run_id = await h.create("auto")
        await asyncio.sleep(0.1)
        await h.pause(run_id)  # settles for 0.05 s only and answers with the running state
        await h.resume(run_id, keys())  # the researcher changes their mind at once
        await asyncio.sleep(1.2)
        st = await h.state(run_id)
        # Expected: the run, resumed by the researcher, goes on and publishes.
        assert st["phase"] == "published", (st["phase"], st["pause_reason"])


# --- E9: a malformed tool schema (check_tools -> SpecError) is swallowed as "model call failed" ---


async def test_E9_bad_tool_schema_is_reported_as_a_model_failure_and_the_run_publishes(tmp_path):
    """Audit of live6: a SpecError from check_tools fails the run loudly."""
    import httpx
    from pydantic import BaseModel

    from logos_engine import Finish, Tool, run_agent_blocking
    from logos_engine.llm import LLMConfig, OpenAIClient

    class Out(BaseModel):
        text: str

    seen = {}

    def factory(role, config, usage, settings=None):
        def handler(request):  # never reached: check_tools raises before the HTTP call
            seen["http"] = True
            return httpx.Response(500)

        return OpenAIClient(
            LLMConfig(base_url="http://llm.test", model="m"),
            "k",
            transport=httpx.MockTransport(handler),
        )

    def s0(ctx):
        bad = Tool("bad", "no properties", dict, lambda c, a: {}, parameters={"type": "object"})
        res = run_agent_blocking(
            ctx,
            "a",
            role="stage",
            system="s",
            task="t",
            tools=[bad],
            finish=Finish(Out, lambda o, t: []),
        )
        return StepResult(outputs={"out.md": f"stopped={res.stopped}; problems={res.problems}"})

    async with EngineHarness(_spec(s0), tmp_path / "runs", client_factory=factory) as h:
        run_id = await h.create("auto")
        st = await h.wait_phase(run_id, "failed")
        # A developer error in a tool definition should fail loudly (STEP/SpecError), not look like
        # a model-provider failure that the step quietly absorbs.
        assert st["phase"] == "failed"
