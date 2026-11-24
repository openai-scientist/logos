"""A stage that names its hand-off: a run that ends without it says so in its gaps and its signal
ledger, and a run that makes it carries no such gap."""

from dataclasses import replace

from logos_engine.harness import (
    Actor,
    CheckResult,
    ContractItem,
    Workspace,
    to_engine_spec,
)
from logos_engine.testing import EngineHarness, FakeLLMFactory

from .toy_engine import GIVE_UP_REPLIES, GOOD_REPLIES, TOY, published

PLAN = ("plan.json", "toy.plan/v1")
NOTE = "the next stage needs the plan: write a greeting that starts with Hello"


def _plan(ws: Workspace) -> dict | None:
    """The object the next stage needs: made only when the greeting is met."""
    greeting = ws.get("greeting")
    if greeting is None or not greeting["text"].startswith("Hello"):
        return None
    return {"greeting": greeting["text"]}


def _echo(ws: Workspace) -> CheckResult:
    return CheckResult(ws.get("greeting") is not None, "echo is missing")


def _toy(preludes: list[str], *, declared: bool = True):
    def prelude(ctx, ws: Workspace) -> None:
        preludes.append("ran")
        ws.put("asked", {"answer": "given once"}, Actor.code)

    spec = replace(
        TOY,
        prelude=[prelude],
        outputs=[(*PLAN, _plan)],
        contract=[*TOY.contract, ContractItem("echo", "echo", _echo)],  # evidence only
    )
    return replace(spec, handoff_items={PLAN[0]: "greeting"}) if declared else spec


def _gap_signals(h) -> list[dict]:
    meta = next(m for m, _ in h.platform.artifacts.values() if m.primary)
    return [s for s in meta.metadata["signals"] if s["refs"]["object"] == "next_stage_input"]


def _limits(h) -> list[dict]:
    meta = next(m for m, _ in h.platform.artifacts.values() if m.primary)
    return meta.metadata["stated_limits"]


async def _run(h, **kwargs) -> str:
    run = await h.create(mode="light", **kwargs)
    await h.wait_phase(run, "published")
    await h.wait_delivered(run)
    return run


async def test_a_run_without_its_hand_off_says_why_in_its_gaps_and_signals(tmp_path):
    factory = FakeLLMFactory(tool_replies={"stage": GIVE_UP_REPLIES})
    async with EngineHarness(to_engine_spec(_toy([])), tmp_path, client_factory=factory) as h:
        await _run(h)
        gaps, _ = published(h)
        assert gaps[0].startswith("no hand-off: toy.plan/v1 was not made")
        assert "Greeting is not met" in gaps[0]
        (signal,) = _gap_signals(h)
        assert signal["kind"] == "stage_gap" and signal["status"] == "open"
        assert signal["detail"].startswith("toy.plan/v1 was not made. Greeting is not met:")
        (limit,) = _limits(h)
        assert (limit["stage"], limit["item"]) == ("toy", "echo")
        assert limit["label"] and "echo is missing" in limit["reason"]


async def test_a_run_that_makes_its_hand_off_carries_no_such_gap(tmp_path):
    # positive control: the same stage with the item met
    factory = FakeLLMFactory(tool_replies={"stage": GOOD_REPLIES})
    async with EngineHarness(to_engine_spec(_toy([])), tmp_path, client_factory=factory) as h:
        await _run(h)
        assert published(h)[0] == [] and _gap_signals(h) == []
        assert _limits(h) == []
