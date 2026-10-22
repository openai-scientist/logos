"""A revision run (``inputs.revision``) reuses the steps before the engine's ``revise_entry``."""

from collections import Counter

import pytest
from logos_contract import Phase

from logos_engine import EngineSpec, SpecError, Step, StepResult
from logos_engine.testing import EngineHarness

KEYS = ["s1", "s2", "s3", "s4"]
SHA = "a" * 64


def _spec(calls: Counter, seen: list, *, entry: str | None = "s3") -> EngineSpec:
    """Four steps. A step that runs in a revision records what ``ctx.revision`` offers."""

    def make(key: str, previous: str | None):
        def run(ctx):
            calls[key] += 1
            if previous is not None:
                ctx.read_text(previous, f"{previous}.txt")
            revision = ctx.revision
            if revision is not None and key == "s3":
                prior_s4 = None
                if revision.prior is not None and revision.prior.exists("s4", "s4.json"):
                    prior_s4 = revision.prior.read_json("s4", "s4.json")
                seen.append(
                    {
                        "reused": revision.reused,
                        "findings": len(revision.findings),
                        "notes": revision.notes,
                        "prior": revision.prior is not None,
                        "prior_s4": prior_s4,
                    }
                )
            outputs = {f"{key}.txt": f"{key} output"}
            if key == "s4":
                outputs |= {"s4.json": {"from": "s4"}, "out.md": "done"}
            return StepResult(outputs=outputs)

        return run

    steps = [
        Step(k, k, Phase.drafting, make(k, KEYS[i - 1] if i else None)) for i, k in enumerate(KEYS)
    ]
    return EngineSpec(
        engine_key="boom",
        version="1",
        steps=steps,
        primary_artifact="out.md",
        output_schemas={
            "out.md": "boom.out/v1",
            "s4.json": "boom.s4json/v1",
            **{f"{k}.txt": f"boom.{k}/v1" for k in KEYS},
        },
        reuses_prior_run=True,
        revise_entry=entry,
    )


def _finding(n: int) -> dict:
    return {
        "finding_id": f"f{n}",
        "anchor": {"locator": "section 1"},
        "severity": "major",
        "issue": f"problem {n}",
        "author": "pi",
    }


def _revision(**overrides) -> dict:
    feedback = [
        {
            "source_stage_key": "experiment_design",
            "note": "  tighten it  ",
            "findings": [_finding(1), _finding(2)],
        }
    ]
    return {
        "inputs": {
            "prior_engine_run_id": overrides.pop("prior"),
            "revision": True,
            "feedback": feedback,
            **overrides,
        }
    }


async def _first(h: EngineHarness) -> str:
    first = await h.create("auto", stage_run_id="sr-1")
    await h.wait_phase(first, "published")
    return first


async def test_a_revision_reuses_only_the_steps_before_the_entry(tmp_path):
    calls: Counter = Counter()
    seen: list = []
    async with EngineHarness(_spec(calls, seen), tmp_path / "runs") as h:
        first = await _first(h)
        second = await h.create("auto", stage_run_id="sr-2", **_revision(prior=first))
        await h.wait_phase(second, "published")
        await h.wait_delivered(second)
        events = await h.events(second)
        record = h.manager.runs[second].store.record
    assert calls == {"s1": 1, "s2": 1, "s3": 2, "s4": 2}
    revising = [e for e in events if e["type"] == "boom.run_revising"]
    assert len(revising) == 1 and revising[0]["step_key"] == "s2"
    assert revising[0]["payload"] == {
        "prior_engine_run_id": first,
        "steps": ["s1", "s2"],
        "findings": 2,
    }
    assert [e for e in events if e["type"] == "boom.run_reused"] == []
    assert seen[-1] == {
        "reused": True,
        "findings": 2,
        "notes": ("tighten it",),
        "prior": True,
        "prior_s4": {"from": "s4"},
    }
    assert record.revision_reused and record.loops == {} and record.attempt == 1


async def test_new_feedback_does_not_block_reuse_and_its_notes_reach_the_entry_step(tmp_path):
    # By design: the steps before the entry do not read the feedback, so it is left out of the
    # reuse equality and reaches the entry step through ``ctx.revision``.
    calls: Counter = Counter()
    seen: list = []
    async with EngineHarness(_spec(calls, seen), tmp_path / "runs") as h:
        first = await _first(h)
        feedback = [{"source_stage_key": "experiment_design", "note": "use a larger sample"}]
        body = {"inputs": {"prior_engine_run_id": first, "revision": True, "feedback": feedback}}
        second = await h.create("auto", stage_run_id="sr-2", **body)
        await h.wait_phase(second, "published")
    assert calls["s1"] == 1 and calls["s2"] == 1  # reused although the feedback differs
    assert seen[-1]["reused"] is True and seen[-1]["notes"] == ("use a larger sample",)


async def test_the_reuse_flag_survives_a_restart(tmp_path):
    calls: Counter = Counter()
    async with EngineHarness(_spec(calls, []), tmp_path / "runs") as h:
        first = await _first(h)
        second = await h.create("auto", stage_run_id="sr-2", **_revision(prior=first))
        await h.wait_phase(second, "published")
        await h.restart()
        assert h.manager.runs[second].store.record.revision_reused is True


async def test_a_revision_after_a_code_change_reuses_nothing_but_keeps_the_prior(tmp_path):
    calls: Counter = Counter()
    seen: list = []
    async with EngineHarness(_spec(calls, seen), tmp_path / "runs") as h:
        first = await _first(h)
        h.manager.build = "code-after-the-fix"
        second = await h.create("auto", stage_run_id="sr-2", **_revision(prior=first))
        await h.wait_phase(second, "published")
        await h.wait_delivered(second)
        events = await h.events(second)
    assert calls == {"s1": 2, "s2": 2, "s3": 2, "s4": 2}
    skipped = [e for e in events if e["type"] == "boom.run_not_reused"]
    assert len(skipped) == 1 and skipped[0]["payload"]["reason"] == "code_changed"
    assert [e for e in events if e["type"] == "boom.run_revising"] == []
    assert seen[-1]["reused"] is False and seen[-1]["prior"] is True
    assert seen[-1]["prior_s4"] == {"from": "s4"}


async def test_a_revision_with_another_upstream_artifact_is_not_reused(tmp_path):
    calls: Counter = Counter()
    async with EngineHarness(_spec(calls, []), tmp_path / "runs") as h:
        first = await _first(h)
        artifact = {
            "artifact_id": "up-1",
            "schema": "boom.up/v1",
            "version": 1,
            "sha256": SHA,
            "download_url": "http://engine.test/none",
        }
        body = _revision(prior=first, artifacts=[artifact])
        second = await h.create("auto", stage_run_id="sr-2", **body)
        events = await h.events(second)
    assert [e for e in events if e["type"] == "boom.run_revising"] == []
    assert h.manager.runs[second].store.record.revision_reused is False


async def test_a_send_back_without_the_revision_flag_is_not_reused(tmp_path):
    calls: Counter = Counter()
    async with EngineHarness(_spec(calls, []), tmp_path / "runs") as h:
        first = await _first(h)
        body = _revision(prior=first, revision=False)
        second = await h.create("auto", stage_run_id="sr-2", **body)
        await h.wait_phase(second, "published")
        events = await h.events(second)
    assert calls == {"s1": 2, "s2": 2, "s3": 2, "s4": 2}
    assert [e for e in events if e["type"] == "boom.run_revising"] == []


async def test_without_a_revise_entry_a_revision_needs_equal_inputs(tmp_path):
    calls: Counter = Counter()
    seen: list = []
    async with EngineHarness(_spec(calls, seen, entry=None), tmp_path / "runs") as h:
        first = await _first(h)
        second = await h.create("auto", stage_run_id="sr-2", **_revision(prior=first))
        await h.wait_phase(second, "published")
        events = await h.events(second)
    assert calls == {"s1": 2, "s2": 2, "s3": 2, "s4": 2}
    assert [e for e in events if e["type"] == "boom.run_revising"] == []
    assert seen[-1]["reused"] is False and seen[-1]["findings"] == 2 and seen[-1]["prior"] is True


def test_a_revise_entry_that_names_no_step_is_refused():
    with pytest.raises(SpecError, match="revise_entry"):
        _spec(Counter(), [], entry="nope")
