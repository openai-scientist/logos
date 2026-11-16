"""A workbench run end to end on the harness: code builds the design, the agent asks for the lock,
and the researcher locks with a teach-back sentence."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from logos_contract.handoff import AnalysisPlan, Lock
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.testing import EngineHarness

from tests.flow.test_engine import ScriptedModel, create_inputs, turn, uploaded, world_spec
from tests.support import world

SETTINGS = {**world.FAST, "mode": "workbench"}
POLICY = {"presets": {"experiment_design": "autopilot"}, "presence": "present"}
SAID = (
    "It compares remote and in-person developers on what they reported, "
    "so it says nothing about why."
)
PICK = {"H1": "linear_regression", "H2": "linear_regression", "H3": "linear_regression"}
SPLIT = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}


REMINDER = "the researcher can still close these"


def _lock_turn():
    said = "The design adjusts for background columns and compares two groups."
    return turn(("lock_plan", {"explanation": said}))


class WorkbenchModel(ScriptedModel):
    """The scripted model, which also answers the one call that picks the families."""

    def __init__(self, script: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.script = script or {"lock": [[_lock_turn()]]}
        #: Whether the agent calls lock_plan again after it was told which questions nobody asked
        #: the researcher; the agent of this script asks none of them.
        self.again = True
        self.family_calls = 0

    def complete(self, messages, tools, **kwargs):
        if "Pick one family" in json.dumps(messages):
            self.family_calls += 1
            self._ids += 1
            call = ToolCall(f"pick-{self._ids}", "submit_families", json.dumps({"families": PICK}))
            return Reply(tool_calls=(call,), usage=Usage(10, 5))
        last = messages[-1]
        if self.again and last["role"] == "tool" and REMINDER in last["content"]:
            self.seen.append(json.dumps(messages))
            return self._reply(*_lock_turn())
        return super().complete(messages, tools, **kwargs)


def _snapshot() -> dict:
    snapshot = world.snapshot_dict()
    snapshot["split"]["fractions"] = dict(SPLIT)
    return snapshot


async def _run(tmp_path: Path, model: WorkbenchModel, said: str = SAID):
    h = EngineHarness(
        world_spec(),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        settings=SETTINGS,
    )
    h.platform.job_handler = world.host(world.make_frame())
    prompts: list[str] = []
    async with await h.start():
        run = await h.create(
            "light", inputs=create_inputs(h, _snapshot()), permission_policy=POLICY
        )
        for _ in range(900):
            state = await h.state(run)
            if state["phase"] in ("published", "failed", "cancelled"):
                break
            if state["phase"] == "awaiting_researcher":
                prompt = state["open_gate"]["prompt"]
                prompts.append(prompt)
                extra = (
                    {"text": said}
                    if said and "teach-back" not in prompt and "one sentence" in prompt
                    else {}
                )
                answered = await h.answer(
                    run,
                    state["open_gate"]["gate_id"],
                    action="answer",
                    option_id="approve",
                    **extra,
                )
                assert answered.status_code == 200, answered.text
            await asyncio.sleep(0.02)
        else:
            pytest.fail("the run did not end")
        if state["phase"] == "published":
            await h.wait_delivered(run)
        files = uploaded(h)
        return state, prompts, files, h


@pytest.mark.slow
async def test_a_workbench_run_locks_with_a_teach_back_and_names_what_it_did_not_do(tmp_path):
    model = WorkbenchModel()
    state, prompts, files, _ = await _run(tmp_path, model)
    assert state["phase"] == "published", state
    assert model.family_calls == 1
    # one question only: the lock, which carries the design, the first answers and the gaps
    assert len(prompts) == 1
    assert "first answer on the exploration rows" in prompts[0]
    assert "Not done before the lock" in prompts[0]
    assert "one sentence" in prompts[0]
    lock = Lock.model_validate(json.loads(files["lock.json"][1]))
    assert lock.teach_back == SAID and lock.teach_back_by == "researcher"
    plan = AnalysisPlan.model_validate(json.loads(files["analysis_plan.json"][1]))
    kinds = {g["kind"] for g in plan.open_gaps}
    assert {
        "robustness_not_done",
        "diagnosis_not_done",
        "premortem_not_done",
        "tiers_not_done",
        "forecasts_not_done",
    } <= kinds
    sap = files["sap.md"][1].decode()
    assert "## Chưa làm trước lock" in sap and "exploration" in sap
    assert all(h["first_answer"]["label"] == "exploration" for h in plan.hypotheses)
    assert files["exp_plan.md"][0].metadata["gaps"], "the gaps travel with the plan"


@pytest.mark.slow
async def test_a_lock_approved_with_no_teach_back_sentence_is_refused_with_the_reminder(tmp_path):
    model = WorkbenchModel()
    state, prompts, files, h = await _run(tmp_path, model, said="")
    assert "lock.json" not in files
    refusals = [json.dumps(m) for m in model.seen if "teach-back sentence" in m]
    assert refusals, "the agent was told what the lock needs"


@pytest.mark.slow
async def test_a_reviewer_finding_does_not_block_the_lock_and_travels_as_a_named_gap(tmp_path):
    model = WorkbenchModel()
    statement = world.set_dict()["hypotheses"][0]["statement"]
    model.review = {
        "findings": [
            {
                "category": "estimand",
                "severity": "blocking",
                "anchor": "hypotheses",
                "evidence": statement,
                "failure_scenario": "the estimand answers another question",
                "fix": "restate the estimand",
            }
        ]
    }
    state, prompts, files, _ = await _run(tmp_path, model)
    assert state["phase"] == "published", state
    # the harness adds the open findings to the question after the stage wrote its words
    assert "They stay known risks" in prompts[-1]
    assert "the estimand answers another question" in prompts[-1]
    plan = AnalysisPlan.model_validate(json.loads(files["analysis_plan.json"][1]))
    risk = [g for g in plan.open_gaps if g["kind"] == "review_finding_open"]
    assert [g["field"] for g in risk] == ["plan.hypotheses"]
    assert "the estimand answers another question" in risk[0]["text"]
    assert "Rủi ro reviewer nêu" in files["sap.md"][1].decode()
    assert "lock.json" in files


@pytest.mark.slow
async def test_the_first_lock_call_names_the_questions_nobody_asked_and_the_second_locks(tmp_path):
    model = WorkbenchModel()
    state, _, files, _ = await _run(tmp_path, model)
    told = [m for m in model.seen if REMINDER in m]
    assert told and "confirm_timing asks" in told[0] and "ask_margin asks" in told[0]
    assert "lock.json" in files, "the second call locks: the agent decides"
    # positive control: an agent that calls once is not locked, and the run ends without the lock
    (tmp_path / "once").mkdir()
    once = WorkbenchModel()
    once.again = False
    _, _, files, _ = await _run(tmp_path / "once", once)
    assert "lock.json" not in files


def test_the_lock_pins_the_programs_the_plan_holds_as_the_execution_stage_reads_them(tmp_path):
    import hashlib

    from logos_analysis.program import program_sha256
    from logos_contract.artifacts import IndexedExperiment
    from logos_engine.harness import bound_workspace

    from logos_experiment_design.plan import assemble, lock_for
    from tests.workbench.test_design import _built

    _, ws, _ = _built(tmp_path)
    with bound_workspace(ws):
        plan = assemble(ws)
        lock = lock_for(ws, plan, "researcher", "2026-01-01T00:00:00Z")
    # the digest as the stage that runs the plan forms it: from the plan alone
    found = []
    for h in plan.hypotheses:
        found.append(program_sha256(IndexedExperiment.model_validate(h["program"])))
        for fork in (plan.robustness.get(h["id"]) or {}).get("forks") or []:
            found.append(program_sha256(IndexedExperiment.model_validate(fork["program"])))
    assert found, "the plan holds no program"

    def digest(values: list[str]) -> str:
        return hashlib.sha256(chr(10).join(sorted(values)).encode()).hexdigest()

    assert lock.program_hash == digest(found)
    # positive control: one program fewer gives another digest
    assert lock.program_hash != digest(sorted(found)[1:])
