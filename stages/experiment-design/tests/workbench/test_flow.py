"""A workbench run end to end on the harness: code builds the design, the agent asks for the lock,
and the researcher locks with a teach-back sentence."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from logos_contract.handoff import AnalysisPlan, Lock, content_hash
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.testing import EngineHarness

from tests.support import world
from tests.support.engine import ScriptedModel, create_inputs, turn, uploaded, world_spec

SETTINGS = {**world.FAST}
POLICY = {"presets": {"experiment_design": "autopilot"}, "presence": "present"}
SAID = (
    "It compares remote and in-person developers on what they reported, "
    "so it says nothing about why."
)
PICK = {"H1": "linear_regression", "H2": "linear_regression", "H3": "linear_regression"}
SPLIT = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}


REMINDER = "these can still be put right"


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
            why = {hid: f"{f} estimates the contrast {hid} asks about" for hid, f in PICK.items()}
            pick = {"families": PICK, "reasons": why}
            call = ToolCall(f"pick-{self._ids}", "submit_families", json.dumps(pick))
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


#: What the reviewer's confirmed finding says, and the words the agent rejects of it.
FAULT = "the design leaves out a column fixed before the exposure"


class ChallengingModel(WorkbenchModel):
    """The scripted model whose reviewer confirms one finding on a record of the plan; the agent
    leaves the challenge open before the lock question and, given the chance after the lock,
    keeps the record. After a refused lock it asks for the lock again."""

    def __init__(self) -> None:
        super().__init__()
        self.record = ""
        #: Set when the researcher's reply would lock the plan.
        self.locked = False

    def before_answer(self, text: str) -> None:
        self.locked = text == SAID

    def _finding(self, task: str) -> dict[str, Any]:
        self.record = re.findall(r'"([a-z_]+:[^"]+?#\d+)": \{', task)[0]
        path, value = next(
            (p, v)
            for p, v in re.findall(r"^\[([^\]]+)\] (.+)$", task, re.M)
            if len(v.split()) >= 3 and not v.endswith("[cut]")
        )
        return {
            "category": "design",
            "severity": "minor",
            "anchor": path,
            "evidence": value,
            "failure_scenario": FAULT,
            "fix": "state the column",
            "record": self.record,
        }

    def complete(self, messages, tools, **kwargs):
        head, last = messages[0]["content"], messages[-1]
        if "an independent reviewer" in head and not self.review["findings"]:
            self.review = {"findings": [self._finding(messages[1]["content"])]}
        if "You now answer challenges" in head:
            pending = re.search(r"- record (\S+) .*?; challenge (\S+):", messages[1]["content"])
            if self.locked and last["role"] != "tool" and pending:
                keep = {
                    "record_id": pending.group(1),
                    "challenge_id": pending.group(2),
                    "answer": "keep",
                    "fact": "leaves out a column",
                    "reason": "the column is stated in the plan as a premise.",
                }
                return self._reply(("answer_challenge", keep))
            return self._reply(("finish", {"note": "answered"}))
        if last["role"] == "tool" and "nothing is locked" in last["content"]:
            return self._reply(*_lock_turn())
        return super().complete(messages, tools, **kwargs)


async def _run(
    tmp_path: Path,
    model: WorkbenchModel,
    said: str = SAID,
    first: str | Callable[[Any], str] | None = None,
    chosen: tuple[str, ...] = (),
):
    """The run to its end, every question approved; the lock question with ``said``, the first
    one with ``first`` when given (a text, or one made from the model). With ``chosen`` (the
    hypotheses of the findings the researcher chose) the run is the confirmation round of those
    findings, which locks with the researcher's sentence; without, it is the first round."""
    h = EngineHarness(
        world_spec(),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        settings=SETTINGS,
    )
    h.platform.job_handler = world.host(world.make_frame())
    gates: list[dict[str, Any]] = []
    async with await h.start():
        inputs = create_inputs(h, _snapshot())
        inputs["chosen_findings"] = [
            {"node_id": f"n-{hid}", "hypothesis_id": hid, "line": f"finding of {hid}"}
            for hid in chosen
        ]
        run = await h.create("light", inputs=inputs, permission_policy=POLICY)
        for _ in range(900):
            state = await h.state(run)
            if state["phase"] in ("published", "failed", "cancelled"):
                break
            if state["phase"] == "awaiting_researcher":
                gates.append(state["open_gate"])
                text = said
                if first is not None and len(gates) == 1:
                    text = first(model) if callable(first) else first
                # the lock question carries its records as data; the researcher's sentence goes
                # with that answer only
                extra = {"text": text} if text and state["open_gate"].get("data") else {}
                if hook := getattr(model, "before_answer", None):
                    hook(extra.get("text", ""))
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
        return state, gates, files, h


@pytest.mark.slow
async def test_a_workbench_run_locks_with_a_teach_back_and_names_what_it_did_not_do(tmp_path):
    model = WorkbenchModel()
    state, gates, files, _ = await _run(tmp_path, model, chosen=("H1", "H2"))
    assert state["phase"] == "published", state
    assert model.family_calls == 1
    # one question only: the lock of the confirmation round, which asks for the sentence
    assert len(gates) == 1 and gates[0]["data"]["records"]
    lock = Lock.model_validate(json.loads(files["lock.json"][1]))
    assert lock.teach_back == SAID and lock.teach_back_by == "researcher"
    plan = AnalysisPlan.model_validate(json.loads(files["analysis_plan.json"][1]))
    kinds = {g["kind"] for g in plan.open_gaps}
    assert {
        "robustness_not_done",
        "diagnosis_not_done",
        "forecasts_not_done",
    } <= kinds
    assert all(h["first_answer"]["label"] == "exploration" for h in plan.hypotheses)
    assert files["exp_plan.md"][0].metadata["gaps"], "the gaps travel with the plan"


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


@pytest.mark.slow
@pytest.mark.parametrize("change_asked", [False, True])
async def test_the_lock_handed_off_pins_the_plan_handed_off_after_a_challenge(
    tmp_path, change_asked
):
    # a challenge the agent left open at the lock question and could answer after it; with
    # change_asked the first approving reply names a record to change, which locks nothing
    model = ChallengingModel()
    first = (lambda m: f"{SAID} Change {m.record} first.") if change_asked else None
    state, gates, files, _ = await _run(tmp_path, model, first=first, chosen=("H1", "H2"))
    assert state["phase"] == "published", state
    assert model.record, "the reviewer named no record"
    locks = [g for g in gates if g.get("data")]
    assert len(locks) == (2 if change_asked else 1)
    assert "lock.json" in files, "the hand-off holds no lock"
    lock = Lock.model_validate(json.loads(files["lock.json"][1]))
    plan = AnalysisPlan.model_validate(json.loads(files["analysis_plan.json"][1]))
    assert lock.spec_hash == content_hash(plan)
    assert lock.teach_back == SAID


@pytest.mark.slow
async def test_the_agent_builds_the_whole_plan_in_two_calls_and_the_researcher_is_asked_once(
    tmp_path,
):
    """The margins of every hypothesis and several designs go in one call each, with a result for
    each design; the researcher is asked at the lock only, and the plan states the margins as the
    agent's own."""
    forks = [
        {
            "hypothesis_id": "H2",
            "name": "empty design",
            "change": "changes nothing at all",
            "reason": "A design that changes nothing is refused and leaves the others.",
        },
        {
            "hypothesis_id": "H1",
            "name": "country only",
            "change": "Adjust for the country alone.",
            "covariates": ["Country"],
            "reason": "Shows how far the answer rests on the adjustment set.",
        },
    ]
    margins = [
        {
            "hypothesis_id": hid,
            "source": "own",
            "value": 0.37,
            "reason": "A reader of this field would act on a difference of this size.",
        }
        for hid in ("H1", "H2")
    ]
    model = WorkbenchModel(
        {
            "lock": [
                [
                    turn(("set_margin", {"proposals": margins})),
                    turn(("set_forks", {"forks": forks})),
                    _lock_turn(),
                ]
            ]
        }
    )
    state, gates, files, _ = await _run(tmp_path, model, chosen=("H1", "H2"))
    assert state["phase"] == "published", state
    assert len(gates) == 1 and gates[0]["data"]["records"]  # the lock, and nothing before it
    plan = AnalysisPlan.model_validate(json.loads(files["analysis_plan.json"][1]))
    rules = {h["id"]: h["decision_rule"] for h in plan.hypotheses}
    assert {r["sesoi_source_kind"] for r in rules.values()} == {"agent"}
    assert all(r["sesoi"] > 0 and r["sesoi_set_by"] == "agent" for r in rules.values())
    held = {hid: [f["name"] for f in plan.robustness[hid].get("forks") or []] for hid in rules}
    assert "country only" in held["H1"]
    assert "empty_design" not in held["H2"] and "empty design" not in held["H2"]
