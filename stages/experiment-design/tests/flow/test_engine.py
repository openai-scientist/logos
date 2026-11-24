"""The experiment design engine end to end on the harness: a hypothesis set and a dataset snapshot
in, a synthetic data host behind the table jobs, a scripted model and a scripted researcher."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from logos_contract.handoff import AnalysisPlan, Lock
from logos_contract.handoff_decisions import MARGIN
from logos_contract.jobs import DESIGN_NODE_FAMILY_FOR
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.testing import EngineHarness, RepairScript

from logos_experiment_design import engine, names
from logos_experiment_design.engine import build_spec
from logos_experiment_design.report.render import render_sap
from logos_experiment_design.tools.timing import ORDER_SENTENCE
from tests.support import world

PRESENT = {"presets": {"experiment_design": "autopilot"}, "presence": "present"}
AWAY = {"presets": {"experiment_design": "autopilot"}, "presence": "away"}
QUESTION = "Do fully remote developers report greater job satisfaction?"


def turn(*calls: tuple[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    return list(calls)


# the margin code can compute (H1, H3) is the convention the researcher keeps; the log of pay (H2)
# has none, so the model proposes it
CONVENTION_RULES = [
    {k: v for k, v in r.items() if k != "sesoi"} | {"sesoi_source_kind": "convention"}
    if r["hypothesis_id"] != "H2"
    else r
    for r in world.RULES
]

# contract item -> for each repair task of that item, the tool calls of each turn
SCRIPT: dict[str, list[list[list[tuple[str, dict[str, Any]]]]]] = {
    "estimands": [
        [
            turn(
                ("show_levels", world.LEVELS),
                ("ask_comparison", {}),
                ("define_estimands", world.ESTIMANDS),
            )
        ]
    ],
    "protocols": [[turn(*(("set_protocol", p) for p in world.PROTOCOLS))]],
    "adjustment": [[turn(("set_dag", world.DAG))]],
    "programs": [[turn(*(("set_program", p) for p in world.PROGRAMS))]],
    "decision_rules": [[turn(*(("set_decision_rule", r) for r in CONVENTION_RULES))]],
    "robustness": [[turn(*(("set_robustness", r) for r in world.ROBUSTNESS))]],
    "design_diagnosis": [[turn(("run_diagnosis", {}))]],
    "external_validation": [[turn(*(("set_external_validation", v) for v in world.VALIDATION))]],
    # one turn holds at most eight calls, so the timing is confirmed before the lock turn
    "forecasts": [[turn(("record_forecasts", world.FORECASTS), ("confirm_timing", {}))]],
    "lock": [
        [
            turn(
                ("record_prior_knowledge", {}),
                ("record_premortem", {}),
                ("lock_covariates", {}),
                ("rehearse", {}),
                *(("choose_model_form", f) for f in world.MODEL_FORMS),
                ("lock_plan", {}),
            ),
        ]
    ],
}


class ScriptedModel:
    """One model for both roles. A repair task follows ``SCRIPT``."""

    max_tokens = 1
    script: dict[str, Any] | None = None  # the SCRIPT of the module when None

    def __init__(self) -> None:
        self._ids = 0
        self.repair: RepairScript | None = None
        self.seen: list[str] = []
        self.review: dict[str, Any] = {"findings": []}  # the answer of the independent review
        self.reviewed: list[str] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        self.seen.append(json.dumps(messages))
        if "an independent reviewer" in messages[0]["content"]:
            self.reviewed.append(messages[1]["content"])
            answer = json.dumps(self.review)
            if tools:  # a review that may read answers by calling finish
                return Reply(tool_calls=[ToolCall("r", "finish", answer)], usage=Usage(10, 5))
            return Reply(content=answer, usage=Usage(10, 5))
        if self.repair is None:  # read at the first task: a test may replace SCRIPT before
            self.repair = RepairScript(self.script or SCRIPT)
        return self._reply(*self.repair.turn(messages))

    def _reply(self, *calls: tuple[str, dict[str, Any]]) -> Reply:
        built = []
        for name, args in calls:
            self._ids += 1
            built.append(ToolCall(f"call-{self._ids}", name, json.dumps(args)))
        return Reply(tool_calls=tuple(built), usage=Usage(10, 5))


def world_spec():
    """The spec of the engine over the world: its prelude clears the default of H3 (see
    ``world.world``)."""
    saved = engine.PRELUDE
    engine.PRELUDE = world.PRELUDE_WITHOUT_H3_DEFAULT
    try:
        return build_spec()
    finally:
        engine.PRELUDE = saved


async def start(tmp_path: Path) -> tuple[EngineHarness, ScriptedModel]:
    model = ScriptedModel()
    h = EngineHarness(
        world_spec(),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        settings=world.FAST,
    )
    h.platform.job_handler = world.host(world.make_frame())
    return await h.start(), model


def answer_to(prompt: str) -> str:
    """The option the researcher picks: approve, except that they do not know whom to compare nor
    whether the exposure could have changed a column, nor whether an exposure came first."""
    if "Whom do you want to compare" in prompt:
        return "unknown"
    if "have changed each of these columns" in prompt or ORDER_SENTENCE in prompt:
        return "reject"
    return "approve"


def create_inputs(
    h: EngineHarness,
    snapshot: dict[str, Any] | None = None,
    hypothesis_set: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body = json.dumps(snapshot or world.snapshot_dict()).encode()
    set_body = json.dumps(hypothesis_set or world.set_dict()).encode()
    refs = [
        h.platform.add_input(world.SNAPSHOT_SCHEMA, body, "in-snapshot"),
        h.platform.add_input(world.SET_SCHEMA, set_body, "in-set"),
    ]
    params = {
        "case": {"problem": {"text": QUESTION, "source": "researcher"}},
        "dataset": {
            "original_filename": "so.csv",
            "dataset_version_id": "dv-1",
            "sha256": world.FILE_SHA,
        },
    }
    return {"params": params, "artifacts": refs}


async def drive(
    h: EngineHarness,
    policy: dict[str, Any],
    questions: list[tuple[str, int]] | None = None,
    snapshot: dict[str, Any] | None = None,
    hypothesis_set: dict[str, Any] | None = None,
    refuse_lock: str | None = None,
    local_capabilities: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int]:
    """Approve every question the run asks until it ends; its last state and the question count.
    ``questions`` collects each question's text and the number of review events before it.
    ``refuse_lock`` is what the researcher types when they first refuse the lock question."""
    inputs = create_inputs(h, snapshot, hypothesis_set)
    if local_capabilities is not None:
        inputs["params"]["dataset"].update(storage="local", runner_capabilities=local_capabilities)
    run = await h.create("light", inputs=inputs, permission_policy=policy)
    asked = 0
    for _ in range(900):
        state = await h.state(run)
        if state["phase"] in ("published", "failed", "cancelled"):
            break
        if state["phase"] == "awaiting_researcher":
            gate = state["open_gate"]
            if gate["header"] == "Margin":
                assert gate["default_option_id"] == "approve"
            if questions is not None:
                reviews = len(h.platform.of_type("experiment_design.review"))
                questions.append((state["open_gate"]["prompt"], reviews))
            refusing = refuse_lock is not None and "Adjusts for" in state["open_gate"]["prompt"]
            answered = await h.answer(
                run,
                state["open_gate"]["gate_id"],
                action="answer",
                option_id="reject" if refusing else answer_to(state["open_gate"]["prompt"]),
                **({"text": refuse_lock} if refusing else {}),
            )
            assert answered.status_code == 200, answered.text
            asked += 1
            refuse_lock = None if refusing else refuse_lock
        await asyncio.sleep(0.02)
    else:
        pytest.fail("the run did not end")
    if state["phase"] == "published":
        await h.wait_delivered(run)
    return state, asked


def uploaded(h: EngineHarness) -> dict[str, tuple[Any, bytes]]:
    return {m.filename: (m, c) for m, c in h.platform.artifacts.values()}


def _green_with_no_unit_break(states):
    """Every item is green, and the snapshot has no unit break for its own item to check."""
    rest = dict(states)
    assert rest.pop("unit_breaks") == "not_applicable", states
    assert set(rest.values()) == {"green"}, states


def last_states(h: EngineHarness) -> dict[str, str]:
    return {
        e.payload["key"]: e.payload["state"] for e in h.platform.of_type("experiment_design.item")
    }


@pytest.fixture(scope="module")
def present_run(tmp_path_factory) -> tuple[EngineHarness, dict[str, Any], int]:
    """One run of a present researcher on the default world, its last state and its question
    count. The run is deterministic, and the tests that use it only read it."""

    async def run() -> tuple[EngineHarness, dict[str, Any], int]:
        h, _ = await start(tmp_path_factory.mktemp("present"))
        async with h:
            state, asked = await drive(h, PRESENT)
        return h, state, asked

    return asyncio.run(run())


@pytest.mark.slow
async def test_local_dataset_releases_support_the_decision_rule_diagnosis_and_lock(tmp_path):
    h, _ = await start(tmp_path)
    families = [
        {
            "family": family,
            "kind": "table",
            "op": op,
            "max_calls": 1,
            "scopes": ["whole", "exploration", "reserve"],
        }
        for op, family in DESIGN_NODE_FAMILY_FOR.items()
    ]
    host = h.platform.job_handler
    calls = []

    def node(request):
        assert request.table is not None
        (call,) = request.table.calls
        assert call.op in DESIGN_NODE_FAMILY_FOR
        calls.append(call)
        return host(request)

    h.platform.job_handler = node
    async with h:
        state, _ = await drive(h, PRESENT, local_capabilities={"families": families})
    assert state["phase"] == "published", state
    states = last_states(h)
    assert states["decision_rules"] == "green"
    assert states["design_diagnosis"] == "green"
    files = uploaded(h)
    lock, _ = files["lock.json"]
    assert lock.schema_id == names.LOCK
    assert {"relations", "covariate_screen", "collinearity"} <= {call.op for call in calls}
    assert any(
        call.op == "relations"
        and call.args["related"] == []
        and any(c["kind"] == "numeric" for c in call.args["columns"])
        for call in calls
    )


@pytest.mark.slow
def test_a_present_researcher_locks_a_plan_with_all_items_green(present_run):
    h, state, asked = present_run
    assert state["phase"] == "published", state
    # one question of each of the three hypotheses (whom to compare), the
    # estimands, the margin of the three hypotheses (the computed convention of two, the
    # researcher's own value of the one with a transformed outcome), the one question of what the
    # researcher has seen, the one question of what could explain an opposite result, the lock;
    # the timeline places every column that matters, so no timing question is asked
    assert asked == 10
    states = last_states(h)
    assert len(states) == 11, states
    _green_with_no_unit_break(states)
    files = uploaded(h)
    assert set(files) == {
        "exp_plan.md",
        "experiment_index.json",
        "analysis_plan.json",
        "lock.json",
        "sap.md",
        "preregistration.md",
        "rehearsal.json",
        "release_log.json",
        "design_diagnosis.json",
        "story.json",
        # the stage's review, published for the Platform and the PI
        "review_findings.json",
        "reviewed.json",
    }
    review_meta, review_body = files["review_findings.json"]
    assert review_meta.schema_id == "review.findings/v1"
    assert json.loads(review_body)["passed"] is True
    meta, plan_bytes = files["exp_plan.md"]
    assert meta.primary and meta.schema_id == names.EXP_PLAN and meta.metadata["gaps"] == []
    plan = AnalysisPlan.model_validate(json.loads(files["analysis_plan.json"][1]))
    assert plan_bytes.decode() == render_sap(plan, question=QUESTION) == files["sap.md"][1].decode()
    assert QUESTION in plan_bytes.decode()
    assert QUESTION in files["preregistration.md"][1].decode()
    assert "The researcher accepted the agent's proposal" in plan_bytes.decode()
    assert {hypothesis["decision_rule"]["sesoi_source_kind"] for hypothesis in plan.hypotheses} == {
        "agent_proposal_accepted"
    }
    margins = [
        decision
        for decision in plan.decisions
        if decision.stage == "experiment_design" and decision.kind == MARGIN
    ]
    assert len(margins) == 3
    assert {decision.reason for decision in margins} == {
        "The researcher accepted the agent's proposal"
    }
    # the reply of the researcher is in every plan item and in the preregistration
    assert {h["prior_knowledge"]["status"] for h in plan.hypotheses} == {"none_seen"}
    assert "none of the data values" in files["preregistration.md"][1].decode()
    index = json.loads(files["experiment_index.json"][1])
    assert index["plan_sha256"] == hashlib.sha256(plan_bytes).hexdigest()
    assert [e["experiment_id"] for e in index["experiments"]] == ["H1-main", "H2-main", "H3-main"]
    lock = Lock.model_validate(json.loads(files["lock.json"][1]))
    assert lock.locked_by == "researcher" and lock.split_digest == "e" * 64
    assert files["lock.json"][0].schema_id == names.LOCK
    assert [(f.hypothesis_id, f.probability) for f in lock.forecasts] == [
        ("H1", 0.6),
        ("H2", 0.35),
        ("H3", 0.5),
    ]
    assert render_sap(plan) == render_sap(AnalysisPlan.model_validate(plan.model_dump()))


@pytest.mark.slow
async def test_a_timeline_that_orders_nothing_asks_the_timing_question_and_holds_the_claim(
    tmp_path,
):
    snapshot = world.snapshot_dict()
    snapshot["timeline"] = world.unordered_timeline()
    questions: list[tuple[str, int]] = []
    h, _ = await start(tmp_path)
    async with h:
        state, _ = await drive(h, PRESENT, questions=questions, snapshot=snapshot)
    assert state["phase"] == "published", state
    assert [p for p, _ in questions if "Did each exposure come before its outcome?" in p]
    plan = AnalysisPlan.model_validate(json.loads(uploaded(h)["analysis_plan.json"][1]))
    assert {r["claim_ceiling"] for r in plan.robustness.values()} == {"association"}


async def test_the_twin_is_outcome_blind_and_the_releases_are_logged(tmp_path):
    h, _ = await start(tmp_path)
    async with h:
        await drive(h, PRESENT)
    # the first table job looks for the copies of each exposure (the collinearity of the exposure
    # with each column alone, no outcome), the next screens the covariates (it names the exposures
    # and the candidates, no outcome), one releases the level labels, one the spread of the outcome
    # the margin question shows, then the diagnosis asks for its releases in one job per outcome
    # and exposure pair, each naming that pair so the data host can refuse an outcome read with an
    # exposure
    copies, screen, *rest = h.platform.jobs
    assert {c.op for c in copies.table.calls} == {"collinearity"}
    copies_args = json.dumps([c.args for c in copies.table.calls])
    assert "RemoteWork" in copies_args
    assert "JobSat" not in copies_args and "ConvertedCompYearly" not in copies_args
    # the collinearity check of the covariate set reads the exposure and covariates only
    vif = [j for j in rest if {c.op for c in j.table.calls} == {"collinearity"}]
    assert len(vif) == 1
    vif_args = json.dumps([c.args for c in vif[0].table.calls])
    assert "RemoteWork" in vif_args
    assert "JobSat" not in vif_args and "ConvertedCompYearly" not in vif_args
    rest = [j for j in rest if j not in vif]
    diagnosis = rest[2:]
    assert len(diagnosis) == 2
    assert all(job.table.outcome and job.table.exposure for job in diagnosis)
    assert {c.op for c in screen.table.calls} == {"covariate_screen"}
    # the job names the outcome as a role for the data host's gate; no call reads it
    asked = json.dumps([c.model_dump(mode="json") for c in screen.table.calls])
    assert "JobSat" not in asked and "ConvertedCompYearly" not in asked
    for job in rest:
        for call in job.table.calls:
            assert call.op == "relations"
            assert not set(call.args["related"]) & {"JobSat", "ConvertedCompYearly"}
    log = json.loads(uploaded(h)["release_log.json"][1])
    assert [r["id"] for r in log] == [f"release-{i}" for i in range(1, len(log) + 1)]
    assert log[0]["columns"] == ["RemoteWork"] and log[0]["population"] == []
    assert [r["columns"] for r in log[:2]] == [["RemoteWork"], ["AISelect"]]
    assert log[0]["job_id"] == log[1]["job_id"]
    # the marginal spread of the outcome of the margin question, then the diagnosis
    assert log[2]["columns"] == ["JobSat"] and log[2]["job_id"] != log[3]["job_id"]
    # the log keeps one id for the diagnosis batch, whatever number of jobs carried it
    assert all(r["job_id"] == log[3]["job_id"] for r in log[3:])


async def test_an_away_researcher_leaves_the_plan_open_as_a_gap(tmp_path):
    h, _ = await start(tmp_path)
    async with h:
        state, asked = await drive(h, AWAY)
    assert state["phase"] == "published" and asked == 0
    files = uploaded(h)
    assert "lock.json" not in files
    meta, _ = files["exp_plan.md"]
    # nobody locks for the researcher: the first pinned action waits, and the lock after it
    assert "ready_to_define_estimand" in meta.metadata["gaps"]
    assert any(g.startswith("estimands:") for g in meta.metadata["gaps"])
    assert "experiment_index.json" not in files  # no program exists yet
    actions = [e.payload for e in h.platform.of_type("experiment_design.action")]
    assert any(
        a["action"].endswith("define_estimand")
        and a["level"] == "must_ask"
        and a["outcome"] == "queued"
        for a in actions
    )
