"""The experiment design engine end to end on the harness: a hypothesis set and a dataset snapshot
in, a synthetic data host behind the table jobs, a scripted model and a scripted researcher."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
from logos_contract.handoff import AnalysisPlan, Lock
from logos_engine.agent import Reply, ToolCall, Usage
from logos_engine.testing import EngineHarness, RepairScript

from logos_experiment_design import engine, names
from logos_experiment_design.engine import build_spec
from logos_experiment_design.report.render import render_sap
from tests.support import world

PRESENT = {"presets": {"experiment_design": "autopilot"}, "presence": "present"}
AWAY = {"presets": {"experiment_design": "autopilot"}, "presence": "away"}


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
    whether the exposure could have changed a column."""
    if "Whom do you want to compare" in prompt:
        return "unknown"
    if "have changed each of these columns" in prompt:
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
        "dataset": {
            "original_filename": "so.csv",
            "dataset_version_id": "dv-1",
            "sha256": world.FILE_SHA,
        }
    }
    return {"params": params, "artifacts": refs}


async def drive(
    h: EngineHarness,
    policy: dict[str, Any],
    questions: list[tuple[str, int]] | None = None,
    snapshot: dict[str, Any] | None = None,
    hypothesis_set: dict[str, Any] | None = None,
    refuse_lock: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Approve every question the run asks until it ends; its last state and the question count.
    ``questions`` collects each question's text and the number of review events before it.
    ``refuse_lock`` is what the researcher types when they first refuse the lock question."""
    run = await h.create(
        "light", inputs=create_inputs(h, snapshot, hypothesis_set), permission_policy=policy
    )
    asked = 0
    for _ in range(900):
        state = await h.state(run)
        if state["phase"] in ("published", "failed", "cancelled"):
            break
        if state["phase"] == "awaiting_researcher":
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
    assert plan_bytes.decode() == render_sap(plan) == files["sap.md"][1].decode()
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


def _rename_h3(value: Any) -> Any:
    """The scripted answers with every id of the third hypothesis written as H4."""
    if isinstance(value, str):
        return re.sub(r"\bH3\b", "H4", value)
    if isinstance(value, dict):
        return {k: _rename_h3(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_rename_h3(v) for v in value)
    return value


async def test_a_hypothesis_keeps_the_id_it_had_at_the_hypothesis_gate(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "SCRIPT", _rename_h3(SCRIPT))
    body = world.set_dict()
    for entry, hid in zip(body["hypotheses"], ("H1", "H2", "H4"), strict=True):
        entry["id"] = hid
    h, _ = await start(tmp_path)
    async with h:
        state, _ = await drive(h, PRESENT, hypothesis_set=body)
    assert state["phase"] == "published", state
    files = uploaded(h)
    plan = AnalysisPlan.model_validate(json.loads(files["analysis_plan.json"][1]))
    assert [x["id"] for x in plan.hypotheses] == ["H1", "H2", "H4"]
    index = json.loads(files["experiment_index.json"][1])
    assert [e["experiment_id"] for e in index["experiments"]] == ["H1-main", "H2-main", "H4-main"]
    assert "H3" not in files["sap.md"][1].decode()


@pytest.mark.slow
async def test_the_claim_the_student_stated_stays_in_the_plan_up_to_the_lock(tmp_path):
    body = world.set_dict()
    body["hypotheses"][1]["origin"] = "student"
    stated = body["hypotheses"][1]
    h, _ = await start(tmp_path)
    async with h:
        state, _ = await drive(h, PRESENT, hypothesis_set=body)
    assert state["phase"] == "published", state
    files = uploaded(h)
    assert "lock.json" in files
    plan = AnalysisPlan.model_validate(json.loads(files["analysis_plan.json"][1]))
    assert [x.get("origin") for x in plan.hypotheses] == [None, "student", None]
    claim = plan.hypotheses[1]
    assert (claim["statement"], claim["claim_key"]) == (stated["statement"], stated["claim_key"])
    assert plan.set_aside == []
    assert stated["statement"] in files["sap.md"][1].decode()


@pytest.mark.slow
async def test_an_empty_harmonisation_leaves_a_gap_and_does_not_hold_the_lock(tmp_path):
    snapshot = world.snapshot_dict()
    (validation,) = [s for s in snapshot["sources"] if s["role"] == "validation"]
    validation["harmonisation"] = {"pairs": [], "absent": []}  # the dataset stage paired nothing
    h, _ = await start(tmp_path)
    async with h:
        state, _ = await drive(h, PRESENT, snapshot=snapshot)
    assert state["phase"] == "published", state
    states = last_states(h)
    assert states.pop("external_validation") == "needs_you"
    _green_with_no_unit_break(states)
    files = uploaded(h)
    assert "lock.json" in files
    plan = AnalysisPlan.model_validate(json.loads(files["analysis_plan.json"][1]))
    assert plan.external_validation is None
    (gap,) = files["exp_plan.md"][0].metadata["gaps"]
    assert gap.startswith("external_validation: the snapshot pairs no column of validation")
    assert "the dataset stage must harmonise it first" in gap


@pytest.mark.slow
async def test_the_plan_is_reviewed_before_the_lock_question_and_a_blocking_finding_is_kept(
    tmp_path,
):
    h, model = await start(tmp_path)
    # the finding goes back to the agent once; a second call on the same version is asked
    model.script = {**SCRIPT, "lock": [[*SCRIPT["lock"][0], turn(("lock_plan", {}))]]}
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
    questions: list[tuple[str, int]] = []
    async with h:
        state, _ = await drive(h, PRESENT, questions)
        assert state["phase"] == "published", state
        gaps = uploaded(h)["exp_plan.md"][0].metadata["gaps"]
    # the lock question is the last one; the review event and the finding came before it
    lock_prompt, reviews_before = questions[-1]
    assert reviews_before == 1
    assert "the estimand answers another question" in lock_prompt
    assert all("the estimand answers another question" not in p for p, _ in questions[:-1])
    # one review only: the final step skips the version the question covered
    assert len(model.reviewed) == 1
    [path] = list(h.runs_root.rglob("review.json"))
    review = json.loads(path.read_text(encoding="utf-8"))
    [finding] = review["findings"]
    assert finding["anchor"] == "plan.hypotheses" and finding["verification"] == "confirmed"
    assert [r["anchor"] for r in review["known_risks"]] == ["plan.hypotheses"]
    assert "known risk at plan.hypotheses: the estimand answers another question" in gaps
    # the object sits between the marks of untrusted text
    assert model.reviewed[0].startswith("OBJECT plan" + chr(10) + "<<outside:")
    assert chr(10) + "[hypotheses.0." in model.reviewed[0]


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


@pytest.mark.slow
async def test_two_renders_of_the_locked_plan_are_identical_across_runs(tmp_path, present_run):
    first = present_run[0]
    second, _ = await start(tmp_path / "b")
    async with second:
        await drive(second, PRESENT)
    a, b = uploaded(first), uploaded(second)
    assert a["exp_plan.md"][1] == b["exp_plan.md"][1]
    assert a["preregistration.md"][1] == b["preregistration.md"][1]


WORDS = "Drop the last variable from the adjustment set of the primary hypothesis"


class Waiving(ScriptedModel):
    """When the researcher refuses the lock with WORDS, the agent leaves the last covariate out of
    the program of H1 with a waiver, runs the diagnosis again and asks for the lock."""

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **kwargs: Any):
        last = messages[-1]
        if (
            last["role"] == "tool"
            and WORDS in last["content"]
            and "did not approve" in last["content"]
        ):
            waived = {
                **world.PROGRAMS[0],
                "covariates": world.COVARIATES[:-1],
                "waived_covariates": [
                    {"name": world.COVARIATES[-1], "reason": f'The researcher wrote: "{WORDS}"'}
                ],
            }
            return self._reply(
                ("set_program", waived),
                ("confirm_timing", {}),
                ("run_diagnosis", {}),
                ("lock_covariates", {}),
                ("rehearse", {}),
                ("lock_plan", {}),
            )
        return super().complete(messages, tools, **kwargs)


@pytest.mark.slow
async def test_the_researcher_overrides_an_adjustment_set_and_the_plan_records_it(tmp_path):
    model = Waiving()
    h = EngineHarness(
        world_spec(),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        settings=world.FAST,
    )
    h.platform.job_handler = world.host(world.make_frame())
    questions: list[tuple[str, int]] = []
    async with await h.start():
        state, _ = await drive(h, PRESENT, questions, refuse_lock=WORDS)
    assert state["phase"] == "published", state
    locks = [q for q, _ in questions if "Adjusts for" in q]
    assert len(locks) == 2
    # the second question quotes the words and shows what was left out
    assert f'You wrote earlier: "{WORDS}"' in locks[1]
    assert f"Left out at your request: {world.COVARIATES[-1]}" in locks[1]
    files = uploaded(h)
    assert "lock.json" in files
    plan = AnalysisPlan.model_validate(json.loads(files["analysis_plan.json"][1]))
    first = plan.hypotheses[0]
    assert first["program"]["covariates"] == world.COVARIATES[:-1]
    assert list(first["waived_covariates"]) == [world.COVARIATES[-1]]
    assert "Limitation: the researcher asked to leave" in files["sap.md"][1].decode()
    _green_with_no_unit_break(last_states(h))


@pytest.mark.slow
async def test_a_hypothesis_that_cannot_compute_is_set_aside_and_the_rest_locks(
    tmp_path, monkeypatch
):
    from logos_experiment_design.tools import diagnosis

    real = diagnosis.compile_program

    def compile_program(program, card, frame, seed):
        if program.hypothesis_ids[0] == "H3":
            return "too_few_rows"
        return real(program, card, frame, seed)

    monkeypatch.setattr(diagnosis, "compile_program", compile_program)
    repaired = {**world.PROGRAMS[2], "reference_level": "No"}
    aside = {"hypothesis_id": "H3", "reason": "the repaired program still has too few rows"}
    script = {
        **SCRIPT,
        "programs": [
            *SCRIPT["programs"],
            [turn(("set_program", repaired), ("run_diagnosis", {}), ("set_aside", aside))],
        ],
        # H3 is set aside, so the plan covers two hypotheses and takes two forecasts
        "forecasts": [
            [turn(("record_forecasts", {"forecasts": world.FORECASTS["forecasts"][:2]}))]
        ],
        # the model form of the hypothesis set aside is no longer chosen
        "lock": [
            [
                turn(
                    ("confirm_timing", {}),
                    ("record_prior_knowledge", {}),
                    ("record_premortem", {}),
                    ("lock_covariates", {}),
                    ("rehearse", {}),
                    *(("choose_model_form", f) for f in world.MODEL_FORMS[:2]),
                    ("lock_plan", {}),
                )
            ]
        ],
    }
    monkeypatch.setitem(globals(), "SCRIPT", script)
    h, _ = await start(tmp_path)
    questions: list[tuple[str, int]] = []
    async with h:
        state, _ = await drive(h, PRESENT, questions)
    assert state["phase"] == "published", state
    files = uploaded(h)
    assert "lock.json" in files
    plan = AnalysisPlan.model_validate(json.loads(files["analysis_plan.json"][1]))
    assert [x["id"] for x in plan.hypotheses] == ["H1", "H2"]
    assert [s["id"] for s in plan.set_aside] == ["H3"]
    lock_question = next(q for q, _ in reversed(questions) if "Adjusts for" in q)
    assert "Set aside: H3" in lock_question and "too few rows" in lock_question
    sap = files["sap.md"][1].decode()
    assert "Limitation: H3 is set aside" in sap
    gaps = files["exp_plan.md"][0].metadata["gaps"]
    assert any(g.startswith("hypothesis H3") and "too few rows" in g for g in gaps)
    _green_with_no_unit_break(last_states(h))


@pytest.mark.slow
async def test_a_column_of_mixed_units_is_filtered_and_what_was_not_studied_reaches_the_plan(
    tmp_path, monkeypatch
):
    """WorkExp is recorded in another unit where Country is IN: H1 reads it, so its program filters
    those rows away, and the plan states it. The hypothesis stage's not_studied list rides along."""
    kept = {**world.PROGRAMS[0], "population": [{"variable": "Country", "levels": ["US", "DE"]}]}
    # code never defaults to the flagged column, so H2 adjusts for the others only
    unflagged = {**world.PROGRAMS[1], "covariates": world.DEFAULT_H2[1:]}
    levels = {"variables": ["RemoteWork", "AISelect", "Country"]}
    monkeypatch.setitem(
        SCRIPT,
        "estimands",
        [
            [
                turn(
                    ("show_levels", levels),
                    ("ask_comparison", {}),
                    ("define_estimands", world.ESTIMANDS),
                )
            ]
        ],
    )
    monkeypatch.setitem(
        SCRIPT,
        "programs",
        [[turn(*(("set_program", p) for p in [kept, unflagged, world.PROGRAMS[2]]))]],
    )
    left = [{"target": "Remote work x Pay", "reason": "no card links them"}]
    h, _ = await start(tmp_path)
    async with h:
        state, _ = await drive(
            h,
            PRESENT,
            snapshot=world.snapshot_dict(unit_shift=True),
            hypothesis_set={**world.set_dict(), "not_studied": left},
        )
    assert state["phase"] == "published", state
    files = uploaded(h)
    plan = AnalysisPlan.model_validate(json.loads(files["analysis_plan.json"][1]))
    assert plan.hypotheses[0]["unit_limitations"][0]["how"] == "excludes"
    assert "unit_limitations" not in plan.hypotheses[1]
    assert (
        "WorkExp looks recorded in another unit where Country is IN" in files["sap.md"][1].decode()
    )
    assert plan.not_studied == left
    _green_with_no_unit_break(last_states(h))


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
        a["action"].endswith("define_estimand") and a["outcome"] == "queued" for a in actions
    )


class SkipsCovariateLock(ScriptedModel):
    """A model that never calls lock_covariates, rehearse or choose_model_form."""

    script = {
        **SCRIPT,
        "lock": [
            [
                turn(
                    ("record_prior_knowledge", {}),
                    ("record_premortem", {}),
                    ("lock_plan", {}),
                )
            ]
        ],
    }


async def test_a_run_that_never_calls_the_tier_tools_ends_with_the_lock_open_and_named(tmp_path):
    model = SkipsCovariateLock()
    h = EngineHarness(
        world_spec(),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        settings=world.FAST,
    )
    h.platform.job_handler = world.host(world.make_frame())
    async with h:
        state, _ = await drive(h, PRESENT)
    assert state["phase"] == "published", state
    files = uploaded(h)
    assert "lock.json" not in files
    meta, _ = files["exp_plan.md"]
    assert any(g.startswith("lock:") for g in meta.metadata["gaps"]), meta.metadata["gaps"]
    actions = [e.payload for e in h.platform.of_type("experiment_design.action")]
    refused = [
        a for a in actions if a["action"].endswith("lock_plan") and a["outcome"] == "refused"
    ]
    assert refused and "lock_covariates" in refused[0]["reason"], actions


@pytest.mark.slow
async def test_a_run_with_the_question_checks_off_gives_the_same_plan(tmp_path, present_run):
    model = ScriptedModel()
    h = EngineHarness(
        world_spec(),
        tmp_path / "runs",
        client_factory=lambda role, _config, _usage, _settings: model,
        settings={**world.FAST, "question_checks": False},
    )
    h.platform.job_handler = world.host(world.make_frame())
    async with h:
        state, asked = await drive(h, PRESENT)
    assert state["phase"] == "published" and asked == 10
    first, again = uploaded(present_run[0]), uploaded(h)
    assert again["exp_plan.md"][1] == first["exp_plan.md"][1]
