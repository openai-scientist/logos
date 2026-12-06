"""What a run learned and what the researcher said carry to the next run of the project: the
timing answer column by column, the margin and the rivals of an accepted plan. An answer is
offered back only on the same dataset file, and nothing computed in a plan is copied."""

from datetime import UTC, datetime
from types import SimpleNamespace

from logos_contract import Intent
from logos_contract.artifacts import ANSWER_KEPT, KeptAnswer
from logos_contract.events import EventEnvelope
from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan
from logos_contract.handoff_decisions import Decision

from management.identity.models import User
from management.projects.models import Project
from management.research.case import new_case
from management.research.models import StageDecision, StageRun
from management.research.orchestrator import apply_engine_event, start_research_run

# ``world`` is the fixture of the project record tests: a finished first run and a second run
from tests.integration.research.test_project_record import (
    FIRST_SNAPSHOT,
    MARKER,
    dataset_block,
    publish_json,
    records_of,
    start_design,
    views_sent,
)
from tests.integration.research.test_project_record import world as world  # noqa: F401

DESIGN = "experiment_design"


def plan_body(carried: str = "", decisions: list[Decision] = ()) -> dict:
    hypothesis = {
        "id": "H1",
        "claim_key": "education|hours|>0",
        "statement": "More education goes with more hours.",
        "program": {"exposure": ["education_num"], "outcome": ["hours_per_week"]},
        "decision_rule": {
            "sesoi": 1.0,
            "sesoi_source_kind": "researcher",
            "sesoi_unit": "hours_per_week units per one unit of education_num",
            **({"sesoi_carried": carried} if carried else {}),
        },
        "first_answer": {"estimate": MARKER, "ci_low": MARKER, "ci_high": MARKER},
        "rivals": [
            {"kind": "confounder", "columns": ["age"], "handled": False, "statement": "Age."},
            {"kind": "confounder", "columns": ["sex"], "handled": True, "statement": "Sex."},
        ],
    }
    return AnalysisPlan(
        id="plan", version=1, hypotheses=[hypothesis], decisions=list(decisions)
    ).model_dump(mode="json", by_alias=True)


async def design_stage(
    harness, db, run, *, status="ACCEPTED", carried="", decisions=(), more=None
) -> StageRun:
    stage = StageRun(
        research_run_id=run.id,
        stage_key=DESIGN,
        engine_key=DESIGN,
        status=status,
        finished_at=datetime.now(UTC),
    )
    db.add(stage)
    await db.flush()
    body = plan_body(carried, list(decisions))
    if more:
        body = {**body, "hypotheses": body["hypotheses"] + more["hypotheses"]}
        body["robustness"] = more["robustness"]
    await publish_json(harness, db, run, stage, HANDOFF_SCHEMAS[AnalysisPlan], body)
    return stage


def order(column: str, by: str, **more) -> Decision:
    status = "confirmed" if by == "researcher" else "standing"
    return Decision(
        id=f"column_time:{column}#1",
        kind="column_time",
        subject=column,
        value="before",
        by=by,
        status=status,
        stage=DESIGN,
        at="2026-11-19",
        **({"answer_ref": "gate:order"} if by == "researcher" else {}),
        **more,
    )


async def run_of(harness, db, project, user):
    """Another run of the project, started by ``user``, on the first file."""
    run = await start_research_run(
        db,
        harness.app.state,
        project=project,
        principal=SimpleNamespace(user=user),
        case=new_case(
            intent=Intent(kind="compare", text="Choose a retrieval method to use"),
            problem="Compare two retrieval methods",
            context="",
            constraints=[],
            references=[],
            domains=["ml"],
            dataset_version_id=None,
        ),
        interaction_mode="light",
        token_budget=4_000_000,
        pipeline_key="default",
    )
    run.research_case = run.research_case | {"dataset": dataset_block(FIRST_SNAPSHOT)}
    await db.flush()
    return run


async def test_only_the_researchers_own_settled_order_is_carried_never_an_agents_or_another_owners(
    world,
):
    """The researcher's own order on the file reaches the next run as a confirmed record of
    theirs, for the exposure it was settled against (the positive control). An agent's order,
    though it stands on a passage, an order another user of the project settled in a run of
    theirs, and the same order for another exposure of the plan never do."""
    harness, db, first, second, fakes = world
    agent = order(
        "sex", "agent", reason="the codebook says so", evidence_refs=["passage:codebook:4"]
    )
    # every order below was answered for H1 (exposure education_num); H2 has another exposure
    plan = {
        "hypotheses": [
            {
                "id": "H2",
                "claim_key": "age|hours|>0",
                "statement": "Older people work more hours.",
                "program": {"exposure": ["capital_gain"], "outcome": ["hours_per_week"]},
            }
        ],
        "robustness": {
            "H1": {"timing_answers": {"age": "before", "sex": "before", "income": "before"}}
        },
    }
    await design_stage(harness, db, first, decisions=[order("age", "researcher"), agent], more=plan)
    project = await db.get(Project, first.project_id)
    second.status = "completed"  # one run at a time in a project
    other = User(email="other@example.com", email_normalized="other@example.com")
    db.add(other)
    await db.flush()
    theirs = await run_of(harness, db, project, other)
    theirs.status = "completed"
    await design_stage(harness, db, theirs, decisions=[order("income", "researcher")], more=plan)
    owner = await db.get(User, first.created_by_user_id)

    viewer = await run_of(harness, db, project, owner)
    row = await start_design(harness, db, viewer)
    views = await views_sent(harness, db, row, fakes)

    found = [(p.record.subject, p.record.by, p.record.status, p.exposure) for p in views.premises]
    # settled for exposure A (education_num), never for exposure B (capital_gain)
    assert found == [("age", "researcher", "confirmed", ["education_num"])]
    assert views.premises[0].run_id == str(first.id)


async def test_a_premise_settled_on_another_file_is_never_carried(world):
    """The researcher's own order, as in the test above (where it is carried on the same file),
    but the second run reads another file: no premise reaches it."""
    harness, db, first, second, fakes = world  # second is on SECOND_SNAPSHOT
    plan = {
        "hypotheses": [],
        "robustness": {"H1": {"timing_answers": {"age": "before"}}},
    }
    await design_stage(harness, db, first, decisions=[order("age", "researcher")], more=plan)

    row = await start_design(harness, db, second)
    views = await views_sent(harness, db, row, fakes)

    assert views.premises == []
    # a rival is an idea about the question, not a result on rows: it still carries
    assert any(r.status == "open" for r in views.rivals)


def answer(kind: str, subject: str, value, by: str = "researcher") -> Decision:
    return Decision(
        id=f"{kind}:{subject}#1",
        kind=kind,
        subject=subject,
        value=value,
        by=by,
        status="confirmed" if by == "researcher" else "standing",
        stage=DESIGN,
        at="2026-11-19",
        reason="the researcher's words" if by == "researcher" else "an argued reason",
        **({"answer_ref": "gate:answer"} if by == "researcher" else {}),
    )


async def test_what_a_stopped_design_stage_published_as_it_went_reaches_the_redo_of_its_run(world):
    """A design stage run that stops before it ends publishes no plan. The researcher's records it
    published while it ran (the decisions object, newest first) still reach the stage run that
    starts again in the same run: the margin, the comparison and an order for the exposure it was
    read against. An agent's record never does (the control)."""
    from logos_contract import EXPERIMENT_DESIGN_DECISIONS

    harness, db, _first, second, fakes = world
    second.research_case = second.research_case | {"dataset": dataset_block(FIRST_SNAPSHOT)}
    stopped = StageRun(
        research_run_id=second.id,
        stage_key=DESIGN,
        engine_key=DESIGN,
        status="STOPPED",
        finished_at=datetime.now(UTC),
    )
    db.add(stopped)
    await db.flush()
    form = {"variable": "sex", "contrast": ["female", "male"], "unread": []}
    held = [
        answer("margin", "H1", 1.0),
        answer("exposure_form", "H1", form),
        order("age", "researcher"),
        answer("margin", "H2", 2.0, by="agent"),
    ]
    body = {
        "decisions": [d.model_dump(mode="json") for d in held],
        "orders": {"age": [["education_num"]]},
    }
    await publish_json(harness, db, second, stopped, EXPERIMENT_DESIGN_DECISIONS, body)

    row = await start_design(harness, db, second)
    views = await views_sent(harness, db, row, fakes)

    found = {(p.record.kind, p.record.subject): p for p in views.premises}
    assert set(found) == {("margin", "H1"), ("exposure_form", "H1"), ("column_time", "age")}
    assert found[("column_time", "age")].exposure == ["education_num"]
    assert {(p.record.by, p.record.status) for p in found.values()} == {("researcher", "confirmed")}
    assert {p.run_id for p in found.values()} == {str(second.id)}


async def kept_event(db, run, stage, actor: str, seq: int) -> None:
    """The researcher (``user``) or the PI (``pi``) answers a gate; the stage then says what the
    answer settled."""
    decision = StageDecision(
        stage_run_id=stage.id,
        gate_id=f"ask_user-{seq}",
        action="answer_gate",
        payload={"action": "answer", "option_id": "approve"},
        actor=actor,
    )
    db.add(decision)
    await db.flush()
    await apply_engine_event(db, stage, kept_envelope(stage, seq))
    await db.flush()


def kept_envelope(stage, seq: int) -> EventEnvelope:
    kept = KeptAnswer(
        topic="outcome", column="outcome", word="income", question="Choose the outcome column."
    )
    return EventEnvelope(
        source_seq=seq,
        type=f"{stage.engine_key}.{ANSWER_KEPT}",
        event_class="activity",
        step_key="work",
        actor="agent",
        summary="Kept the researcher's answer",
        payload=kept.model_dump(mode="json"),
        occurred_at=datetime.now(UTC),
    )


async def test_an_answer_the_stage_kept_is_the_researchers_from_the_moment_it_is_given(world):
    """The dataset stage answers before any snapshot is known: the answer is kept at once, with
    the column it fixed, and a later run on the same file is offered it."""
    harness, db, first, second, fakes = world
    stage = StageRun(
        research_run_id=first.id, stage_key="dataset", engine_key="dataset", status="RUNNING"
    )
    db.add(stage)
    await db.flush()
    await kept_event(db, first, stage, "user", 1)
    (record,) = [r for r in await records_of(db, first) if (r.payload or {}).get("word")]
    assert record.source == "researcher"
    assert {k: record.payload[k] for k in ("topic", "column", "word")} == {
        "topic": "outcome",
        "column": "outcome",
        "word": "income",
    }
    # the same event again adds nothing
    await apply_engine_event(db, stage, kept_envelope(stage, 2))
    assert len([r for r in await records_of(db, first) if (r.payload or {}).get("word")]) == 1

    second.research_case = second.research_case | {"dataset": dataset_block(FIRST_SNAPSHOT)}
    row = await start_design(harness, db, second)
    views = await views_sent(harness, db, row, fakes)
    assert [(a.topic, a.word) for a in views.earlier_answers] == [("outcome", "income")]


async def test_positive_control_an_answer_the_pi_gave_is_not_kept_as_the_researchers(world):
    harness, db, first, _second, fakes = world
    stage = StageRun(
        research_run_id=first.id, stage_key="dataset", engine_key="dataset", status="RUNNING"
    )
    db.add(stage)
    await db.flush()
    await kept_event(db, first, stage, "pi", 1)
    assert not [r for r in await records_of(db, first) if (r.payload or {}).get("word")]
