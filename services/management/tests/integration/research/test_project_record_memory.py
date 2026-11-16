"""What a run learned and what the researcher said carry to the next run of the project: the
timing answer column by column, the margin and the rivals of an accepted plan. An answer is
offered back only on the same dataset file, and nothing computed in a plan is copied."""

import json
from datetime import UTC, datetime

from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan

from management.research.models import StageDecision, StageRun
from management.research.project_record import gate_question, record_decision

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
TIMING_QUESTION = (
    "Did each exposure come before its outcome? Could education_num have changed each of these "
    "columns?"
)


def plan_body() -> dict:
    hypothesis = {
        "id": "H1",
        "claim_key": "education|hours|>0",
        "statement": "More education goes with more hours.",
        "program": {"exposure": ["education_num"], "outcome": ["hours_per_week"]},
        "decision_rule": {
            "sesoi": 1.0,
            "sesoi_source_kind": "researcher",
            "sesoi_unit": "hours_per_week units per one unit of education_num",
        },
        "first_answer": {"estimate": MARKER, "ci_low": MARKER, "ci_high": MARKER},
        "rivals": [
            {"kind": "confounder", "columns": ["age"], "handled": False, "statement": "Age."},
            {"kind": "confounder", "columns": ["sex"], "handled": True, "statement": "Sex."},
        ],
    }
    return AnalysisPlan(id="plan", version=1, hypotheses=[hypothesis]).model_dump(
        mode="json", by_alias=True
    )


async def design_stage(harness, db, run, *, status="ACCEPTED") -> StageRun:
    stage = StageRun(
        research_run_id=run.id,
        stage_key=DESIGN,
        engine_key=DESIGN,
        status=status,
        finished_at=datetime.now(UTC),
    )
    db.add(stage)
    await db.flush()
    await publish_json(harness, db, run, stage, HANDOFF_SCHEMAS[AnalysisPlan], plan_body())
    return stage


async def timing_answer(db, run, stage, words: dict[str, str]) -> None:
    gate = {"header": "Timing", "prompt": f"Decision: {TIMING_QUESTION}\nThe data shows: ..."}
    decision = StageDecision(
        stage_run_id=stage.id,
        gate_id=f"ask-{len(words)}-{next(iter(words.values()))}",
        action="answer_gate",
        payload={"action": "answer", "option_id": "answer", "params": words} | gate_question(gate),
        actor="user",
    )
    db.add(decision)
    await db.flush()
    record_decision(db, run, stage, decision)
    await db.flush()


def test_a_gate_question_keeps_its_header_as_the_topic():
    found = gate_question({"header": "Timing", "prompt": "Decision: Could X change Y?\nmore"})
    assert found == {"topic": "timing", "question": "Could X change Y?"}
    assert gate_question({"prompt": "Decision: Lock it."}) == {"question": "Lock it."}


async def test_a_timing_answer_keeps_each_column_and_its_word(world):
    harness, db, first, _second, _ = world
    stage = await design_stage(harness, db, first)
    await timing_answer(db, first, stage, {"sex": "before", "occupation": "changed"})

    answers = [r for r in await records_of(db, first) if r.kind == "answer"]
    whole = next(r for r in answers if "column" not in r.payload)
    # the answer is no longer reduced to the option it chose
    assert "sex=before" in whole.payload["text"] and "occupation=changed" in whole.payload["text"]
    by_column = {r.payload["column"]: r for r in answers if "column" in r.payload}
    assert {c: r.payload["word"] for c, r in by_column.items()} == {
        "sex": "before",
        "occupation": "changed",
    }
    assert all(r.source == "researcher" and r.payload["topic"] == "timing" for r in answers)
    assert by_column["sex"].snapshot_sha256 == FIRST_SNAPSHOT


async def test_an_accepted_plan_leaves_its_rivals_and_margin_and_no_number_it_computed(world):
    harness, db, first, second, fakes = world
    await design_stage(harness, db, first)
    await design_stage(harness, db, first, status="COMPLETED")  # never accepted: not read

    row = await start_design(harness, db, second)
    views = await views_sent(harness, db, row, fakes)

    rivals = [r for r in await records_of(db, first) if r.kind == "rival"]
    assert sorted((r.payload["columns"][0], r.payload["status"]) for r in rivals) == [
        ("age", "open"),
        ("sex", "handled"),
    ]
    assert {(r.topic, r.status, r.pair) for r in views.rivals} == {
        ("confounder", "open", "education_num|hours_per_week"),
        ("confounder", "handled", "education_num|hours_per_week"),
    }
    assert "[open] confounder (age) against education_num|hours_per_week" in views.brief
    margin = next(r for r in await records_of(db, first) if r.payload.get("topic") == "margin")
    assert margin.payload["word"] == "1" and margin.source == "researcher"
    assert margin.claim_key == "education|hours|>0"
    # positive control: the plan the records came from holds the computed estimate
    assert str(MARKER) in json.dumps(plan_body())
    assert str(MARKER) not in json.dumps([r.payload for r in await records_of(db)], default=str)
    assert str(MARKER) not in views.model_dump_json(by_alias=True)


async def test_an_earlier_answer_is_offered_on_the_same_file_with_its_change(world):
    harness, db, first, second, fakes = world
    second.research_case = second.research_case | {"dataset": dataset_block(FIRST_SNAPSHOT)}
    stage = await design_stage(harness, db, first)
    await timing_answer(db, first, stage, {"occupation": "before"})
    await timing_answer(db, first, stage, {"occupation": "changed", "sex": "before"})

    row = await start_design(harness, db, second)
    views = await views_sent(harness, db, row, fakes)

    offered = {(a.topic, a.column): a for a in views.earlier_answers}
    assert offered[("timing", "occupation")].word == "changed"
    assert offered[("timing", "occupation")].earlier_words == ["before"]
    assert offered[("timing", "occupation")].question == TIMING_QUESTION
    assert offered[("timing", "sex")].earlier_words == []
    assert offered[("margin", "education_num|hours_per_week")].word == "1"
    assert "timing of occupation: changed" in views.brief and "before that: before" in views.brief


async def test_positive_control_an_answer_on_another_file_is_never_offered(world):
    """The same records as above, but the second run reads another file: nothing is offered."""
    harness, db, first, second, fakes = world  # second is on SECOND_SNAPSHOT
    stage = await design_stage(harness, db, first)
    await timing_answer(db, first, stage, {"occupation": "before"})

    row = await start_design(harness, db, second)
    views = await views_sent(harness, db, row, fakes)

    assert views.earlier_answers == []
    assert "Earlier answers of the researcher" not in views.brief
    # a rival is an idea about the question, not a result on rows: it still carries
    assert any(r.status == "open" for r in views.rivals)


async def test_a_run_is_not_offered_its_own_answers(world):
    harness, db, first, _second, fakes = world
    stage = await design_stage(harness, db, first)
    await timing_answer(db, first, stage, {"occupation": "before"})
    from management.research.project_artifact import build_project_views  # noqa: PLC0415

    views = await build_project_views(db, harness.app.state, first)
    assert views is None or (views.earlier_answers == [] and views.rivals == [])
