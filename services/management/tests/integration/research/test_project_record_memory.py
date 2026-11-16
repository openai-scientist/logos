"""What a run learned and what the researcher said carry to the next run of the project: the
timing answer column by column, the margin and the rivals of an accepted plan. An answer is
offered back only on the same dataset file, and nothing computed in a plan is copied."""

import json
from datetime import UTC, datetime

from logos_contract.artifacts import ANSWER_KEPT, KeptAnswer
from logos_contract.events import EventEnvelope
from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan

from management.research.models import StageDecision, StageRun
from management.research.orchestrator import apply_engine_event
from management.research.project_record import gate_question, record_decision

# ``world`` is the fixture of the project record tests: a finished first run and a second run
from tests.integration.research.test_project_record import (
    FIRST_SNAPSHOT,
    MARKER,
    SECOND_SNAPSHOT,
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


def plan_body(carried: str = "") -> dict:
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
    return AnalysisPlan(id="plan", version=1, hypotheses=[hypothesis]).model_dump(
        mode="json", by_alias=True
    )


async def design_stage(harness, db, run, *, status="ACCEPTED", carried="") -> StageRun:
    stage = StageRun(
        research_run_id=run.id,
        stage_key=DESIGN,
        engine_key=DESIGN,
        status=status,
        finished_at=datetime.now(UTC),
    )
    db.add(stage)
    await db.flush()
    await publish_json(harness, db, run, stage, HANDOFF_SCHEMAS[AnalysisPlan], plan_body(carried))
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


async def test_a_margin_the_plan_used_again_is_not_recorded_as_a_new_answer(world):
    """A margin taken from an earlier answer is that answer: the plan, whose value may be
    converted, does not hide it under a record of its own."""
    harness, db, first, second, fakes = world
    await design_stage(harness, db, first, carried="earlier in this run")
    await start_design(harness, db, second)
    records = await records_of(db, first)
    assert not [r for r in records if r.payload.get("topic") == "margin"]
    # positive control: the rest of the same plan is read
    assert len([r for r in records if r.kind == "rival"]) == 2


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


async def test_a_stage_run_that_starts_again_is_offered_the_answers_of_its_own_run(world):
    """A design stage run superseded after the timing answer: the next stage run of the same run
    gets the answer, said to come from this run. Its own plan's rivals are not offered back."""
    harness, db, first, _second, fakes = world
    stage = await design_stage(harness, db, first, status="SUPERSEDED")
    await timing_answer(db, first, stage, {"occupation": "before"})
    from management.research.project_artifact import build_project_views  # noqa: PLC0415

    views = await build_project_views(db, harness.app.state, first)
    (answer,) = views.earlier_answers
    assert (answer.topic, answer.column, answer.word) == ("timing", "occupation", "before")
    assert answer.run_id == str(first.id) and views.rivals == []
    assert "timing of occupation: before (earlier in this run" in views.brief


async def test_positive_control_an_answer_of_the_run_on_another_file_is_not_offered(world):
    harness, db, first, _second, fakes = world
    stage = await design_stage(harness, db, first, status="SUPERSEDED")
    await timing_answer(db, first, stage, {"occupation": "before"})  # made on FIRST_SNAPSHOT
    first.research_case = first.research_case | {"dataset": dataset_block(SECOND_SNAPSHOT)}
    await db.flush()
    from management.research.project_artifact import build_project_views  # noqa: PLC0415

    views = await build_project_views(db, harness.app.state, first)
    assert views.earlier_answers == []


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
