import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from logos_contract.artifacts import PROJECT_VIEWS, KeptAnswer, ProjectRequest
from logos_contract.handoff_decisions import (
    ADJUSTMENT_SET,
    COLUMN_MEANING,
    COLUMN_TIME,
    QUESTION_COLUMN,
    Decision,
)

from management.research import project_record

pytestmark = pytest.mark.unit


def _run(snapshot="a" * 64):
    return SimpleNamespace(
        id=uuid4(),
        project_id=uuid4(),
        created_by_user_id=uuid4(),
        dataset_version_id=None,
        research_case={"dataset": {"snapshot_sha256": snapshot}},
    )


def _decision(
    *,
    kind=COLUMN_MEANING,
    subject="age",
    by="researcher",
    status="confirmed",
    evidence_refs=None,
    reason="the researcher stated this",
    value=None,
    stage="dataset",
):
    return Decision(
        id="decision-1",
        kind=kind,
        subject=subject,
        by=by,
        status=status,
        value=value,
        stage=stage,
        at="2026-12-05T00:00:00Z",
        evidence_refs=evidence_refs or [],
        reason=reason,
    )


def test_project_record_helpers_keep_payloads_bounded_and_extract_input_pins():
    run = _run()
    record = project_record._record(
        run,
        "note",
        {"text": "kept", "estimate": None},
        source="model",
        observed_at=datetime(2026, 12, 5),
    )
    assert record.project_id == run.project_id
    assert record.payload == {"text": "kept"}
    assert record.observed_at.tzinfo == UTC
    assert project_record.snapshot_of(run) == "a" * 64
    assert project_record.snapshot_of(SimpleNamespace(research_case={})) is None
    assert project_record._rows_of("confirmation:split:abc") == ("confirmation", "abc")
    assert project_record._rows_of(None) == ("other", None)
    assert project_record._words(["a", 2, "b"]) == ["a", "b"]
    assert project_record._words("not a list") == []
    assert project_record._texts(
        {"assumptions": [{"question": "Q?", "default": "yes", "reason": "because"}, "bad"]}
    ) == ["Q? Assumed: yes. because"]

    stage = SimpleNamespace(
        config_snapshot={
            "inputs": {
                "artifacts": [
                    {"artifact_id": "one", "schema": "dataset.profile/v1", "sha256": "A" * 64},
                    {"artifact_id": "view", "schema": PROJECT_VIEWS, "sha256": "B" * 64},
                    {"artifact_id": 3, "schema": "bad", "sha256": "C" * 64},
                ]
            }
        }
    )
    assert project_record.input_pins(stage) == [
        {"artifact_id": "one", "schema_id": "dataset.profile/v1", "sha256": "a" * 64}
    ]


def test_gate_and_plan_words_are_structured_without_copying_numbers():
    long_prompt = "Decision: " + "word " * 80
    question = project_record.gate_question(
        {
            "data": {"entry_ids": ["2", "1"], "lock_id": "lock"},
            "action": "accept",
            "header": " Timing ",
            "prompt": long_prompt,
        }
    )
    assert question == {
        "shown_entry_ids": ["1", "2"],
        "shown_lock_id": "lock",
        "gate_action": "accept",
        "topic": "timing",
    } | {"question": question["question"]}
    assert len(question["question"]) < 200
    assert question["question"].startswith("word word")
    assert question["question"].endswith("word...")
    assert project_record.gate_question(None) == {}
    assert project_record._words_of({"x": " yes ", "empty": " ", "number": 2}) == {"x": "yes"}
    assert project_record._words_of(None) == {}
    assert (
        project_record._pair({"program": {"exposure": ["age", "sex"], "outcome": ["score"]}})
        == "age+sex|score"
    )
    assert project_record._pair({"program": {"exposure": [], "outcome": ["score"]}}) is None
    assert project_record._margin_line("H1", {"sesoi": 2.5, "sesoi_unit": "points"}) == (
        "H1: the smallest effect that matters is 2.5 (points), as the researcher stated it"
    )


def test_decision_records_preserve_gate_words_and_make_one_timing_record_per_column():
    captured = []
    db = SimpleNamespace(add=captured.append)
    run = _run()
    stage = SimpleNamespace(id=uuid4(), stage_key="experiment_design")
    decision = SimpleNamespace(
        id=None,
        action="answer_gate",
        actor="user",
        reason="Researcher chose the timing",
        decided_at=datetime(2026, 12, 5, tzinfo=UTC),
        payload={
            "question": "Was age recorded before exposure?",
            "text": "yes",
            "topic": "timing",
            "params": {"age": " Before ", "sex": "concurrent"},
        },
    )
    project_record.record_decision(db, run, stage, decision)
    assert len(captured) == 3
    assert captured[0].kind == "answer"
    assert "age=Before" in captured[0].payload["text"]
    assert {row.payload["column"] for row in captured[1:]} == {"age", "sex"}
    assert {row.payload["word"] for row in captured[1:]} == {"before", "concurrent"}
    assert all(row.source == "researcher" for row in captured)


def test_note_and_premise_rules_require_known_references_and_researcher_confirmation():
    assert project_record.note_refusal("No numbers here", [], []) is None
    assert "digit" in project_record.note_refusal("The result is 2", [], [])
    assert "do not exist" in project_record.note_refusal("See {{record:missing}}", [], [])

    confirmed = _decision()
    assert project_record.settles(confirmed)
    assert not project_record.settles(_decision(by="agent", status="standing"))
    assert not project_record.settles(_decision(evidence_refs=["carried:earlier-run:record-1"]))
    time_order = _decision(kind=COLUMN_TIME, subject="age")
    assert project_record.settles(time_order)
    assert (
        project_record.settles(
            time_order,
            {
                "decisions": [
                    {
                        "kind": "question_column",
                        "subject": "exposure:x",
                        "by": "researcher",
                        "status": "confirmed",
                    }
                ]
            },
        )
        is True
    )
    covariate = _decision(
        kind=QUESTION_COLUMN,
        subject="covariate:age",
        by="agent",
        status="standing",
        value="a covariate",
    )
    raw = {
        "decisions": [
            {
                "kind": QUESTION_COLUMN,
                "subject": "exposure:x",
                "by": "researcher",
                "status": "confirmed",
            },
            {
                "kind": QUESTION_COLUMN,
                "subject": "outcome:y",
                "by": "researcher",
                "status": "confirmed",
            },
        ]
    }
    assert project_record.settles(covariate, raw)
    code_added = _decision(
        kind=ADJUSTMENT_SET,
        subject="H1:+code",
        by="code",
        status="standing",
        value=["age"],
    )
    assert project_record.settles(
        code_added,
        {
            "decisions": [
                {"kind": ADJUSTMENT_SET, "subject": "H1", "by": "researcher", "status": "confirmed"}
            ]
        },
    )
    assert project_record.exposures_of(
        {
            "orders": {"age": [["treatment"]]},
            "hypotheses": [
                {"id": "H1", "program": {"exposure": ["treatment"]}, "exposure": ["treatment"]}
            ],
            "question_map": [{"kind": "exposure", "column": "treatment"}],
        },
        _decision(kind=COLUMN_TIME, subject="age", stage="dataset"),
    ) == [["treatment"]]


def test_request_and_object_records_are_deduplicated_by_the_db_boundary():
    captured = []

    class Db:
        async def scalar(self, _query):
            return None

        def add(self, value):
            captured.append(value)

        async def flush(self):
            return None

    db = Db()
    run = _run()
    stage = SimpleNamespace(id=uuid4(), stage_key="hypothesis", config_snapshot={"inputs": {}})
    request = ProjectRequest(to="researcher", kind="question", reasons=["Need a decision"])
    assert asyncio.run(project_record.record_request(db, run, stage, request))
    artifact = SimpleNamespace(
        id=uuid4(),
        schema_id="hypothesis.hypotheses/v2",
        sha256="D" * 64,
        created_at=datetime.now(UTC),
    )
    assert asyncio.run(project_record.record_object_pin(db, run, stage, artifact))
    assert [item.kind for item in captured] == ["request", "object"]
    assert captured[0].payload["request_state"] == "open"
    assert captured[1].payload["sha256"] == "d" * 64


def test_send_back_words_and_stage_records_preserve_failure_and_gap_details():
    decision = SimpleNamespace(
        action="send_back",
        payload={
            "note": "Repair the input",
            "findings": [{"severity": "blocking", "issue": "The input is stale"}],
        },
    )
    assert project_record._sent_back_words(decision) == (
        "Repair the input\nblocking: The input is stale"
    )
    assert project_record._sent_back_words(None) is None
    assert project_record._sent_back_words(SimpleNamespace(action="accept", payload={})) is None

    captured = []

    class Db:
        async def scalar(self, _query):
            return None

        async def get(self, _model, _key):
            return None

        def add(self, value):
            captured.append(value)

    run = _run()
    stage = SimpleNamespace(
        id=uuid4(),
        status="FAILED",
        stage_key="execution",
        engine_key="execution",
        failure={"message": "The stage could not finish"},
        config_snapshot={},
        finished_at=datetime(2026, 12, 5, tzinfo=UTC),
        updated_at=datetime(2026, 12, 5, tzinfo=UTC),
    )
    asyncio.run(project_record.record_stage_end(Db(), run, stage))
    assert captured[0].kind == "stage_outcome"
    assert captured[0].payload == {
        "stage_key": "execution",
        "engine_key": "execution",
        "status": "FAILED",
        "gaps": [],
        "text": "The stage could not finish",
    }


def test_researcher_kept_answers_and_premises_are_written_once():
    captured = []

    class Db:
        def __init__(self, values):
            self.values = list(values)

        async def scalar(self, _query):
            return self.values.pop(0)

        def add(self, value):
            captured.append(value)

        async def flush(self):
            return None

    run = _run()
    stage = SimpleNamespace(id=uuid4(), stage_key="dataset")
    researcher = SimpleNamespace(
        actor="user", action="answer_gate", id="decision-id", decided_at=datetime.now(UTC)
    )
    kept = KeptAnswer(topic="timing", column="age", word="before", question="When?")
    assert asyncio.run(project_record.record_kept_answer(Db([researcher, None]), run, stage, kept))
    assert captured[-1].payload["word"] == "before"
    assert not asyncio.run(
        project_record.record_kept_answer(Db([SimpleNamespace(actor="pi")]), run, stage, kept)
    )

    db = Db([None, None])
    assert asyncio.run(
        project_record.record_premise(
            db,
            run,
            _decision(),
            stage_run_id=stage.id,
            question="What does age mean?",
            observed_at=datetime.now(UTC),
        )
    )
    assert captured[-1].kind == "premise"
    assert not asyncio.run(
        project_record.record_premise(
            Db([None]),
            run,
            _decision(kind=COLUMN_TIME),
            stage_run_id=stage.id,
            question=None,
            observed_at=None,
        )
    )
