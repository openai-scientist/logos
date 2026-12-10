"""Phase trails report recorded proposals and actions without rewriting history."""

import json

from logos_data.record import MemoryRecord
from logos_question import decisions, phases
from logos_question.objects import Decision, Question, QuestionInteraction, QuestionPhaseSummary


def _row(record: MemoryRecord, key: str):
    return next(row for row in phases.progress(record, None) if row["key"] == key)


def test_all_nine_phases_have_finite_json_trails_without_recursion():
    record = MemoryRecord()
    rows = phases.progress(record, None)
    assert len(rows) == 9
    assert {row["key"] for row in rows} == {key for key, _ in phases.PHASES}
    for row in rows:
        trail = row["output"]["trail"]
        assert trail["proposed"] == []
        assert trail["user_did"] == []
        assert "trail" not in trail["output"]
        assert {key: val for key, val in row["output"].items() if key != "trail"} == trail["output"]
    assert len(json.dumps(rows)) < 100_000


def test_asked_is_a_proposal_and_nonfinal_responses_are_recorded_actions():
    record = MemoryRecord()
    phases.change_phase(record, None, "question", by="person", summary="frame left")
    asked = decisions.record_interaction(
        record, state="asked", call_key="call-1", stop="gap", subject="x", by="agent:question",
        asked="Which gap?", sources=["gap:missing"],
        options=[{"label": "A", "consequence": "Does A", "recommended": True}],
        explanation="A matches", safe_default="A",
    )
    trail = _row(record, "question")["output"]["trail"]
    assert trail["proposed"][-1]["id"] == asked.id
    assert trail["proposed"][-1]["sources"][0]["missing"] is True
    assert not any(action["id"] == asked.id for action in trail["user_did"])
    clarified = decisions.record_interaction(
        record, state="clarify", call_key="call-1", stop="gap", subject="x", by="person",
        text="What is A?", own_reason="Need detail",
    )
    deferred = decisions.record_interaction(
        record, state="defer", call_key="call-1", stop="gap", subject="x", by="person",
        text="Later",
    )
    decided = decisions.record_decision(
        record, stop="gap", subject="x", choice="A", by="person", call_key="call-1",
        response="choose", asked="Which gap?", sources=["gap:missing"], own_reason="Fit",
    )
    trail = _row(record, "question")["output"]["trail"]
    assert [action["id"] for action in trail["user_did"]] == [
        clarified.id, deferred.id, decided.id,
    ]
    assert [action["final"] for action in trail["user_did"]] == [False, False, True]
    assert [action["response"] for action in trail["user_did"]] == ["clarify", "defer", "choose"]
    assert trail["user_did"][-1]["data"]["sources_shown"][0]["missing"] is True
    assert len([proposal for proposal in trail["proposed"] if proposal["id"] == asked.id]) == 1


def test_recorded_phase_wins_over_stop_and_unknown_legacy_phase_is_unassigned():
    record = MemoryRecord()
    old = record.append(Decision(stop="gap", subject="old", choice="yes", by="person"))
    phases.change_phase(record, None, "question", by="person", summary="frame left")
    current = decisions.record_decision(record, stop="gap", subject="new", choice="yes",
                                        by="person", response="answer")
    assert old.id not in [x["id"] for x in _row(record, "gaps")["output"]["trail"]["user_did"]]
    assert current.id in [x["id"] for x in _row(record, "question")["output"]["trail"]["user_did"]]
    assert current.id not in [x["id"] for x in _row(record, "gaps")["output"]["trail"]["user_did"]]
    assert _row(record, "gaps")["output"]["decisions"][0]["id"] == old.id


def test_new_snapshot_contains_trail_old_snapshot_stays_exact_and_backtrack_keeps_history():
    record = MemoryRecord()
    old = record.append(QuestionPhaseSummary(
        phase="frame", text="legacy", open=[], carried=[], counts={}, output={"purpose": None},
        by="person", number=0,
    ))
    baseline = old.model_dump(mode="json")
    phases.change_phase(record, None, "question", by="person", summary="framed")
    new, _ = phases.change_phase(record, None, "literature", by="person", summary="questioned")
    assert "trail" in new.output
    assert "trail" not in new.output["trail"]["output"]
    unchanged = next(s for s in phases.summaries(record) if s.id == old.id)
    assert unchanged.model_dump(mode="json") == baseline
    phases.change_phase(record, None, "question", by="person", summary="again", reason="refine")
    assert _row(record, "question")["output"]["trail"]["user_did"]
    assert json.dumps(phases.progress(record, None))


def test_agent_phase_change_is_not_mislabeled_as_user_action():
    record = MemoryRecord()
    phases.change_phase(record, None, "question", by="agent:question", summary="moved")
    assert _row(record, "frame")["output"]["trail"]["user_did"] == []


def test_pending_interaction_alone_does_not_claim_user_action():
    record = MemoryRecord()
    record.append(QuestionInteraction(state="asked", stop="gap", subject="x", by="agent:question",
                                      call_key="pending", phase="gaps", asked="Choose?"))
    trail = _row(record, "gaps")["output"]["trail"]
    assert len(trail["proposed"]) == 1
    assert trail["user_did"] == []


def test_agent_revision_of_a_person_question_is_not_a_person_action():
    record = MemoryRecord()
    phases.change_phase(record, None, "threats", by="person", summary="enter threats")
    original = record.append(Question(
        text="What changes?", source="researcher", kind="effect", family="effect",
        ceiling="adjusted_association", proposed_by="person", sources=["purpose"],
    ))
    revised = record.append(original.model_copy(update={
        "id": "agent-threat-revision", "based_on": [original.id],
        "threats": ["Confounder"], "threat_sources": {"Confounder": ["column:age"]},
    }))
    trail = _row(record, "threats")["output"]["trail"]
    assert revised.id not in [action["id"] for action in trail["user_did"]]
    threat = next(item for item in trail["proposed"] if item["id"] == revised.id)
    assert threat["by"] is None
    assert [source["ref"] for source in threat["sources"]] == ["column:age"]


def test_out_of_stop_decision_still_resolves_its_sources_in_trail():
    record = MemoryRecord()
    decision = decisions.record_decision(record, stop="custom", subject="x", choice="yes",
                                         by="person", sources=["column:age"], response="answer")
    action = next(item for item in _row(record, "frame")["output"]["trail"]["user_did"]
                  if item["id"] == decision.id)
    assert action["data"]["sources"] == ["column:age"]
    assert action["data"]["sources_shown"][0]["missing"] is True


def test_prompt_and_answer_in_different_phases_keep_prompt_author():
    record = MemoryRecord()
    prompt = decisions.record_interaction(
        record, state="asked", call_key="cross-phase", stop="gap", subject="x",
        by="agent:question", asked="Choose a gap?",
    )
    phases.change_phase(record, None, "question", by="person", summary="move")
    answer = decisions.record_decision(
        record, stop="gap", subject="x", choice="yes", by="person",
        call_key="cross-phase", asked="Choose a gap?", response="answer",
    )
    frame = _row(record, "frame")["output"]["trail"]
    question = _row(record, "question")["output"]["trail"]
    assert any(item["id"] == prompt.id and item["by"] == "agent:question"
               for item in frame["proposed"])
    assert not any(item["id"] == answer.id for item in question["proposed"])
    assert any(item["id"] == answer.id for item in question["user_did"])
