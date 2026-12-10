"""Stored choices retain their context without turning an open interaction into an answer."""

import json

import pytest
from pydantic import ValidationError

from logos_data.record import JsonlRecord, MemoryRecord
from logos_question import decisions, ethics, phases
from logos_question.objects import (
    Decision,
    DecisionOption,
    Question,
    QuestionInteraction,
    QuestionPhaseEntered,
)

PERSON, AGENT = "person:researcher", "agent:question"
LEGACY_LINE = (
    '{"type":"Decision","object":{"id":"decision-a87e42b920c0dcaf",'
    '"version":1,"based_on":[],"stop":"gap","subject":"study",'
    '"choice":"context","reason":"Which gap matters?","known":false,'
    '"sources":["gap:old"],"by":"person:researcher"}}'
)
OPTIONS = [
    {"label": "context", "consequence": "study this population", "recommended": True},
    {"label": "method", "consequence": "compare methods", "recommended": False},
]


def _enter(record, phase):
    record.append(
        QuestionPhaseEntered(
            phase=phase,
            from_phase=phases.current_phase(record),
            by=PERSON,
            number=record.count(QuestionPhaseEntered),
        )
    )


def _fields(**extra):
    return {"stop": "gap", "subject": "study", "by": PERSON, **extra}


@pytest.mark.parametrize("storage", ["memory", "jsonl"])
def test_a_legacy_record_keeps_its_id_bytes_and_unknown_context(tmp_path, storage):
    if storage == "memory":
        record = MemoryRecord()
        record.lines = [LEGACY_LINE]
    else:
        record = JsonlRecord(tmp_path)
        record.path.write_bytes((LEGACY_LINE + "\n").encode())
    (loaded,) = list(record.items(Decision))
    assert loaded.id == "decision-a87e42b920c0dcaf"
    assert loaded.reason == "Which gap matters?"
    assert loaded.choice == "context" and loaded.known is False
    assert loaded.sources == ["gap:old"]
    assert loaded.phase is loaded.response is loaded.followed_recommendation is None
    assert loaded.asked == loaded.own_reason == loaded.explanation == loaded.safe_default == ""
    assert loaded.options == [] and loaded.context == {}
    assert loaded.recommended is loaded.call_key is loaded.kind is None
    assert Decision.model_validate(loaded.model_dump()).id == loaded.id
    if storage == "memory":
        assert record.lines == [LEGACY_LINE]
    else:
        assert record.path.read_bytes() == (LEGACY_LINE + "\n").encode()


def test_every_added_decision_field_is_optional_including_c_fields():
    old_fields = {
        "id", "version", "based_on", "stop", "subject", "choice", "reason", "known",
        "sources", "by",
    }
    assert all(
        not field.is_required()
        for name, field in Decision.model_fields.items()
        if name not in old_fields
    )
    assert Decision.model_fields["rejection_reasons"].default_factory is dict


@pytest.mark.parametrize("stop", ["ethics", "refine"])
def test_phase_is_read_at_each_write_even_for_the_same_stop_and_after_going_back(stop):
    record = MemoryRecord()
    _enter(record, "question")
    first = decisions.record_decision(record, **_fields(stop=stop), choice="keep")
    _enter(record, "gaps")
    second = decisions.record_decision(record, **_fields(stop=stop), choice="keep")
    _enter(record, "question")
    third = decisions.record_decision(record, **_fields(stop=stop), choice="keep")
    assert [first.phase, second.phase, third.phase] == ["question", "gaps", "question"]


def test_no_phase_event_uses_frame_and_caller_cannot_override_derived_fields():
    record = MemoryRecord()
    made = decisions.record_decision(
        record,
        **_fields(),
        choice="method",
        response="choose",
        options=OPTIONS,
        phase="handoff",
        recommended="method",
        followed_recommendation=True,
    )
    assert made.phase == "frame"
    assert made.recommended == "context"
    assert made.followed_recommendation is False


def test_answer_phase_is_the_current_phase_not_the_prompt_phase():
    record = MemoryRecord()
    _enter(record, "question")
    prompt = decisions.record_interaction(
        record, state="asked", call_key="workspace:turn:call", **_fields(by=AGENT)
    )
    _enter(record, "gaps")
    final = decisions.record_decision(
        record,
        **_fields(),
        call_key=prompt.call_key,
        choice="context",
        response="choose",
        options=OPTIONS,
    )
    assert prompt.phase == "question" and final.phase == "gaps"
    assert final.based_on == [prompt.id]
    assert prompt.by == AGENT and final.by == PERSON


def test_agent_question_and_person_reason_stay_separate_after_disk_reload(tmp_path):
    record = JsonlRecord(tmp_path)
    _enter(record, "gaps")
    details = {
        "asked": "Which gap matters?",
        "options": OPTIONS,
        "explanation": "Choose the decision this study should serve.",
        "safe_default": "context",
        "sources": ["gap:context", "card:study"],
        "kind": "value",
        "context": {"seen": "two gaps", "refs": []},
    }
    prompt = decisions.record_interaction(
        record, state="asked", call_key="workspace:turn:call", **_fields(by=AGENT), **details
    )
    clarification = decisions.record_interaction(
        record, state="clarify", call_key=prompt.call_key, text="What does method mean?",
        **_fields(), **details,
    )
    final = decisions.record_decision(
        record, **_fields(), **details, call_key=prompt.call_key,
        choice="context", response="choose", reason=details["asked"],
        own_reason="This population needs a decision.",
    )
    reloaded = JsonlRecord(tmp_path)
    assert list(reloaded.items(QuestionInteraction)) == [prompt, clarification]
    assert list(reloaded.items(Decision)) == [final]
    assert final.reason == final.asked == details["asked"]
    assert final.own_reason == "This population needs a decision."
    assert final.options == [DecisionOption(**o) for o in OPTIONS]
    assert final.sources == details["sources"] and final.context == details["context"]
    assert clarification.text == "What does method mean?"
    assert clarification.response == "clarify" and clarification.based_on == [prompt.id]


@pytest.mark.parametrize("state", ["asked", "clarify", "defer"])
def test_replay_after_reload_does_not_duplicate_or_change_the_first_capture(state):
    record = MemoryRecord()
    _enter(record, "question")
    args = _fields(call_key="workspace:turn:call", asked="Which gap matters?")
    first = decisions.record_interaction(record, state=state, **args)
    restored = MemoryRecord()
    restored.lines = list(record.lines)
    _enter(restored, "handoff")
    before = list(restored.lines)
    replay = decisions.record_interaction(restored, state=state, **args)
    assert replay == first and replay.phase == "question"
    assert restored.lines == before


def test_final_replay_keeps_its_original_phase_and_prompt_link_after_reload():
    record = MemoryRecord()
    args = _fields(call_key="workspace:turn:call", choice="context", response="answer")
    prompt = decisions.record_interaction(
        record, state="asked", **_fields(by=AGENT, call_key=args["call_key"])
    )
    first = decisions.record_decision(record, **args)
    restored = MemoryRecord()
    restored.lines = list(record.lines)
    _enter(restored, "handoff")
    before = list(restored.lines)
    assert decisions.record_decision(restored, **args) == first
    assert first.based_on == [prompt.id] and first.phase == "frame"
    assert restored.lines == before


def test_independent_calls_keep_identical_prompts_and_choices_as_separate_occurrences():
    record = MemoryRecord()
    keys = ["workspace:turn-a:call", "workspace:turn-b:call", "workspace:turn-a:other"]
    for key in keys:
        decisions.record_interaction(record, state="asked", call_key=key, **_fields(by=AGENT))
        decisions.record_decision(record, call_key=key, choice="context", **_fields())
    prompts = list(record.items(QuestionInteraction))
    final = list(record.items(Decision))
    assert len({p.id for p in prompts}) == len({d.id for d in final}) == 3
    assert [d.based_on for d in final] == [[p.id] for p in prompts]


@pytest.mark.parametrize(
    ("response", "choice", "options", "expected"),
    [
        ("choose", "context", OPTIONS, True),
        ("choose", "method", OPTIONS, False),
        ("choose", "unknown", OPTIONS, None),
        ("choose", "context", [], None),
        ("answer", "context", OPTIONS, None),
        ("delegate", "context", OPTIONS, None),
        (None, "context", OPTIONS, None),
        ("choose", "context", [{**o, "recommended": False} for o in OPTIONS], None),
        ("choose", "context", [{**o, "recommended": True} for o in OPTIONS], None),
    ],
)
def test_only_an_explicit_offered_choice_can_follow_a_single_recommendation(
    response, choice, options, expected
):
    made = decisions.record_decision(
        MemoryRecord(), **_fields(), response=response, choice=choice, options=options,
        known=response != "delegate", safe_default="context",
    )
    assert made.followed_recommendation is expected
    assert made.choice == choice and made.known is (response != "delegate")


@pytest.mark.parametrize("state", ["asked", "clarify", "defer"])
@pytest.mark.parametrize("stop", ["ethics", "refine", "sensitive", "rivals"])
def test_non_final_interactions_do_not_answer_ethics_refine_or_any_phase_gate(state, stop):
    record = MemoryRecord()
    record.append(
        Question(text="How many people work?", source="researcher", kind="describe",
                 family="describe", ceiling="describe", proposed_by=PERSON)
    )
    before = phases.progress(record, None)
    made = decisions.record_interaction(
        record, state=state, call_key="workspace:turn:call", **_fields(stop=stop, subject="purpose")
    )
    assert not isinstance(made, Decision)
    assert list(record.items(Decision)) == []
    assert ethics.answers(record) == {} and not phases.refined(record)
    after = phases.progress(record, None)
    def without_trail(rows):
        return [
            {**row, "output": {key: value for key, value in row["output"].items()
                               if key != "trail"}}
            for row in rows
        ]
    assert without_trail(after) == without_trail(before)
    trail = next(row for row in after if row["key"] == made.phase)["output"]["trail"]
    if state == "asked":
        assert any(item["id"] == made.id for item in trail["proposed"])
        assert all(item["id"] != made.id for item in trail["user_did"])
    else:
        assert any(item["id"] == made.id and item["final"] is False
                   for item in trail["user_did"])


@pytest.mark.parametrize("response", ["clarify", "defer"])
def test_non_final_responses_cannot_be_written_as_decisions(response):
    record = MemoryRecord()
    with pytest.raises(ValidationError):
        decisions.record_decision(record, **_fields(), response=response, choice="context")
    assert record.lines == []


def test_interaction_schema_rejects_inconsistent_response_and_final_choice():
    base = _fields(call_key="workspace:turn:call")
    with pytest.raises(ValidationError, match="must match its state"):
        QuestionInteraction(**base, state="asked", response="clarify")
    with pytest.raises(ValidationError):
        QuestionInteraction(**base, state="choose", response="choose", choice="context")


def test_direct_decisions_do_not_fabricate_prompt_response_or_reason():
    record = MemoryRecord()
    made = decisions.record_decision(record, **_fields(), choice="context", reason="user reason")
    assert made.asked == made.own_reason == "" and made.response is None
    assert made.reason == "user reason" and made.phase == "frame"
    assert json.loads(record.lines[0])["object"]["id"] == made.id
