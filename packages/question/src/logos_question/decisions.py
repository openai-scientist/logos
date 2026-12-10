"""Capture decisions and non-final interactions on the record being written.

Call these inside the writer's record operation, after checking sources and user input. The
writer supplies the authenticated actor and, for an agent call, its stable runtime identity.
The core supplies the phase and recommendation metadata; it never interprets legacy reason.
"""

from __future__ import annotations

from typing import Any, Literal

from logos_data.record import StudyRecord
from logos_question.objects import Decision, DecisionOption, QuestionInteraction
from logos_question.phases import current_phase


def _captured[T: Decision | QuestionInteraction](
    record: StudyRecord, kind: type[T], call_key: str | None, state: str | None = None
) -> T | None:
    if call_key is None:
        return None
    for item in record.items(kind):
        if (
            isinstance(item, kind)
            and item.call_key == call_key
            and (state is None or (isinstance(item, QuestionInteraction) and item.state == state))
        ):
            return item
    return None


def _prompt_fields(record: StudyRecord, fields: dict[str, Any]) -> dict[str, Any]:
    options = [DecisionOption.model_validate(o) for o in fields.get("options", [])]
    recommended = [o.label for o in options if o.recommended]
    return {
        **fields,
        "phase": current_phase(record),
        "options": options,
        "recommended": recommended[0] if len(recommended) == 1 else None,
    }


def _link_prompt(record: StudyRecord, fields: dict[str, Any]) -> None:
    prompt = _captured(record, QuestionInteraction, fields.get("call_key"), "asked")
    if prompt is not None:
        fields["based_on"] = list(dict.fromkeys([*fields.get("based_on", []), prompt.id]))


def record_decision(record: StudyRecord, **fields: Any) -> Decision:
    """Append a final response, or return the response already captured for this runtime call.

    ``choice`` and ``known`` keep the writer's existing policy. Only a choice of an offered
    option can count as following the recommendation; free words and delegation stay unknown.
    Direct decisions and handoff seeds may omit response metadata altogether.
    """
    if old := _captured(record, Decision, fields.get("call_key")):
        return old
    made = _prompt_fields(record, fields)
    made["followed_recommendation"] = None
    if (
        made.get("response") == "choose"
        and made["recommended"] is not None
        and made.get("choice") in [o.label for o in made["options"]]
    ):
        made["followed_recommendation"] = made["choice"] == made["recommended"]
    _link_prompt(record, made)
    decision = Decision(**made)
    record.append(decision)
    return decision


def record_interaction(
    record: StudyRecord,
    *,
    state: Literal["asked", "clarify", "defer"],
    call_key: str,
    **fields: Any,
) -> QuestionInteraction:
    """Append a prompt/clarification/deferral once per runtime call and state.

    Replaying a capture keeps the first record, including its phase at the original write.
    Different call identities retain even identical wording as separate occurrences.
    """
    if old := _captured(record, QuestionInteraction, call_key, state):
        return old
    made = _prompt_fields(record, {**fields, "call_key": call_key})
    if state != "asked":
        _link_prompt(record, made)
    interaction = QuestionInteraction(
        **{**made, "state": state, "response": None if state == "asked" else state}
    )
    record.append(interaction)
    return interaction
