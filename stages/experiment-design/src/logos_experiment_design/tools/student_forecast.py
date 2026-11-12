"""record_student_forecasts: the student's own forecast of each hypothesis, asked before the lock.

The student gives the probability that the verdict of a hypothesis will be ``supported``. The
question never blocks the lock: the student may skip it, and an auto run, which has no student to
answer, records the skip as an assumption and stores no forecast. Only a recorded reply of the
researcher counts; the tool takes no number from the agent. The lock keeps the student's number
next to the model's forecast, and the execution stage scores both after the verdicts."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import AskOption, Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Ask, HarnessTool, QuestionRefused, current_workspace, frame
from pydantic import BaseModel

from logos_experiment_design.tools.common import ask_researcher, refuse
from logos_experiment_design.tools.forecast import MAX_PROBABILITY, MIN_PROBABILITY
from logos_experiment_design.workspace import hypotheses_of, put

#: The tool puts the questions itself and records only a researcher's reply, so the action passes
#: the pipeline without a question of its own: a second one would ask the same thing twice.
RECORD_STUDENT_FORECASTS = ActionType(
    name="experiment_design.record_student_forecasts", group=ActionGroup.read_compute
)
KEY = "student_forecasts"
SKIP = "skip"
EVEN = "even"
EVEN_PROBABILITY = 0.5
WHY = "Only you can say what you expect. The score compares your guess with the result later."
_NUMBER = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(%?)\s*$")


class StudentForecastArgs(BaseModel):
    pass


def question_words(hid: str, statement: str) -> str:
    return frame(
        f"Before the plan is locked: how likely is it that the data will support {hid}?",
        f"The hypothesis: {statement}",
        "Type a number from 0.01 to 0.99 (or a percentage), for example 0.7 for 'probably'. "
        "Pick the first option to skip.",
        "If you skip, the plan keeps only the forecast of the model. Nothing else changes.",
        "After the results are opened, code scores your guess and the model's against the "
        "verdict. A surprise is a point to discuss, not an error.",
    )


def probability_of(text: str) -> float | None:
    """The probability a reply states, as a number or a percentage; None when the reply is not
    one or lies outside the bounds of a forecast."""
    found = _NUMBER.match(text)
    if found is None:
        return None
    value = float(found.group(1)) / (100 if found.group(2) else 1)
    return value if MIN_PROBABILITY <= value <= MAX_PROBABILITY else None


def _ask(hid: str, statement: str) -> Ask:
    return Ask(
        header="Forecast",
        text=question_words(hid, statement),
        options=(
            AskOption(
                id=SKIP,
                label="Skip: I give no forecast",
                description="The plan keeps only the forecast of the model for this hypothesis.",
            ),
            AskOption(
                id=EVEN,
                label=f"No lean either way ({EVEN_PROBABILITY})",
                description=f"Your forecast is recorded as {EVEN_PROBABILITY}.",
            ),
        ),
        recommended=SKIP,
        why=WHY,
    )


def _record(ctx: RunContext, args: StudentForecastArgs) -> dict[str, Any]:
    ws = current_workspace()
    if ws.get(KEY) is not None:
        return refuse("the student forecasts are recorded already")
    given: dict[str, float] = {}
    unread: list[str] = []
    for h in hypotheses_of(ws):
        try:
            answer = ask_researcher(
                ctx,
                f"{KEY}:{h['id']}",
                lambda ws, h=h: _ask(h["id"], h["statement"]),
                (KEY,),
                suggestion_last=False,
            )
        except QuestionRefused as exc:
            return refuse(str(exc))
        if answer.by != "researcher":
            continue
        if answer.option_id == EVEN:
            given[h["id"]] = EVEN_PROBABILITY
        elif answer.option_id != SKIP:
            if (value := probability_of(answer.text)) is None:
                unread.append(h["id"])
            else:
                given[h["id"]] = value
    put(ws, KEY, given, Actor.user)
    return {"ok": True, "recorded": sorted(given), "not_read": unread}


def student_forecast_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "record_student_forecasts",
                "Ask the researcher, for each hypothesis, how likely it is that its verdict will "
                "be supported, and record their reply. You pass no number: your own guess is "
                "never the reply. The researcher may skip. Call it once, before lock_plan; "
                "lock_plan does not wait for it.",
                StudentForecastArgs,
                _record,
                mutates=True,
            ),
            RECORD_STUDENT_FORECASTS.name,
        )
    ]
