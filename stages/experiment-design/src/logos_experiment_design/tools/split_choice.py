"""choose_split: the researcher decides what the split does once the data have been looked at, or
the confirmation part is too small to test the claim.

It is asked when the researcher said they looked at the data, or when the measured power of the
confirmation part is under 0.5. Three options, the suggestion first: use every row with no
confirmation part and call every result exploratory, keep the split and state its power as a limit,
or collect more data first. Only the researcher's recorded reply counts.

Every row is chosen only before a confirmation row has been read or the plan is locked: the choice
gives up a confirmation, and it must never follow one. After either, code refuses it."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import AskOption, Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    Ask,
    HarnessTool,
    QuestionRefused,
    Workspace,
    current_workspace,
    frame,
)
from logos_engine.harness.questions import owed as asks_only_owed
from pydantic import BaseModel

from logos_experiment_design.plan import current_diagnosis, label_reason
from logos_experiment_design.tools.common import decide_or_ask, refuse
from logos_experiment_design.tools.diagnosis import settle_label
from logos_experiment_design.workspace import (
    ALL_ROWS,
    SPLIT_CHOICE,
    mapping,
    prior_knowledge_of,
    put,
    release_log,
    split_of,
)

#: The tool puts the question itself, so the action passes the pipeline without one of its own.
CHOOSE_SPLIT = ActionType(name="experiment_design.choose_split", group=ActionGroup.read_compute)
KEY = SPLIT_CHOICE
#: The options: every row with no confirmation part, keep the split, collect more data first.
EVERY_ROW, KEEP_SPLIT, MORE_DATA = "all_rows", "split_anyway", "collect_more"
#: The power under which the question is asked whether or not the researcher looked at the data.
POWER_FLOOR = 0.5


class SplitArgs(BaseModel):
    pass


def confirmation_power(ws: Workspace) -> float | None:
    """The lowest power the diagnoses measured for the confirmation part, or None when none was."""
    found = [
        entry["power"]["value"]
        for hid, entry in mapping(ws, "diagnosis").items()
        if not entry.get("light") and current_diagnosis(ws, hid) is not None
    ]
    return min(found) if found else None


def why_asked(ws: Workspace) -> list[str]:
    """What makes the question due: ``prior`` (the researcher looked at the data) and ``power``
    (the confirmation part detects the smallest effect that matters under half the time)."""
    power = confirmation_power(ws)
    return [
        *(["prior"] if prior_knowledge_of(ws)["status"] == "recorded" else []),
        *(["power"] if power is not None and power < POWER_FLOOR else []),
    ]


def split_question_due(ws: Workspace) -> bool:
    """Whether the researcher must answer the split question before the lock: the table has a
    split, the plan is not locked, and the researcher looked at the data or the power is low."""
    return (
        str(split_of(ws).get("kind") or "none") != "none"
        and ws.get("lock") is None
        and bool(why_asked(ws))
    )


def confirmation_read(ws: Workspace) -> str:
    """Why every row can no longer be chosen: a release read the confirmation part, or the plan is
    locked. Empty while neither holds (S2: the choice never follows a confirmation row)."""
    if ws.get("lock") is not None:
        return "the plan is locked, so its split is fixed; reopen the lock first"
    for entry in release_log(ws):
        rows = (entry.get("args") or {}).get("rows")
        if "confirmation" in ((rows or {}).get("parts") or []):
            return "a release already read the confirmation part"
    return ""


def _power_words(power: float | None) -> str:
    return "not measured yet" if power is None else f"{power:.2f}"


def _ask(ws: Workspace) -> Ask:
    asked = why_asked(ws)
    power = confirmation_power(ws)
    recommended = EVERY_ROW if "prior" in asked else KEEP_SPLIT
    reasons = []
    if "prior" in asked:
        reasons.append("you said you looked at this data")
    if "power" in asked and power is not None:
        reasons.append(
            f"the confirmation part detects the smallest effect that matters {power:.0%} of "
            "the time"
        )
    options = (
        AskOption(
            id=EVERY_ROW,
            label="No confirmation part: use every row, and call every result exploratory",
            description="Every result states what these rows show and is no test of a claim. "
            "No claim reads supported.",
        ),
        AskOption(
            id=KEEP_SPLIT,
            label="Keep the split, and state the power as a limit",
            description=f"The plan states that the confirmation part has a power of "
            f"{_power_words(power)}, so a test may miss a real effect.",
        ),
        AskOption(
            id=MORE_DATA,
            label="Collect more data first",
            description="The stage stops here and waits for you. Send a new version of the "
            "file to start again.",
        ),
    )
    return Ask(
        header="Split",
        text=frame(
            "What should the split do before the plan is locked?",
            f"The measured power of the confirmation part is {_power_words(power)}; "
            + "; ".join(reasons)
            + ".",
            "The first option is the suggested one: when you looked at the data, a part set aside "
            "to test a claim cannot test it after you have seen the outcome; otherwise keep the "
            "split.",
            "Another option changes what the result may claim, as each option says.",
            "A result is a test only when the rows that test it were not used to choose it.",
        ),
        # the suggested option comes first
        options=tuple(sorted(options, key=lambda o: o.id != recommended)),
        recommended=recommended,
        why="Only you decide how much the data can be asked to prove.",
    )


def _every_row(ws: Workspace) -> None:
    """Every program reads every row and every hypothesis is exploratory."""
    programs = {hid: {**program, "rows": "all"} for hid, program in mapping(ws, "programs").items()}
    put(ws, "programs", programs, Actor.code)
    robustness = {}
    for hid, entry in mapping(ws, "robustness").items():
        forks = [
            {**fork, "program": {**fork["program"], "rows": "all"}} if fork.get("program") else fork
            for fork in entry.get("forks") or []
        ]
        robustness[hid] = {**entry, "forks": forks} if entry.get("forks") else entry
    put(ws, "robustness", robustness, Actor.code)
    rules = mapping(ws, "decision_rules")
    for hid, rule in rules.items():
        if rule.get("label") != "exploratory":
            held = {**rule, "label": "exploratory"}
            rules = {**rules, hid: {**held, "label_reason": label_reason(ws, hid, held)}}
    put(ws, "decision_rules", rules, Actor.code)


def _decided_why(ws: Workspace) -> str:
    """The reason the agent states when it decides the split: what made the question due, plainly,
    and how the researcher reverses it."""
    asked = why_asked(ws)
    power = confirmation_power(ws)
    facts = []
    if "prior" in asked:
        facts.append("you said you looked at this data before the plan")
    if "power" in asked:
        facts.append(f"the confirmation part has a power of {_power_words(power)}, under 0.5")
    return (
        "The agent chose the suggested split because "
        + " and ".join(facts)
        + ". The plan states it as a limit. To change it, type the split you want at the lock "
        "note: every row as exploratory, the split kept, or collect more data first."
    )


def _store(
    ws: Workspace, option: str, power: float | None, actor: Actor = Actor.user
) -> dict[str, Any]:
    kind = ALL_ROWS if option == EVERY_ROW else str(split_of(ws).get("kind") or "none")
    choice: dict[str, Any] = {"kind": kind, "option": option, "power": power}
    if actor is Actor.agent:
        choice["by"] = "agent"
    if option == EVERY_ROW:
        choice["limit"] = (
            "the researcher chose to use every row with no confirmation part, so no result is a "
            "test of a claim"
        )
    elif option == KEEP_SPLIT and power is not None and power < POWER_FLOOR:
        choice["limit"] = (
            f"the researcher kept the split although the confirmation part has a power of "
            f"{power:.2f}, so a test may miss a real effect"
        )
    put(ws, KEY, choice, actor)
    if option == EVERY_ROW:
        _every_row(ws)
    # the choice is a limit of the label of every claim: settle the label of a diagnosed one
    for hid, entry in mapping(ws, "diagnosis").items():
        if not entry.get("light") and current_diagnosis(ws, hid) is not None:
            settle_label(ws, hid, entry)
    return {"ok": True, "option": option, "kind": kind}


def _record(ctx: RunContext, args: SplitArgs) -> dict[str, Any]:
    ws = current_workspace()
    if ws.get(KEY) is not None:
        return refuse("the split choice is recorded already")
    if str(split_of(ws).get("kind") or "none") == "none":
        return refuse("the table has no split, so there is nothing to choose")
    if not why_asked(ws):
        return refuse(
            "the question is asked when the researcher said they looked at the data or when the "
            "measured power of the confirmation part is under 0.5; neither holds, so the split "
            "stands (the power is measured by design_diagnosis)"
        )
    if reason := confirmation_read(ws):
        return refuse(f"{reason}; every row can be chosen only before that")
    try:
        answer = decide_or_ask(ctx, KEY, _ask, (KEY,), why=_decided_why(ws))
    except QuestionRefused as exc:
        return refuse(str(exc))
    # a light run decides it: the agent takes the suggested option, and the choice is stored as
    # code's with the same limits; the researcher overrules it at the lock
    by_agent = answer.by != "researcher" and asks_only_owed(ctx)
    if answer.by != "researcher" and not by_agent:
        return refuse("no researcher answered the question, so the split stands unchanged")
    if answer.option_id not in (EVERY_ROW, KEEP_SPLIT, MORE_DATA):
        return refuse("the answer was none of the three options, so the split stands unchanged")
    if answer.option_id == EVERY_ROW and (reason := confirmation_read(ws)):
        return refuse(f"{reason}; every row can be chosen only before that")
    return _store(
        ws, answer.option_id, confirmation_power(ws), Actor.agent if by_agent else Actor.user
    )


def split_choice_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "choose_split",
                "Ask the researcher what the split does, when they looked at the data or the "
                "measured power of the confirmation part is under 0.5: use every row with no "
                "confirmation part, keep the split with its power stated as a limit, or collect "
                "more data first. You pass no text; your own guess is never the answer. Call it "
                "before lock_plan; code refuses it once a confirmation row was read or the plan "
                "is locked.",
                SplitArgs,
                _record,
                mutates=True,
            ),
            CHOOSE_SPLIT.name,
        )
    ]
