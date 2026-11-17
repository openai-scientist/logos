"""ask_researcher and keep_design: a question in the agent's own words, and a record of an
alternative the agent weighed and did not take.

The fixed questions (timing, margin, comparison) ask what code knows to ask. A decision that only
the researcher can take and no tool asks (who counts as a working adult, whether a coarse level
code may stand for the exposure) had no way to reach them: the agent could only give up. With
ask_researcher it writes the decision, the options and what each changes, and why only the
researcher can answer. Code adds what the released rows show (labels and counts from a release,
never a number the agent typed), checks the question against the frame of every question, puts it
through the gate and the permission policy, and counts it against the questions an agent may ask
in a step. The answer is recorded as the researcher's, or as not theirs when nobody answered; the
agent acts on it with its tools, and the lock question shows the question and the answer.

keep_design records "considered, kept, because": the part of a hypothesis's design the agent
weighed, the alternative it weighed, and why it kept the part as code built it. A choice the agent
made already carries its reason; a choice it did not make was lost. The lock question shows it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType, Presence
from logos_engine import AskOption, Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    Ask,
    HarnessTool,
    QuestionRefused,
    Workspace,
    current_workspace,
)
from logos_engine.harness.permissions import policy_for
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from logos_engine.spec import EngineBaseSettings
from pydantic import BaseModel, Field

from logos_experiment_design.tools.common import ask_researcher, refuse, unknown_hypothesis
from logos_experiment_design.workbench import state as workbench
from logos_experiment_design.workspace import put, shown_levels

#: The questions the agent put in its own words, each with the answer: a list of dicts.
OWN_QUESTIONS = "own_questions"
#: The parts of a design the agent weighed and kept as code built them: a list of dicts.
CONSIDERED = "considered_kept"
#: The questions an agent may ask in a step when the settings give none: the engine's default.
ASK_LIMIT = EngineBaseSettings.model_fields["ask_limit"].default
#: The tool puts the question itself, through the frame and the gate, so the action passes the
#: pipeline without a question of its own: a second one would ask the same thing twice.
ASK_RESEARCHER = ActionType(name="experiment_design.ask_researcher", group=ActionGroup.read_compute)
#: A record of the agent's reasoning: it changes no part of the plan.
KEEP_DESIGN = ActionType(name="experiment_design.keep_design", group=ActionGroup.read_compute)


class OwnOption(BaseModel):
    id: str = Field(min_length=1, max_length=40, description="A short id, never 'other'.")
    label: str = Field(min_length=1, description="The answer as the researcher reads it.")
    changes: str = Field(
        min_length=10, description="What picking it changes in the design or the claim."
    )


class OwnQuestionArgs(BaseModel):
    header: str = Field(description="A topic label of at most twelve characters.")
    decision: str = Field(
        min_length=20, description="The decision, as one plain question to the researcher."
    )
    why_researcher: str = Field(
        min_length=20,
        description="Why only the researcher can answer it and no tool or object of the plan can.",
    )
    options: list[OwnOption] = Field(description="Two or three answers; the run adds one to type.")
    recommended: str = Field(description="The id of the option you would pick; it is shown first.")
    released: list[str] = Field(
        default_factory=list,
        description="Columns whose released levels and counts code shows with the question; read "
        "each with show_levels first.",
    )
    hypothesis_id: str | None = Field(None, description="The hypothesis it is about, if one.")


@dataclass(frozen=True)
class _Asked:
    ws: Workspace
    args: OwnQuestionArgs
    limit: int


def _words(args: OwnQuestionArgs) -> list[str]:
    return [
        args.header,
        args.decision,
        args.why_researcher,
        *[part for o in args.options for part in (o.label, o.changes)],
    ]


def _on(subject: Any) -> str | None:
    return None if workbench.on(subject.ws) else "the run is not a workbench run"


def _no_digit(subject: _Asked) -> str | None:
    if any(c.isdigit() for text in _words(subject.args) for c in text):
        return "your words hold a digit"
    return None


def _released(subject: _Asked) -> str | None:
    missing = [c for c in subject.args.released if shown_levels(subject.ws, c) is None]
    return f"no release shows the levels of {', '.join(missing)}" if missing else None


def _room(subject: _Asked) -> str | None:
    put_already = len(subject.ws.get(OWN_QUESTIONS) or [])
    if put_already >= subject.limit:
        return f"the questions of your own this stage allows are spent ({put_already} put)"
    return None


def _known(subject: Any) -> str | None:
    hid = subject.args.hypothesis_id
    return unknown_hypothesis(subject.ws, hid) if hid else None


WORKBENCH = ToolRule(
    "The run is a workbench run.", _on, "the fixed questions of the stage ask the researcher"
)
KNOWN = ToolRule(
    "A hypothesis it names is one of the set.", _known, "take the id from the hypotheses listed"
)
NO_DIGIT = ToolRule(
    "Your words hold no digit: every number the question shows comes from code.",
    _no_digit,
    "say it in words, and name in released the columns whose counts the researcher should see",
)
RELEASED = ToolRule(
    "Each column in released has a release that shows its levels.",
    _released,
    "call show_levels with the column first",
)
ROOM = ToolRule(
    "The stage has a question of your own left (the setting ask_limit).",
    _room,
    "decide with your tools, record what you weighed with keep_design, and say in the lock "
    "explanation what the researcher should decide",
)
ASK_RULES = [WORKBENCH, KNOWN, NO_DIGIT, RELEASED, ROOM]


def _shown(ws: Workspace, columns: list[str]) -> list[str]:
    """What the released rows show of each column: its labels with their counts, from a release."""
    lines = []
    for column in columns:
        levels = (shown_levels(ws, column) or {}).get("levels") or []
        said = ", ".join(
            f"{lv['label']} {lv['count']}" if lv.get("count") is not None else str(lv["label"])
            for lv in levels
        )
        lines.append(f"- {column}: {said}")
    return ["What the released rows show (rows outside the sealed confirmation part):", *lines]


def own_ask(ws: Workspace, args: OwnQuestionArgs) -> Ask:
    """The question as the researcher sees it: the decision, what the released rows show, and why
    only they can answer. The suggestion comes first."""
    options = sorted(args.options, key=lambda o: o.id != args.recommended)
    text = "\n".join(
        [
            args.decision.strip(),
            *(_shown(ws, args.released) if args.released else []),
            f"Why only you can answer: {args.why_researcher.strip()}",
        ]
    )
    return Ask(
        header=args.header.strip(),
        text=text,
        options=tuple(
            AskOption(id=o.id, label=o.label, description=o.changes.strip()) for o in options
        ),
        recommended=args.recommended,
        why=args.why_researcher.strip(),
    )


def _record(ws: Workspace, entry: dict[str, Any], by_researcher: bool) -> None:
    held = list(ws.get(OWN_QUESTIONS) or [])
    put(ws, OWN_QUESTIONS, [*held, entry], Actor.user if by_researcher else Actor.code)


def _ask(ctx: RunContext, args: OwnQuestionArgs) -> dict[str, Any]:
    ws = current_workspace()
    limit = int(getattr(ctx.settings, "ask_limit", ASK_LIMIT))
    if found := violations(ASK_RULES, _Asked(ws, args, limit)):
        return observation(found)
    entry: dict[str, Any] = {
        "header": args.header.strip(),
        "decision": args.decision.strip(),
        "hypothesis_id": args.hypothesis_id,
        "options": [o.model_dump() for o in args.options],
    }
    if policy_for(ctx.request).presence is Presence.away:
        # nobody is there to answer: the agent decides with its tools and the plan says so
        _record(ws, {**entry, "answer": None, "by": None, "status": "researcher_away"}, False)
        return accepted(
            status="researcher_away",
            note="nobody answered: decide with your tools and say in the lock explanation what "
            "the researcher should decide",
        )
    key = f"{OWN_QUESTIONS}:{len(ws.get(OWN_QUESTIONS) or []) + 1}"
    try:
        said = ask_researcher(ctx, key, lambda ws: own_ask(ws, args), counted=True)
    except QuestionRefused as exc:
        return refuse(str(exc))
    by_researcher = said.by == "researcher"
    answer = {"option_id": said.option_id, "label": said.label, "text": said.text.strip()}
    _record(
        ws,
        {
            **entry,
            "answer": answer,
            "by": said.by,
            "status": "answered" if by_researcher else "not_answered",
        },
        by_researcher,
    )
    return accepted(
        answer=answer,
        by=said.by,
        note=(
            "the researcher's answer: act on it with your tools; the lock question shows the "
            "question and this answer"
            if by_researcher
            else "nobody answered and the run applied your suggestion; it is not the "
            "researcher's answer, and the lock question says so"
        ),
    )


class KeepArgs(BaseModel):
    hypothesis_id: str
    part: Literal["rows", "adjustment", "comparison", "family", "negative_control", "exposure_form"]
    considered: str = Field(min_length=10, description="The alternative you weighed, in words.")
    reason: str = Field(
        min_length=20,
        description="Why the part stays as code built it, in one plain sentence the researcher "
        "reads in the lock question. Never a reason about the size of an estimate.",
    )


@dataclass(frozen=True)
class _Kept:
    ws: Workspace
    args: KeepArgs


def _kept_digit(subject: _Kept) -> str | None:
    text = subject.args.considered + subject.args.reason
    return "your words hold a digit" if any(c.isdigit() for c in text) else None


KEEP_RULES = [
    WORKBENCH,
    KNOWN,
    ToolRule(
        "Your words hold no digit: every number of the plan comes from code.",
        _kept_digit,
        "say it in words",
    ),
]


def _keep(ctx: RunContext, args: KeepArgs) -> dict[str, Any]:
    ws = current_workspace()
    if found := violations(KEEP_RULES, _Kept(ws, args)):
        return observation(found)
    entry = {
        "hypothesis_id": args.hypothesis_id,
        "part": args.part,
        "considered": args.considered.strip(),
        "reason": args.reason.strip(),
    }
    # one record per part of a hypothesis: weighing it again replaces the earlier one
    held = [
        e
        for e in ws.get(CONSIDERED) or []
        if (e["hypothesis_id"], e["part"]) != (args.hypothesis_id, args.part)
    ]
    put(ws, CONSIDERED, [*held, entry], Actor.agent)
    return accepted(
        recorded=entry,
        note="the lock question shows what you weighed and why you kept the part; it changes "
        "nothing of the plan",
    )


def own_question_lines(ws: Workspace) -> list[str]:
    """The questions the agent put in its own words, each with its answer, for the lock question."""
    lines = []
    for e in ws.get(OWN_QUESTIONS) or []:
        about = f"{e['hypothesis_id']} " if e.get("hypothesis_id") else ""
        if e["status"] == "answered":
            typed = f" ({e['answer']['text']})" if e["answer"]["text"] else ""
            said = f"you answered: {e['answer']['label']}{typed}"
        elif e["status"] == "researcher_away":
            said = "not asked, because you were away; the agent decided"
        else:
            said = f"nobody answered; the run applied the agent's suggestion {e['answer']['label']}"
        lines.append(f"{about}{e['header']}: {e['decision']} {said[0].upper()}{said[1:]}.")
    return ["Questions the agent asked in its own words:", *lines] if lines else []


def considered_lines(ws: Workspace) -> list[str]:
    """What the agent weighed and kept as code built it, for the lock question."""
    lines = [
        f"{e['hypothesis_id']} {e['part'].replace('_', ' ')}: considered {e['considered']}; kept "
        f"as code built it, because {e['reason']}"
        for e in ws.get(CONSIDERED) or []
    ]
    return ["Weighed and kept as code built it:", *lines] if lines else []


def own_question_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "ask_researcher",
                describe(
                    "Put a question of your own to the researcher, for a decision that is theirs "
                    "and that no other tool asks. Write the decision, two or three options with "
                    "what each changes, the one you would pick, and why only the researcher can "
                    "answer; name the columns whose released counts they should see. Code checks "
                    "the question, adds those counts and asks it; the answer comes back and the "
                    "lock question shows both. A stage has few such questions: ask what changes "
                    "the design.",
                    ASK_RULES,
                ),
                OwnQuestionArgs,
                _ask,
                memo=False,
                mutates=True,
            ),
            ASK_RESEARCHER.name,
        ),
        HarnessTool(
            Tool(
                "keep_design",
                describe(
                    "Record that you weighed another choice for one part of a hypothesis's "
                    "design and kept the part as code built it: what you considered and why you "
                    "kept it. It changes nothing of the plan; the lock question shows it beside "
                    "the choices you made.",
                    KEEP_RULES,
                ),
                KeepArgs,
                _keep,
                memo=False,
                mutates=True,
            ),
            KEEP_DESIGN.name,
        ),
    ]
