"""ask_researcher: a question the agent puts from its own uncertainty, in its own words.

Code builds a question when it knows one is owed (a commitment, a zero, a timing). A decision that
only the researcher can take and that no code question asks used to be a gap the agent could only
note. With ``ask_researcher`` the agent states the decision it is about to make, the question in the
run's language, the answers it derives from its analysis (each with what it would do) or no answers
at all (an open question), why it cannot decide alone, and the records it rests on.

Code checks what must hold whatever the agent thinks: every number in the words is in a record the
agent names (S1: the agent produces no result); the words are in the run's language; the stage has
a question left (``ask_limit``); the same question was not answered already; and the decision is not
a commitment (lock, unseal, accepting a claim: those are asked by code, S4). The words then go to
the gate as written, with no model between the agent and the researcher. The answer is recorded as
the researcher's with what they typed, or as not theirs when nobody answered, and the agent acts on
it with its tools: the answer itself changes nothing.

The tool is offered only when the run's ``outcome_tasks`` setting is on, to a stage that has no
tool of that name of its own."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping
from typing import Any

from logos_contract.actions import ActionGroup, ActionType, Presence
from pydantic import BaseModel, Field

from ..agent import Tool
from ..ask_text import agent_text_problems, citable_ids, show_marks
from ..context import Answer, AskOption, RunContext
from .contract import Actor, Workspace
from .loop import HarnessTool, current_workspace
from .permissions import policy_for
from .questions import HEADER_MAX, Ask, Question, QuestionRefused, ask_question
from .rules import HarnessRule, accepted, describe, observation, violations

TOOL = "ask_researcher"
#: The workspace object that keeps the questions the agent put, with each answer: a list of dicts.
AGENT_QUESTIONS = "agent_questions"
#: The id of the answer "I do not know", which code adds when the agent's options leave room.
DONT_KNOW = "dont_know"
_DONT_KNOW_LABEL = "I don't know"
_DONT_KNOW_DOES = "The study goes on without this answer and states the gap."
#: The answer code adds to a question the agent leaves open, beside "I do not know".
LEAVE_TO_AGENT = "leave_to_agent"
LEFT_TO_AGENT_NOTE = (
    "the researcher left this to you: decide with your tools and record the decision as your "
    "own, with its reason"
)
_LEAVE_LABEL = "Leave it to the agent to decide with its tools"
_LEAVE_DOES = "The agent decides with its tools and says in its finish note what it chose."
#: The actions whose decision is the researcher's commitment: code asks them, never the agent.
COMMITMENTS = frozenset({ActionGroup.pinned, ActionGroup.acceptance, ActionGroup.unseal})
_SPACE = re.compile(r"\s+")


def enabled(ws: Workspace) -> bool:
    """Whether this run lets the agent put its own questions (the stage's ``outcome_tasks``)."""
    return bool(getattr(getattr(ws.ctx, "settings", None), "outcome_tasks", False))


class OptionArgs(BaseModel):
    id: str = Field(min_length=1, max_length=40, description="A short id, never 'other'.")
    label: str = Field(min_length=1, description="The answer as the researcher reads it.")
    does: str = Field(min_length=10, description="What you would do if the researcher picks it.")


class AskResearcherArgs(BaseModel):
    decision: str = Field(
        min_length=10, description="The decision you are about to make and cannot make alone."
    )
    question: str = Field(
        min_length=10,
        description="The question to the researcher, written in the language of the run.",
    )
    header: str = Field(description=f"A topic label of at most {HEADER_MAX} characters.")
    options: list[OptionArgs] = Field(
        default_factory=list,
        description="Two or three answers you derived from the analysis, each with what you would "
        "do; none asks an open question the researcher answers in their own words.",
    )
    recommended: str = Field(
        "", description="The id of the answer you would pick; empty shows no suggestion."
    )
    why_researcher: str = Field(
        min_length=10, description="Why no tool or record can settle it and you cannot decide."
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="The objects of the workspace the question rests on; every number you write "
        "must be in one of them.",
    )
    dont_know_label: str = Field(
        "", description="The words of the answer 'I don't know', in the language of the run."
    )
    affects_tool: str = Field(
        "", description="The tool whose call this answer informs, when one is."
    )


class _Put:
    """A call of the tool with what its checks read."""

    def __init__(
        self,
        ws: Workspace,
        ctx: RunContext,
        args: AskResearcherArgs,
        limit: int,
        tools: Collection[str],
        committing: Collection[str],
        hidden: Collection[str],
    ) -> None:
        self.ws, self.ctx, self.args, self.limit = ws, ctx, args, limit
        self.tools, self.committing, self.hidden = tools, committing, hidden

    @property
    def held(self) -> list[str]:
        out = []
        for name in self.args.evidence:
            value = self.ws.get(name)
            out.append(json.dumps(value, ensure_ascii=False, default=str))
        return out


def _words(args: AskResearcherArgs) -> list[str]:
    return [
        args.header,
        args.question,
        args.decision,
        args.why_researcher,
        args.dont_know_label,
        *(f"{o.label} {o.does}" for o in args.options),
    ]


def _refs(p: _Put) -> str | None:
    bad = [n for n in p.args.evidence if n in p.hidden or p.ws.get(n) is None]
    return (
        f"these records are not readable objects of the workspace: {', '.join(bad)}"
        if bad
        else None
    )


def _grounded(p: _Put) -> str | None:
    found = agent_text_problems(
        _words(p.args),
        p.held,
        language=getattr(p.ctx, "language", None),
        cite_ids=citable_ids(p.ws),
    )
    return "; ".join(found) if found else None


def _shape(p: _Put) -> str | None:
    n = len(p.args.options)
    if n == 1 or n > 3:
        return f"{n} options: give two or three, or none for an open question"
    ids = [o.id for o in p.args.options]
    if len(set(ids)) != len(ids) or {"other", DONT_KNOW, LEAVE_TO_AGENT} & set(ids):
        return "the ids of the options are distinct and none is 'other', 'dont_know' or " + (
            "'leave_to_agent' (code adds those)"
        )
    if p.args.recommended and p.args.recommended not in ids:
        return "the recommended id is not one of the options"
    return None


def _room(p: _Put) -> str | None:
    put = [e for e in p.ws.get(AGENT_QUESTIONS) or [] if e.get("status") != "refused"]
    return (
        f"the questions of this stage are spent ({len(put)} put)" if len(put) >= p.limit else None
    )


def _norm(text: str) -> str:
    return _SPACE.sub(" ", text).strip().casefold()


def _once(p: _Put) -> str | None:
    for e in p.ws.get(AGENT_QUESTIONS) or []:
        if _norm(e["question"]) == _norm(p.args.question) and e.get("answer") is not None:
            return (
                f"this question was answered already: {json.dumps(e['answer'], ensure_ascii=False)}"
            )
    return None


def _not_commitment(p: _Put) -> str | None:
    name = p.args.affects_tool
    if not name:
        return None
    if name not in p.tools:
        return f"{name!r} is not a tool of this stage"
    if name in p.committing:
        return f"{name!r} is a commitment the researcher makes: code asks it, you do not"
    return None


RULES = [
    HarnessRule(
        "The records you name are objects of the workspace.", _refs, "name existing objects"
    ),
    HarnessRule(
        "Every number in your words is in a record you name, the words fit a gate and are in "
        "the language of the run.",
        _grounded,
        "say it in words, name the record that holds the number, or write in the run's language",
    ),
    HarnessRule(
        "You give two or three options, or none; the one you recommend is among them.",
        _shape,
        "fix the options",
    ),
    HarnessRule(
        "The stage has a question left (the setting ask_limit).",
        _room,
        "decide with your tools and say in your finish note what the researcher should decide",
    ),
    HarnessRule(
        "A question already answered is not asked again.",
        _once,
        "use the answer it gave",
    ),
    HarnessRule(
        "The decision is not a commitment: lock, unseal and accepting a claim are asked by code.",
        _not_commitment,
        "ask about the analysis, not about the commitment",
    ),
]


def _ask_of(args: AskResearcherArgs) -> Ask:
    own = [
        AskOption(id=o.id, label=o.label.strip(), description=o.does.strip()) for o in args.options
    ]
    unknown = AskOption(
        id=DONT_KNOW,
        label=args.dont_know_label.strip() or _DONT_KNOW_LABEL,
        description=_DONT_KNOW_DOES,
    )
    open_question = not own
    if open_question:
        # an open question still needs two answers; the researcher types theirs under 'other'
        own = [
            AskOption(id=LEAVE_TO_AGENT, label=_LEAVE_LABEL, description=_LEAVE_DOES),
        ]
    if args.recommended:
        own.sort(key=lambda o: o.id != args.recommended)
    options = tuple(own if len(own) == 3 else [*own, unknown])
    return Ask(
        header=args.header.strip(),
        text=show_marks(args.question.strip()),
        options=options,
        recommended=args.recommended or options[0].id,
        why=args.why_researcher.strip(),
        sealed=not args.recommended,
        open=open_question,
        as_written=True,
    )


def _entry(args: AskResearcherArgs) -> dict[str, Any]:
    return {
        "decision": args.decision.strip(),
        "question": args.question.strip(),
        "options": [o.model_dump() for o in args.options],
        "evidence": list(args.evidence),
        "affects_tool": args.affects_tool or None,
        "why": args.why_researcher.strip(),
    }


def _record(ws: Workspace, entry: dict[str, Any], answer: Answer | None) -> None:
    held = list(ws.get(AGENT_QUESTIONS) or [])
    by_researcher = answer is not None and answer.by == "researcher"
    ws.put(
        AGENT_QUESTIONS,
        [*held, entry],
        Actor.user if by_researcher else Actor.code,
        **({"answer": answer} if by_researcher else {}),
    )


def _run(
    ctx: RunContext,
    args: AskResearcherArgs,
    tools: Collection[str],
    committing: Collection[str],
    hidden: Collection[str],
) -> dict[str, Any]:
    ws = current_workspace()
    limit = int(getattr(ctx.settings, "ask_limit", 3))
    if found := violations(RULES, _Put(ws, ctx, args, limit, tools, committing, hidden)):
        return observation(found)
    entry = _entry(args)
    if policy_for(ctx.request).presence is Presence.away:
        _record(ws, {**entry, "answer": None, "by": None, "status": "researcher_away"}, None)
        return accepted(
            status="researcher_away",
            note="nobody answered: decide with your tools and say in your finish note what the "
            "researcher should decide",
        )
    key = f"{AGENT_QUESTIONS}:{len(ws.get(AGENT_QUESTIONS) or []) + 1}"
    question = Question(key, lambda _: _ask_of(args), _kept, counted=True)
    try:
        said = ask_question(ctx, question)
    except QuestionRefused as exc:
        return {"error": str(exc)}
    except Exception as exc:  # the step's own limit on counted asks
        if type(exc).__name__ != "AskLimitReached":
            raise
        return {"error": str(exc)}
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
        said,
    )
    return accepted(
        answer=answer,
        by=said.by,
        note=(
            LEFT_TO_AGENT_NOTE
            if by_researcher and said.option_id == LEAVE_TO_AGENT
            else "the researcher's answer: act on it with your tools"
            if by_researcher
            else "nobody answered and the run applied your suggestion; it is not the "
            "researcher's answer"
        ),
    )


def _kept(ws: Workspace, answer: Answer) -> None:
    """The tool reads the answer it gets back and writes it itself."""


def question_tool(
    tools: Collection[str],
    actions: Mapping[str, ActionType],
    action: str,
    hidden: Collection[str] = (),
    committing: Collection[str] = (),
) -> HarnessTool:
    """The tool for a stage whose tools are named ``tools``; ``committing`` names those that
    commit the researcher."""

    def run(ctx: RunContext, args: AskResearcherArgs) -> dict[str, Any]:
        return _run(ctx, args, tools, committing, hidden)

    return HarnessTool(
        Tool(
            TOOL,
            describe(
                "Put a question to the researcher when you cannot decide alone and a wrong guess "
                "would change the study. Write the decision you are about to make, the question in "
                "the language of the run, the answers you derived from the analysis with what you "
                "would do for each (or none, for an open question), why you cannot decide, and the "
                "records it rests on. The words reach the researcher as you wrote them. The "
                "answer comes back as theirs, with what they typed; it changes nothing by itself.",
                RULES,
            ),
            AskResearcherArgs,
            run,
            memo=False,
            mutates=True,
        ),
        action,
        when=enabled,
    )


__all__ = [
    "AGENT_QUESTIONS",
    "COMMITMENTS",
    "TOOL",
    "AskResearcherArgs",
    "enabled",
    "question_tool",
]
