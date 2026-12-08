"""ask_researcher: a question the Engineer puts from its own uncertainty, in its own words.

Code asks the questions it owes (the unseal, a claim, the findings to confirm); a decision that only
the researcher can take and that no such question covers would otherwise be a gap the agent can only
note. The agent states the question in the run language, the answers it derived (each with what it
would do) or none, and the records it rests on. Code checks that every number is in a record it
names (S1) and that the words are in the run language, then puts the words to the researcher as
written. The answer comes back as theirs, or as not theirs when nobody answered, and changes
nothing by itself."""

from __future__ import annotations

import json
from typing import Any

from logos_engine import AskOption, Tool
from logos_engine.ask_text import agent_text_problems, show_marks
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace
from pydantic import BaseModel, Field

from logos_execution.tools.common import refuse
from logos_execution.tools.look import evidence_view
from logos_execution.workspace import listing, put

KEY = "agent_questions"
DONT_KNOW = "dont_know"
_HEADER_MAX = 12


class OptionArgs(BaseModel):
    id: str = Field(min_length=1, max_length=40, description="A short id, never 'other'.")
    label: str = Field(min_length=1, description="The answer as the researcher reads it.")
    does: str = Field(min_length=10, description="What you would do if the researcher picks it.")


class AskArgs(BaseModel):
    question: str = Field(
        min_length=10, description="The question to the researcher, in the language of the run."
    )
    header: str = Field(max_length=_HEADER_MAX, description="A topic label of at most 12 letters.")
    options: list[OptionArgs] = Field(
        default_factory=list,
        max_length=3,
        description="Up to three answers you derived from the analysis, each with what you would "
        "do; none asks an open question the researcher answers in their own words.",
    )
    why_researcher: str = Field(
        min_length=10, description="Why no tool or record can settle it and you cannot decide."
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="Readable workspace objects or exploration node IDs that ground the question.",
    )
    dont_know_label: str = Field(
        "", description="The words of 'I don't know', in the run language."
    )


def _problems(ws: Workspace, args: AskArgs) -> list[str]:
    ids = [o.id for o in args.options]
    found = []
    if {"other", DONT_KNOW, "leave_to_agent"} & set(ids) or len(set(ids)) != len(ids):
        found.append(
            "the ids of the options are distinct and none is 'other', 'dont_know' or "
            "'leave_to_agent' (code adds those)"
        )
    evidence = {name: evidence_view(ws, name) for name in dict.fromkeys(args.evidence)}
    if unreadable := [name for name, value in evidence.items() if value is None]:
        found.append(f"these records are not readable evidence: {', '.join(unreadable)}")
    held = [json.dumps(value, ensure_ascii=False, default=str) for value in evidence.values()]
    words = [
        args.header,
        args.question,
        args.why_researcher,
        args.dont_know_label,
        *(f"{o.label} {o.does}" for o in args.options),
    ]
    found += agent_text_problems(words, held, language=ws.ctx.language)
    return found


def _plain(value: Any) -> bool:
    return isinstance(value, str | int | float | bool) or (
        isinstance(value, list) and all(isinstance(x, str) for x in value)
    )


def ask_context(ws: Workspace) -> dict[str, Any]:
    """What an answer to a question the researcher types at a gate may read besides the question:
    every hypothesis of the locked plan with the facts it states (its id, statement, method and
    design columns), not only the one asked."""
    plan = ws.get("plan") or {}
    return {
        "hypotheses": [
            {k: v for k, v in h.items() if v not in (None, "", []) and _plain(v)}
            for h in plan.get("hypotheses") or []
        ]
    }


def ask_researcher_tool(ws: Workspace) -> Tool[Any]:
    def run(ctx: RunContext, args: AskArgs) -> dict[str, Any]:
        if problems := _problems(ws, args):
            return refuse("; ".join(problems))
        own = [
            AskOption(id=o.id, label=o.label.strip(), description=o.does.strip())
            for o in args.options
        ]
        unknown = AskOption(
            id=DONT_KNOW,
            label=args.dont_know_label.strip() or "I don't know",
            description="The study goes on without this answer and states the gap.",
        )
        if not own:
            # an open question still needs two answers; the researcher types theirs under 'other'
            own = [
                AskOption(
                    id="leave_to_agent",
                    label="Leave it to the agent to decide with its tools",
                    description="The agent decides with its tools and says in finish what it did.",
                )
            ]
        options = own if len(own) == 3 else [*own, unknown]
        # the agent asks because it cannot decide, so no answer is shown as recommended and the
        # researcher's pick does not lean on its guess; without an answer the fact stays open
        kept_open = DONT_KNOW if any(o.id == DONT_KNOW for o in options) else options[0].id
        try:
            answer = ctx.ask(
                show_marks(args.question.strip()),
                options,
                kept_open,
                args.why_researcher.strip(),
                sealed=True,
                header=args.header.strip(),
                as_written=True,
                action="execution.ask_researcher",
            )
        except Exception as error:  # noqa: BLE001
            if type(error).__name__ != "AskLimitReached":
                raise
            return refuse(f"{error}; decide with your tools and say in finish what is open")
        said = {"option_id": answer.option_id, "label": answer.label, "text": answer.text.strip()}
        entry = {
            "question": args.question.strip(),
            "why": args.why_researcher.strip(),
            "evidence": args.evidence,
            **said,
        }
        by_researcher = answer.by == "researcher"
        put(
            ws,
            KEY,
            [*listing(ws, KEY), {**entry, "by": answer.by}],
            Actor.user if by_researcher else Actor.code,
            **({"answer": answer} if by_researcher else {}),
        )
        return {
            "answer": said,
            "by": answer.by,
            "note": (
                "the researcher left this to you: decide with your tools and record the decision "
                "as your own, with its reason"
            )
            if by_researcher and answer.option_id == "leave_to_agent"
            else "the researcher's answer: act on it with your tools"
            if by_researcher
            else "no researcher answer is recorded. The suggested option is an agent assumption. "
            "Keep the fact open unless other evidence settles it.",
        }

    return Tool(
        "ask_researcher",
        "Put a question to the researcher when you cannot decide alone and a wrong guess would "
        "change the study. Write the question in the language of the run, the answers you derived "
        "with what you would do for each (or none, for an open question), why you cannot decide "
        "and the records it rests on. The words reach the researcher as you wrote them; the answer "
        "comes back as theirs and changes nothing by itself. The unseal, the choice of findings "
        "and a claim are asked by their own tools, never here.",
        AskArgs,
        run,
        memo=False,
        mutates=True,
    )
