"""The agent's own account of a stage, for the question at its end.

With the run's ``outcome_tasks`` on, the stage review opens with words the agent wrote: what it
did, what it is unsure of, what it recommends and why, in the run's language. Code gives it the
facts it holds (what was done and decided, what is not finished, which problems the review left
open) and checks only what must hold: every number is in the workspace (S1), the words are in the
run's language and fit the gate. Code's own limits follow the account whatever it says (S6)."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

from logos_contract.language import NAMES
from pydantic import BaseModel, Field

from ..agent import AgentLimits, Finish, run_agent
from ..ask_text import agent_text_problems, citable_ids, show_marks
from ..context import RunContext
from .contract import Workspace
from .loop import current_tools

_LOOKS = ("read_object", "contract_status")


class Account(BaseModel):
    account: str = Field(min_length=20)


def _task(facts: str, language: str, room: int) -> str:
    return (
        "The stage is ending and the researcher will read your account first. Write it yourself, "
        f"in {language}, in at most {room} characters (the gate shows no more, and code's limits "
        "follow your account): what you did, what you found, what you are unsure of, what you "
        "recommend and why. Say it as a colleague would; do not list tool names or ids. Every "
        "number must be one you read in an object of the workspace. Code lists the unfinished "
        "items and the open problems after your account, so do not repeat them; weigh the "
        "limits of the table in your words.\n"
        f"What code knows:\n{facts or '- nothing to add'}"
    )


def writer(
    ctx: RunContext, ws: Workspace, system: str, name: str
) -> Callable[[str], Awaitable[str]]:
    """The function ``ask_stage_review`` takes as ``account``: the facts and the room the gate
    leaves in, the agent's words out, or an empty text when the agent wrote none that passes."""
    rounds = 0

    async def account(facts: str, room: int) -> str:
        nonlocal rounds
        rounds += 1
        held = [json.dumps(ws.get(n), ensure_ascii=False, default=str) for n in ws.names()]
        language = getattr(ctx, "language", "en")

        def check(out: Account, trace: object) -> list[str]:
            found = agent_text_problems(
                [out.account], held, language=language, cite_ids=citable_ids(ws)
            )
            if len(out.account) > room:
                found.append(f"write at most {room} characters, not {len(out.account)}")
            return found

        result = await run_agent(
            ctx,
            f"{name}-account-{rounds}",
            role="stage",
            system=f"{system}\n\nYou now write your account of the stage for the researcher.",
            task=_task(facts, NAMES.get(language, language), room),
            tools=[t for t in current_tools() if t.name in _LOOKS],
            finish=Finish(Account, check),
            limits=AgentLimits(max_turns=6, max_tokens=max(1, int(0.05 * ctx.budget.remaining))),
        )
        return show_marks(result.output.account.strip()) if result.output else ""

    return account
