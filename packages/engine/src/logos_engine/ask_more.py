"""The agent's answer to a question the researcher typed at a gate instead of deciding.

The agent reads the ask as the researcher saw it, the background kept with it (why it matters, the
risk, what approving does) and the options, and answers in a few plain sentences in the run's
language. Code checks the answer before it is shown: every number is one the ask already holds (S1:
the agent produces no result), and it stays short. When no answer passes, the gate says so and puts
the same decision again; the question stays in the record either way.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from logos_contract.language import NAMES
from pydantic import BaseModel

from logos_engine.agent import Finish
from logos_engine.ask_text import new_numbers
from logos_engine.context import AskOption
from logos_engine.framing import RULE as OUTSIDE
from logos_engine.harness.calls import CallSpec, call
from logos_engine.harness.tool_rules import ToolRule, describe

__all__ = ["answer"]

#: The longest answer, in characters: the ask it goes into stays within its own limit.
MAX_CHARS = 380
#: What the gate says when the agent could not answer in time or within the rules.
UNANSWERED = {
    "en": "I could not answer that here; decide with what is shown, or type your own answer.",
    "vi": "Mình chưa trả lời được câu này ở đây; hãy quyết định theo nội dung đã nêu hoặc tự gõ "
    "câu trả lời.",
}


class _Reply(BaseModel):
    reply: str


class _Held:
    """What the answer is checked against: the words of the ask and the researcher's question."""

    def __init__(self, text: str, said: str) -> None:
        self.text, self.said = text, said


def _no_new_numbers(h: _Held) -> str | None:
    added = new_numbers(h.said, h.text)
    return f"the answer holds numbers that are not in the question ({added})" if added else None


def _short(h: _Held) -> str | None:
    n = len(h.said)
    return None if 0 < n <= MAX_CHARS else f"the answer has {n} characters; write 1 to {MAX_CHARS}"


_RULES = (
    ToolRule(
        "Use only the numbers that the question, its background and the researcher's words hold; "
        "state no result and no number of your own.",
        _no_new_numbers,
        "remove the number that is not in the question",
    ),
    ToolRule(
        f"Answer in at most {MAX_CHARS} characters, in two or three plain sentences.",
        _short,
        "shorten the answer",
    ),
)

_PROSE = """\
A researcher reading {name} was asked to decide something and typed a question instead. \
Answer the question in a professional, neutral tone, in plain {name}, in two or three \
sentences, then stop: the decision is asked again right after your answer.
- Use the question, its background, the options and the stage's plan and hypotheses you are \
given (the researcher may ask about a hypothesis the question does not name); if none of them say, \
say that they do not, and do not guess.
- Never decide for the researcher and never say which option to pick unless the question marks one \
as recommended.
- Explain a statistical term in a few words the first time you use it."""

_CALL = CallSpec(
    "answer_more",
    (),
    "the gate says the question could not be answered here and asks the decision again",
    timeout_s=45,
)


async def answer(
    ctx: Any, question: str, background: str, options: list[AskOption], typed: str
) -> str:
    """The reply to ``typed``, in the run's language, or the line that says none passed."""
    language = "vi" if ctx.language == "vi" else "en"
    task = {
        "question": question,
        "background": background,
        "options": [{"label": o.label, "does": o.description} for o in options],
        "student_asked": typed,
    }
    bound = getattr(ctx, "ask_context", None)
    if bound is not None and (stage := bound()):
        task["stage"] = stage
    text = json.dumps({k: v for k, v in task.items() if k != "student_asked"}, ensure_ascii=False)
    held_text = f"{text} {typed}"
    digest = hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()[:16]

    def check(said: _Reply, trace: Any) -> list[str]:
        h = _Held(held_text, said.reply.strip())
        found = ((rule, rule.check(h)) for rule in _RULES)
        return [f"{problem} ({rule.fix})" for rule, problem in found if problem]

    prose = _PROSE.format(name=NAMES["vi" if language == "vi" else "en"])
    result = await call(
        ctx,
        _CALL,
        system=f"{describe(prose, _RULES)}\n\n{OUTSIDE}",
        role="stage",
        task=task,
        finish=Finish(_Reply, check),
        repairs=2,
        key=f"ask-more:{digest}",
    )
    said = None if result is None else result.output
    return said.reply.strip() if said is not None else UNANSWERED[language]
