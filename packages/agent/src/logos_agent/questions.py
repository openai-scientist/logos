"""The question contract every Workspace's agent asks by: code decides whether a question may be
put to the researcher; the agent only words it.

A question states what must be decided (``question``), what the agent already knows and the
records it knows it from (``context``), why the researcher and not the agent must decide
(``explanation``), what applies if the researcher hands the decision to the system
(``safe_default``), and the valid choices, each with its consequence (``options``).

Its ``kind`` says who answers:

- ``self_answerable``: the agent can find it itself. Refused, with where to look.
- ``method``: how to do something. The agent chooses (the recommended option) and the researcher
  is told and may change it later. Nobody waits.
- ``fact``: only the data's source knows it. Options, one recommended, an answer kept as given
  (an independent critic may check it against the documents).
- ``value``: a goal or a value. Options, one recommended, each with its consequence.

A Workspace gives its own ``sources`` (where its agent looks things up) and the items a question
may ``settle`` when handed to the system; the rules are the same everywhere."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

KINDS = ("self_answerable", "method", "fact", "value")
#: How a question that settles items closes them when the researcher hands it to the system.
DECISIONS = ("approve", "reject")
#: A label that asks the researcher to type: only "Other" is that way, never a listed option.
OWN_WORDS = re.compile(
    r"tôi sẽ (nêu|nói|viết|gõ|tự)|tự (nêu|nhập|gõ|viết)|my own words|"
    r"i('ll| will) (state|type|write|say)|something else|^\s*(other|khác)\s*$",
    re.IGNORECASE,
)


class Context(BaseModel):
    """What the agent saw, and the records it saw it in."""

    seen: str
    refs: list[str]


def refusal(code: str, message: str, **more: Any) -> str:
    """A refusal the agent reads: its ``code`` and what to do instead, as JSON."""
    return json.dumps({"code": code, "message": message, **more}, ensure_ascii=False)


def _text(value: Any) -> str:
    return str(value or "").strip()


def question_problem(
    arguments: dict[str, Any], *, sources: Sequence[str] = (), settles: Sequence[str] = ()
) -> str | None:
    """Why a question is not fit to ask (a JSON refusal with its ``code``), or None. Every
    question needs its text, its context and its explanation; a ``self_answerable`` one is sent
    back with where to look (``sources``); a ``value`` or ``fact`` one needs options, each with
    its consequence, one of them recommended and none of them a request to type (only "Other" is
    that way, and the card adds it); a ``method`` one needs the option chosen (the recommended
    one). A question that settles items (one of ``settles``) needs a safe default that closes
    each one (``default_decision``), never "do nothing"."""
    kind = arguments.get("kind")
    if not _text(arguments.get("question")):
        return refusal("missing_question", "a question needs its text")
    if kind not in KINDS:
        return refusal("unknown_kind", "kind is self_answerable, method, fact or value")
    if kind == "self_answerable":
        return refusal(
            "find_it_yourself",
            "you can find this yourself: look it up, then settle it with its evidence",
            sources=list(sources),
        )
    context = arguments.get("context")
    seen = context.get("seen") if isinstance(context, dict) else context
    if not _text(seen):
        return refusal("missing_context", "say what you saw that leads to the question")
    if not _text(arguments.get("explanation")):
        return refusal("missing_explanation", "say why the researcher, not you, must decide")
    if not _text(arguments.get("safe_default")):
        return refusal("missing_safe_default", "say what applies if the system decides")
    options = [o for o in arguments.get("options") or [] if isinstance(o, dict)]
    recommended = [o for o in options if o.get("recommended")]
    if kind in ("value", "fact") and (
        len(options) < 2
        or len(recommended) != 1
        or not all(_text(o.get("label")) and _text(o.get("consequence")) for o in options)
    ):
        return refusal(
            "needs_options",
            "a question needs two or more specific options, each with its consequence, and "
            "exactly one recommended: the researcher chooses, never types",
        )
    if kind in ("value", "fact") and OWN_WORDS.search(_text(recommended[0].get("label"))):
        return refusal(
            "recommended_is_typing",
            "the recommended option is a specific answer, not a request to type: the card "
            "already offers Other for the researcher's own words",
        )
    settled = [x for x in arguments.get("settles") or [] if x]
    if settled and (
        not set(settled) <= set(settles) or arguments.get("default_decision") not in DECISIONS
    ):
        return refusal(
            "safe_default_must_close",
            "a question that settles items needs default_decision approve or reject: handing "
            "it to the system closes every item, none stays proposed",
        )
    if kind == "method" and not (
        len(recommended) == 1 and _text(recommended[0].get("consequence"))
    ):
        return refusal(
            "method_needs_choice",
            "a method you choose is the one recommended option, with its consequence",
        )
    return None


def waits(arguments: dict[str, Any]) -> bool:
    """A method the agent chose does not wait: the researcher is told and may change it."""
    return arguments.get("kind") != "method"
