"""The question contract every Workspace's agent asks by: code decides whether a question may be
put to the researcher; the agent only words it.

A question states what must be decided (``question``), what the agent already knows and the
records it knows it from (``context``), why the researcher and not the agent must decide
(``explanation``), and the valid choices, each with its consequence (``options``). The
recommended option is what the agent would decide from the goal and the evidence. An
optional ``detail`` explains the question in plain words to someone new to it.

Its ``kind`` says who answers:

- ``self_answerable``: the agent can find it itself. Refused, with where to look.
- ``method``: how to do something. The agent chooses (the recommended option) and the researcher
  is told and may change it later. Nobody waits.
- ``fact``: only the data's source knows it. Options, one recommended, an answer kept as given
  (an independent critic may check it against the documents).
- ``value``: a goal or a value. Options, one recommended, each with its consequence.

A Workspace gives its own ``sources`` (where its agent looks things up); the rules are the same
everywhere."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

KINDS = ("self_answerable", "method", "fact", "value")
#: The longest ``detail``: a plain explanation, not a document.
DETAIL_MAX = 1500
#: A label that asks the researcher to type: only "Other" is that way, never a listed option.
OWN_WORDS = re.compile(
    r"my own words|"
    r"i('ll| will) (state|type|write|say)|something else|^\s*other\s*$",
    re.IGNORECASE,
)


class Evidence(BaseModel):
    """One reason, as the researcher reads it: ``says`` in their words; ``source`` where it comes
    from in two to four words ("counted in the table", "your own words"); ``ref`` the id of the
    record that gives it, empty only for the researcher's own words."""

    says: str
    source: str
    ref: str = ""


class Context(BaseModel):
    """What the agent saw, the records it saw it in, and why it recommends what it does."""

    seen: str
    refs: list[str]
    evidence: list[Evidence] = []
    #: what could still make the recommendation wrong
    unsure: str = ""


class PictureItem(BaseModel):
    """One bar or one range: its label in the researcher's words, and its number."""

    label: str
    value: float
    #: the two ends of a range
    low: float | None = None
    high: float | None = None
    #: the one the question is about
    stands_out: bool = False


class Picture(BaseModel):
    """What the researcher sees beside the words, drawn by the interface. ``bars`` compares
    amounts; ``range`` sets an estimate and its interval beside ``mark``, the number that matters
    to them (their threshold, or zero). ``source``: the id of the run or finding that gave the
    numbers."""

    form: Literal["bars", "range"]
    title: str
    source: str
    unit: str = ""
    items: list[PictureItem] = Field(min_length=1)
    mark: float | None = None
    mark_label: str = ""


#: How the researcher answers: tap one option; tap several; yes or no; or an amount, whose options
#: are likely values and whose card takes another number.
Pick = Literal["one", "several", "yes_no", "amount"]

#: How a question is made easy, the same in every Workspace: added to each ``ask_researcher``.
EASY = """

The card shows why beside the options, and that is what a newcomer decides on.
``context.evidence``: one to three reasons for the option you recommend (for an amount: why you
ask them), each one short sentence on their own data or their own words, with its record.
``context.unsure``: the one thing that could make you wrong, never left out when there is one.
``picture``: draw what the question rests on whenever a run or finding holds it: bars of how
many rows sit where, with ``stands_out`` on the group in question; with no numbers to show,
leave it out and just ask. The question is one sentence, ``context.seen`` at most two; two or
three options that truly differ, each consequence one short sentence on what happens next and
what it costs them. An everyday example goes in ``detail``, which opens only on
request. They tap, they do not type. ``pick`` fits the card to the question: ``yes_no`` to check
what you understood (two options), ``one`` to choose a way, ``several`` when more than one may
hold (recommend each you would take), ``amount`` for a number only they know (likely values as
options, none recommended: it is not yours to say). For how to clean or read the data, show the
data themselves, never what each option would do to the result: a cleaning chosen by its result
proves nothing."""


def refusal(code: str, message: str, **more: Any) -> str:
    """A refusal the agent reads: its ``code`` and what to do instead, as JSON."""
    return json.dumps({"code": code, "message": message, **more}, ensure_ascii=False)


def _text(value: Any) -> str:
    return str(value or "").strip()


def question_problem(arguments: dict[str, Any], *, sources: Sequence[str] = ()) -> str | None:
    """Why a question is not fit to ask (a JSON refusal with its ``code``), or None. Every
    question needs its text, its context and its explanation; a ``self_answerable`` one is sent
    back with where to look (``sources``); a ``value`` or ``fact`` one needs options, each with
    its consequence, one of them recommended and none of them a request to type (only "Other" is
    that way, and the card adds it); a ``method`` one needs the option chosen (the recommended
    one). A ``detail`` longer than ``DETAIL_MAX`` is refused."""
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
    if len(_text(arguments.get("detail"))) > DETAIL_MAX:
        return refusal(
            "detail_too_long",
            f"keep detail under {DETAIL_MAX} characters: what is asked, why it matters, what each "
            "option changes",
        )
    options = [o for o in arguments.get("options") or [] if isinstance(o, dict)]
    recommended = [o for o in options if o.get("recommended")]
    pick = arguments.get("pick") or "one"
    fits = {"several": len(recommended) >= 1, "amount": True}.get(pick, len(recommended) == 1)
    if kind in ("value", "fact") and (
        len(options) < 2
        or not fits
        or not all(
            _text(o.get("label")) and (pick == "amount" or _text(o.get("consequence")))
            for o in options
        )
    ):
        return refusal(
            "needs_options",
            "a question needs two or more specific options, each with its consequence, and "
            "exactly one recommended (pick several: one or more; pick amount: none needed): the "
            "researcher chooses, never types",
        )
    if kind in ("value", "fact") and any(
        OWN_WORDS.search(_text(o.get("label"))) for o in recommended
    ):
        return refusal(
            "recommended_is_typing",
            "the recommended option is a specific answer, not a request to type: the card "
            "already offers Other for the researcher's own words",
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
