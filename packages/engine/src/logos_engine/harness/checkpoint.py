"""The words of a checkpoint: what the researcher decides when the run asks to approve or review an
action, in plain sentences a beginner can follow."""

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from ..ask_text import split_background, with_background

#: The defaults of the settings ``note_limit`` and ``content_limit``.
NOTE_LIMIT = 160
CONTENT_LIMIT = 300

# Keys that name the object an action works on, not something the researcher decides.
_QUIET = frozenset({"id", "object_ref"})


@dataclass(frozen=True)
class Checkpoint:
    """The four parts of a question put to the researcher, and optionally the idea behind the
    decision. Each part is plain sentences."""

    decides: str  # what is being decided
    why: str  # why it matters
    if_approved: str  # what approving does
    risk: str  # what can go wrong
    idea: str = ""  # the established idea behind the decision, with its source; optional
    otherwise: str = ""  # what follows when the researcher does not approve; optional
    header: str = ""  # a topic label of at most 12 characters; set, the question has the full frame
    yours: bool = False  # the decision is the researcher's alone: the ask carries the mark
    #: What a request about this action is "done by", as a phrase; empty: the first clause of
    #: ``decides``.
    done_by: str = ""
    #: The same frame written for another language, by language code (see ``worded``). The
    #: researcher reads the frame of the run's language directly; nothing translates it.
    said: Mapping[str, "Checkpoint"] = field(default_factory=dict, compare=False, repr=False)

    def in_language(self, language: str) -> "Checkpoint":
        """The frame as written for ``language``; this one when it has no other."""
        return self.said.get(language, self)


def worded(base: Checkpoint, **languages: Checkpoint) -> Checkpoint:
    """``base`` (English) with its frame in each of ``languages`` (``vi=Checkpoint(...)``). A
    frame in another language is written whole: decision, why, what approving does, risk, the
    topic label (``header``) and the ``done_by`` phrase, in that language."""
    return replace(base, said=dict(languages))


class _InLanguage(Mapping[str, Checkpoint]):
    """A view of ``checkpoints`` in one language. Each lookup goes through the source mapping, so
    a frame the stage picks at read time (by the round of the run) is the one shown."""

    def __init__(self, checkpoints: Mapping[str, Checkpoint], language: str) -> None:
        self._checkpoints = checkpoints
        self._language = language

    def __getitem__(self, name: str) -> Checkpoint:
        return self._checkpoints[name].in_language(self._language)

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self._checkpoints)

    def __len__(self) -> int:
        return len(self._checkpoints)


def in_language(checkpoints: Mapping[str, Checkpoint], language: str) -> Mapping[str, Checkpoint]:
    """Each action's frame as written for ``language``."""
    return _InLanguage(checkpoints, language)


def done_by_labels(checkpoints: Mapping[str, Checkpoint], language: str) -> dict[str, str]:
    """The ``done_by`` phrases of ``language``, for the catalog's ``labels`` (a request line says
    what it was done by in these words)."""
    found = in_language(checkpoints, language).values()
    return {c.done_by: c.done_by for c in found if c.done_by}


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, dict):
        return ", ".join(f"{_label(k)} {_value(v)}" for k, v in value.items() if _shown(v))
    if isinstance(value, (list, tuple)):
        return ", ".join(_value(v) for v in value if _shown(v))
    return str(value)


def _label(key: Any) -> str:
    return str(key).replace("_", " ")


def _shown(value: Any) -> bool:
    return value is not None and value != "" and value != [] and value != {}


def words(args: dict[str, Any], limit: int = CONTENT_LIMIT) -> str:
    """The arguments of a call in one short line: no field names of the code, no braces and no
    empty field."""
    parts = []
    for key, value in args.items():
        if key in _QUIET or not _shown(value):
            continue
        parts.append(f"{_label(key)}: {_value(value)}")
    line = "; ".join(parts)
    return line if len(line) <= limit else line[: limit - 3] + "..."


#: What follows a refusal when a checkpoint does not say more.
NOT_APPROVED_DEFAULT = (
    "Nothing is saved or run. Type what you want changed and the agent revises its call."
)
#: What follows when the action already ran and is shown for review: it stays unless changed.
REVIEWED_OTHERWISE = (
    "This already happened and stays as it is. To change it, send the stage back with a note "
    "at the end of the stage."
)

#: The labels of the frame, in order. Every question at a decision point carries them.
FRAME_LABELS = (
    "Decision",
    "The data shows",
    "Suggested",
    "If you choose otherwise",
    "Why it matters",
)
#: The label of the line that ends the frame of a checkpoint.
RISK_LABEL = "Risk"


def frame(decision: str, data: str, suggested: str, otherwise: str, matters: str) -> str:
    """The frame of every decision: the decision in one sentence, what the data shows (numbers
    printed by code), the suggested choice with its reason, and what follows from another choice
    when that is more than the default. Why it matters goes after the background line: the
    researcher is not shown it, the record keeps it. A part without words is left out."""
    parts = zip(
        FRAME_LABELS,
        (decision, data, suggested, "" if otherwise == NOT_APPROVED_DEFAULT else otherwise, ""),
        strict=True,
    )
    body = "\n".join(f"{label}: {text}" for label, text in parts if text)
    kept = []
    if otherwise == NOT_APPROVED_DEFAULT:
        kept.append(f"{FRAME_LABELS[3]}: {otherwise}")
    if matters:
        kept.append(f"{FRAME_LABELS[4]}: {matters}")
    return with_background(body, "\n".join(kept))


#: The suggestion line of a checkpoint around the label of the option that approves: it opens with
#: ``CHOOSE_OPEN``, and ends with ``ACCEPT_TAIL`` when content is shown, else ``CHOOSE_TAIL``.
CHOOSE_OPEN = 'Choose "'
ACCEPT_TAIL = '" if you accept what is shown above.'
CHOOSE_TAIL = '".'

#: What marks the option code recommends in its label; the suggestion names the option without it.
_RECOMMENDED = " (recommended)"


def render(
    checkpoint: Checkpoint,
    content: str,
    reviewing: bool = False,
    approve: str = "Approve",
    language: str = "en",
) -> str:
    """The question as the frame: the decision and the content in words. When the checkpoint says
    what follows another choice, or ``reviewing`` (an action that already ran, so what stays is
    said), that line follows. What approving does, why it matters with the idea behind it, and the
    risk go after the background line: the approving option says what approving does, and the
    record keeps the rest. The frame is the one written for ``language``."""
    checkpoint = checkpoint.in_language(language)
    matters = checkpoint.why + (f" The idea: {checkpoint.idea}" if checkpoint.idea else "")
    text = frame(
        f"Review: {checkpoint.decides}" if reviewing else checkpoint.decides,
        content,
        "",
        REVIEWED_OTHERWISE if reviewing else checkpoint.otherwise or NOT_APPROVED_DEFAULT,
        matters,
    )
    body, background = split_background(text)
    kept = [
        background,
        f"If approved: {checkpoint.if_approved}",
        f"{RISK_LABEL}: {checkpoint.risk}",
    ]
    return with_background(body, "\n".join(filter(None, kept)))


# What marks text written for the code, not for the researcher: an identifier with a hash, a Greek
# letter or an equation, a call, and the words of the repair loop. A name with an underscore is
# the code's only when the harness knows it (a tool, an item, an action): the columns of a table
# are often named that way too ("job_sat"), and so are words of the data ("survey items").
_INTERNAL = re.compile(
    r"\b[a-z]{1,4}-[0-9a-f]{8,}\b|[\u0370-\u03ff=]|\w+\(\)"
    r"|\b(?:repair(?:s|ed|ing)?|workspace|validator)\b",
    re.IGNORECASE,
)
_NAME = re.compile(r"\w+")


def plain_note(text: str, limit: int = NOTE_LIMIT, internal: Collection[str] = ()) -> str | None:
    """Words the agent wrote, fit to show the researcher behind a prefix that names the agent as
    the speaker: one line, cut at a word. ``None`` when the text holds a word of the code (see
    ``_INTERNAL``), a name of ``internal``, or is empty; such a note stays in the log only."""
    line = " ".join(text.split())
    if not line or _INTERNAL.search(line) or not set(internal).isdisjoint(_NAME.findall(line)):
        return None
    if len(line) <= limit:
        return line
    return line[: limit - 3].rsplit(" ", 1)[0].rstrip(",;:") + "..."
