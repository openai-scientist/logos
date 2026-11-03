"""The words of a checkpoint: what the researcher decides when the run asks to approve or review an
action, in plain sentences a beginner can follow."""

import re
from dataclasses import dataclass
from typing import Any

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


def words(args: dict[str, Any], limit: int = 300) -> str:
    """The arguments of a call in one short line: no field names of the code, no braces and no
    empty field."""
    parts = []
    for key, value in args.items():
        if key in _QUIET or not _shown(value):
            continue
        parts.append(f"{_label(key)}: {_value(value)}")
    line = "; ".join(parts)
    return line if len(line) <= limit else line[: limit - 3] + "..."


def render(checkpoint: Checkpoint, content: str, reviewing: bool = False) -> str:
    """The question: the decision first, the content in words, then why, the idea behind it when
    the checkpoint has one, what approving does and the risk. ``reviewing`` is for an action that
    already ran."""
    lead = f"Review: {checkpoint.decides}" if reviewing else checkpoint.decides
    lines = [lead, content] if content else [lead]
    lines.append(f"Why: {checkpoint.why}")
    if checkpoint.idea:
        lines.append(f"The idea: {checkpoint.idea}")
    lines += [
        f"If you approve: {checkpoint.if_approved}",
        f"Risk: {checkpoint.risk}",
    ]
    return "\n".join(lines)


# What marks text written for the code, not for the researcher: a name with an underscore (a tool,
# an item, a field), an identifier with a hash, a Greek letter or an equation, and the words of
# the repair loop.
_INTERNAL = re.compile(
    r"\w*_\w*|\b[a-z]{1,4}-[0-9a-f]{8,}\b|[\u0370-\u03ff=]|\w+\(\)"
    r"|\b(?:tasks?|repair(?:s|ed|ing)?|contract|workspace|items?|schema|validator|guard)\b",
    re.IGNORECASE,
)
_NOTE_LIMIT = 160


def plain_note(text: str, limit: int = _NOTE_LIMIT) -> str | None:
    """Words the agent wrote, fit to show the researcher behind a prefix that names the agent as
    the speaker: one line, cut at a word. ``None`` when the text holds a word of the code (see
    ``_INTERNAL``) or is empty; such a note stays in the log only."""
    line = " ".join(text.split())
    if not line or _INTERNAL.search(line):
        return None
    if len(line) <= limit:
        return line
    return line[: limit - 3].rsplit(" ", 1)[0].rstrip(",;:") + "..."


def has_internal_words(text: str) -> bool:
    """True when ``text`` holds a name or symbol of the code that a researcher should not read."""
    return _INTERNAL.search(text) is not None
