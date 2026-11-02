"""The words of a checkpoint: what the researcher decides when the run asks to approve or review an
action, in plain sentences a beginner can follow."""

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
