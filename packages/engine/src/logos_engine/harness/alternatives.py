"""The alternatives of a decision: real choices the agent proposes with the call, shaped as a gate
option each (a label of a few words and one line of what picking it does), the agent's own pick
first and recommended.

The agent writes them; code only checks them. A stage keeps the alternatives that pass its own
check (the column exists, the value maps to a field or a setting the stage reads) and whose words
hold no number the stage did not print (S1), and supplies its own list when none passes. The pick
of an alternative is the researcher's approval of the call that alternative stands for
(``HarnessTool.take``), so the decision is asked once.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from logos_contract.language import numbers
from pydantic import BaseModel, Field

from ..context import AskOption
from .actions import APPROVE
from .stage_review import RECOMMENDED_MARK

__all__ = ["ALTERNATIVES_MAX", "Alternative", "chosen_key", "options_of", "plain_words"]

#: The most alternatives besides the agent's own pick: a gate holds three options of its own.
ALTERNATIVES_MAX = 2
#: The longest line that says what an alternative does, in characters.
DOES_MAX = 140
_PREFIX = "alt:"


class Alternative(BaseModel):
    """One choice the agent proposes besides its own pick."""

    label: str = Field(description="The choice in one to five words, in the student's words.")
    does: str = Field(
        description="One line: what the study does if the student picks this. State no number "
        "of your own."
    )


def plain_words(text: str, held: Iterable[str]) -> str | None:
    """``text`` as one line within ``DOES_MAX`` characters, or ``None`` when it is empty, too long
    or holds a number that ``held`` (the texts the stage printed) does not."""
    line = " ".join(text.split())
    if not line or len(line) > DOES_MAX:
        return None
    return line if set(numbers(line)) <= set(numbers(*held)) else None


def options_of(
    pick: str,
    approves: str,
    alternatives: Sequence[tuple[str, str, str]],
    pick_key: str = "",
) -> list[AskOption]:
    """The options of the decision: ``approve``, labelled ``pick`` and recommended, saying what
    approving does, then each alternative as ``(key, label, does)``. ``approve`` always means the
    agent's own pick, so which choice it is changes with the pick; with ``pick_key`` every option
    also carries the key of the choice it is in ``strategy``, the same whichever one is
    recommended, so a client that answers by what a choice is never reads ``approve`` as a fixed
    choice."""
    first = AskOption(
        id=APPROVE, label=f"{pick}{RECOMMENDED_MARK}", description=approves, strategy=pick_key
    )
    rest = [
        AskOption(
            id=f"{_PREFIX}{key}", label=label, description=does, strategy=key if pick_key else ""
        )
        for key, label, does in alternatives[:ALTERNATIVES_MAX]
    ]
    return [first, *rest]


def chosen_key(option_id: str) -> str | None:
    """The key of the alternative that ``option_id`` is, or ``None`` for any other option."""
    return option_id.removeprefix(_PREFIX) if option_id.startswith(_PREFIX) else None
