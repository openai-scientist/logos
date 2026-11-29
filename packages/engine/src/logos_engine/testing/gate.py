"""An answer a test double of a run context gives as a real gate does: at a gate with an id, which
the context holds (``gate_answers``) so a record that cites the gate can be checked against it."""

from __future__ import annotations

from typing import Any

from ..context import Answer


def answered(ctx: Any, **fields: Any) -> Answer:
    """The ``Answer(**fields)`` given at the next gate of ``ctx``; a researcher's is kept by its
    gate id in ``ctx.gate_answers``, as the run context keeps the answers it receives."""
    held: dict[str, Answer] = ctx.__dict__.setdefault("gate_answers", {})
    gate_id = fields.pop("gate_id", "") or f"gate-{len(held) + 1}"
    answer = Answer(gate_id=gate_id, **fields)
    if answer.by == "researcher":
        held[gate_id] = answer
    return answer
