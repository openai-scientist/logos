"""The bounds of the model calls that read the literature: screening, cards, appraisal, the
concept and quote checks. Each is a short structured answer, not open reasoning, so it gets a
bounded reply, a low reasoning effort and its own deadline below the provider gateway's limit. A
call that cannot finish in that time ends as a failed part, recorded, not as an outage that takes
the rest of the round down with it."""

from __future__ import annotations

from typing import Any


def reading_options(ctx: Any) -> dict[str, Any]:
    """The ``call_options`` of one reading call."""
    settings = ctx.settings
    return {
        "max_output_tokens": settings.reading_output_tokens,
        "reasoning_effort": settings.reading_effort,
        "max_attempts": settings.reading_attempts,
        "deadline_sec": settings.reading_deadline_sec,
    }
