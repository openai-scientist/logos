"""An error of the model's provider that came back as an answer.

A gateway in front of the models may answer a request it refused with HTTP 200 and the refusal as
the model's text ("[Error] Your input exceeds the context window of this model..."). The runtime
sees an answer, so the turn ends ``done``: a review that never read the work was kept as a review
that found nothing. Every reviewer reads its end through here.
"""

from __future__ import annotations

import math
import time
from email.utils import parsedate_to_datetime
from typing import Any

from openai import DefaultAsyncHttpxClient

from management.core.errors import APIError

_MARK = "[Error] "
#: How a run of a reviewer ended when its answer is the provider's error.
PROVIDER_ERROR = "an error of the model provider"


def is_provider_error(output: Any) -> bool:
    return isinstance(output, str) and output.lstrip().startswith(_MARK)


# ---- a provider that is busy --------------------------------------------------------------------
#
# A rate limit (429) or an overload (503) says nothing about the work: the person is told the AI
# service is busy and when to try again. The status and ``Retry-After`` are read from the model's
# own connection, since the runtime keeps neither. The client itself does not retry a wait of more
# than two minutes.

_BUSY = (429, 503)


def _seconds(headers: Any) -> float | None:
    """The wait the provider asked for, or None when it named none."""
    try:
        if (ms := headers.get("retry-after-ms")) is not None:
            wait = float(ms) / 1000
        else:
            said = headers.get("retry-after")
            if said is None:
                return None
            try:
                wait = float(said)
            except ValueError:
                wait = parsedate_to_datetime(said).timestamp() - time.time()
    except (TypeError, ValueError):
        return None
    return wait if math.isfinite(wait) and wait > 0 else None


def watched_client(seen: dict[str, float | None], **options: Any) -> Any:
    """The connection of one model, noting in ``seen`` that its last answer was a refusal to serve
    now (``seen["busy"]``: the seconds asked for, or None); an answer that succeeds clears it."""

    async def note(response: Any) -> None:
        if response.status_code in _BUSY:
            seen["busy"] = _seconds(response.headers)
        elif response.is_success:
            seen.pop("busy", None)

    return DefaultAsyncHttpxClient(event_hooks={"response": [note]}, **options)


def _when(wait: float | None) -> str:
    if wait is None:
        return "in a few minutes"
    minutes = math.ceil(wait / 60)
    if minutes <= 1:
        return "in about a minute"
    if minutes < 90:
        return f"in about {minutes} minutes"
    return f"in about {round(minutes / 60)} hours"


def busy_error(model: Any) -> APIError | None:
    """What to answer when ``model``'s provider was busy at its last call; None otherwise."""
    seen = getattr(model, "refusals", None)
    if not seen or "busy" not in seen:
        return None
    wait = seen["busy"]
    return APIError(
        503,
        "AI_SERVICE_BUSY",
        f"The AI service is busy. Try again {_when(wait)}.",
        retry_after=None if wait is None else math.ceil(wait),
    )


async def run_or_busy(runtime: Any, model: Any, text: str, **options: Any) -> Any:
    """``runtime.run``, refused as busy when the provider of ``model`` would not serve it."""
    try:
        outcome = await runtime.run(text, **options)
    except Exception as error:
        if (busy := busy_error(model)) is not None:
            raise busy from error
        raise
    if (outcome is None or ended(outcome)[0] != "done") and (busy := busy_error(model)):
        raise busy
    return outcome


def ended(outcome: Any) -> tuple[str, str]:
    """How a run ended and what it said, never ``done`` on a provider's error."""
    output = outcome.output or ""
    if outcome.status == "done" and is_provider_error(output):
        return PROVIDER_ERROR, output
    return outcome.status, output
