"""An error of the model's provider that came back as an answer.

A gateway in front of the models may answer a request it refused with HTTP 200 and the refusal as
the model's text ("[Error] Your input exceeds the context window of this model..."). The runtime
sees an answer, so the turn ends ``done``: a review that never read the work was kept as a review
that found nothing. Every reviewer reads its end through here.
"""

from __future__ import annotations

from typing import Any

_MARK = "[Error] "
#: How a run of a reviewer ended when its answer is the provider's error.
PROVIDER_ERROR = "an error of the model provider"


def is_provider_error(output: Any) -> bool:
    return isinstance(output, str) and output.lstrip().startswith(_MARK)


def ended(outcome: Any) -> tuple[str, str]:
    """How a run ended and what it said, never ``done`` on a provider's error."""
    output = outcome.output or ""
    if outcome.status == "done" and is_provider_error(output):
        return PROVIDER_ERROR, output
    return outcome.status, output
