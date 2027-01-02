"""Errors of a model provider call, shared by the client, the agent loop and the runner.

Only ``ProviderUnavailable`` is an infrastructure failure: the runner pauses the run (reason
``interrupted``) and the Platform resumes it. The other two are answers the call will not improve
by waiting.
"""


class ServiceUnavailable(RuntimeError):
    """An outside service (model provider, literature source) stayed down past its retries.
    The runner waits, pauses the run (reason ``interrupted``) and the Platform resumes it.

    ``rerun_from``: the step whose output holds the outage (a search that a source failed);
    the resume runs again from there, not only the step that noticed it.

    ``opens_in``: seconds until the service says it opens again (a usage limit that resets). The
    runner waits that long, and the wait is no failed try."""

    def __init__(
        self, message: str = "", *, rerun_from: str | None = None, opens_in: float | None = None
    ):
        super().__init__(message)
        self.rerun_from = rerun_from
        self.opens_in = opens_in


class ProviderError(RuntimeError):
    """A model call failed."""


class ProviderUnavailable(ProviderError, ServiceUnavailable):
    """Timeouts, dropped connections, 408, 429, 5xx or a transient 400 outlasted the retries."""


class ProviderRejected(ProviderError):
    """The provider refused the request (a 4xx that is not transient)."""


class ProviderMalformed(ProviderError):
    """A 2xx reply that is not a chat completion."""


class CallDeadline(ProviderError):
    """The time limit the caller gave one call ran out: the request was cut and its slot freed.
    It is not an outage, so the runner does not pause the run; the caller decides what follows."""
