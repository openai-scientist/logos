from dataclasses import dataclass


@dataclass(slots=True)
class APIError(Exception):
    status_code: int
    code: str
    message: str
    # The session cookie is dead; tell the browser to drop it with the error response.
    clear_session_cookie: bool = False
    # Seconds the caller should wait; sent as the Retry-After header.
    retry_after: int | None = None
    # Stable machine-readable cause, sent as error.reason when a client can act on it.
    reason: str | None = None
    # A refusal by the policy decision point: what was asked, on what, and why. The error
    # handler records it as an audit event after the request's own transaction is gone.
    denied: dict | None = None
    # Structured facts a stage engine can act on, sent as ``detail`` in the engine-internal error
    # body only.
    detail: dict | None = None
    # Each item the client can act on, sent as ``error.details`` (``{"field", "message"}``).
    details: list[dict[str, str]] | None = None

    def __str__(self) -> str:
        return self.message
