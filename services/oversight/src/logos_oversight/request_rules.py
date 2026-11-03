"""PI-only rules over the shared `ConsultationRequest`."""

from typing import Any

from logos_contract import AllowedAction, ConsultationRequest


def allowed_for(req: ConsultationRequest, action: str) -> AllowedAction | None:
    return next((a for a in req.allowed if a.action == action), None)


def redacted(req: ConsultationRequest) -> dict[str, Any]:
    """The request as stored: credentials removed."""
    data = req.model_dump(mode="json", by_alias=True)
    data["models"]["lead"].pop("api_key", None)
    return data
