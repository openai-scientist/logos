"""PI-only rules over the shared `ConsultationRequest`."""

from typing import Any

from logos_contract import AllowedAction, ConsultationKind, ConsultationRequest

#: The Platform no longer sends these kinds and the PI refuses them.
GATE_KINDS = frozenset({ConsultationKind.gate_question, ConsultationKind.gate_review})


def refuse_gate_kinds(req: ConsultationRequest) -> None:
    if req.kind in GATE_KINDS:
        raise ValueError(f"unsupported_kind: the PI no longer decides {req.kind}")


def allowed_for(req: ConsultationRequest, action: str) -> AllowedAction | None:
    return next((a for a in req.allowed if a.action == action), None)


def redacted(req: ConsultationRequest) -> dict[str, Any]:
    """The request as stored: credentials removed."""
    data = req.model_dump(mode="json", by_alias=True)
    for role in ("lead", "critic"):
        data["models"][role].pop("api_key", None)
    return data
