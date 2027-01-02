"""JSON schema helpers for the answer tool of ``run_call`` (``SUBMIT`` is the usual name)."""

from typing import Any

SUBMIT = "submit"


def strings(description: str = "") -> dict[str, Any]:
    return {"type": "array", "items": {"type": "string"}, "description": description}


def obj(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}
