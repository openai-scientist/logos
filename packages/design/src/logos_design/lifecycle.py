"""Submitting, locking and comparing designs.

A design may be submitted when nothing blocks it: its decisions are complete and no critique item
blocks it. Too little precision, or no statement of what it will conclude, is a limit it carries,
not a block. Locking hashes the
whole Protocol: the hash is what Execution pins, and a locked design never changes."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from logos_design.model import Protocol


def lock_hash(protocol: Protocol) -> str:
    """The sha256 of the Protocol's canonical JSON."""
    text = json.dumps(protocol.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def holds_sealed(protocol: Protocol) -> bool:
    """Whether a locked version of this design holds the sealed rows."""
    return protocol.level == "confirmation" and protocol.validation.sealed


def differences(a: Protocol, b: Protocol) -> list[dict[str, Any]]:
    """The fields two designs differ in, in the order the comparison screen shows them: the
    researcher's decisions, the deviations, the matrix, the validation, the analysis, the limits."""
    order = [
        ("decisions", a.decisions.model_dump(mode="json"), b.decisions.model_dump(mode="json")),
        ("level", a.level, b.level),
        (
            "deviations",
            [x.model_dump(mode="json") for x in a.deviations],
            [x.model_dump(mode="json") for x in b.deviations],
        ),
        (
            "matrix",
            [x.model_dump(mode="json") for x in a.matrix],
            [x.model_dump(mode="json") for x in b.matrix],
        ),
        ("validation", a.validation.model_dump(mode="json"), b.validation.model_dump(mode="json")),
        ("analysis", a.analysis.model_dump(mode="json"), b.analysis.model_dump(mode="json")),
        ("limits", a.limits, b.limits),
    ]
    out = []
    for name, left, right in order:
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right)):
                if left.get(key) != right.get(key):
                    out.append({"field": f"{name}.{key}", "a": left.get(key), "b": right.get(key)})
        elif left != right:
            out.append({"field": name, "a": left, "b": right})
    return out
