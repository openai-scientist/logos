"""Submitting, locking and comparing designs.

A design may be submitted when nothing blocks it: its decisions are complete, no critique item
blocks it, and the researcher's statement names the primary metric and the smallest difference (or
says there is none). Too little precision is a limit it carries, not a block. Locking hashes the
whole Protocol: the hash is what Execution pins, and a locked design never changes."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from logos_design.model import Protocol
from logos_design.problems import Problem, blocking


def lock_hash(protocol: Protocol) -> str:
    """The sha256 of the Protocol's canonical JSON."""
    text = json.dumps(protocol.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def statement_problems(protocol: Protocol) -> list[Problem]:
    """A statement of when the study will conclude what must exist; the agent may draft it."""
    if (protocol.statement or "").strip():
        return []
    return [
        Problem(
            code="SUBMISSION_NOT_READY",
            field="statement",
            message="The plan does not say yet what it will conclude from which number: ask the "
            "assistant to draft it, then change what you do not mean.",
        )
    ]


def submit_problems(
    protocol: Protocol, problems: list[Problem], critique: list[dict[str, Any]] | None = None
) -> list[Problem]:
    """Everything that stops this design from being submitted."""
    stops = blocking(problems) + statement_problems(protocol)
    for item in critique or []:
        if item.get("blocking") and item.get("resolution") is None:
            stops.append(
                Problem(
                    code="CRITIQUE_BLOCKING",
                    field="critique",
                    message=f"The critique found a blocking problem: {item.get('text', '')}",
                )
            )
    return stops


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
