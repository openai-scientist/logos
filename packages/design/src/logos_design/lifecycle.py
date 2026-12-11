"""Submitting, locking and comparing designs (BR-ED-11, BR-ED-12, BR-ED-13).

A design may be submitted when nothing blocks it: its decisions are complete, no precision
warning is left at confirmation, no critique item blocks it, and the researcher's statement names
the primary metric and the smallest difference (or says there is none). Locking hashes the whole
Protocol: the hash is what Execution pins, and a locked design never changes."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from logos_design.model import Protocol
from logos_design.problems import Problem, blocking

_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


def lock_hash(protocol: Protocol) -> str:
    """The sha256 of the Protocol's canonical JSON."""
    text = json.dumps(protocol.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _mentions_number(text: str, number: float) -> bool:
    for found in _NUMBER.findall(text):
        try:
            if abs(float(found.replace(",", ".")) - number) < 1e-9:
                return True
        except ValueError:
            continue
    return False


def statement_problems(protocol: Protocol) -> list[Problem]:
    """The researcher's statement must say when they will conclude what: it names the primary
    metric and the smallest difference, or says there is none."""
    text = (protocol.statement or "").strip()
    if len(text) < 30:
        return [
            Problem(
                code="BR-ED-11",
                field="statement",
                message="Write in your own words when you will conclude what (at least one "
                "sentence): 'I will conclude … if …; I will report it as inconclusive if …'.",
            )
        ]
    problems = []
    metric = protocol.analysis.primary_metric
    if (
        metric
        and metric.replace("_", " ") not in text.lower().replace("_", " ")
        and metric not in text
    ):
        problems.append(
            Problem(
                code="BR-ED-11",
                field="statement",
                message=f"Name the primary metric ({metric.replace('_', ' ')}) in your statement.",
            )
        )
    sesoi = protocol.decisions.sesoi
    if sesoi is not None and not _mentions_number(text, sesoi):
        problems.append(
            Problem(
                code="BR-ED-11",
                field="statement",
                message=f"Name the smallest difference that matters ({sesoi:g}) in your statement.",
            )
        )
    return problems


def submit_problems(
    protocol: Protocol, problems: list[Problem], critique: list[dict[str, Any]] | None = None
) -> list[Problem]:
    """Everything that stops this design from being submitted (BR-ED-11, EX-ED-14)."""
    stops = blocking(problems) + statement_problems(protocol)
    for item in critique or []:
        if item.get("blocking") and item.get("resolution") is None:
            stops.append(
                Problem(
                    code="EX-ED-14",
                    field="critique",
                    message=f"The critique found a blocking problem: {item.get('text', '')}",
                )
            )
    return stops


def holds_sealed(protocol: Protocol) -> bool:
    """Whether a locked version of this design holds the sealed rows (BR-ED-13)."""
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
