"""What a hypothesis claims, as a key that code compares: exposure, outcome and direction.

A hypothesis names its variables in ``variables`` (a dataset run) or in its ``exposure`` and
``outcome`` text. An evidence record carries ``claim_key`` as ``exposure|outcome|direction``, with
several variables of one side joined by ``+``. Two claims match when both sides name the same
variables and the direction is the same.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from logos_contract.artifacts import EvidenceRecord

#: Exposure variables, outcome variables, direction.
Claim = tuple[frozenset[str], frozenset[str], str]

_SPLIT = re.compile(r"[+,]")


def _words(text: str) -> str:
    return " ".join(text.lower().split())


def _direction(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).replace("≠", "!=")


def _side(h: dict[str, Any], role: str) -> frozenset[str]:
    variables = h.get("variables")
    named = variables.get(role) if isinstance(variables, dict) else None
    if isinstance(named, list) and named and all(isinstance(n, str) for n in named):
        return frozenset(_words(n) for n in named)
    text = h.get(role)
    return frozenset([_words(text)]) if isinstance(text, str) and text.strip() else frozenset()


def claim_of(h: dict[str, Any]) -> Claim | None:
    """The claim of a hypothesis; ``None`` when it names no exposure, no outcome or no direction."""
    exposure, outcome, direction = (
        _side(h, "exposure"),
        _side(h, "outcome"),
        _direction(h.get("prediction")),
    )
    return (exposure, outcome, direction) if exposure and outcome and direction else None


def record_claim(record: EvidenceRecord) -> Claim | None:
    """The claim a record tested, from its ``claim_key``; ``None`` when it has none."""
    parts = (record.claim_key or "").split("|")
    if len(parts) != 3:
        return None
    sides = [frozenset(_words(n) for n in _SPLIT.split(p) if n.strip()) for p in parts[:2]]
    direction = _direction(parts[2])
    return (sides[0], sides[1], direction) if sides[0] and sides[1] and direction else None


def verdicts_by_claim(records: Iterable[EvidenceRecord]) -> dict[Claim, set[str]]:
    """The verdicts earlier rounds reached, by the claim each record tested."""
    found: dict[Claim, set[str]] = {}
    for record in records:
        claim = record_claim(record)
        if claim is not None:
            found.setdefault(claim, set()).add(record.verdict)
    return found
