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

from logos_contract.artifacts import EvidenceRecord, claim_key

#: The shared ``exposure|outcome|direction`` key.
Claim = str

_SPLIT = re.compile(r"[+,]")


def _side(h: dict[str, Any], role: str) -> list[str]:
    variables = h.get("variables")
    named = variables.get(role) if isinstance(variables, dict) else None
    if isinstance(named, list) and named and all(isinstance(n, str) for n in named):
        return named
    text = h.get(role)
    return [text] if isinstance(text, str) else []


def claim_of(h: dict[str, Any]) -> Claim | None:
    """The claim of a hypothesis; ``None`` when it names no exposure, no outcome or no direction."""
    direction = str(h.get("prediction") or "")
    exposure, outcome = _side(h, "exposure"), _side(h, "outcome")
    if not (any(n.strip() for n in exposure) and any(n.strip() for n in outcome)):
        return None
    return claim_key(exposure, outcome, direction) if direction.strip() else None


def record_claim(record: EvidenceRecord) -> Claim | None:
    """The claim a record tested, from its ``claim_key``; ``None`` when it has none."""
    parts = (record.claim_key or "").split("|")
    if len(parts) != 3 or not parts[2].strip():
        return None
    exposure, outcome = (_SPLIT.split(p) for p in parts[:2])
    if not (any(n.strip() for n in exposure) and any(n.strip() for n in outcome)):
        return None
    return claim_key(exposure, outcome, parts[2])


def verdicts_by_claim(records: Iterable[EvidenceRecord]) -> dict[Claim, set[str]]:
    """The verdicts earlier rounds reached, by the claim each record tested."""
    found: dict[Claim, set[str]] = {}
    for record in records:
        claim = record_claim(record)
        if claim is not None:
            found.setdefault(claim, set()).add(record.verdict)
    return found
