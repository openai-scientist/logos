"""The construct each side of the question stands for, written once from the protocol. Screening
and the concept check both read it, so a study is admitted and then placed against the same
words: the PECO line of the side and the concepts that carry it, never a column label."""

from __future__ import annotations

from typing import Any

from .models import Concept, Protocol


def _concept(concept: Concept) -> dict[str, Any]:
    return {"key": concept.key, "label": concept.label, "also": list(concept.terms)}


def definition(protocol: Protocol) -> dict[str, Any]:
    """What the exposure and the outcome mean in this review: the PECO line of each side with its
    concepts, and the comparator."""
    return {
        "exposure": {
            "peco": protocol.peco.exposure,
            "concepts": [_concept(c) for c in protocol.exposures],
        },
        "comparator": protocol.peco.comparator,
        "outcome": {
            "peco": protocol.peco.outcome,
            "concepts": [_concept(c) for c in protocol.outcomes],
        },
    }
