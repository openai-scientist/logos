"""What the stages share to build the result-package sections they own."""

from collections.abc import Iterable

from logos_contract.erp import LEDGER, section_hash
from logos_contract.handoff_decisions import Decision

from logos_engine.erp.knowledge import (
    data_intelligence,
    data_intelligence_for,
    data_intelligence_whole,
    scientific_foundation,
    scientific_foundation_for,
    scientific_foundation_whole,
)

__all__ = [
    "data_intelligence",
    "data_intelligence_for",
    "data_intelligence_whole",
    "ledger_of",
    "scientific_foundation",
    "scientific_foundation_for",
    "scientific_foundation_whole",
]


def ledger_of(decisions: Iterable[Decision]) -> dict[str, str]:
    """The ``built_from`` entry that names the decisions a section was built on."""
    return {LEDGER: section_hash([d.model_dump(mode="json") for d in decisions])}
