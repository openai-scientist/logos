"""The input and the output of a chart renderer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_contract.handoff import AnalysisPlan, EvidenceBundle


@dataclass(frozen=True)
class RenderInput:
    slot: dict[str, Any]  # the plan figure slot
    entry_index: int  # index of the slot's entry in ``bundle.tables_and_figures``
    bundle: EvidenceBundle
    plan: AnalysisPlan
    #: 0 is the default; 1, 2 ... give a wider figure, wrapped labels and larger fonts.
    variant: int = 0


@dataclass(frozen=True)
class Rendered:
    png: bytes  # 200 dpi
    pdf: bytes  # no creation date, so the same inputs give the same bytes
    #: Every number drawn: ``{"pointer", "value", "label"}``; a derived value also holds ``from``
    #: (its pointers) and ``formula``.
    drawn: list[dict[str, Any]]
    elements: dict[str, bool]  # each required element -> found in the drawn figure
    caption: str  # text with tokens only


def objects_of(bundle: EvidenceBundle, plan: AnalysisPlan) -> dict[str, Any]:
    """The documents a pointer is read from."""
    return {"bundle": bundle.model_dump(mode="json"), "plan": plan.model_dump(mode="json")}
