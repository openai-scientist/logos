"""The Evidence Registry every Workspace keeps: each thing the system tells the researcher, with
where it comes from and how far it was checked. Code builds it from the Study Record; nothing in
it is the agent's own word about itself.

An entry's ``type`` says what kind of thing is claimed and so what must back it:

- ``fact``: a fact of the data, confirmed by code (a check of the library), or one only the
  researcher knows (their answer, checked by the critic when it can be).
- ``calculation``: a number computed by code (a run, a statistic): it names its method and inputs.
- ``literature``: what a source document says, with the words it says it in.
- ``method``: how something is done, chosen by the agent; the researcher may change it.
- ``inference``: what the agent concluded from evidence; labelled so, never shown as a fact.
- ``value``: a goal or a value the researcher decided; nobody checks it, it is theirs.

``verification``: ``verified`` (code confirmed it, or a quote was found word for word),
``not_contradicted`` (an independent critic found nothing against it: that is not a proof, two
models can agree and both be wrong), ``checking`` (an independent check is under way),
``unchecked`` (nothing independent confirmed it), ``contradicted`` (a check found it at odds
with the evidence), ``decided`` (the researcher's own decision). ``stale``: it rests on a data
version that is no longer the current one."""

from __future__ import annotations

from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, Field

Type = Literal["fact", "calculation", "literature", "method", "inference", "value"]
Verification = Literal[
    "verified", "not_contradicted", "checking", "unchecked", "contradicted", "decided"
]
TYPES: tuple[str, ...] = Type.__args__  # type: ignore[attr-defined]
VERIFICATIONS: tuple[str, ...] = Verification.__args__  # type: ignore[attr-defined]


class Entry(BaseModel):
    """One thing the system tells the researcher, with what backs it."""

    id: str = Field(description="The object or record it is: open it to see everything.")
    claim: str = Field(description="What is claimed, in the researcher's language.")
    type: Type
    source: dict[str, Any] = Field(description="Where it comes from: `kind` and its references.")
    method: str | None = Field(default=None, description="How it was computed or concluded.")
    version: dict[str, Any] | None = Field(
        default=None, description="The data version, document or tool version it rests on."
    )
    verification: Verification
    limitation: str | None = None
    stale: bool = False
    values: dict[str, Any] | None = Field(default=None, description="The numbers it states.")
    warnings: list[str] = Field(
        default=[], description="Numbers its text states that nothing it cites gives."
    )


def counts(entries: list[Entry]) -> dict[str, Any]:
    """How many entries of each type and each verification, and how many are stale."""
    return {
        "total": len(entries),
        "by_type": dict(Counter(e.type for e in entries)),
        "by_verification": dict(Counter(e.verification for e in entries)),
        "stale": sum(1 for e in entries if e.stale),
    }
