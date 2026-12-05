"""The sections of the experiment result package a stage publishes at its handoff.

Each stage owns the sections it has the knowledge for and builds them from its own objects. A
section carries the sha256 of its content and the versions it was built from: the sha256 of each
upstream section (``section:<key>``) and of the decisions it was built on (``ledger``). A reader
compares them with the sections in force to tell a section that is current from one an upstream
change made stale."""

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from pydantic import Field

from logos_contract.base import ContractModel
from logos_contract.envelope import as_sent

__all__ = [
    "DATA_INTELLIGENCE",
    "DESIGN",
    "FIGURES",
    "LEDGER",
    "PROTOCOL",
    "PROVENANCE",
    "QUALITY",
    "RESEARCH_TREE",
    "RESULTS",
    "SCIENTIFIC_FOUNDATION",
    "SECTION_OWNERS",
    "ErpSection",
    "ErpSectionRef",
    "section_hash",
    "section_key",
]

DATA_INTELLIGENCE = "data_intelligence"
PROVENANCE = "provenance"
SCIENTIFIC_FOUNDATION = "scientific_foundation"
PROTOCOL = "protocol"
DESIGN = "design"
RESULTS = "results"
FIGURES = "figures"
RESEARCH_TREE = "research_tree"
QUALITY = "quality"

#: The stage that owns each section, in the order a run builds them.
SECTION_OWNERS = {
    DATA_INTELLIGENCE: "dataset",
    PROVENANCE: "dataset",
    SCIENTIFIC_FOUNDATION: "hypothesis",
    PROTOCOL: "experiment_design",
    DESIGN: "experiment_design",
    RESULTS: "execution",
    FIGURES: "execution",
    RESEARCH_TREE: "execution",
    QUALITY: "execution",
}

#: The key of ``built_from`` that names the decisions a section was built on.
LEDGER = "ledger"


def section_key(key: str) -> str:
    """The key of ``built_from`` that names an upstream section."""
    return f"section:{key}"


def section_hash(content: Any) -> str:
    """The sha256 of the canonical JSON of a section's content."""
    canonical = json.dumps(as_sent(content), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


class ErpSectionRef(ContractModel):
    """A section of the package by its version, without its content."""

    key: str = Field(min_length=1)
    stage: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    built_from: dict[str, str] = Field(default_factory=dict)


class ErpSection(ErpSectionRef):
    """A section as the stage that owns it published it."""

    content: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def build(
        cls, key: str, content: Mapping[str, Any], built_from: Mapping[str, str] | None = None
    ) -> "ErpSection":
        held = json.loads(json.dumps(as_sent(dict(content)), allow_nan=False))
        return cls(
            key=key,
            stage=SECTION_OWNERS[key],
            sha256=section_hash(held),
            built_from=dict(built_from or {}),
            content=held,
        )


def execution_contents(package: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The content of each section the execution stage builds, read from a result package: the
    stage hashes these parts, and a reader compares two versions of them."""
    found = {
        RESULTS: dict(package.get("results") or {}),
        FIGURES: {"figures": list(package.get("figures") or [])},
        QUALITY: dict(package.get("quality") or {}),
    }
    if tree := package.get("research_tree"):
        found[RESEARCH_TREE] = dict(tree)
    return found
