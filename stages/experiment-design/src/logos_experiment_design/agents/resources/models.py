"""``experiment_design.resources/v1``: the resources a plan may rely on, and their verification."""

from typing import Literal

from pydantic import Field

from logos_experiment_design.contracts import Record


class Resource(Record):
    resource_id: str
    kind: Literal["dataset", "benchmark", "baseline", "metric"]
    name: str
    # "scout": found by the resource scout on GitHub or PyPI (a Hub find is "hf_hub").
    origin: Literal["researcher", "evidence_card", "registry", "hf_hub", "scout"]
    source_url: str | None = None
    revision: str | None = None
    license: str | None = None
    splits: list[str] = Field(default_factory=list)
    size_bytes: int | None = None
    sha256: str | None = None
    retrieved_at: str | None = None
    contamination_risk: Literal["low", "medium", "high", "unknown"] = "unknown"
    # "cited": a baseline with a source URL that was not fetched (independent review I2).
    status: Literal["verified", "cited", "unknown", "not_found"] = "unknown"
    reasons: list[str] = Field(default_factory=list)
    hypothesis_ids: list[str] = Field(default_factory=list)
    rank: int | None = None
    rationale: str = ""
    hf_repo_id: str | None = None
    # An algorithm baseline or a metric with a software implementation: the PyPI name;
    # ``revision`` is its exact version.
    package: str | None = None
    # A Hub baseline: the README's usage section, quoted as is.
    usage: str | None = None


class ResourcesDoc(Record):
    schema_id: Literal["experiment_design.resources/v1"] = Field(
        "experiment_design.resources/v1", alias="schema"
    )
    resources: list[Resource]
    minimums: dict[str, int]
    shortfalls: list[str]
