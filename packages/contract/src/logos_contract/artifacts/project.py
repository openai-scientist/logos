"""The project views: what the Platform tells a stage about the earlier work of its project.

The Platform writes one frozen copy at the start of a stage run, from the append-only project
record, and the stage reads it through the read-only tools ``project_brief`` and
``project_records``. A view holds ids, counts, statuses and words. It never holds an estimate, an
interval or a p value, and it holds a verdict word or a grade only for a record made on another
dataset snapshot than the one of the viewing run."""

from typing import Any, Literal

from pydantic import Field, model_validator

from logos_contract.base import PROJECT_VIEWS, ContractModel

__all__ = [
    "PROJECT_VIEWS",
    "ClaimView",
    "ClaimVerdict",
    "ProjectRecordView",
    "ProjectViews",
    "TriedCount",
]

RecordKind = Literal[
    "stage_outcome", "test", "decision", "answer", "assumption", "finding", "note", "proposal"
]
ClaimStatus = Literal["contested", "supported", "not_supported", "unresolved"]


class ProjectRecordView(ContractModel):
    """One record as a stage may see it."""

    record_id: str
    kind: RecordKind
    run_id: str
    stage_run_id: str | None = None
    stage_key: str | None = None
    claim_key: str | None = None
    claim_scope: str | None = None
    hypothesis_ids: list[str] = Field(default_factory=list)
    #: The dataset snapshot and the rows (the split digest) the record was made on.
    snapshot_sha256: str | None = None
    rows: str | None = None
    recorded_at: str
    #: Who wrote it: ``code``, ``researcher`` or ``model``.
    source: Literal["code", "researcher", "model"] = "code"
    status: str | None = None
    #: What kind of test a ``test`` record is: ``confirmatory``, ``validation``,
    #: ``subgroup_scan`` and so on.
    test_kind: str | None = None
    subgroups: list[str] = Field(default_factory=list)
    count: int | None = Field(default=None, ge=0)
    gaps: list[str] = Field(default_factory=list)
    #: A dead end, an answer, an assumption or a note, in words.
    text: str | None = None
    #: Set only when the record was made on another snapshot than the viewing run's.
    verdict: str | None = None
    grade: str | None = None


class ClaimVerdict(ContractModel):
    run_id: str
    verdict: str
    grade: str | None = None


class ClaimView(ContractModel):
    """One claim key and scope with every test of it in the project."""

    claim_key: str
    claim_scope: str | None = None
    status: ClaimStatus
    tests: int = Field(ge=0)
    run_ids: list[str] = Field(default_factory=list)
    hypothesis_ids: list[str] = Field(default_factory=list)
    #: The verdicts of records made on other snapshots; empty when every test used this one.
    verdicts: list[ClaimVerdict] = Field(default_factory=list)


class TriedCount(ContractModel):
    """How many times a procedure was tried on the same snapshot and rows: the project tried
    ledger. A stage reads it to raise the bar for a candidate."""

    snapshot_sha256: str
    rows: str | None = None
    procedure: str
    #: The tests tried: a screen of 46 pairs counts 46, a scan for subgroups counts 1.
    count: int = Field(ge=1)
    #: The procedures run: each screen or scan counts 1, however many tests it held, and a
    #: deterministic repeat of one counts once. A ledger without it counts a procedure per test.
    procedures: int = Field(ge=1)
    run_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _procedures_default_to_the_tests(cls, data: Any) -> Any:
        if isinstance(data, dict) and "procedures" not in data and "count" in data:
            return {**data, "procedures": data["count"]}
        return data


class ProjectViews(ContractModel):
    schema_id: Literal["platform.project_views/v1"] = Field(PROJECT_VIEWS, alias="schema")
    run_id: str
    #: The snapshot of the viewing run; None while the run has none. Without it no verdict word
    #: or grade is shown.
    snapshot_sha256: str | None = None
    brief: str = ""
    #: How many items the brief cut to stay under its cap; the tool ``project_records`` has them.
    brief_cut: int = Field(default=0, ge=0)
    claims: list[ClaimView] = Field(default_factory=list)
    tried: list[TriedCount] = Field(default_factory=list)
    open_work: list[str] = Field(default_factory=list)
    lessons: list[str] = Field(default_factory=list)
    records: list[ProjectRecordView] = Field(default_factory=list)
    #: Why the views are incomplete, for example when building them failed.
    gaps: list[str] = Field(default_factory=list)
