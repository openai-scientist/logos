"""Typed body of the public dataset candidates that the dataset stage finds and ranks.

A candidate holds the metadata a repository publishes about a dataset, never a row of it. Coverage,
ranks and counts come from code; ``fit``, ``why``, ``limits`` and ``concept_columns`` come from a
model call checked against the candidate's own column list.
"""

from typing import Literal

from pydantic import Field

from logos_contract.base import ContractModel

__all__ = [
    "DATASET_CANDIDATES",
    "Access",
    "Candidate",
    "CandidateColumn",
    "CandidateFile",
    "Candidates",
    "Concept",
    "Fit",
    "Purpose",
    "SearchBrief",
]

DATASET_CANDIDATES = "dataset.candidates/v1"

#: ``open``: downloadable without an account; ``manual``: needs an account, a registration or a
#: signed data use agreement; ``token``: downloadable with the researcher's own API key.
Access = Literal["open", "manual", "token"]
Fit = Literal["strong", "partial", "weak"]
#: Why the search ran: a dataset for a run without one, or a suggestion beside the run's dataset.
Purpose = Literal["primary", "new_direction", "missing_construct", "replication", "power"]


class Concept(ContractModel):
    """One thing the data must measure."""

    name: str = Field(min_length=1)
    synonyms: list[str] = Field(min_length=1)
    variable_hints: list[str] = Field(default_factory=list)


class SearchBrief(ContractModel):
    concepts: list[Concept] = Field(min_length=1, max_length=6)
    unit: str | None = None
    population: str | None = None
    geography: str | None = None
    years: str | None = None
    queries: list[str] = Field(min_length=1, max_length=5)


class CandidateColumn(ContractModel):
    name: str
    type: str | None = None
    n_missing: int | None = Field(default=None, ge=0)
    n_distinct: int | None = Field(default=None, ge=0)


class CandidateFile(ContractModel):
    url: str
    filename: str
    format: str  # a format the dataset reader opens: csv, tsv, xlsx, parquet, sav, zsav, dta
    size_bytes: int | None = Field(default=None, ge=0)


class Candidate(ContractModel):
    candidate_id: str  # "C1", "C2", ... in rank order
    source: str  # a key of IMPORT_HOSTS, or "datacite" for a hit no source can download
    repository: str  # "Harvard Dataverse", "ICPSR", ...
    record_id: str
    doi: str | None = None
    title: str
    source_url: str
    access: Access
    access_note: str | None = None  # what access needs, for a manual candidate
    license: str | None = None
    file: CandidateFile | None = None  # an open candidate always has one
    n_rows: int | None = Field(default=None, ge=0)
    n_columns: int | None = Field(default=None, ge=0)
    columns: list[CandidateColumn] = Field(default_factory=list)
    concept_columns: dict[str, str | None] = Field(default_factory=dict)
    coverage: float | None = Field(
        default=None, ge=0, le=1
    )  # None when the source lists no columns
    fit: Fit
    why: str
    limits: str = ""


class Candidates(ContractModel):
    schema_id: Literal["dataset.candidates/v1"] = Field(DATASET_CANDIDATES, alias="schema")
    purpose: Purpose = "primary"
    brief: SearchBrief
    candidates: list[Candidate]
    gaps: list[str] = Field(default_factory=list)
