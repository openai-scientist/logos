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
    "DATASET_DATA_SUGGESTIONS",
    "EXPERIMENT_DESIGN_DATA_SUGGESTIONS",
    "Access",
    "Candidate",
    "CandidateColumn",
    "CandidateFile",
    "Candidates",
    "Concept",
    "DataSuggestions",
    "Fit",
    "NextRunDirection",
    "Purpose",
    "SearchBrief",
]

DATASET_CANDIDATES = "dataset.candidates/v1"
DATASET_DATA_SUGGESTIONS = "dataset.data_suggestions/v1"
EXPERIMENT_DESIGN_DATA_SUGGESTIONS = "experiment_design.data_suggestions/v1"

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
    format: str  # a format the Platform takes on upload: csv, tsv, xlsx, sav, zsav, dta, zip
    size_bytes: int | None = Field(default=None, ge=0)
    member: str | None = None  # for a zip: the data file the Platform will read from it
    member_size_bytes: int | None = Field(default=None, ge=0)  # its unpacked size
    # What the repository says the file is, so a download can be checked against it. Named for
    # whose value it is: the version's own ``sha256`` is of the bytes as stored and its
    # ``content_sha256`` is of the data, and neither is this. None when the repository publishes
    # no digest, which is a state to record rather than a failure.
    published_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    published_md5: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")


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


class DataSuggestions(ContractModel):
    """Reference datasets that a stage suggests beside its own output, one list per purpose.

    The dataset stage suggests datasets for new hypothesis directions; experiment design suggests
    datasets for replication, missing constructs and larger samples. They never gate, import or
    change the run's dataset or plan.
    """

    schema_id: Literal["dataset.data_suggestions/v1", "experiment_design.data_suggestions/v1"] = (
        Field(EXPERIMENT_DESIGN_DATA_SUGGESTIONS, alias="schema")
    )
    suggestions: list[Candidates]


class NextRunDirection(ContractModel):
    """A hypothesis direction that needs a public dataset outside the run, for a later run."""

    origin: Literal["data_suggestion"]
    statement: str
    candidate_id: str
    title: str
    doi: str | None = None
    source_url: str
