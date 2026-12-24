"""Typed bodies of the dataset artifacts that hypothesis and experiment design read.

The data card follows the Variable View of IBM SPSS Statistics: each variable has a name, a storage
type, a label, value labels, user-missing values, a measurement level and a role. An attribute that
was not read from the file says where it came from (``*_source``), so a reader can tell a fact of
the file from a guess of code or of a model.

Only aggregates appear in these artifacts. No row of the data is ever copied into one, and a
category with fewer than ``min_cell`` rows shows no count.

Every model allows extra fields, so the dataset engine may add fields without a contract change.
"""

from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from logos_contract.base import ContractModel

DATASET_DATA_CARD = "dataset.data_card/v1"

__all__ = [
    "DATASET_DATA_CARD",
    "NUMERIC_MEASURES",
    "AttributeSource",
    "Chosen",
    "DataSource",
    "Decision",
    "Measure",
    "Question",
    "Split",
    "Summary",
    "ValueLabel",
    "Variable",
]

#: Where an attribute comes from: the data file itself (for example SPSS metadata), a codebook the
#: researcher supplied, a rule in code, a model, or the researcher at a gate.
AttributeSource = Literal["file", "codebook", "code", "llm", "researcher"]
#: SPSS measurement level, and ``count`` for a whole number of events.
Measure = Literal["nominal", "ordinal", "scale", "count"]
#: The measures a program reads as numbers: a count is a number, not a set of groups.
NUMERIC_MEASURES: tuple[Measure, ...] = ("scale", "count")


class _Open(ContractModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class ValueLabel(ContractModel):
    """One stored value of a categorical variable, in the order of the scale for an ordinal one."""

    value: str  # as stored: "1", "Remote", "Less than 1 year"
    label: str | None = None
    # None when withheld: below the card's min_cell, or the count that would give a small one back
    count: int | None = Field(default=None, ge=0)
    missing: bool = False  # a user-missing code (SPSS "Missing" column), e.g. "NA", "-99"


class Summary(ContractModel):
    """Univariate statistics over all rows. Code computes them; a model never writes a number."""

    # None on a published card when the count, or the count it is the complement of, is between
    # 1 and the card's min_cell minus 1
    n_valid: int | None = Field(ge=0)
    n_missing: int | None = Field(ge=0)  # system-missing (empty) plus user-missing codes
    n_distinct: int | None = Field(default=None, ge=0)
    # Cells equal to 0 in a numeric column, None for another column or when withheld as small
    # (the count, or the rows left of ``n_zero_of``). Whether a 0 is a value or stands for a
    # measure nobody took is a reading, not a count. On a published card it is counted over the
    # exploration rows of the run's split, and ``n_zero_of`` is the filled cells of those rows.
    n_zero: int | None = Field(default=None, ge=0)
    n_zero_of: int | None = Field(default=None, ge=0)
    # Where the statistics of a numeric column were read: "exploration rows" once the run's rows
    # are split, otherwise they are None. The file's own statistics hold the confirmation rows.
    statistics_scope: str | None = None
    mean: float | None = None
    sd: float | None = None
    min: float | None = None
    p25: float | None = None
    median: float | None = None
    p75: float | None = None
    max: float | None = None


class Variable(_Open):
    name: str = Field(min_length=1)  # exact column name in the file
    position: int = Field(ge=0)
    type: Literal["numeric", "string", "date"]  # storage type after ingest
    label: str | None = None
    label_source: AttributeSource | None = None
    measure: Measure
    measure_source: AttributeSource
    # SPSS roles. "none" for identifiers and free text; the analysis role comes with a question.
    role: Literal["input", "target", "both", "none", "partition", "split"] = "input"
    # What the cells hold beyond the storage type: one answer, several answers joined by
    # ``delimiter`` (SPSS multiple response set), free text, or a row identifier.
    kind: Literal["single", "multi_response", "free_text", "identifier"] = "single"
    delimiter: str | None = None
    values: list[ValueLabel] = Field(default_factory=list)
    values_source: AttributeSource | None = None
    missing_values: list[str] = Field(default_factory=list)  # user-missing codes
    missing_source: AttributeSource | None = None
    summary: Summary
    # Code flags: high_missing, constant, near_unique, possible_pii, numeric_with_text_codes, ...
    flags: list[str] = Field(default_factory=list)
    description: str | None = None  # what the variable measures, in words (model or codebook)
    concept: str | None = None  # the construct it measures: "job satisfaction"
    # What an empty cell means when it is not "missing": "0" for a question left blank on a zero.
    blank_means: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "Variable":
        if self.kind == "multi_response" and not self.delimiter:
            raise ValueError(f"{self.name}: a multi_response variable needs its delimiter")
        if self.measure == "scale" and self.type == "string" and self.kind == "single":
            if "numeric_with_text_codes" not in self.flags:
                raise ValueError(f"{self.name}: a scale variable stored as text needs a flag")
        return self


class DataSource(ContractModel):
    filename: str = Field(min_length=1)  # the file the researcher uploaded
    format: Literal["csv", "tsv", "xlsx", "sav", "zsav", "dta", "parquet"]
    sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")  # of the uploaded file
    size_bytes: int | None = Field(default=None, ge=0)
    dataset_version_id: str | None = None  # the Platform dataset version
    member: str | None = None  # the data file inside an uploaded .zip
    sheet: str | None = None  # the sheet of a workbook
    encoding: str | None = None
    delimiter: str | None = None
    codebook: str | None = None  # file name of the codebook that labelled variables
    license: str | None = None
    citation: str | None = None
    # A dataset read through a connection: its kind, when it was read (UTC, ISO 8601) and what
    # was read. The text of a query is never here.
    connection_kind: str | None = None
    fetched_at: str | None = None
    selection: Literal["table", "query", "timeseries"] | None = None


class Split(ContractModel):
    """Rows split once, before anyone looks at relations between variables. A split by unit draws
    once per unit of ``unit_column``, so no unit has rows in two parts."""

    method: Literal["random_rows", "by_unit"] = "random_rows"
    unit_column: str | None = None  # the column of the units; set when the method is by_unit
    # the rule that drew rows of a copy together: "identity" (exact duplicates only); a split that
    # names none was drawn with "pattern" (a shared pattern of covariates) and is rebuilt that way
    copy_rule: Literal["identity", "pattern"] | None = None
    seed: int
    exploration_fraction: float = Field(ge=0, lt=1)  # 0 when the run keeps no exploration rows
    n_exploration: int = Field(ge=0)
    n_confirmation: int = Field(ge=0)
    # the rows kept back from the search and from the confirmation; left out when none is
    n_reserve: int = Field(0, ge=0, exclude_if=lambda value: not value)
    # sha256 of the labels of the split the run uses; before the run decides one, of
    # numpy.packbits(exploration_mask).tobytes()
    mask_sha256: str | None = None


class Decision(ContractModel):
    """A question about the data that a researcher (or, in auto mode, the agent) settled."""

    question: str = Field(min_length=1)
    variables: list[str] = Field(default_factory=list)
    option: str  # id of the chosen option; "other" when the researcher typed the answer
    label: str
    note: str = ""  # what the researcher typed
    by: Literal["researcher", "agent"]


class Question(_Open):
    """A research question the dataset can answer, in variables of the data card."""

    id: str = Field(min_length=1)  # "Q1", "Q2", ...
    text: str = Field(min_length=1)
    variables: list[str] = Field(min_length=1)  # names in the data card
    rationale: str | None = None
    n_complete: int | None = Field(default=None, ge=0)  # code: rows valid on every variable
    source: Literal["llm", "researcher"] = "llm"


class Chosen(ContractModel):
    """The question the researcher settled on."""

    question_id: str = Field(min_length=1)
    text: str = Field(min_length=12)
    # proposed: a question the engine proposed; researcher_refined: the researcher's wording of one.
    source: Literal["proposed", "researcher_refined"]
