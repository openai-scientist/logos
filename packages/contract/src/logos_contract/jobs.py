"""Jobs that an engine queues on the Platform and a runner computes next to the data.

A job result holds aggregates only. No data row appears in a request or a result.
"""

from typing import Any, Literal, get_args

from pydantic import ConfigDict, Field, model_validator

from .artifacts.dataset import (
    DataCard,
    DataSource,
    Disclosure,
    Measure,
    Split,
    Summary,
    Variable,
)
from .artifacts.experiment_design import IndexedExperiment
from .base import ContractModel
from .handoff import AnalysisPlan, DatasetSnapshot, Lock

JobKind = Literal["profile", "table", "describe", "execution"]
JobStatus = Literal["done", "not_computed", "snapshot_changed", "failed_technical"]
NotComputed = Literal[
    "missing_variable",
    "levels",
    "too_few_rows",
    "not_converged",
    "separation",
    "disclosure",
    "split_mismatch",
    "snapshot_changed",
    "unsupported",
    "error",
    "design_unsupported",
    "design_invalid",
    "undeclared_column",
    "sandbox_unavailable",
    "calibration_failed",
    "bundle_mismatch",
    "budget_exhausted",
    "plan_sealed",
]
Diagnostic = Literal[
    "expected_cell_below_5",
    "separation",
    "not_converged",
    "vif_above_10",
    "heteroscedasticity",
    "few_clusters",
]

__all__ = [
    "Diagnostic",
    "DiagnosticResult",
    "Disclosure",
    "Estimate",
    "ExecutionAsk",
    "ExposureScanArgs",
    "IngestReport",
    "JobKind",
    "JobContext",
    "JobLimits",
    "JobRequest",
    "JobResult",
    "JobState",
    "JobStatus",
    "LeakageArgs",
    "LeakageRows",
    "NegativeControl",
    "NotComputed",
    "ProfileAsk",
    "ProfileOptions",
    "ProfileResult",
    "Recomputed",
    "TableAsk",
    "TableCall",
    "TableOp",
    "TableRecipe",
]


class JobLimits(ContractModel):
    max_seconds: int = Field(1800, gt=0)


class JobContext(ContractModel):
    """Optional display context for a Local Node live run; contains no research prompt or data."""

    run_id: str
    stage: str
    step_key: str | None = None
    step_index: int | None = Field(default=None, ge=1)
    steps_total: int | None = Field(default=None, ge=1)
    step_label: str | None = None


class ProfileOptions(ContractModel):
    min_cell: int = Field(5, ge=1)
    high_missing: float = Field(0.5, gt=0, le=1)
    max_levels: int = Field(30, ge=2)
    text_codes_max: int = Field(5, ge=0)
    numeric_share: float = Field(0.98, gt=0, le=1)
    ordinal_max_levels: int = Field(11, ge=2)
    exploration_fraction: float = Field(0.3, gt=0, lt=1)
    max_unpacked_bytes: int = Field(1_500_000_000, ge=1)


class ProfileAsk(ContractModel):
    options: ProfileOptions
    filename: str  # the original file name; the format is detected from it
    # non-empty: recompute these variables' summaries as given and report which of their
    # missing_values codes occur in the column; empty: profile the whole file
    variables: list[Variable] = []


#: The computations a ``table`` job may ask for. Each returns aggregates of one table only.
TableOp = Literal[
    "quality",
    "keys",
    "hash",
    "missingness",
    "text_variants",
    "checks",
    "order_candidates",
    "recipe",
    "complete",
    "leakage",
    "overlap",
    "relations",
    "covariate_screen",
    "collinearity",
    "unit_icc",
    "dominance",
    "screening",
    "cross_rules",
    "exposure_scan",
    "lead_scan",
    "marginals",
    "balance",
    "positivity",
    "sparsity",
    "missing_by",
    "reliability",
    "estimate",
    "partial_association",
]


LEAKAGE_NODE_FAMILY = "leakage_screen"
MAX_LEAKAGE_COLUMNS = 2_000
EXPOSURE_SCAN_NODE_FAMILY = "exposure_scan"
MAX_EXPOSURE_CALLS = 16
MAX_EXPOSURE_PAIRS = 512
MAX_SCAN_OUTCOMES = 16
MAX_SCAN_ADJUSTMENTS = 16
MAX_SCAN_LEVELS = 20
MAX_SCAN_ROWS = 4_194_304
LEAKAGE_FLAG = "near-perfect prediction: leakage suspect"


# Local Node supports a registered disclosure family for each of these table operations.
DESIGN_NODE_FAMILY_FOR: dict[TableOp, str] = {
    "relations": "design_relations",
    "covariate_screen": "covariate_screen",
    "collinearity": "collinearity",
    "unit_icc": "unit_icc",
}


class LeakageRows(ContractModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    seed_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    fractions: dict[Literal["exploration", "confirmation", "reserve"], float]
    unit_column: str | None = None
    outcomes: list[str] = Field(default_factory=list, max_length=MAX_LEAKAGE_COLUMNS)
    parts: list[Literal["exploration"]] = Field(min_length=1, max_length=1)

    @model_validator(mode="after")
    def _split(self) -> "LeakageRows":
        fractions = self.fractions
        if (
            not all(0 <= f <= 1 for f in fractions.values())
            or not fractions.get("exploration")
            or not fractions.get("confirmation")
            or abs(sum(fractions.values()) - 1) > 1e-8
            or len(set(self.outcomes)) != len(self.outcomes)
        ):
            raise ValueError("invalid exploration split")
        return self


class LeakageArgs(ContractModel):
    """The Local Node's single, exploration-only leakage call."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    outcome: str
    columns: list[str] = Field(max_length=MAX_LEAKAGE_COLUMNS)
    threshold: float = Field(gt=0, le=1)
    mask_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    rows: LeakageRows

    @model_validator(mode="after")
    def _columns(self) -> "LeakageArgs":
        if (
            self.outcome in self.columns
            or self.outcome == self.rows.unit_column
            or len(set(self.columns)) != len(self.columns)
        ):
            raise ValueError("invalid leakage columns")
        return self


class ExposureScanArgs(ContractModel):
    """One bounded call on the recorded exploration split of a Local Node snapshot."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    outcomes: list[str] = Field(min_length=1, max_length=MAX_SCAN_OUTCOMES)
    exposures: list[str] = Field(max_length=MAX_EXPOSURE_PAIRS)
    adjust: dict[str, list[str]] = Field(default_factory=dict, max_length=MAX_SCAN_OUTCOMES)
    cluster: str | None = None
    min_rows: int = Field(ge=3, le=MAX_SCAN_ROWS)
    min_cell: int = Field(ge=1, le=1000)
    max_levels: int = Field(default=10, ge=2, le=MAX_SCAN_LEVELS)
    rows: LeakageRows
    mask_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _variables(self) -> "ExposureScanArgs":
        if (
            len(self.outcomes) != len(set(self.outcomes))
            or len(self.exposures) != len(set(self.exposures))
            or self.cluster != self.rows.unit_column
            or self.cluster
            in {
                *self.outcomes,
                *self.exposures,
                *(c for cols in self.adjust.values() for c in cols),
            }
            or any(
                outcome not in self.outcomes
                or len(columns) > MAX_SCAN_ADJUSTMENTS
                or len(columns) != len(set(columns))
                for outcome, columns in self.adjust.items()
            )
        ):
            raise ValueError("invalid exposure scan variables")
        return self

    def pairs(self) -> list[tuple[str, str]]:
        return [(o, e) for o in self.outcomes for e in self.exposures if o != e]


class TableCall(ContractModel):
    op: TableOp
    args: dict[str, Any] = {}


class TableRecipe(ContractModel):
    """Cleaning steps applied to the table, in order, before the calls; ``checks`` are the data
    checks a step cites."""

    steps: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []


class TableAsk(ContractModel):
    """Calls over one table, computed where the table is; one answer per call, in order."""

    filename: str  # the original file name; the format is detected from it
    max_unpacked_bytes: int = Field(1_500_000_000, ge=1)
    recipe: TableRecipe | None = None
    calls: list[TableCall] = Field(min_length=1)
    # The run's state and column roles, from which the runner refuses a call that reads the
    # outcome with another column before unseal. A call that names its own outcome or exposure
    # uses that name.
    unsealed: bool = False
    outcome: str | None = None
    exposure: str | None = None
    # The exposure is shuffled among the rows of each group of ``scramble_within`` (all rows when
    # empty) before the calls, so that a read of the outcome with other columns, which is allowed
    # before unseal only for such a table, holds no relation with the real exposure.
    scramble_exposure: bool = False
    scramble_within: list[str] = []
    scramble_seed: int = 0
    # The outcomes of a locked analysis whose results are sealed. While it names any and the run is
    # not unsealed, a call on rows other than the exploration part answers only when its operation
    # is outcome-blind and declares every one of them, and an answer that changes when their
    # values are shuffled among their rows is withheld.
    blind_outcomes: list[str] = []


class ExecutionAsk(ContractModel):
    """A stage's prelude or one program, computed where the table is. The Node derives the row
    parts from ``snapshot``; no row label travels."""

    op: Literal["prelude", "program"]
    filename: str  # the original file name; the format is detected from it
    max_unpacked_bytes: int = Field(1_500_000_000, ge=1)
    snapshot: DatasetSnapshot
    plan: AnalysisPlan
    lock: Lock | None = None
    min_cell: int = Field(ge=1)
    program: IndexedExperiment | None = None  # "program"
    card: DataCard | None = None  # "program"
    seed: int = 0
    permutation_k: int = Field(0, ge=0)
    kind: str = "main"
    merge_rare_below: int | None = None

    @model_validator(mode="after")
    def _program_has_its_inputs(self) -> "ExecutionAsk":
        if self.op == "program" and (self.program is None or self.card is None):
            raise ValueError("a program op carries its program and card")
        return self


class JobRequest(ContractModel):
    kind: JobKind
    dataset_version_id: str
    snapshot_sha256: str  # the file the job must find
    profile: ProfileAsk | None = None  # "profile"
    table: TableAsk | None = None  # "table"
    execution: ExecutionAsk | None = None  # "execution"
    disclosure: Disclosure = "standard"  # the Platform sets it from the dataset version
    limits: JobLimits = JobLimits()
    # Added by the Platform when a Local Node claims the job. Older runners ignore it.
    context: JobContext | None = None

    @model_validator(mode="after")
    def _kind_has_its_inputs(self) -> "JobRequest":
        if self.kind == "profile" and self.profile is None:
            raise ValueError("a profile job carries its profile ask")
        if self.kind == "table" and self.table is None:
            raise ValueError("a table job carries its table ask")
        if self.kind == "execution" and self.execution is None:
            raise ValueError("an execution job carries its execution ask")
        return self


class IngestReport(ContractModel):
    """Everything a file says about itself but its cells."""

    source: DataSource
    labels: dict[str, str] = {}
    label_sources: dict[str, str] = {}
    value_labels: dict[str, dict[str, str]] = {}
    user_missing: dict[str, list[str]] = {}
    measures: dict[str, Measure] = {}
    gaps: list[str] = []
    warnings: list[str] = []
    # member, matched, unmatched and unmatched_total of the codebook a zip held; None without one
    codebook_match: dict[str, Any] | None = None


class ProfileResult(ContractModel):
    report: IngestReport
    variables: list[Variable]
    n_rows: int = Field(ge=0)
    split: Split  # built by the runner from the true row count
    disclosure: Disclosure


class Recomputed(ContractModel):
    name: str
    summary: Summary
    absent_codes: list[str] = []  # missing_values codes that do not occur in the column


class Estimate(ContractModel):
    model_config = ConfigDict(allow_inf_nan=False)

    metric: str  # "mean_difference", "log_odds_ratio", "cramers_v", ...
    value: float
    ci_low: float
    ci_high: float
    ci90_low: float  # the 1 - 2*alpha interval, for equivalence
    ci90_high: float
    p_value: float
    n_used: int
    min_cell: int | None = None  # smallest cell count a table family used
    residual_df: int | None = None
    # The standard error of ``value`` and the degrees of freedom of its t law (none: normal law),
    # set by the families whose interval is value +/- a quantile * se. The equivalence test reads
    # them; a result without ``se`` is read through its 1 - 2*alpha interval alone.
    se: float | None = Field(default=None, gt=0)
    df: float | None = Field(default=None, gt=0)


class DiagnosticResult(ContractModel):
    model_config = ConfigDict(allow_inf_nan=False)

    check: Diagnostic
    value: float | None = None
    bad: bool


class NegativeControl(ContractModel):
    k: int
    n_significant: int


class NodeReceipt(ContractModel):
    """What a Local Node signed for one release. `body_json` is the exact signed text; the
    Platform checks `signature` (hex Ed25519) with the key the Node paired with."""

    body_json: str = Field(max_length=262144)
    signature: str = Field(pattern=r"^[0-9a-f]{128}$")


class JobResult(ContractModel):
    status: JobStatus
    error: str | None = None  # exception type and phase only, e.g. "ValueError in prepare"
    runner_version: str
    profile: ProfileResult | None = None  # "profile"
    recomputed: list[Recomputed] | None = None  # "profile" with variables
    table: list[dict[str, Any]] | None = None  # "table": one answer per call, in order
    # "execution": a prelude's content_sha256, lock_check, rehearsal and cards, or exactly the
    # program result dict, without timings.
    execution: dict[str, Any] | None = None
    # What computed the job: the runner build, the Python and library versions it imported.
    # Absent on results of older runners.
    environment: dict[str, str] | None = None
    # A Local Node that paired with a key signs every released result.
    receipt: NodeReceipt | None = None

    @model_validator(mode="after")
    def fixed_not_computed_reason(self) -> "JobResult":
        if self.status == "not_computed" and self.error not in get_args(NotComputed):
            raise ValueError("A not_computed result requires a fixed NotComputed reason")
        return self


class JobState(ContractModel):
    """What an engine sees when it polls."""

    job_id: str
    state: Literal["queued", "running", "finished"]
    result: JobResult | None = None
    # Why a job does not progress: a queued job whose runner is offline, or a running job whose
    # result a person reviews on the Local Node before it may leave the machine.
    waiting: Literal["runner_offline", "release_review", "node_review"] | None = None
