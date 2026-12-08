"""Jobs that an engine queues on the Platform and a runner computes next to the data.

A job result holds aggregates only. No data row appears in a request or a result.
"""

from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from .artifacts.dataset import (
    DataSource,
    Disclosure,
    Measure,
    Split,
    Summary,
    Variable,
)
from .artifacts.experiment_design import (
    PAIR_KINDS,
    DropRows,
    MissingCodes,
    RowFilter,
    Transform,
)
from .base import ContractModel
from .disclosure import DEFAULT_MIN_CELL
from .envelope import EnvelopeReceipt, result_sha256

#: What a bundle job is for. ``explore`` runs ``analyze`` on the exploration rows; ``search``
#: scores the bundle's fit hooks by k-fold on the exploration rows and returns no estimate;
#: ``confirm`` runs ``analyze`` once on the confirmation rows, for the code a commit names.
BundlePurpose = Literal["explore", "search", "confirm"]
#: The transforms a bundle ask may have the runner make a column with.
DERIVE_KINDS = (
    *PAIR_KINDS,
    "log",
    "zscore",
    "scale_sum",
    "scale_mean",
    "binarize",
    "collapse",
    "reverse",
    "at_least",
)
#: Why a confirm bundle gave no result, the only account of it before the unseal.
ConfirmFailure = Literal[
    "code_error", "timeout", "not_converged", "mismatch", "firewall", "unavailable", "other"
]
JobKind = Literal["profile", "table", "bundle"]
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
    "timeout",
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
    "BundleAsk",
    "BundleControl",
    "BundleDiagnostics",
    "BundleError",
    "BundleErrorType",
    "BundleEstimate",
    "BundleHook",
    "BundlePurpose",
    "BundleResult",
    "ConfirmFailure",
    "BundleSplit",
    "Diagnostic",
    "DiagnosticResult",
    "Disclosure",
    "Estimate",
    "IngestReport",
    "JobKind",
    "JobLimits",
    "JobRequest",
    "JobResult",
    "JobState",
    "JobStatus",
    "NegativeControl",
    "NotComputed",
    "ProfileAsk",
    "ProfileOptions",
    "ProfileResult",
    "Recomputed",
    "RefusalCause",
    "RefusalRule",
    "TableAsk",
    "TableCall",
    "TableOp",
    "TableRecipe",
]

#: The largest data file a run unpacks from a zip; the upload refuses one above it.
MAX_UNPACKED_BYTES = 1_500_000_000


class JobLimits(ContractModel):
    max_seconds: int = Field(1800, gt=0)


class ProfileOptions(ContractModel):
    min_cell: int = Field(DEFAULT_MIN_CELL, ge=1)
    high_missing: float = Field(0.5, gt=0, le=1)
    max_levels: int = Field(30, ge=2)
    text_codes_max: int = Field(5, ge=0)
    numeric_share: float = Field(0.98, gt=0, le=1)
    ordinal_max_levels: int = Field(11, ge=2)
    exploration_fraction: float = Field(0.3, gt=0, lt=1)
    max_unpacked_bytes: int = Field(MAX_UNPACKED_BYTES, ge=1)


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
    "leverage",
    "residuals",
    "influence",
    "spread",
    "form",
]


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
    max_unpacked_bytes: int = Field(MAX_UNPACKED_BYTES, ge=1)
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
    # The digest of the part labels of the run's split (the data card's ``split.mask_sha256``),
    # set by the Platform, never by the stage. While it is set, a call whose ``rows`` or ``split``
    # labels the rows otherwise is not computed, so no call reads confirmation rows by naming
    # its own fractions.
    split_mask_sha256: str | None = None
    # The run's split as the stage states it (``seed_sha256``, ``fractions``, ``unit_column``,
    # ``outcomes``), so that before the Lock a call that reads the values of a column reads the
    # exploration rows and no others: every column may be an outcome. The runner seeds it with the
    # digest of the file. None: the run has no split yet, and every row is read.
    split: dict[str, Any] | None = None


class BundleSplit(ContractModel):
    """The run's split as the stage states it. It names no part and no seed: the runner seeds it
    with the digest of the file and hands the bundle the exploration rows and no others."""

    fractions: dict[str, float]
    unit_column: str | None = None
    outcomes: list[str] = []
    copy_rule: str | None = None  # the rule that drew the split; absent: the legacy rule


class BundleControl(ContractModel):
    """The negative control: ``k`` runs of the bundle with the ``exposure`` columns permuted."""

    exposure: list[str] = Field(min_length=1)
    k: int = Field(ge=1, le=200)
    seed: int = 0
    alpha: float = Field(0.05, gt=0, lt=1)


#: The version of the input a bundle is prepared with. A bundle that names no ``input`` is handed
#: the stored columns as before: code committed before the input specification keeps that.
INPUT_VERSION = 1


class BundleInput(ContractModel):
    """What the code is handed, prepared as the registry prepares the frame of an analysis: the
    snapshot's cleaning recipe, the data card's missing codes, the population filters, the rows
    the researcher read as unmeasured, the codes a program reads as missing, the derived columns
    of the ask, then the complete cases over ``complete_on``. With the ask's ``columns`` and
    ``derive`` it is the whole input of the code, and its digest (``input_digest``) is bound to
    the code's hash by a commit."""

    version: int = Field(INPUT_VERSION, ge=1, le=INPUT_VERSION)
    recipe: TableRecipe | None = None
    declared_missing: dict[str, list[str]] = {}
    population: list[RowFilter] = []
    drop_rows: list[DropRows] = []
    missing_codes: list[MissingCodes] = []
    complete_on: list[str] = []


class BundleAsk(ContractModel):
    """Analysis code run in the sandbox over the exploration rows of one table.

    ``code`` defines ``analyze(frame) -> dict``; the frame holds the ``columns`` of the
    exploration rows only."""

    filename: str  # the original file name; the format is detected from it
    max_unpacked_bytes: int = Field(MAX_UNPACKED_BYTES, ge=1)
    code: str = Field(min_length=1, max_length=200_000)
    columns: list[str] = Field(min_length=1)
    # Columns the plan derives from columns of the file (a ratio, difference, product, log, z-score,
    # scale, binarized, collapsed or reversed column with an ``into``), in order. The runner makes
    # them on the rows of the part it hands over, from the recipe, so a z-score never reads the
    # other part's rows. A name made here may stand in ``columns``, ``outcome`` and ``exposure``;
    # the columns it reads need not.
    derive: list[Transform] = []
    # How the part is prepared before ``derive`` and the columns are taken. None: the stored
    # columns as they are (code committed before the input specification).
    input: BundleInput | None = None
    split: BundleSplit
    control: BundleControl | None = None
    # The digest of the part labels of the run's split, set by the Platform, never by the stage.
    # The runner computes nothing unless the split the ask states labels the rows this way.
    split_mask_sha256: str | None = None
    purpose: BundlePurpose = "explore"
    # ``search``: the folds the harness scores the bundle's fit hooks over, and the columns it
    # scores them against. The outcome and the exposure are columns of ``columns``.
    folds: int = Field(5, ge=2, le=10)
    outcome: str | None = None
    exposure: str | None = None
    # ``confirm``: the SHA-256 of the code a commit entry of the envelope holds. Set by the
    # Platform from that entry, never by the stage; the runner computes nothing on the
    # confirmation rows unless the SHA-256 of ``code`` is this.
    commit_sha256: str | None = None
    # The smallest number of rows a level of the exposure, or an estimate's own support, may have
    # for the result to leave the runner.
    min_cell: int = Field(DEFAULT_MIN_CELL, ge=1)
    # The columns the dataset recorded as a measurement (a scale or a count), set
    # by the stage from the dataset's dictionary, never from the code. Such a column has no levels
    # to count, however few distinct values it has.
    measured: list[str] = []

    @model_validator(mode="after")
    def _purpose_has_its_inputs(self) -> "BundleAsk":
        for step in self.derive:
            if step.kind not in DERIVE_KINDS or not step.into:
                raise ValueError(
                    f"a derived column is made by {', '.join(DERIVE_KINDS)} into a name"
                )
        if self.purpose != "explore" and self.control is not None:
            raise ValueError("only an explore bundle runs the negative control")
        if self.purpose == "search":
            if self.outcome is None or self.outcome not in self.columns:
                raise ValueError("a search bundle names its outcome among its columns")
            if self.exposure is not None and self.exposure not in self.columns:
                raise ValueError("a search bundle names its exposure among its columns")
        return self


def input_digest(ask: BundleAsk) -> str | None:
    """The SHA-256 of what a bundle's code is handed (the input specification, the columns and the
    derived columns); None for a bundle with no input specification."""
    if ask.input is None:
        return None
    return result_sha256(
        {
            "input": ask.input.model_dump(mode="json"),
            "columns": list(ask.columns),
            "derive": [step.model_dump(mode="json") for step in ask.derive],
        }
    )


def input_columns(ask: BundleAsk) -> set[str]:
    """Every column of the file an ask names: the columns handed over, the ones a derived column
    is made from and the ones the input specification reads. A refusal may name any of them."""
    named = {
        *ask.columns,
        *ask.split.outcomes,
        *([ask.split.unit_column] if ask.split.unit_column else []),
        *(n for step in ask.derive for n in step.variables),
    }
    if ask.input is not None:
        named |= {
            *(c.variable for c in ask.input.population),
            *(n for rule in ask.input.drop_rows for n in (rule.variable, *rule.when_above)),
            *(r.variable for r in ask.input.missing_codes),
            *ask.input.complete_on,
        }
    return named


class JobRequest(ContractModel):
    kind: JobKind
    dataset_version_id: str
    snapshot_sha256: str  # the file the job must find
    profile: ProfileAsk | None = None  # "profile"
    table: TableAsk | None = None  # "table"
    bundle: BundleAsk | None = None  # "bundle"
    disclosure: Disclosure = "standard"  # the Platform sets it from the dataset version
    limits: JobLimits = JobLimits()

    @model_validator(mode="after")
    def _kind_has_its_inputs(self) -> "JobRequest":
        if self.kind == "profile" and self.profile is None:
            raise ValueError("a profile job carries its profile ask")
        if self.kind == "table" and self.table is None:
            raise ValueError("a table job carries its table ask")
        if self.kind == "bundle" and self.bundle is None:
            raise ValueError("a bundle job carries its bundle ask")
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


#: The exception types a bundle failure may name. Any other type leaves as ``Error``, so the name
#: of an exception the bundle made up cannot carry a cell out.
BundleErrorType = Literal[
    "Error",
    "BadOutput",
    "undeclared_column",
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "ConnectionError",
    "FileNotFoundError",
    "FloatingPointError",
    "ImportError",
    "IndentationError",
    "IndexError",
    "KeyError",
    "LinAlgError",
    "LookupError",
    "MemoryError",
    "MissingDataError",
    "ModuleNotFoundError",
    "NameError",
    "NotImplementedError",
    "OSError",
    "OverflowError",
    "PatsyError",
    "PerfectSeparationError",
    "PermissionError",
    "RecursionError",
    "RuntimeError",
    "StopIteration",
    "SyntaxError",
    "SystemExit",
    "TimeoutError",
    "TypeError",
    "UnboundLocalError",
    "ValueError",
    "ZeroDivisionError",
]


class BundleEstimate(ContractModel):
    """The estimate a bundle returned, with its 95 % and 1 - 2*alpha intervals and, when its
    analyze returned one, the p-value of the bundle's own test. An answer on the exploration rows
    is exploratory whatever its p-value."""

    model_config = ConfigDict(allow_inf_nan=False)

    value: float
    ci_low: float
    ci_high: float
    ci90_low: float
    ci90_high: float
    n_used: int = Field(ge=0)
    p_value: float | None = Field(default=None, ge=0, le=1, exclude_if=lambda value: value is None)


#: The hooks a search bundle must define; a bundle that lacks one names it in its failure.
BundleHook = Literal["fit_outcome", "predict_outcome", "fit_exposure", "predict_exposure"]


class BundleError(ContractModel):
    """Where a bundle failed: the exception type, the line of the bundle and the phase only. An
    import that failed adds the top-level module it named, when the runner's closed list of module
    names holds it; a search bundle that lacks a hook adds the hook's name from the closed list of
    four; the text of the exception leaves only after the runner dropped every number and quoted
    literal from it, so a value of the data cannot ride on it."""

    type: BundleErrorType
    line: int | None = Field(default=None, ge=1)
    phase: Literal["load", "import", "analyze", "control"]
    module: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,60}$")
    hook: BundleHook | None = None
    message: str | None = Field(default=None, max_length=200)


class BundleDiagnostics(ContractModel):
    """What the harness measured on the held-out folds of a search bundle. The harness computes
    every field from the predictions the bundle's hooks gave; the bundle reports no score. A field
    the bundle's hooks could not give is none."""

    model_config = ConfigDict(allow_inf_nan=False)

    outcome_cv_loss: float | None = Field(default=None, ge=0)  # mean squared error
    exposure_cv_loss: float | None = Field(default=None, ge=0)  # log loss, or squared error
    overlap_outside_share: float | None = Field(default=None, ge=0, le=1)
    smd_max: float | None = Field(default=None, ge=0)
    # Why a measure above is none because it does not apply, never because it is zero: a
    # continuous exposure has no overlap or balance, a coded exposure ("yes"/"no") is not read as
    # a number, and a search with no exposure has no exposure loss.
    not_applicable: dict[
        Literal["exposure_cv_loss", "overlap_outside_share", "smd_max"],
        Literal["no_exposure", "exposure_not_binary", "no_covariate", "exposure_not_numeric"],
    ] = {}
    # The state of each measure. Only "computed" can pass a bound and "not_applicable" is no
    # bound; "not_computed" (could apply, was not), "failed" (not finite) and "indeterminate"
    # (computed but cannot be judged, such as too few rows in an exposure group) never pass.
    # Absent on results of older runners.
    status: dict[
        Literal["exposure_cv_loss", "overlap_outside_share", "smd_max"],
        Literal["computed", "not_applicable", "not_computed", "failed", "indeterminate"],
    ] = {}
    # Why a measure is not_computed, failed or indeterminate.
    status_reason: dict[
        Literal["exposure_cv_loss", "overlap_outside_share", "smd_max"],
        Literal["no_fold_scored", "exposure_levels", "non_finite", "too_few_rows"],
    ] = {}
    converged: bool
    fold_failures: int = Field(ge=0)
    # The first fold whose hooks raised: its exception type, line in the bundle and scrubbed text.
    fold_error: BundleError | None = None
    folds: int = Field(ge=2)


class BundleResult(ContractModel):
    n_rows: int = Field(ge=0)  # the rows of the part the bundle was given
    # The distinct units (persons) of those rows when the split names a unit column; none without
    # one, and none when fewer than ``min_cell`` units. The runner counts it, so two computations
    # of one analysis can be told apart by what their ``n_used`` counts.
    n_units: int | None = Field(default=None, ge=0, exclude_if=lambda value: value is None)
    # For each column the ask derived, the rows of the part where it is empty (a source missing, or
    # undefined such as a ratio over 0); none when fewer than ``min_cell`` rows, so a count of a
    # few rows is not released.
    derived_empty: dict[str, int | None] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    estimate: BundleEstimate | None = None
    negative_control: NegativeControl | None = None
    diagnostics: BundleDiagnostics | None = None  # a search bundle only; it has no estimate
    error: BundleError | None = None
    # Who vouches for the estimate's ``n_used``: the analysis code states it, the runner has not
    # checked it (the code may have dropped rows inside ``analyze``).
    support: Literal["stated_by_code"] | None = None


#: The rule a runner applied when it computed nothing. ``small_exposure_level``: a level of the
#: exposure has fewer than ``min_cell`` rows. ``small_estimate_support``: the estimate rests on
#: fewer than ``min_cell`` rows. ``free_code_at_strict_disclosure``: free code cannot round what it
#: returns. ``code_not_committed``: the code is not the one a commit names. ``column_absent``: the
#: file lacks a column the request named. ``split_differs``: the file's split is not the run's.
#: ``no_rows_in_part``: the part holds no row. ``sandbox_refused``: the sandbox did not run the
#: code. ``code_result_unusable``: the code's result is not a result.
RefusalRule = Literal[
    "small_exposure_level",
    "small_estimate_support",
    "free_code_at_strict_disclosure",
    "code_not_committed",
    "column_absent",
    "split_differs",
    "no_rows_in_part",
    "sandbox_refused",
    "code_result_unusable",
]


class RefusalCause(ContractModel):
    """Why a job computed nothing, as facts the agent can act on. ``column`` is a column the
    request named. A refusal for too few rows carries ``min_cell`` and neither the count nor the
    level, which are the small cell itself."""

    rule: RefusalRule
    column: str | None = Field(default=None, max_length=128)
    min_cell: int | None = Field(default=None, ge=1)


class JobResult(ContractModel):
    status: JobStatus
    error: str | None = None  # exception type and phase only, e.g. "ValueError in prepare"
    runner_version: str
    profile: ProfileResult | None = None  # "profile"
    recomputed: list[Recomputed] | None = None  # "profile" with variables
    table: list[dict[str, Any]] | None = None  # "table": one answer per call, in order
    bundle: BundleResult | None = None  # "bundle"
    not_computed: NotComputed | None = None  # why a "not_computed" job computed nothing
    cause: RefusalCause | None = None  # the rule, column and level behind ``not_computed``
    # With ``missing_variable``: the names the request asked for that the file lacks. They are the
    # request's own names, never a name or a value read from the file.
    missing_columns: list[str] | None = Field(default=None, max_length=64)
    # What computed the job: the runner build, the Python and library versions it imported.
    # Absent on results of older runners.
    environment: dict[str, str] | None = None
    # The id of this computation: the SHA-256 of the request it answered and the runner build that
    # answered it. The Platform keeps it with the result, so a number traces to its computation.
    computation_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    # A confirm bundle's result goes into the envelope and never stays in the job: the job holds
    # this receipt instead, set by the Platform.
    receipt: EnvelopeReceipt | None = None
    # With the receipt: why a confirm did not give a result, as a word of a closed list. It
    # holds no text, row count or value; the full result waits in the envelope.
    confirm_failure: ConfirmFailure | None = None


class JobState(ContractModel):
    """What an engine sees when it polls."""

    job_id: str
    state: Literal["queued", "running", "finished"]
    result: JobResult | None = None
    waiting: Literal["runner_offline"] | None = None  # why a queued job does not start
