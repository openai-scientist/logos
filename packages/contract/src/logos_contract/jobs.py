"""Jobs that an engine queues on the Platform and a runner computes next to the data.

A job result holds aggregates only. No data row appears in a request or a result.
"""

import hashlib
from typing import Any, Literal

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
from .artifacts.experiment_design import AnalysisFamily, ExperimentIndex
from .base import ContractModel

JobKind = Literal["execute", "dry_run", "profile", "count", "agent_trial", "explore", "table"]
JobStatus = Literal["done", "not_computed", "snapshot_changed", "failed_technical"]
RowStatus = Literal["computed", "not_computed"]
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
]
Diagnostic = Literal[
    "expected_cell_below_5",
    "separation",
    "not_converged",
    "vif_above_10",
    "heteroscedasticity",
    "few_clusters",
]
Variant = Literal["no_covariates", "winsorized", "rank_family"]

__all__ = [
    "Bundle",
    "BundleDigest",
    "BundleSeal",
    "BundleSealed",
    "Calibration",
    "CalibrationCheck",
    "Diagnostic",
    "DiagnosticResult",
    "Disclosure",
    "Estimate",
    "ExploreAsk",
    "IngestReport",
    "JobKind",
    "JobLimits",
    "JobRequest",
    "JobResult",
    "JobState",
    "JobStatus",
    "NegativeControl",
    "NotComputed",
    "Pattern",
    "Plant",
    "ProfileAsk",
    "ProfileOptions",
    "ProfileResult",
    "Recomputed",
    "RowResult",
    "RowStatus",
    "TableAsk",
    "TableCall",
    "TableOp",
    "TableRecipe",
    "Variant",
    "VariantResult",
]


class JobLimits(ContractModel):
    min_residual_df: int = Field(10, ge=1)
    negative_control_k: int = Field(20, ge=0)
    max_seconds: int = Field(1800, gt=0)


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
    max_unpacked_bytes: int = Field(1_500_000_000, ge=1)
    recipe: TableRecipe | None = None
    calls: list[TableCall] = Field(min_length=1)


class Bundle(ContractModel):
    """The code a coding agent wrote for one experiment, with the digest that seals it."""

    experiment_id: str
    code: str
    sha256: str

    @model_validator(mode="after")
    def _digest_matches_code(self) -> "Bundle":
        if self.sha256 != hashlib.sha256(self.code.encode("utf-8")).hexdigest():
            raise ValueError("a bundle's sha256 is the sha256 of its code encoded as UTF-8")
        return self


class Plant(ContractModel):
    """The effect a calibration trial plants in the synthetic copy: up, down or none."""

    direction: Literal[1, -1, 0]
    seed: int


class ExploreAsk(ContractModel):
    max_pairs: int = Field(40, ge=1)  # the most variable pairs the screen tests
    alpha: float = 0.05


class JobRequest(ContractModel):
    kind: JobKind
    dataset_version_id: str
    snapshot_sha256: str  # the file the seal names
    seal_id: str | None = None  # required for "execute"; a dry run comes before the seal
    spec_sha256: str | None = None  # sha256 of the sealed index bytes; required for "execute"
    spec: ExperimentIndex | None = None  # "execute" and "dry_run"
    card: DataCard | None = None  # "execute", "dry_run" and "count"
    seed: int = 0  # permutation seed, from the seal
    profile: ProfileAsk | None = None  # "profile"
    count: list[list[str]] | None = None  # "count": sets of variable names
    bundles: list[Bundle] = []  # "agent_trial": the code to run on the synthetic copy
    plant: Plant | None = None  # "agent_trial": the effect planted in the synthetic copy
    explore: ExploreAsk | None = None  # "explore"
    table: TableAsk | None = None  # "table"
    disclosure: Disclosure = "standard"  # the Platform sets it from the dataset version
    limits: JobLimits = JobLimits()

    @model_validator(mode="after")
    def _kind_has_its_inputs(self) -> "JobRequest":
        if self.kind in ("execute", "dry_run") and (self.spec is None or self.card is None):
            raise ValueError("an execute or dry-run job carries its spec and card")
        if self.kind == "execute" and (self.seal_id is None or self.spec_sha256 is None):
            raise ValueError("an execute job names its seal and the sealed spec's sha256")
        if self.kind == "agent_trial" and (
            self.spec is None or self.card is None or not self.bundles
        ):
            raise ValueError("an agent-trial job carries its spec, card and at least one bundle")
        if self.plant is not None and self.kind != "agent_trial":
            raise ValueError("only an agent-trial job plants an effect")
        if self.kind == "profile" and self.profile is None:
            raise ValueError("a profile job carries its profile ask")
        if self.kind == "count" and (self.card is None or not self.count):
            raise ValueError("a count job carries a card and at least one variable set")
        if self.kind == "explore" and (self.card is None or self.explore is None):
            raise ValueError("an explore job carries a card and its explore ask")
        if self.kind == "table" and self.table is None:
            raise ValueError("a table job carries its table ask")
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


class DiagnosticResult(ContractModel):
    model_config = ConfigDict(allow_inf_nan=False)

    check: Diagnostic
    value: float | None = None
    bad: bool


class VariantResult(ContractModel):
    variant: Variant
    status: RowStatus
    reason: NotComputed | None = None
    estimate: Estimate | None = None


class NegativeControl(ContractModel):
    k: int
    n_significant: int


class RowResult(ContractModel):
    experiment_id: str
    status: RowStatus
    reason: NotComputed | None = None
    # the family that ran (the fallback when one was used); None for an agent row
    family: AnalysisFamily | None = None
    fallback: Literal["not_converged", "expected_cell_below_5", "separation"] | None = None
    estimate: Estimate | None = None
    diagnostics: list[DiagnosticResult] = []
    variants: list[VariantResult] = []
    negative_control: NegativeControl | None = None
    computed_by: Literal["registry", "sealed_agent_code"] = "registry"


class Pattern(ContractModel):
    """One variable pair the exploration screen found, with its adjusted p-value."""

    pattern_id: str
    outcome: str
    exposure: str
    family: AnalysisFamily
    estimate: Estimate
    p_adjusted: float


class JobResult(ContractModel):
    status: JobStatus
    rows: list[RowResult] = []
    error: str | None = None  # exception type and phase only, e.g. "ValueError in prepare"
    runner_version: str
    split_mask_sha256: str | None = None  # the digest the runner rebuilt
    profile: ProfileResult | None = None  # "profile"
    recomputed: list[Recomputed] | None = None  # "profile" with variables
    counts: list[int] | None = None  # "count": complete cases per variable set
    patterns: list[Pattern] | None = None  # "explore": the pairs that passed the screen
    table: list[dict[str, Any]] | None = None  # "table": one answer per call, in order
    # What computed the job: the runner build, the Python and library versions it imported and,
    # when a sandbox ran, the digest of the sandbox image. Absent on results of older runners.
    environment: dict[str, str] | None = None


class JobState(ContractModel):
    """What an engine sees when it polls."""

    job_id: str
    state: Literal["queued", "running", "finished"]
    result: JobResult | None = None
    waiting: Literal["runner_offline"] | None = None  # why a queued job does not start


class CalibrationCheck(ContractModel):
    model_config = ConfigDict(allow_inf_nan=False)

    name: Literal["planted", "reversed", "null"]
    passed: bool
    estimate: float | None = None
    p_value: float | None = None
    detail: str | None = None


class Calibration(ContractModel):
    """Whether one bundle recovers a planted effect, its reverse and a null in synthetic data."""

    experiment_id: str
    passed: bool
    checks: list[CalibrationCheck]


class BundleDigest(ContractModel):
    experiment_id: str
    sha256: str


class BundleSeal(ContractModel):
    """The engine asks the Platform to seal bundles; the code itself never travels here."""

    bundles: list[BundleDigest]
    calibrations: list[Calibration]


class BundleSealed(ContractModel):
    bundle_seal_ids: list[str]
