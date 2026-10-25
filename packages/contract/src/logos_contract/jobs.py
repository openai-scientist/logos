"""Jobs that the execution engine queues on the Platform and a runner computes.

A job result holds aggregates only. No data row appears in a request or a result.
"""

from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from .artifacts.dataset import DataCard
from .artifacts.experiment_design import AnalysisFamily, ExperimentIndex
from .base import ContractModel

JobKind = Literal["execute", "dry_run"]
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
]
Diagnostic = Literal[
    "expected_cell_below_5", "separation", "not_converged", "vif_above_10", "heteroscedasticity"
]
Variant = Literal["no_covariates", "winsorized", "rank_family"]

__all__ = [
    "Diagnostic",
    "DiagnosticResult",
    "Estimate",
    "JobKind",
    "JobLimits",
    "JobRequest",
    "JobResult",
    "JobState",
    "JobStatus",
    "NegativeControl",
    "NotComputed",
    "RowResult",
    "RowStatus",
    "Variant",
    "VariantResult",
]


class JobLimits(ContractModel):
    min_residual_df: int = Field(10, ge=1)
    negative_control_k: int = Field(20, ge=0)
    max_seconds: int = Field(1800, gt=0)


class JobRequest(ContractModel):
    kind: JobKind
    dataset_version_id: str
    snapshot_sha256: str  # the file the seal names
    seal_id: str | None = None  # required for "execute"; a dry run comes before the seal
    spec_sha256: str | None = None  # sha256 of the sealed index bytes; required for "execute"
    spec: ExperimentIndex
    card: DataCard
    seed: int  # permutation seed, from the seal
    limits: JobLimits = JobLimits()

    @model_validator(mode="after")
    def _execute_is_sealed(self) -> "JobRequest":
        if self.kind == "execute" and (self.seal_id is None or self.spec_sha256 is None):
            raise ValueError("an execute job names its seal and the sealed spec's sha256")
        return self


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
    family: AnalysisFamily  # the family that ran (the fallback when one was used)
    fallback: Literal["not_converged", "expected_cell_below_5", "separation"] | None = None
    estimate: Estimate | None = None
    diagnostics: list[DiagnosticResult] = []
    variants: list[VariantResult] = []
    negative_control: NegativeControl | None = None


class JobResult(ContractModel):
    status: JobStatus
    rows: list[RowResult] = []
    error: str | None = None  # exception type and phase only, e.g. "ValueError in prepare"
    runner_version: str
    split_mask_sha256: str | None = None  # the digest the runner rebuilt


class JobState(ContractModel):
    """What an engine sees when it polls."""

    job_id: str
    state: Literal["queued", "running", "finished"]
    result: JobResult | None = None
