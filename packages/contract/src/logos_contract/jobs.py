"""What one estimate of a registered analysis holds: aggregates only, never a data row."""

from typing import Literal

from pydantic import ConfigDict, Field

from .base import ContractModel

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
    "Diagnostic",
    "DiagnosticResult",
    "Estimate",
    "NotComputed",
]

#: The largest data file a run unpacks from a zip; the upload refuses one above it.
MAX_UNPACKED_BYTES = 1_500_000_000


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
