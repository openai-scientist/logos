"""The records of the power and statistics calculators: a request and its result."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Quantity(Record):
    value: float | None = None
    unit: str = ""
    provenance: str
    source_ref: str | None = None
    source_span: str | None = None
    note: str = ""


class ClusterInputs(Record):
    unit: str
    size: Quantity | None = None
    icc: Quantity | None = None
    clusters_per_arm: int | None = None
    equal_size: bool | None = None
    independent_clusters: bool | None = None


class CalculationRequest(Record):
    calculator_id: str | None = None
    model: str | None = None
    contrast_type: str | None = None
    direction: str | None = None
    outcome_kind: str | None = None
    outcome_unit: str = ""
    alpha: float | None = None
    sidedness: str | None = None
    margin: Quantity | None = None
    effect: Quantity | None = None
    sd: Quantity | None = None
    n_per_arm: int | None = None
    n_groups: list[int] | None = None
    n_total: int | None = None
    target_power: float | None = None
    common_variance: bool | None = None
    allocation: str = "1:1"
    unit_of_randomization: str | None = None
    unit_of_analysis: str | None = None
    cluster: ClusterInputs | None = None
    p_discordant_10: Quantity | None = None
    p_discordant_01: Quantity | None = None
    n_pairs: int | None = None
    family_size: int | None = None
    p_values: list[float] | None = None
    values: list[float] | None = None
    confidence: float | None = None
    a12: Quantity | None = None
    cliffs_delta: Quantity | None = None
    resamples: int | None = None
    random_seed: int | None = None


class CalculationResult(Record):
    id: str
    request_hash: str
    method_id: str
    implementation: str = "scipy-noncentral-t"
    applicability: list[str] = Field(default_factory=list)
    normalized_inputs: dict[str, float] = Field(default_factory=dict)
    input_provenance: dict[str, str] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    status: Literal["computed", "not_computed"]
    power: float | None = None
    required_n_per_arm: int | None = None
    required_clusters_per_arm: int | None = None
    df: int | None = None
    mde: float | None = None
    reasons: list[str] = Field(default_factory=list)
    ci_low: float | None = None
    ci_high: float | None = None
    adjusted: list[float] | None = None
