"""Typed body of the execution run that the execution engine publishes beside its results."""

from typing import Literal

from pydantic import Field

from logos_contract.base import EXECUTION_RESULTS, EXECUTION_RUN, ContractModel
from logos_contract.jobs import RowResult

__all__ = [
    "EXECUTION_RESULTS",
    "EXECUTION_RUN",
    "ExecutionRun",
    "Flag",
    "JudgedRow",
    "Verdict",
]

Verdict = Literal["supported", "trivial", "not_supported", "insufficient", "not_tested"]
Flag = Literal[
    "not_robust",
    "bad_diagnostic",
    "no_sesoi",
    "fallback_used",
    "negative_control_associated",
    "permutation_disagrees",
]


class JudgedRow(ContractModel):
    experiment_id: str
    hypothesis_ids: list[str]
    role: Literal["primary", "secondary", "exploratory"]
    verdict: Verdict
    reason: str  # a fixed code: "negative_control_failed", "p_and_direction", ...
    p_adjusted: float | None = None
    flags: list[Flag] = []
    result: RowResult  # the runner's numbers, unchanged


class ExecutionRun(ContractModel):
    schema_id: Literal["execution.run/v1"] = Field(EXECUTION_RUN, alias="schema")
    seal_id: str
    spec_sha256: str
    confirmatory: bool
    rule: Literal["verdict/2"] = "verdict/2"
    sampling: Literal["simple_random", "survey"] = "simple_random"
    rows: list[JudgedRow]
    attempts: int
    gaps: list[str] = []
