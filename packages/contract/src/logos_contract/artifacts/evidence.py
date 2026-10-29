"""Evidence records: one immutable record per judged row, with its grade, and the job attempts."""

from typing import Literal

from pydantic import Field

from logos_contract.base import EVIDENCE_RECORDS, ContractModel
from logos_contract.jobs import DiagnosticResult, NegativeControl

from .execution import Flag, Verdict
from .experiment_design import AnalysisFamily

__all__ = [
    "EVIDENCE_RECORDS",
    "Attempt",
    "EvidenceRecord",
    "EvidenceRecords",
    "Grade",
    "NextStep",
    "Suggestion",
    "claim_key",
]

Grade = Literal["A", "B", "C", "D"]
Suggestion = Literal["rerun", "refine", "pivot", "underpowered", "proceed"]


def claim_key(exposure: list[str], outcome: list[str], direction: str) -> str:
    """The key of what a hypothesis claims: ``exposure|outcome|direction``.

    Names are lower-cased with single spaces, sorted and joined by ``+``; the direction has no
    spaces and ``≠`` reads ``!=``. Code builds every key with this function, so two claims match
    when their keys are equal."""

    def side(names: list[str]) -> str:
        return "+".join(sorted({" ".join(n.lower().split()) for n in names if n.strip()}))

    return f"{side(exposure)}|{side(outcome)}|{''.join(direction.split()).replace('≠', '!=')}"


class EvidenceRecord(ContractModel):
    record_id: str  # "<engine_run_id>/<experiment_id>"
    kind: Literal["empirical", "literature"] = "empirical"
    analysis_id: str  # IndexedExperiment.experiment_id
    round: int = Field(1, ge=1)  # the evidence round of the run
    hypothesis_ids: list[str]
    role: Literal["primary", "secondary", "exploratory"]
    family: AnalysisFamily | None = None
    metric: str | None = None
    estimate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n: int | None = None
    p: float | None = None
    p_adj: float | None = None
    claim_key: str | None = None  # "exposure|outcome|direction", set by code
    # kappa * p^(kappa - 1) with kappa 0.5 of a valid p in the claimed direction, on rows not used
    # before; none for an equivalence claim or an omnibus test of a negative effect
    e_value: float | None = None
    # Set by code on every record whose test used a set of rows, whatever its e_value, and it names
    # the rows themselves: "confirmatory:<sha256 of the primary file>:<split digest>",
    # "reserve:<sha256 of the primary file>:<split digest>" or "validation:<sha256 of the source>";
    # the first run that used a set of rows owns it in the e-value product
    evidence_rows: str | None = None
    sesoi: float | None = None
    verdict: Verdict
    reason: str
    rule_id: Literal["verdict/2", "verdict/3"] = "verdict/2"
    flags: list[Flag] = []
    negative_control: NegativeControl | None = None
    diagnostics: list[DiagnosticResult] = []
    confirmatory: bool
    computed_by: Literal["registry", "sealed_agent_code"] = "registry"
    bundle_sha256: str | None = None  # the sealed agent code that computed the row
    deviations: list[str] = []
    grade: Grade
    grade_rule: Literal["grade/1", "grade/2"] = "grade/1"
    grade_reasons: list[str] = []
    seal_id: str
    spec_sha256: str
    snapshot_sha256: str
    runner_version: str | None = None


class Attempt(ContractModel):
    attempt_id: str  # "<engine_run_id>/job-<number>"
    number: int = Field(ge=1)
    status: Literal["done", "failed", "abandoned", "superseded"]
    reason: str | None = None
    after_seeing_results: bool = False
    record_ids: list[str] = []


class NextStep(ContractModel):
    """The step code suggests after a round of evidence, and the rule that chose it."""

    suggestion: Suggestion
    action: Literal["rerun", "send_back", "accept"]
    target_stage_key: str | None = None  # only for send_back
    rule: str
    record_ids: list[str] = []


class EvidenceRecords(ContractModel):
    schema_id: Literal["evidence.records/v1"] = Field(EVIDENCE_RECORDS, alias="schema")
    engine_run_id: str
    records: list[EvidenceRecord] = []
    attempts: list[Attempt] = []
    next_step: NextStep | None = None
