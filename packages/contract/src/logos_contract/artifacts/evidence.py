"""Evidence records: one immutable record per judged row, with its grade, and the job attempts."""

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any, Literal

from pydantic import Field

from logos_contract.base import EVIDENCE_RECORDS, ContractModel
from logos_contract.jobs import DiagnosticResult, NegativeControl

from .execution import ClaimAssessment, ExecutionStatus, Flag, Verdict
from .experiment_design import AnalysisFamily

__all__ = [
    "CERTAINTY",
    "EVIDENCE_RECORDS",
    "Attempt",
    "EvidenceRecord",
    "EvidenceRecords",
    "Grade",
    "NextStep",
    "Suggestion",
    "claim_id",
    "claim_key",
    "pair_key",
    "program_claim_key",
    "claim_scope",
]

Grade = Literal["A", "B", "C", "D"]
#: The certainty of evidence in the four words of GRADE, from the most to the least certain. Every
#: stage that rates certainty uses these words.
CERTAINTY = ("high", "moderate", "low", "very_low")
Suggestion = Literal["rerun", "refine", "pivot", "underpowered", "proceed"]


def _key_side(names: list[str]) -> str:
    return "+".join(sorted({" ".join(n.lower().split()) for n in names if n.strip()}))


def claim_key(exposure: list[str], outcome: list[str], direction: str) -> str:
    """The key of what a hypothesis claims: ``exposure|outcome|direction``.

    Names are lower-cased with single spaces, sorted and joined by ``+``; the direction has no
    spaces and ``≠`` reads ``!=``. Code builds every key with this function, so two claims match
    when their keys are equal."""
    direction = "".join(direction.split()).replace("≠", "!=")
    return f"{_key_side(exposure)}|{_key_side(outcome)}|{direction}"


def program_claim_key(program: Mapping[str, Any], direction: str) -> str:
    """The claim key of a locked program: ``claim_key`` of the columns it reads, never of the
    concept names a hypothesis was worded with, so a stage and the Platform read one key of one
    claim."""
    return claim_key(
        [str(c) for c in program.get("exposure") or []],
        [str(c) for c in program.get("outcome") or []],
        direction,
    )


def pair_key(exposure: list[str], outcome: list[str]) -> str:
    """The key of the columns a hypothesis reads: ``exposure|outcome``, with names written as in
    ``claim_key``. It has no direction: two claims on the same columns are one look at the data."""
    return f"{_key_side(exposure)}|{_key_side(outcome)}"


def claim_scope(
    effect_measure: str | None, summary_measure: str | None, population: Iterable[Mapping[str, Any]]
) -> str:
    """A 12-character digest of what a claim is about besides its key: the estimand's effect
    measure and summary measure, and the population filters.

    Words are lower-cased with single spaces. A filter is its variable, its sorted levels and its
    bounds; the filters are sorted, so the order of the filters, of the levels and of the keys
    does not change the digest. Two records multiply in the evidence ledger only when their claim
    key and their scope are equal."""

    def words(text: str | None) -> str:
        return " ".join((text or "").lower().split())

    def bound(value: Any) -> float | None:
        return None if value is None else float(value)

    filters = sorted(
        (
            [
                words(f.get("variable")),
                sorted({words(level) for level in f.get("levels") or []}),
                bound(f.get("min")),
                bound(f.get("max")),
            ]
            for f in population
        ),
        key=json.dumps,
    )
    canonical = json.dumps(
        [words(effect_measure), words(summary_measure), filters], separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def claim_id(
    key: str,
    effect_measure: str | None,
    summary_measure: str | None,
    population: Iterable[Mapping[str, Any]],
    reference_level: str | None,
    event_level: str | None,
) -> str:
    """The identity of a claim as the locked plan states it: ``<claim key>#<12 hex characters>``.

    The digest covers ``claim_scope`` (effect measure, summary measure, population filters) and the
    contrast of the program: its reference level and its event level, lower-cased with single
    spaces. Two runs of the same claim give the same id; a changed contrast, population or measure
    gives another. Unlike the run id, it does not depend on the run."""

    def words(text: str | None) -> str:
        return " ".join((text or "").lower().split())

    canonical = json.dumps(
        [
            claim_scope(effect_measure, summary_measure, population),
            words(reference_level),
            words(event_level),
        ],
        separators=(",", ":"),
    )
    return f"{key}#{hashlib.sha256(canonical.encode()).hexdigest()[:12]}"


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
    # Set by code with claim_scope(): the digest of the estimand and the population filters. Records
    # multiply in the e-value product only when claim_key and claim_scope are equal; a record
    # without a scope (written by an earlier version) forms a group of its own.
    claim_scope: str | None = None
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
    # under ``verdict/5`` a failed requirement of an earlier stage sets the step that can meet it
    # (collect data, revise the plan or replicate) in place of replicate for every kind, and a
    # result whose scales disagree about the margin (``scales_disagree``) revises the plan
    rule_id: Literal["verdict/2", "verdict/3", "verdict/4", "verdict/5"] = "verdict/2"
    flags: list[Flag] = []
    negative_control: NegativeControl | None = None
    diagnostics: list[DiagnosticResult] = []
    confirmatory: bool
    computed_by: Literal["registry", "sealed_agent_code"] = "registry"
    bundle_sha256: str | None = None  # the sealed agent code that computed the row
    deviations: list[str] = []
    grade: Grade
    # under ``grade/4`` observational data is a note that costs no point, and only a program that
    # is not a main program loses the exploratory point; under ``grade/5`` a comparison set costs
    # a point only when its interval places the effect elsewhere against the margin; under
    # ``grade/6`` so does the scale the researcher stated a converted margin in
    # (``scales_disagree``); under ``grade/7`` no weakness costs a point: the letter is read from
    # the computation and whether any limit bears on the claim (``grade_reasons`` lists them);
    # under ``grade/8`` the codes of the claim assessment that hold the claim below a confirmed
    # effect (an open rival, no margin, no diagram, a seen claim, weak confirmation) bear too
    grade_rule: Literal[
        "grade/1", "grade/2", "grade/3", "grade/4", "grade/5", "grade/6", "grade/7", "grade/8"
    ] = "grade/1"
    grade_reasons: list[str] = []
    seal_id: str
    spec_sha256: str
    snapshot_sha256: str
    runner_version: str | None = None
    # Layer 1 of a main program, fork or validation record (see ``artifacts.execution``); none on
    # a candidate's record and on a record of an earlier version
    execution_status: ExecutionStatus | None = None
    # Layer 3 of the claim of a main program's record; none on any other record
    assessment: ClaimAssessment | None = None
    # Whether the independent second computation of the estimate from the raw file agreed with
    # the first (equal), gave another number (differs) or could not be run (unproven, with the
    # reason); none on any record but a main program's, and on a record of an earlier version
    second_path: Literal["equal", "differs", "unproven"] | None = None
    second_path_reason: str | None = None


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
