"""The experiment result package: what an experiment hands the writing stage, as one object.

The experiment runs outside Logos, by a script of the researcher; its results arrive as one package.
The package holds the protocol the experiment ran under, the matrix of jobs, the runs and their
attempts, the results, the data of every figure, provenance and quality. Large files (traces,
predictions, models, the plan as written) stay outside the object; ``artifacts`` names each one
with its sha256.

The package states results. It may also carry the verdict of each hypothesis, decided by its
producer under the locked rule (``results.verdicts``); without them the reader applies the
decision rule itself. ``results.findings`` holds the producer's typed answer to each hypothesis
and ``results.claim_acceptances`` the researcher's acceptance of it.
A finished package never changes; a correction is a new version that names the one it supersedes.

The models check shape. :func:`check_result_package` checks what shape cannot: every id a part
names exists where it points, no record contradicts itself, and a package marked complete is
complete. Every model allows extra fields, so a producer may add fields without a contract change.
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import AwareDatetime, ConfigDict, Field

from logos_contract.base import PLATFORM_EXPERIMENT_RESULT, ContractModel
from logos_contract.erp import ErpSectionRef
from logos_contract.handoff import ClaimAcceptance, NextStepKind
from logos_contract.handoff_finding import ResearchFinding
from logos_contract.runs import StageModelUse

__all__ = [
    "PLATFORM_EXPERIMENT_RESULT",
    "AddedAnalysis",
    "AnalysisPlan",
    "ArtifactRecord",
    "Comparison",
    "ConfoundingSensitivity",
    "DataIntelligence",
    "DataStatusItem",
    "Descriptive",
    "DecisionRule",
    "Deviation",
    "ExperimentResultPackage",
    "FigureData",
    "ForecastScore",
    "GroupRows",
    "HypothesisPlan",
    "HypothesisVerdict",
    "Identification",
    "Interpretation",
    "MetricDefinition",
    "NextStepItem",
    "NextStudy",
    "NextStudyPower",
    "Observation",
    "ReadinessItem",
    "RowCount",
    "ScientificFoundation",
    "Specification",
    "StrobeCoverage",
    "TrustBlock",
    "check_result_package",
]

Sha256 = str
AssuranceLevel = Literal["E1", "E2", "E3", "E4"]
AnalysisClass = Literal["confirmatory", "exploratory"]
RunStatus = Literal["queued", "running", "completed", "failed", "skipped", "censored", "cancelled"]
Number = int | float

_SHA = Field(pattern=r"^[0-9a-f]{64}$")


class _Open(ContractModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


# ---------- protocol: the locked plan, as a specification ----------
class Classification(_Open):
    objectives: list[
        Literal[
            "prediction",
            "comparison",
            "optimization",
            "ablation",
            "robustness",
            "causal_effect",
            "system_performance",
        ]
    ]
    methods: list[
        Literal[
            "offline_evaluation",
            "controlled_experiment",
            "benchmark",
            "simulation",
            "online_ab",
            "observational_evaluation",
        ]
    ]
    strategy: Literal["exploratory", "confirmatory", "sequential", "iterative"]
    result_kinds: list[
        Literal[
            "model",
            "algorithm",
            "benchmark",
            "empirical_finding",
            "decision_policy",
            "system_evaluation",
        ]
    ]
    templates: list[str]  # experiment templates combined, e.g. predictive evaluation + benchmark
    #: The study's design among the Writing Bank's designs (``rd.*``), as the plan chose it before
    #: the lock; left out when the plan chose none.
    design: str | None = Field(default=None, exclude_if=lambda value: value is None)


class ExperimentalUnit(_Open):
    unit_id: str = Field(min_length=1)
    name: str
    definition: str
    nested_in: str | None  # the unit that contains it, when units are nested


class Factor(_Open):
    factor_id: str = Field(min_length=1)
    name: str
    role: Literal["treatment", "control", "nuisance", "block", "scenario"]
    levels: list[str]


class InputGroup(_Open):
    """A group of inputs and when it becomes known: an input is fair only if known in time."""

    group_id: str = Field(min_length=1)
    name: str
    columns: int = Field(ge=0)
    known_at: str | None  # None when the data does not say when it was recorded
    used: bool
    note: str | None
    #: The names of its columns, as the data file spells them: a reader repeating the study needs
    #: the list. Empty when the producer does not give it.
    column_names: list[str] = Field(default_factory=list)


class Treatment(_Open):
    treatment_id: str = Field(min_length=1)
    name: str
    role: Literal["proposed", "baseline", "control", "ablation", "sensitivity"]
    model: str
    inputs: list[str]  # InputGroup ids
    #: The tuning grid, fixed before the lock; a setting may be a name ("sqrt" features).
    grid: dict[str, list[Number | str]]
    #: The work the model's software is cited as ("Pedregosa et al. (2011)"), first author and
    #: year as the references of the case give it; None when not given.
    reference: str | None = None


class MetricDefinition(_Open):
    metric_id: str = Field(min_length=1)
    name: str
    definition: str
    unit: str
    direction: Literal["higher", "lower"]
    aggregation: str
    granularity: str  # what one value is computed over
    primary: bool
    valid_min: Number | None
    valid_max: Number | None


class PlanRival(_Open):
    """An explanation that competes with a hypothesis, as the plan holds it, whoever put it
    forward (``by``: the researcher, an agent or code; None when the hypothesis stage named it).
    ``handled`` says whether the plan tells it from the hypothesis and ``settled_by`` how."""

    kind: str
    statement: str = Field(min_length=1)
    by: str | None = None
    columns: list[str] = Field(default_factory=list)
    handled: bool | None = None
    settled_by: str | None = None
    #: What the hypothesis stage judged of a rival it named: whether the table can tell it from the
    #: hypothesis, and why. Left out for a rival that stage did not name.
    distinguishable: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    distinguishing_note: str | None = Field(default=None, exclude_if=lambda value: value is None)


class HypothesisPlan(_Open):
    hypothesis_id: str = Field(min_length=1)
    statement: str
    priority: Literal["primary", "secondary"]
    status: Literal["planned", "deferred"]  # a deferred hypothesis keeps its reason, never dropped
    reason: str | None
    metric_ids: list[str]
    #: Every rival explanation the plan holds for the hypothesis. Left out when it holds none.
    rivals: list[PlanRival] = Field(default_factory=list, exclude_if=lambda value: not value)


class DecisionRule(_Open):
    """How a confirmatory analysis is judged, so code applies the rule instead of reading prose.

    The estimate is target minus control. Supported: the interval lies wholly on the
    ``direction`` side of ``null_value`` and the estimate passes it by at least ``min_effect``.
    Contradicted: the interval lies wholly on the other side. Otherwise not shown."""

    null_value: float = 0.0
    direction: Literal["greater", "less"]
    min_effect: float | None = None  # None: any effect past the null counts


class AnalysisPlan(_Open):
    analysis_id: str = Field(min_length=1)
    analysis_class: AnalysisClass
    hypothesis_ids: list[str]
    metric_id: str
    estimand: str  # the effect to estimate, not the metric reported
    comparison: str
    method: str
    interval: str | None
    unit_of_analysis: str
    multiplicity: str | None
    failure_policy: str  # what failed, censored and timed-out runs count as
    # None: the reader judges by the interval alone, in the direction the metric prefers
    decision: DecisionRule | None = None
    #: The smallest effect that matters, as the researcher's answer stands in the locked plan:
    #: ``stated`` (a value), ``asked_none`` (asked, and they gave none), ``not_asked`` (no answer
    #: of theirs). None: the plan does not say.
    sesoi_state: Literal["stated", "asked_none", "not_asked"] | None = None
    #: Why the smallest effect that matters has the size it has, in the words the locked plan gives
    #: for it; None when the plan gives none.
    sesoi_source: str | None = None
    #: How this analysis was made, apart from the reporting class above (which also weighs power
    #: and the limits of the diagnosis): ``confirmatory`` when code established from the lock and
    #: the run's receipts that it was fixed before any confirmation outcome was accessed and its
    #: computation used the confirmation rows; ``exploratory`` when the records show it ran on
    #: the exploration rows. None: not established (an analysis that was not computed, or whose
    #: lock does not match). It says nothing about power, significance or a confirmed claim.
    design_class: AnalysisClass | None = None
    #: Why the plan gave this analysis its reporting class, as code wrote it at the lock; None
    #: when the plan gave no reason.
    analysis_class_reason: str | None = None
    #: A secondary analysis locked with the plan, before any confirmation outcome was read: it is
    #: reported whatever it shows and decides no hypothesis (its class is ``exploratory``), and
    #: the paper calls it planned, never exploratory or added.
    secondary: bool = False
    #: The work the method and its interval are cited as ("Efron and Tibshirani (1993)"), first
    #: author and year as the references of the case give it; None when not given.
    reference: str | None = None


class MergedColumn(_Open):
    """A column whose rare levels the data card merged, and the label the card gives the merge.
    The members and their counts are withheld by the card, so they are not named here."""

    hypothesis_id: str = Field(min_length=1)
    variable: str = Field(min_length=1)
    label: str = Field(min_length=1)


class MergeRule(_Open):
    """How rare levels were merged: a level with fewer than ``min_cell`` rows is merged into one
    label, so a checker with the file reproduces the merge from the rule."""

    rule: Literal["levels_below_min_cell_merged"]
    min_cell: int = Field(ge=1)
    columns: list[MergedColumn]


class ResearcherRequest(_Open):
    """A request of the researcher kept in the research ledger (``kind`` open_question), copied as
    the ledger holds it: its id, the researcher's words and its state."""

    id: str = Field(min_length=1)
    kind: str
    quote: str | None = None
    state: str | None = None


class Specification(_Open):
    ees_id: str = Field(min_length=1)
    version: int = Field(ge=1)
    sha256: Sha256 = _SHA
    document_artifact_id: str | None  # the artifact holding the plan as written
    title: str
    question: str
    objective: str
    population: str
    claim_kind: Literal["predictive", "descriptive", "explanatory", "association", "causal"]
    classification: Classification
    assurance_target: AssuranceLevel | None = None  # None: no level was defined for the plan
    units: list[ExperimentalUnit]
    factors: list[Factor]
    inputs: list[InputGroup]
    treatments: list[Treatment]
    metrics: list[MetricDefinition] = Field(min_length=1)
    hypotheses: list[HypothesisPlan]
    analyses: list[AnalysisPlan]
    decision_rule: str
    exclusion_rule: str
    prior_knowledge: list[str]  # what the team knew of the data before the lock
    #: How rare levels were merged. Left out when the data card merged none.
    merge_rule: MergeRule | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The researcher's requests the ledger holds. Left out when it holds none.
    researcher_requests: list[ResearcherRequest] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )


class ProtocolLock(_Open):
    ees_version: int = Field(ge=1)
    ees_sha256: Sha256 = _SHA
    matrix_sha256: Sha256 = _SHA
    frozen_at: AwareDatetime
    frozen_by: str
    #: False when the record holds no date of the lock: ``frozen_at`` then only orders, and no
    #: paper prints it.
    dated: bool = True


class Amendment(_Open):
    amendment_id: str = Field(min_length=1)
    from_version: int = Field(ge=1)
    to_version: int = Field(ge=1)
    reason: str
    impact: str
    outcome_accessed: bool  # whether anyone had seen confirmatory outcomes when it was made
    at: AwareDatetime


class CheckResult(_Open):
    analysis_id: str
    estimate: float
    ci_low: float
    ci_high: float


class DeviationCheck(_Open):
    """The planned version, rerun as a check."""

    artifact_ids: list[str]
    results: list[CheckResult]
    verdicts_unchanged: bool


#: What ``Deviation.ran`` says of analyses added after the lock and withdrawn after they ran:
#: no step of the plan was changed, so the record lists them with the deviations, in the
#: supplement, and the Methods do not tell them as departures from the plan.
WITHDRAWN = "withdrawn"

#: ``Deviation.planned`` and ``ran`` of a departure told whole in its ``description``: the two
#: fields then add nothing, and a reader prints the description alone.
AS_LOCKED, AS_DESCRIBED = "as locked", "as described"


class Deviation(_Open):
    deviation_id: str = Field(min_length=1)
    kind: Literal["error", "adjustment"]
    description: str
    planned: str
    ran: str
    found: str
    declared_at: AwareDatetime
    severity: Literal["minor", "major", "critical"]
    affected_run_ids: list[str]
    remediation: str | None
    check: DeviationCheck | None


class Protocol(_Open):
    specification: Specification
    lock: ProtocolLock | None  # None: nothing was frozen, so no run may be confirmatory
    amendments: list[Amendment]
    deviations: list[Deviation]


# ---------- design: the matrix of logical jobs ----------
class Job(_Open):
    job_id: str = Field(min_length=1)
    treatment_id: str
    levels: dict[str, str]  # factor_id -> level
    seed: int | None
    split_id: str | None


class SplitRecord(_Open):
    split_id: str = Field(min_length=1)
    seed: int
    method: str
    hash: str
    n_train: int = Field(ge=0)
    n_test: int = Field(ge=0)
    facts: dict[str, Number]  # study-specific numbers of the split


class Randomization(_Open):
    method: str
    seeds: list[int]
    splits: list[SplitRecord]


class Design(_Open):
    matrix_id: str = Field(min_length=1)
    ees_version: int = Field(ge=1)
    sha256: Sha256 = _SHA
    generation_mode: Literal["full", "sampled", "adaptive"]
    jobs: list[Job]
    randomization: Randomization


# ---------- execution: a run per job, an attempt per execution (a retry adds an attempt) ----------
class Run(_Open):
    run_id: str = Field(min_length=1)
    job_id: str
    ees_version: int = Field(ge=1)
    phase: AnalysisClass
    status: RunStatus
    status_reason: str | None  # required when the run did not complete


class Attempt(_Open):
    attempt_id: str = Field(min_length=1)
    run_id: str
    retry_index: int = Field(ge=0)
    exit_reason: Literal[
        "succeeded",
        "error",
        "timeout",
        "out_of_memory",
        "preempted",
        "cancelled",
        "lost_heartbeat",
    ]
    environment_id: str | None
    worker: str | None


class ResourceUsage(_Open):
    attempt_id: str
    resource: str
    amount: Number
    unit: str


class Execution(_Open):
    started_at: AwareDatetime
    runs: list[Run]
    attempts: list[Attempt]
    resource_usage: list[ResourceUsage]


# ---------- results ----------
class Observation(_Open):
    """One metric value of one attempt. A value exists only when recorded; 0 is a recorded zero."""

    observation_id: str = Field(min_length=1)
    run_id: str
    #: None when the record keeps the runs that gave a result and no attempts.
    attempt_id: str | None
    metric_id: str
    status: Literal["recorded", "not_recorded", "failed", "censored"]
    value: float | None


class Descriptive(_Open):
    descriptive_id: str = Field(min_length=1)
    analysis_id: str | None
    metric_id: str | None
    label: str
    value: float
    n: int | None
    unit: str
    run_ids: list[str]
    #: Why the value is what it is, when a reader needs telling: the cause of a metric's ceiling.
    basis: str | None = None


class Exclusion(_Open):
    run_id: str
    reason: str
    rule: str | None  # the protocol rule that allows it; None makes it a deviation


class MarginalEffect(_Open):
    """The average marginal effect of the exposure of a non-linear model (a logistic regression),
    on the scale of the probability of the event, with a delta-method interval.

    ``kind`` is ``derivative`` for a numeric exposure (the average over the rows of the change of
    the probability per one unit of the exposure) and ``difference`` for an exposure with two values
    (the average over the rows of the probability at the exposed value minus the probability at the
    reference value)."""

    kind: Literal["derivative", "difference"]
    value: float
    se: float
    ci_low: float
    ci_high: float
    ci_level: float
    p_value: float
    n_used: int


class GroupRows(_Open):
    """The rows of one group of a comparison, counted by the computation."""

    label: str = Field(min_length=1)
    n: int = Field(ge=0)


class RowCount(_Open):
    """One count of rows and which population it counts: ``table`` is the whole table before any
    split or filter, ``exploration``, ``confirmation`` and ``reserve`` the parts the split drew.
    The rows an analysis used after its filters are ``Comparison.n_used``, never one of these."""

    population: Literal["table", "exploration", "confirmation", "reserve"]
    n: int = Field(ge=0)
    meaning: str = Field(min_length=1)


class VariableEntry(_Open):
    """How one variable entered the fitted model: ``numeric`` is one column of the values;
    ``indicators`` is one 0/1 column for each of ``levels`` against ``reference``, the level left
    out. Read from the design the estimate was fitted on."""

    role: Literal["exposure", "covariate"]
    variable: str = Field(min_length=1)
    entry: Literal["numeric", "indicators"]
    levels: list[str] = Field(default_factory=list)
    reference: str | None = None


class ProgramTransform(_Open):
    """One transform a locked program runs before its estimate. ``learns`` is true when it learns
    a value (a bound, a mean) from the rows."""

    kind: str
    variables: list[str]
    levels: list[str] = Field(default_factory=list)
    into: str | None = None
    learns: bool


class ProgramConfig(_Open):
    """The configuration of a locked program, copied from the replication package: what a checker
    needs to run the estimate again on the data file."""

    experiment_id: str = Field(min_length=1)
    family: str | None = None
    method_version: int | None = None
    outcome: list[str] = Field(default_factory=list)
    exposure: list[str] = Field(default_factory=list)
    reference_level: str | None = None
    event_level: str | None = None
    covariates: list[str] = Field(default_factory=list)
    rows: str | None = None
    #: The row filters: ``variable`` with ``levels``, or ``min`` and ``max``.
    population: list[dict[str, Any]] = Field(default_factory=list)
    transforms: list[ProgramTransform] = Field(default_factory=list)
    drop_rows: list[dict[str, Any]] = Field(default_factory=list)
    missing_codes: list[dict[str, Any]] = Field(default_factory=list)
    complete_on: list[str] = Field(default_factory=list)
    alpha: float | None = None
    sesoi: float | None = None
    sesoi_source: str | None = None
    program_sha256: str | None = None
    computation_sha256: str | None = None


class Comparison(_Open):
    """One estimate of an analysis, traceable to the runs behind it.

    ``role``: primary is the estimate the analysis is judged on; robustness is the same estimate
    computed another way; component is a part the primary estimate is computed from.
    """

    comparison_id: str = Field(min_length=1)
    analysis_id: str
    role: Literal["primary", "robustness", "component"]
    label: str
    metric_id: str
    target_treatment_id: str
    control_treatment_id: str
    run_ids: list[str]
    excluded: list[Exclusion]
    estimate: float
    ci_low: float | None
    ci_high: float | None
    ci_level: float | None
    method: str
    per_seed: list[float] | None
    note: str | None
    #: Set only for the primary estimate of a non-linear model; left out for any other comparison.
    marginal_effect: MarginalEffect | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: The rows this estimate used, after the filters of its program, counted by the computation.
    #: Left out when the producer has no count.
    n_used: int | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The rows of each group of the comparison, among those ``n_used`` counts. Left out when the
    #: producer has none.
    n_by_group: list[GroupRows] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The population ``n_used`` counts, in words: the part of the table, then each filter.
    n_population: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The covariates this estimate adjusts for, in the order the program names them. Left out
    #: when the producer holds no program for it.
    covariates: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The locked program that computed this estimate, copied from the replication package.
    program: ProgramConfig | None = Field(default=None, exclude_if=lambda value: value is None)
    #: How each variable entered the fitted model. Left out for a family that fits no design.
    design: list[VariableEntry] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: For an analysis added after the lock and computed outside the locked matrix: the code
    #: (``provenance.code``) that computed it, which then stands in for its runs. Left out for an
    #: estimate a run of the matrix computed.
    computed_by: str | None = Field(default=None, exclude_if=lambda value: value is None)


class Check(_Open):
    check_id: str = Field(min_length=1)
    analysis_id: str
    assumption: str
    status: Literal["met", "violated", "not_checked"]
    evidence: str
    #: The number the check measured (a variance inflation factor, a largest standard error), so
    #: a reader of the package cites it from the record; None when the check measures none.
    value: float | None = Field(default=None, exclude_if=lambda value: value is None)


class Flag(_Open):
    flag_id: str = Field(min_length=1)
    affected_ids: list[str]
    severity: Literal["info", "warning", "serious"]
    rationale: str


class Failure(_Open):
    failure_id: str = Field(min_length=1)
    run_id: str
    attempt_id: str | None
    category: Literal["error", "timeout", "non_convergence", "resource", "data", "censored"]
    detail: str
    handling: Literal["retried", "kept_as_failed", "kept_as_censored", "excluded_by_rule"]


class AddedAnalysis(AnalysisPlan):
    """An analysis made after the lock: exploratory, with when and why it was added."""

    added_at: AwareDatetime
    reason: str


class Identification(_Open):
    """Whether an unmeasured confounder as strong as the strongest measured covariate could
    explain the main estimate away (Cinelli and Hazlett 2020). ``robust`` when the robustness
    value at the test level is larger than the partial R2 bound of that covariate
    (``benchmark_r2``, the larger of its bounds with the exposure and with the outcome),
    ``fragile`` when it is not, ``not_assessed`` when no robustness value or bound was computed.
    ``reason`` names the covariate."""

    status: Literal["robust", "fragile", "not_assessed"]
    reason: str = Field(min_length=1)
    covariate: str | None = None
    robustness_value: float | None = None
    benchmark_r2: float | None = None


class EvidenceCause(_Open):
    """Why a hypothesis is in its evidence state: a short ``code`` and the ``facts`` it rests on
    (which program, which diagnostics, which numbers)."""

    code: str = Field(min_length=1)
    facts: dict[str, Any] = Field(default_factory=dict)


class EvidenceState(_Open):
    """What the evidence of the run lets a reader say of one hypothesis. A fact label, apart from
    the execution status, the verdict and the claim assessment: a run that failed or a method that
    misfit is never ``contradicted`` or ``not_supported``."""

    state: Literal[
        "not_tested",
        "execution_error",
        "diagnostics_failed",
        "computed_once",
        "computations_differ",
        "not_enough_evidence",
        "not_supported",
        "contradicted",
        "supported",
    ]
    cause: EvidenceCause


class HypothesisEvidenceState(_Open):
    hypothesis_id: str = Field(min_length=1)
    evidence_state: EvidenceState


class ClaimAssessment(_Open):
    """How far the claim of a hypothesis stands, beside the verdict of its decision rule. The rule
    can read "supported" while the claim stays "inconclusive", for instance when only one
    computation stands behind the estimate. ``codes`` name why, ``reason`` says it in words."""

    value: str = Field(min_length=1)
    codes: list[str] = Field(default_factory=list)
    reason: str = ""


class HypothesisVerdict(_Open):
    """The verdict a producer decided for one hypothesis under the rule it locked before the
    outcome was seen. ``reason`` says why in the producer's words; the ids name the analyses and
    comparisons it rests on. ``identification`` is absent when the producer did not assess it."""

    hypothesis_id: str = Field(min_length=1)
    verdict: Literal["supported", "not_shown", "contradicted", "equivalent", "trivial"]
    reason: str
    analysis_ids: list[str]
    comparison_ids: list[str]
    identification: Identification | None = None
    #: The step code names for the claim and why, in numbers of the run. Left out when none.
    next_step: NextStepKind | None = Field(default=None, exclude_if=lambda value: value is None)
    next_step_note: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Left out when the producer did not derive it.
    evidence_state: EvidenceState | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: How far the claim stands apart from the verdict; absent when the producer assessed none.
    assessment: ClaimAssessment | None = Field(default=None, exclude_if=lambda value: value is None)


class ConfoundingSensitivity(_Open):
    """How strong an unmeasured confounder would have to be to explain one comparison away, as
    the E-value of VanderWeele and Ding (not the betting e-value of the prior-test ledger).

    ``evalue_point`` is for the estimate and ``evalue_limit`` for the interval limit nearest the
    null (1 when the interval holds the null); both are risk-ratio strengths of association with
    the exposure and the outcome. ``measure`` is the scale the estimate was read on: smd is a
    mean difference over the standard deviation of the outcome, rr a risk ratio, or an odds ratio
    and hr a hazard ratio. ``conversion`` names the rule that turned the estimate into a risk
    ratio. When no valid conversion exists the status is ``not_computed``, ``reason`` says why and
    no number is given."""

    comparison_id: str = Field(min_length=1)
    hypothesis_id: str = Field(min_length=1)
    status: Literal["computed", "not_computed"]
    measure: Literal["smd", "rr", "or", "hr"] | None = None
    contrast: str | None = None
    evalue_point: float | None = None
    evalue_limit: float | None = None
    conversion: str | None = None
    reason: str | None = None


class ForecastScore(_Open):
    """The Brier score of one forecast of one hypothesis. ``probability`` is the forecast that the
    verdict is supported; ``brier`` is its squared gap to the outcome (1 for supported, 0 for a
    verdict that settles the question against it), so 0 is perfect and 1 the worst. A verdict
    that settles nothing, or no verdict, gives no ``brier`` and a ``reason``."""

    forecaster: Literal["model", "student"]
    hypothesis_id: str = Field(min_length=1)
    probability: float = Field(ge=0, le=1)
    verdict: str = Field(min_length=1)
    brier: float | None = None
    reason: str | None = None


class NextStudyPower(_Open):
    """The power, from the estimate of the candidate, of the test of the next study on the
    validation source. When it is ``not_computed``, ``reason`` says why and no number is given."""

    status: Literal["computed", "not_computed"]
    source_id: str | None = None
    rows: int | None = None
    power: float | None = None
    alpha: float | None = None
    #: How the number was made, so a reader can tell it is an approximation.
    basis: str | None = None
    reason: str | None = None


class NextStudy(_Open):
    """A draft of the next run, built by code from the strongest candidate of the exploration: the
    candidate as a hypothesis with its estimand, its power on the validation source and the label
    ``data_suggested``. No model wrote it, and no verdict reads it."""

    label: Literal["data_suggested"]
    candidate_id: str = Field(min_length=1)
    hypothesis_id: str = Field(min_length=1)
    confirmation_tier: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    estimand: str = Field(min_length=1)
    power: NextStudyPower


ExplanationKind = Literal[
    "mechanism", "confounding", "measurement_error", "chance", "reverse_causation", "selection"
]


class Explanation(_Open):
    """One competing explanation of a result and the test that tells it from the others. ``refs``
    name the records of the run that support the explanation: a flag, a limit of the grade, an
    exploration card, a robustness fork or a result. ``support`` and ``against`` say what in the
    run speaks for and against it; a reading lists its live explanations strongest first."""

    kind: ExplanationKind
    statement: str = Field(min_length=1)
    test: str = Field(min_length=1)
    refs: list[str] = Field(min_length=1)
    support: str | None = Field(default=None, exclude_if=lambda value: value is None)
    against: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: ``evidence`` when the cited records show the explanation, ``speculation`` when it goes
    #: beyond them. Left out when the producer did not tag it.
    tag: Literal["evidence", "speculation"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class Alternative(_Open):
    """What the result means if one answer to an assumption holds, with the specification that
    shows it."""

    case: str = Field(min_length=1)
    reading: str = Field(min_length=1)
    refs: list[str] = Field(min_length=1)


class Assumption(_Open):
    """An assumption the conclusion rests on: wrong, it changes the conclusion. ``made_by`` is who
    made it (``no_one``: nobody stated it); ``settles`` is the observation or the researcher's
    answer that would decide it."""

    assumption: str = Field(min_length=1)
    made_by: Literal["researcher", "code", "agent", "no_one"]
    alternatives: list[Alternative] = Field(min_length=2)
    settles: str = Field(min_length=1)
    refs: list[str] = Field(min_length=1)


class RuledOut(_Open):
    """An explanation the records of the run rule out, with the record that does."""

    kind: ExplanationKind
    why: str = Field(min_length=1)
    refs: list[str] = Field(min_length=1)


class ReadingPart(_Open):
    text: str = Field(min_length=1)
    refs: list[str] = Field(min_length=1)


class ChangePart(ReadingPart):
    """What observation would change the conclusion, and the next study with the data it needs."""

    next_study: str = Field(min_length=1)


class NotPublished(_Open):
    """A part of a reading that failed code's checks after the repairs, and why."""

    part: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class QuotedFact(_Open):
    """The value behind a mark ``{{key}}`` that a published text quotes."""

    key: str = Field(min_length=1)
    value: str | float | int | bool | None
    unit: str = ""
    source: str = ""


class ResultReading(_Open):
    """A model's scientific reading of one main result. Each part is checked on its own: one that
    fails is in ``not_published``, one the model had nothing for is in ``left_out`` with its
    reason."""

    hypothesis_id: str = Field(min_length=1)
    #: The researcher's question answered in plain words, with how far the answer holds.
    answer: ReadingPart | None = Field(default=None, exclude_if=lambda value: value is None)
    explanations: list[Explanation]
    rests_on: list[Assumption] = Field(default_factory=list, exclude_if=lambda value: not value)
    ruled_out: list[RuledOut] = Field(default_factory=list, exclude_if=lambda value: not value)
    size: ReadingPart | None = Field(default=None, exclude_if=lambda value: value is None)
    against_known: ReadingPart | None = Field(default=None, exclude_if=lambda value: value is None)
    would_change: ChangePart | None = Field(default=None, exclude_if=lambda value: value is None)
    left_out: dict[str, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    not_published: list[NotPublished] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )


class PremortemMark(_Open):
    """What the researcher said, at the lock, could explain a result opposite to the prediction,
    and whether a result of the run matches it. ``matched`` needs a result in ``refs``."""

    item_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    status: Literal["matched", "not_matched", "not_testable"]
    refs: list[str] = Field(default_factory=list)


class Interpretation(_Open):
    """A model's reading of each main result, written in one call and checked part by part by
    code. No verdict, grade or next step reads it. ``findings`` holds each check the final answer
    still failed."""

    readings: list[ResultReading]
    premortem: list[PremortemMark] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    #: The value of each mark the published text quotes, so a reader resolves it without the story.
    facts: list[QuotedFact] = Field(default_factory=list, exclude_if=lambda value: not value)


class NextStepItem(_Open):
    """One thing to do next: what, why, and the test or study that would settle it."""

    what: str = Field(min_length=1)
    why: str
    test: str


class Results(_Open):
    observations: list[Observation]
    descriptives: list[Descriptive]
    comparisons: list[Comparison]
    checks: list[Check]
    flags: list[Flag]
    failures: list[Failure]
    added_analyses: list[AddedAnalysis]
    #: Empty when the producer states results only; the reader then applies the decision rule.
    verdicts: list[HypothesisVerdict] = Field(default_factory=list)
    #: One entry per confirmatory comparison the producer read for unmeasured confounding.
    confounding_sensitivity: list[ConfoundingSensitivity] = Field(default_factory=list)
    #: The Brier score of each forecast of the lock, by forecaster. Empty when the lock has none.
    forecast_scores: list[ForecastScore] = Field(default_factory=list)
    #: The draft of the next study. None when the exploration found no candidate with a tier.
    next_study: NextStudy | None = None
    #: Left out when the producer wrote none.
    interpretation: Interpretation | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: The producer's answer to each main hypothesis as one typed object: the claim and its kind,
    #: the answers per premise, what the interval rules out, the limits and the next step. Left
    #: out when empty, so a package built without it keeps its shape.
    findings: list[ResearchFinding] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: What to do next, from the tests of the explanations and the next study. Left out when empty.
    next_steps: list[NextStepItem] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The researcher's acceptance of the final claim, one per main hypothesis at most. Left out
    #: when empty.
    claim_acceptances: list[ClaimAcceptance] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The evidence state of every hypothesis of the plan, those never computed included. Left out
    #: when empty.
    evidence_states: list[HypothesisEvidenceState] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The rows of the table and of each part of the split, each with the population it counts, so
    #: a count in a paper is never the wrong population. Left out when empty.
    row_counts: list[RowCount] = Field(default_factory=list, exclude_if=lambda value: not value)


# ---------- artifacts, figures, provenance ----------
class ArtifactRecord(_Open):
    artifact_id: str = Field(min_length=1)
    kind: Literal[
        "protocol", "model", "trace", "predictions", "figure", "log", "config", "table", "other"
    ]
    uri: str
    sha256: Sha256 = _SHA
    size_bytes: int = Field(ge=0)
    media_type: str
    run_id: str | None
    deviation_id: str | None
    access: Literal["open", "restricted", "private"]
    included: bool  # False: listed for the record, withheld from this package
    withheld_reason: str | None
    checksum_verified: bool  # the packer recomputed the sha256 from the stored file


class Axis(_Open):
    field: str
    label: str
    unit: str | None


class FigureData(_Open):
    """The data behind a figure, so a reader redraws it instead of trusting an image."""

    figure_id: str = Field(min_length=1)
    title: str
    chart: Literal["bar", "line", "scatter", "box", "interval", "table"]
    x: Axis
    y: Axis
    group: str | None
    rows: list[dict[str, str | Number | None]]
    source_ids: list[str]  # observations, descriptives or comparisons
    #: What the rows are, so the paper picks the drawing: ``estimates`` (label, round, role,
    #: estimate, ci_low, ci_high), ``distribution`` (group, n, q25, median, q75, mean, sd; q05 and
    #: q95 when the group is large enough to release them), ``proportion`` (group, level, n, p,
    #: ci_low, ci_high), ``flow`` (step, rows), ``tree`` (node_id, round, kind, status, estimate,
    #: ci_low, ci_high), ``balance`` (covariate, smd; smd_before and smd_after when a figure
    #: shows an adjustment), ``calibration`` (treatment_id, predicted, observed, n for each bin of
    #: the predicted probability; one figure a study, drawn side by side) or ``sensitivity`` (rows
    #: of one of: forks as estimates, a binned permutation null, an E-value point and bound). A row
    #: holds computed values only. ``chart`` stays for readers that do not know ``kind``.
    #: Left out when absent, so a package of an older engine reads and dumps as it did.
    kind: (
        Literal[
            "estimates",
            "distribution",
            "proportion",
            "flow",
            "tree",
            "balance",
            "sensitivity",
            "calibration",
        ]
        | None
    ) = Field(default=None, exclude_if=lambda value: value is None)
    #: The null or margin line the rows are read against.
    reference: Number | None = Field(default=None, exclude_if=lambda value: value is None)
    #: How the rows of a ``sensitivity`` figure are laid out, so the paper draws the right one:
    #: ``spec_curve`` (spec, estimate, ci_low, ci_high, n_covariates, planned, and ``included``,
    #: the covariates of that subset joined by ``|``), ``permutation_null`` (bin_low, bin_high,
    #: count for each bin of the permuted statistic, then a row of ``observed`` and ``p_value``)
    #: or ``evalue`` (comparison_id, label, evalue_point, evalue_limit). A ``balance`` row holds
    #: covariate, label, round and smd, read against ``reference``; an ``estimates`` row of role
    #: ``subgroup`` holds covariate, level, label, n and the estimate, or a ``note`` and no number
    #: for a level a group of which was too small to estimate. Left out when absent.
    layout: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: What ci_low and ci_high are, for example "95% CI".
    interval: str | None = Field(default=None, exclude_if=lambda value: value is None)


class DataProvenance(_Open):
    data_id: str = Field(min_length=1)
    name: str
    version: str | None = None  # the release of the source; the upload id is `upload_id`
    uri: str
    sha256: Sha256 = _SHA  # the researcher's copy
    license: str | None = None  # a stated value; a package of this version may send None
    citation: str | None = None  # a stated value; a package of this version may send None
    personal_data: bool
    rows: int = Field(ge=0)
    columns: int = Field(ge=0)
    classes: dict[str, int]
    facts: dict[str, Number]  # study-specific counts of the data
    doi: str | None = None
    upload_id: str | None = None  # the Platform's id of the uploaded copy; a paper never prints it
    data_kind: (
        Literal["published", "own_unpublished", "third_party_unpublished", "unknown"] | None
    ) = None
    #: Per field (`version`, `license`, `citation`, `doi`, `uri`, `data_kind`): who stands behind
    #: it.
    states: dict[str, Literal["confirmed", "proposed", "none_by_nature", "unknown"]] | None = None
    availability: str | None = None  # where unpublished data can be obtained, or why it cannot
    ethics: str | None = None  # the ethics approval or consent basis of unpublished data
    #: The data checks that ran, found nothing or did not apply, as the dataset snapshot states
    #: them; counts only. Set on the primary source; left out when empty.
    ida_summary: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: not value)


class CodeProvenance(_Open):
    code_id: str = Field(min_length=1)
    entrypoint: str
    command: str
    sha256: Sha256 = _SHA


class Environment(_Open):
    environment_id: str = Field(min_length=1)
    runtime: str
    lockfile: str
    lockfile_sha256: Sha256 = _SHA
    packages: int = Field(ge=0)
    hardware: str
    os: str | None


class DataStatusItem(_Open):
    """One fact about the data as the dataset and design stages recorded it: what it says, whether
    the researcher confirmed it, and who stands behind it. ``subject`` is ``licence``,
    ``citation``, ``doi``, ``address``, ``data_kind``, ``availability``, ``ethics`` or ``timing``;
    ``scope`` is the data source or the input group it is about. ``value`` is None when nobody
    said it. A paper states a ``confirmed`` fact as fact and names a ``proposed`` one as
    proposed."""

    subject: str = Field(min_length=1)
    scope: str = Field(min_length=1)
    value: str | None = None
    state: Literal["confirmed", "proposed", "none_by_nature", "unknown"]
    said_by: Literal["researcher", "agent", "document", "nobody"]


class Provenance(_Open):
    data: list[DataProvenance]
    code: list[CodeProvenance]
    environments: list[Environment]
    models: list[StageModelUse] = Field(default_factory=list)
    #: Left out when the producer built none.
    data_status: list[DataStatusItem] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The ``artifacts`` record of the trace of the session that made the results (turns, tools,
    #: tokens, how it stopped); its ``sha256`` is the digest of the trace. Left out when the run
    #: kept none.
    trace_artifact_id: str | None = Field(default=None, exclude_if=lambda value: value is None)


# ---------- quality ----------
class GateResult(_Open):
    gate_id: str = Field(min_length=1)
    name: str
    status: Literal["pending", "passed", "failed", "not_applicable", "waived"]
    evidence_refs: list[str]
    rationale: str | None
    reviewer: str | None
    decided_at: datetime | None


class Assurance(_Open):
    target: AssuranceLevel | None = None
    achieved: AssuranceLevel | None  # decided from the evidence, never copied from the target
    unmet: list[str]
    conditions: list[str]


class MissingItem(_Open):
    item: str
    required_by: str
    action: str


class Validation(_Open):
    missing_items: list[MissingItem]
    checksum_failures: list[str]
    warnings: list[str]


class StrobeCovered(_Open):
    """A reporting item for which the producer holds a stored record: ``record`` is the path of
    that record in the package (or in the plan or the dataset snapshot it was built from)."""

    checklist: Literal["STROBE", "RECORD"]
    item: str = Field(min_length=1)
    label: str
    record: str = Field(min_length=1)


class StrobeMissing(_Open):
    checklist: Literal["STROBE", "RECORD"]
    item: str = Field(min_length=1)
    label: str
    reason: str


class StrobeCoverage(_Open):
    """Which items of the STROBE checklist (and of its RECORD extension for routinely collected
    data) the producer's records cover. An item is covered only when it points at a stored
    record."""

    covered: list[StrobeCovered]
    missing: list[StrobeMissing]


class TrustBlock(_Open):
    """What a reader weighs a hypothesis with, beside its grade. Every value is read from a
    computed row and none changes a verdict or a grade. ``specifications`` counts the comparisons
    computed, ``same_sign`` those with the sign of the primary estimate and ``exclude_zero``
    those whose interval excludes zero; ``power_at_sesoi`` is the planned power of the
    confirmation part at the stated smallest effect of interest, None when none is stated or the
    plan computed none. ``planned_power`` holds the points the plan computed (the stated one, or
    each candidate when none is stated) with their assumptions and, per point, ``type_m``: the
    expected exaggeration of a significant estimate of a true effect of that size. It is a
    warning, never a correction."""

    specifications: int = Field(ge=0)
    same_sign: int = Field(ge=0)
    exclude_zero: int = Field(ge=0)
    power_at_sesoi: float | None = None
    planned_power: dict[str, Any] | None = None
    failed_checks: list[str] = Field(default_factory=list)


class ReadinessItem(_Open):
    """One thing a paper needs from the package and whether the package holds it. ``reason`` says
    in plain words what is missing; it is None when ``status`` is ``met``. A warning, never a
    gate."""

    need: str = Field(min_length=1)
    status: Literal["met", "missing"]
    reason: str | None = None


class Quality(_Open):
    gates: list[GateResult]
    assurance: Assurance
    validation: Validation
    #: None when the producer did not build the coverage.
    strobe: StrobeCoverage | None = None
    #: One block per hypothesis. Left out when the producer built none.
    trust: dict[str, TrustBlock] = Field(default_factory=dict, exclude_if=lambda value: not value)
    #: What a paper needs and whether the package holds it, written at the end of the execution
    #: stage. Left out when the producer did not check.
    readiness: list[ReadinessItem] = Field(default_factory=list, exclude_if=lambda value: not value)


class Conventions(_Open):
    timezone: str
    notes: list[str]


# ---------- what the earlier stages knew, as a reader takes it ----------
class DataVariable(_Open):
    """One column the study uses, as the dataset stage understood it. ``said_by`` maps each field
    held to ``<by>:<status>`` of the decision in force (``researcher:confirmed``,
    ``agent:standing``, ``code:proposed``); a field nobody recorded is None."""

    column: str = Field(min_length=1)
    label: str | None = None
    meaning: str | None = None
    type: str | None = None
    unit: str | None = None
    measure: str | None = None
    role: str | None = None
    #: The tier of the timeline the column was fixed at, when a claim places it.
    timing: str | None = None
    said_by: dict[str, str] = Field(default_factory=dict)


class DataFinding(_Open):
    """A fact code measured about the table (an anomaly, a structure). ``text`` is code's
    sentence; ``reading`` is an agent's plain reading of it, which is a reading and no fact."""

    finding_id: str = Field(min_length=1)
    check_id: str
    category: str
    columns: list[str] = Field(default_factory=list)
    severity: str | None = None
    counts: dict[str, int | None] = Field(default_factory=dict)
    text: str | None = None
    reading: str | None = None


class DataPair(_Open):
    """How far one exposure and outcome pair can carry a claim: the ceiling, the smallest effect
    the confirmation rows detect, and each dimension of the fitness with its reason."""

    exposure: str
    outcome: str
    claim_ceiling: str
    mde: float | None = None
    mde_unit: str | None = None
    dimensions: dict[str, dict[str, str]] = Field(default_factory=dict)


class DataDecision(_Open):
    """A decision of the dataset stage with who made it, why and how far it stands."""

    decision_id: str = Field(min_length=1)
    kind: str
    subject: str
    value: str | int | float | bool | None = None
    by: str
    status: str
    reason: str = ""
    evidence_refs: list[str] = Field(default_factory=list)


class DataLead(_Open):
    """An exploratory relation the dataset stage found for the hypothesis stage to weigh. The
    numbers are the computation's; ``why`` and ``uncertainty`` are the agent's words."""

    lead_id: str = Field(min_length=1)
    label: str
    target: str
    column: str
    p_value: float
    noise_bar: float
    n: int
    candidates: int
    why: str | None = None
    uncertainty: str | None = None


class DataPreparation(_Open):
    """What was done to the file before the analysis. ``cleaning`` is each rule applied, in order
    (kind, column, codes, type, the anomaly it answers). ``confirmations`` are the researcher's
    answers that confirmed a suggestion. ``sensitivity_requests`` are doubts about values that stay
    in the table and that the analysis was run both ways on. The data checks that ran are in
    ``provenance.data[].ida_summary``."""

    cleaning: list[dict[str, Any]] = Field(default_factory=list)
    rows_after_cleaning: int | None = None
    confirmations: list[dict[str, Any]] = Field(default_factory=list)
    sensitivity_requests: list[dict[str, Any]] = Field(default_factory=list)


class DataIntelligence(_Open):
    """What the dataset stage understood of the data: what each column measures, who the rows are,
    when and how they were measured, what code found in them, how far each pair can carry a claim
    and how the file was prepared. Every sentence is a record of the stage's code, agent or
    researcher. ``not_available`` names each part the snapshot did not hold, with the reason."""

    snapshot_id: str
    snapshot_version: int = Field(ge=1)
    question: str | None = None
    #: The question map's rows: each requirement of the question, the column that covers it and
    #: who said so; the population rows say who the rows are.
    question_map: list[dict[str, Any]] = Field(default_factory=list)
    #: How and over what period the data were measured, as the researcher or the documentation
    #: said, each with who stands behind it (``confirmed``, ``proposed``, ``unknown``).
    measurement: list[dict[str, str]] = Field(default_factory=list)
    variables: list[DataVariable] = Field(default_factory=list)
    findings: list[DataFinding] = Field(default_factory=list)
    pairs: list[DataPair] = Field(default_factory=list)
    verdict: dict[str, Any] = Field(default_factory=dict)
    limits: list[str] = Field(default_factory=list)
    preparation: DataPreparation = Field(default_factory=DataPreparation)
    decisions: list[DataDecision] = Field(default_factory=list)
    leads: list[DataLead] = Field(default_factory=list)
    not_available: dict[str, str] = Field(default_factory=dict)


class StudyReference(_Open):
    """A study of the literature base a reader can cite. ``key`` is its BibTeX key; a field the
    source did not give is None."""

    key: str = Field(min_length=1)
    card_ids: list[str] = Field(default_factory=list)
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    url: str | None = None


class StudyEffect(_Open):
    """One effect a study states on the pair, as its card quotes it."""

    measure: str
    value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    #: What happens to the outcome as the study measured it when ``exposure_text`` rises or is
    #: present.
    direction: str | None = None
    unit: str | None = None
    quote: str = ""
    #: The study's own words for the exposure of this effect; empty when the card has none.
    exposure_text: str = ""
    #: True when ``exposure_text`` names the low end of the exposure ("low grades"), so the
    #: exposure of the pair rises as it falls and ``direction`` turns over for the pair.
    exposure_low_end: bool = False


class PairStudy(_Open):
    """A study on the pair with the design and population its card states, the appraisal of its
    risk of bias and its effects on the pair."""

    card_id: str = Field(min_length=1)
    reference_key: str | None = None
    title: str | None = None
    year: int | None = None
    design: str | None = None
    population: str | None = None
    risk_of_bias: str | None = None
    population_match: bool | None = None
    appraisal_reason: str | None = None
    effects: list[StudyEffect] = Field(default_factory=list)
    #: How many effects of the card are on another pair and so are not listed.
    effects_filtered: int = Field(default=0, ge=0)
    #: How far a reader may compare this study with the tested pair: ``magnitude``, ``direction``,
    #: ``context`` or ``not_comparable``. None when no stage recorded it; code does not infer it.
    comparable_as: str | None = None


class PairEvidence(_Open):
    """The evidence map's cell of a tested pair: how many studies, in which directions, how
    certain, what is missing, and the studies themselves."""

    exposure: str
    outcome: str
    hypothesis_ids: list[str] = Field(default_factory=list)
    #: By hypothesis id, how the cell was matched to it: ``claim_key`` or ``columns``.
    matched_by: dict[str, str] = Field(default_factory=dict)
    #: Cards the cell names that the run could not read; ``study_count`` counts them, ``studies``
    #: does not hold them.
    unread_card_ids: list[str] = Field(default_factory=list)
    study_count: int = Field(ge=0)
    directions: dict[str, int] = Field(default_factory=dict)
    certainty: str | None = None
    certainty_reasons: list[str] = Field(default_factory=list)
    strongest_design: str | None = None
    gaps: list[str] = Field(default_factory=list)
    studies: list[PairStudy] = Field(default_factory=list)
    #: Indirect studies the hypothesis stage's concept check placed beside the cell: they measure
    #: a neighbouring construct, count in no ``study_count`` and no direction, and are not
    #: evidence on the pair itself. Every effect of the card is listed, since they sit on the
    #: neighbouring concepts, not on this pair.
    related_studies: list[PairStudy] = Field(default_factory=list)


class FoundationRival(_Open):
    """An explanation that would produce the same pattern, as the hypothesis stage recorded it,
    with the cards and findings it rests on."""

    kind: str
    statement: str
    columns: list[str] = Field(default_factory=list)
    card_ids: list[str] = Field(default_factory=list)
    grounds: list[str] = Field(default_factory=list)
    distinguishable: bool | None = None
    distinguishing_note: str = ""
    by: str | None = None


class FoundationHypothesis(_Open):
    """A hypothesis of the set with its basis: what the prior work showed (the counts are code's,
    the judgement and its reason are the agent's), its mechanism, what would falsify it and its
    rivals. ``tested`` is whether the locked plan runs it."""

    hypothesis_id: str = Field(min_length=1)
    statement: str
    tested: bool
    primary: bool = False
    claim_type: str | None = None
    basis: str | None = None
    origin: str | None = None
    prediction: str | None = None
    mechanism: str | None = None
    falsification: str = ""
    approved_by: str | None = None
    prior_support: dict[str, Any] | None = None
    #: The decision on pooling for the claim's cell, as the hypothesis stage put it beside the
    #: hypothesis: the id of the full entry, the decision, and the estimate or why not pooled.
    synthesis: dict[str, Any] | None = None
    difference: dict[str, Any] | None = None
    card_ids: list[str] = Field(default_factory=list)
    rivals: list[FoundationRival] = Field(default_factory=list)


class FoundationGap(_Open):
    """A gap of the literature the review chose to work on: where it is, what a study on it would
    add, why it stays open and the cards it rests on."""

    gap_id: str = Field(min_length=1)
    exposure: str | None = None
    outcome: str | None = None
    kind: str | None = None
    text: str = ""
    card_ids: list[str] = Field(default_factory=list)
    chosen_by: str | None = None
    confirmed: bool | None = None


class CellSynthesis(_Open):
    """What the agent decided about pooling the effects of one evidence-map cell: the studies, the
    results code could not put on the common scale, and either the random-effects estimate with
    its heterogeneity (``pooled``: estimate, interval, ``tau2``, ``i2``, prediction interval) or
    why the cell was not pooled. The numbers are code's; ``reason`` is the agent's."""

    synthesis_id: str = Field(min_length=1)
    exposure: str
    outcome: str
    decision: str
    scale: str | None = None
    reason: str = ""
    not_pooled_because: str | None = None
    studies: list[dict[str, Any]] = Field(default_factory=list)
    excluded: list[dict[str, Any]] = Field(default_factory=list)
    pooled: dict[str, Any] | None = None
    warnings: list[dict[str, Any]] = Field(default_factory=list)


class FoundationIdea(_Open):
    """A study worth doing next, in the agent's words, and what it comes from (``gap``, ``rival``
    or ``conflict``, with the ids in ``refs``)."""

    idea_id: str = Field(min_length=1)
    idea: str
    source: str
    refs: list[str] = Field(default_factory=list)
    why: str = ""
    #: ``{target, reason}``: the claim or rival the result would change; ``None`` is not stated.
    would_change: dict[str, str] | None = None


class ScientificFoundation(_Open):
    """What the hypothesis stage knew: the studies a claim rests on (citable), the evidence of each
    tested pair, the hypotheses with their rivals and grounds, the gaps chosen and what was not
    studied. ``not_available`` names each part the run did not receive, with the reason."""

    hypothesis_set_id: str | None = None
    hypothesis_set_version: int | None = None
    literature_base_id: str | None = None
    literature_base_version: int | None = None
    hypotheses: list[FoundationHypothesis] = Field(default_factory=list)
    pair_evidence: list[PairEvidence] = Field(default_factory=list)
    #: The agent's decision on pooling for each cell it looked at.
    syntheses: list[CellSynthesis] = Field(default_factory=list)
    #: Studies worth doing next, from the gaps not taken, the rivals the table cannot tell apart
    #: and the conflicts of the literature.
    research_ideas: list[FoundationIdea] = Field(default_factory=list)
    references: list[StudyReference] = Field(default_factory=list)
    gaps: list[FoundationGap] = Field(default_factory=list)
    not_studied: list[dict[str, Any]] = Field(default_factory=list)
    not_available: dict[str, str] = Field(default_factory=dict)


# ---------- several studies in one package ----------
class StudySplit(_Open):
    """How one study divided its rows, as counts and words a table prints."""

    split_id: str = Field(min_length=1)
    #: None for a study that fits no model: its development rows are read whole.
    folds: int | None = Field(default=None, ge=1)
    repeats: int = Field(default=1, ge=1)
    #: How its sealed rows were drawn ("a random 30% of the rows drawn within each outcome class,
    #: …"), None when the record does not say.
    drawn: str | None = None
    #: The rows the models scored on its sealed rows learned on ("every development row"), None
    #: when the record does not say or its method fits nothing.
    fitted_on: str | None = None


class StudyPart(_Open):
    """One study of a package built from several: what a reader needs to tell it from the others,
    and which records of the package are its own. Everything it says is copied from the study's
    own package; nothing of another study enters it."""

    #: The letter its hypotheses, analyses and deviations carry ("a": H1a, A3a, D1a).
    study_id: str = Field(pattern=r"^[a-z]$")
    #: The name the paper calls it by, given by who chose the studies ("COIL 2000").
    name: str = Field(min_length=1)
    title: str
    question: str
    population: str
    data_id: str
    split: StudySplit | None = None
    #: How the units came into the groups it compares; None when the record does not say.
    assignment: str | None = None
    hypothesis_ids: list[str] = Field(min_length=1)
    analysis_ids: list[str] = Field(min_length=1)
    treatment_ids: list[str] = Field(min_length=1)
    input_ids: list[str] = Field(default_factory=list)
    deviation_ids: list[str] = Field(default_factory=list)
    flag_ids: list[str] = Field(default_factory=list)
    lock: ProtocolLock | None
    started_at: AwareDatetime
    decision_rule: str
    exclusion_rule: str
    prior_knowledge: list[str] = Field(default_factory=list)
    #: What the study recorded of its outcome, its tuning and its preprocessing, as its own
    #: specification holds them.
    outcome: dict[str, Any] | None = None
    tuning: Any = None
    tuning_reason: str | None = None
    preprocessing: Any = None
    #: treatment id -> the ``grid`` its search went through and the ``chosen`` values, for each
    #: model the study tuned.
    tuned: dict[str, dict[str, Any]] = Field(default_factory=dict)
    #: Where its own package is: its checksum, never an address.
    package_sha256: str | None = None


class HypothesisFamily(_Open):
    """One hypothesis several studies tested, each on its own data under its own locked plan:
    the same metric, the same two treatments and the same kind of claim. It carries no verdict:
    no plan locked a rule that reads the studies together."""

    family_id: str = Field(pattern=r"^H\d+$")
    metric_id: str
    #: None for a hypothesis no analysis of its study's plan decides (one put off).
    target_treatment_id: str | None
    control_treatment_id: str | None
    claim: Literal["difference", "equivalence", "below"] | None
    #: study letter -> the hypothesis of that study
    members: dict[str, str] = Field(min_length=1)


class StudyChoice(_Open):
    """Why these studies are in one paper, in the words of who chose them, and the approved
    studies of the same comparison that are not, each with the reason given."""

    question: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    left_out: list[dict[str, str]] = Field(default_factory=list)


class ExperimentResultPackage(_Open):
    """``status``: complete has nothing missing, every checksum verified, no gate pending or
    failed and the assurance decided; partial says in ``quality.validation`` what it lacks;
    blocked could not be finalised."""

    schema_id: str = Field(alias="schema")
    erp_id: str = Field(min_length=1)
    version: int = Field(ge=1)
    supersedes_version: int | None
    status: Literal["complete", "partial", "blocked"]
    generated_at: AwareDatetime
    generated_by: str
    conventions: Conventions
    protocol: Protocol
    design: Design
    execution: Execution
    results: Results
    artifacts: list[ArtifactRecord]
    figures: list[FigureData]
    provenance: Provenance
    quality: Quality
    #: The version of each section of the package: those the earlier stages published and those
    #: this one built, with what each was built from. Left out when the producer kept none.
    sections: list[ErpSectionRef] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: What the dataset stage understood of the data. Left out when the producer built none.
    data_intelligence: DataIntelligence | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: What the hypothesis stage knew of the field. Left out when the producer built none.
    scientific_foundation: ScientificFoundation | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    #: The studies of a package built from several, the hypotheses they share and why they were
    #: chosen. Left out of the package of one study.
    studies: list[StudyPart] = Field(default_factory=list, exclude_if=lambda value: not value)
    families: list[HypothesisFamily] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    study_choice: StudyChoice | None = Field(default=None, exclude_if=lambda value: value is None)

    def analyses(self) -> list[AnalysisPlan]:
        """Every analysis the results may name: the planned ones, then those added later."""
        return [*self.protocol.specification.analyses, *self.results.added_analyses]


# ---------- what shape cannot check ----------
_UNFINISHED = {"failed", "skipped", "censored", "cancelled"}
_GATE_CLEARS = {"passed", "not_applicable", "waived"}


def _unfilled_marks(node: Any, where: str = "") -> list[str]:
    """The paths of the texts of ``node`` that still hold a ``{{`` mark."""
    if isinstance(node, str):
        return [where] if "{{" in node else []
    if isinstance(node, list):
        return [m for i, x in enumerate(node) for m in _unfilled_marks(x, f"{where}/{i}")]
    if isinstance(node, dict):
        return [m for k, v in node.items() for m in _unfilled_marks(v, f"{where}/{k}")]
    return []


def _study_problems(
    pkg: ExperimentResultPackage,
    hypotheses: set[str],
    analyses: set[str],
    treatments: set[str],
    metrics: set[str],
    splits: set[str],
) -> list[str]:
    """What breaks the studies of a package built from several: a record that belongs to no study
    or to two, a study of its own that names what is not there, a family whose members are not
    hypotheses of their studies. Empty for the package of one study."""
    if not pkg.studies:
        return ["families are given without studies"] if pkg.families else []
    out: list[str] = []
    if len(pkg.studies) < 2:
        out.append("a package of several studies holds one")
    letters = [x.study_id for x in pkg.studies]
    if len(set(letters)) != len(letters):
        out.append("two studies carry one letter")
    if len({x.name.casefold() for x in pkg.studies}) != len(pkg.studies):
        out.append("two studies carry one name")
    data = {d.data_id for d in pkg.provenance.data}
    for what, valid, field in (
        ("hypothesis", hypotheses, "hypothesis_ids"),
        ("analysis", analyses, "analysis_ids"),
    ):
        owned = [i for x in pkg.studies for i in getattr(x, field)]
        if loose := sorted(valid - set(owned)):
            out.append(f"no study owns {what}: {', '.join(loose)}")
        if strange := sorted(set(owned) - valid):
            out.append(f"a study names unknown {what}: {', '.join(strange)}")
        if len(owned) != len(set(owned)):
            out.append(f"two studies own one {what}")
    for x in pkg.studies:
        if x.data_id not in data:
            out.append(f"study {x.study_id} names unknown data {x.data_id}")
        if x.split is not None and x.split.split_id not in splits:
            out.append(f"study {x.study_id} names unknown split {x.split.split_id}")
        if strange := sorted(set(x.treatment_ids) - treatments):
            out.append(f"study {x.study_id} names unknown treatment: {', '.join(strange)}")
    own = {x.study_id: set(x.hypothesis_ids) for x in pkg.studies}
    told = [h for f in pkg.families for h in f.members.values()]
    if sorted(told) != sorted(hypotheses):
        out.append("the families do not hold every hypothesis once")
    for f in pkg.families:
        if f.metric_id not in metrics:
            out.append(f"family {f.family_id} names unknown metric {f.metric_id}")
        if {f.target_treatment_id, f.control_treatment_id} - treatments - {None}:
            out.append(f"family {f.family_id} names an unknown treatment")
        for letter, h in f.members.items():
            if h not in own.get(letter, set()):
                out.append(f"family {f.family_id}: {h} is no hypothesis of study {letter}")
    return out


def check_result_package(pkg: ExperimentResultPackage) -> list[str]:
    """What breaks the package: an id that points nowhere, a duplicate id, a record that
    contradicts itself, or a package marked complete that is not. An empty list means a reader can
    trace every number to its analysis, its runs, their jobs and the locked specification."""
    problems: list[str] = []

    def ids(what: str, values: list[str]) -> set[str]:
        seen: set[str] = set()
        twice: list[str] = []
        for value in values:
            if value in seen and value not in twice:
                twice.append(value)
            seen.add(value)
        if twice:
            problems.append(f"duplicate {what} ids: {', '.join(twice)}")
        return seen

    def known(where: str, what: str, values: list[str | None], valid: set[str]) -> None:
        missing = list(dict.fromkeys(v for v in values if v is not None and v not in valid))
        if missing:
            problems.append(f"{where} names unknown {what}: {', '.join(missing)}")

    if pkg.schema_id != PLATFORM_EXPERIMENT_RESULT:
        problems.append(f"schema {pkg.schema_id} is not {PLATFORM_EXPERIMENT_RESULT}")

    spec = pkg.protocol.specification
    res = pkg.results
    units = ids("unit", [u.unit_id for u in spec.units])
    factors = ids("factor", [f.factor_id for f in spec.factors])
    inputs = ids("input group", [g.group_id for g in spec.inputs])
    treatments = ids("treatment", [t.treatment_id for t in spec.treatments])
    metrics = ids("metric", [m.metric_id for m in spec.metrics])
    hypotheses = ids("hypothesis", [h.hypothesis_id for h in spec.hypotheses])
    analyses = ids("analysis", [a.analysis_id for a in pkg.analyses()])
    splits = ids("split", [s.split_id for s in pkg.design.randomization.splits])
    jobs = ids("job", [j.job_id for j in pkg.design.jobs])
    runs = ids("run", [r.run_id for r in pkg.execution.runs])
    attempts = ids("attempt", [a.attempt_id for a in pkg.execution.attempts])
    observations = ids("observation", [o.observation_id for o in res.observations])
    descriptives = ids("descriptive", [d.descriptive_id for d in res.descriptives])
    comparisons = ids("comparison", [c.comparison_id for c in res.comparisons])
    checks = ids("check", [c.check_id for c in res.checks])
    deviations = ids("deviation", [d.deviation_id for d in pkg.protocol.deviations])
    artifacts = ids("artifact", [a.artifact_id for a in pkg.artifacts])
    environments = ids("environment", [e.environment_id for e in pkg.provenance.environments])
    sources = {
        *(d.data_id for d in pkg.provenance.data),
        *(c.code_id for c in pkg.provenance.code),
        *environments,
    }
    everything = {
        pkg.design.matrix_id,
        *units,
        *factors,
        *treatments,
        *metrics,
        *hypotheses,
        *analyses,
        *jobs,
        *runs,
        *observations,
        *descriptives,
        *comparisons,
        *checks,
        *deviations,
        *artifacts,
        *sources,
    }

    versions = {spec.version}
    for a in pkg.protocol.amendments:
        versions |= {a.from_version, a.to_version}
    if spec.version != max(versions):
        problems.append(f"specification v{spec.version} is not the latest version")
    for u in spec.units:
        known(f"unit {u.unit_id}", "unit", [u.nested_in], units)
    for t in spec.treatments:
        known(f"treatment {t.treatment_id}", "input group", list(t.inputs), inputs)
    for h in spec.hypotheses:
        known(f"hypothesis {h.hypothesis_id}", "metric", list(h.metric_ids), metrics)
        if h.status == "deferred" and not (h.reason or "").strip():
            problems.append(f"hypothesis {h.hypothesis_id} is deferred without a reason")
    for a in pkg.analyses():
        known(f"analysis {a.analysis_id}", "metric", [a.metric_id], metrics)
        known(f"analysis {a.analysis_id}", "hypothesis", list(a.hypothesis_ids), hypotheses)
    for a in res.added_analyses:
        if a.analysis_class == "confirmatory":
            problems.append(
                f"analysis {a.analysis_id} was added after the lock, so it is exploratory"
            )
    tested = {
        h for a in spec.analyses if a.analysis_class == "confirmatory" for h in a.hypothesis_ids
    }
    for h in spec.hypotheses:
        if h.status == "planned" and h.priority == "primary" and h.hypothesis_id not in tested:
            problems.append(f"primary hypothesis {h.hypothesis_id} has no confirmatory analysis")
    known("specification", "artifact", [spec.document_artifact_id], artifacts)
    known("provenance", "artifact", [pkg.provenance.trace_artifact_id], artifacts)

    problems += _study_problems(pkg, hypotheses, analyses, treatments, metrics, splits)

    if pkg.design.ees_version not in versions:
        problems.append(f"the matrix names unknown specification v{pkg.design.ees_version}")
    for j in pkg.design.jobs:
        known(f"job {j.job_id}", "treatment", [j.treatment_id], treatments)
        known(f"job {j.job_id}", "factor", list(j.levels), factors)
        known(f"job {j.job_id}", "split", [j.split_id], splits)

    run_of = {a.attempt_id: a.run_id for a in pkg.execution.attempts}
    per_job: dict[str, int] = {}
    for r in pkg.execution.runs:
        known(f"run {r.run_id}", "job", [r.job_id], jobs)
        if r.ees_version not in versions:
            problems.append(f"run {r.run_id} names unknown specification v{r.ees_version}")
        if r.status in _UNFINISHED and not (r.status_reason or "").strip():
            problems.append(f"run {r.run_id} is {r.status} without a reason")
        key = f"{r.job_id} v{r.ees_version}"
        per_job[key] = per_job.get(key, 0) + 1
    for key, n in per_job.items():
        if n > 1:
            problems.append(
                f"job {key} has {n} runs; a retry is an attempt of the same run, never a new run"
            )
    retries: set[tuple[str, int]] = set()
    for a in pkg.execution.attempts:
        known(f"attempt {a.attempt_id}", "run", [a.run_id], runs)
        known(f"attempt {a.attempt_id}", "environment", [a.environment_id], environments)
        if (a.run_id, a.retry_index) in retries:
            problems.append(f"run {a.run_id} has two attempts with retry index {a.retry_index}")
        retries.add((a.run_id, a.retry_index))
    for u in pkg.execution.resource_usage:
        known("resource usage", "attempt", [u.attempt_id], attempts)

    def same_run(where: str, run_id: str, attempt_id: str | None) -> None:
        known(where, "run", [run_id], runs)
        if attempt_id is None:
            return
        known(where, "attempt", [attempt_id], attempts)
        owner = run_of.get(attempt_id)
        if owner and owner != run_id:
            problems.append(f"{where}: attempt {attempt_id} belongs to run {owner}")

    for o in res.observations:
        same_run(f"observation {o.observation_id}", o.run_id, o.attempt_id)
        known(f"observation {o.observation_id}", "metric", [o.metric_id], metrics)
        if (o.status == "recorded") != (o.value is not None):
            problems.append(
                f"observation {o.observation_id} has a value exactly when it is recorded"
            )
    for d in res.descriptives:
        where = f"descriptive {d.descriptive_id}"
        known(where, "analysis", [d.analysis_id], analyses)
        known(where, "metric", [d.metric_id], metrics)
        known(where, "run", list(d.run_ids), runs)
    added = {a.analysis_id for a in res.added_analyses}
    code_ids = {k.code_id for k in pkg.provenance.code}
    for c in res.comparisons:
        where = f"comparison {c.comparison_id}"
        known(where, "analysis", [c.analysis_id], analyses)
        known(where, "metric", [c.metric_id], metrics)
        known(where, "treatment", [c.target_treatment_id, c.control_treatment_id], treatments)
        known(where, "run", [*c.run_ids, *(e.run_id for e in c.excluded)], runs)
        if c.computed_by is not None:
            # Only an analysis added after the lock is computed outside the locked matrix, and
            # the code that computed it is named, so the estimate stays traceable.
            if c.analysis_id not in added:
                problems.append(
                    f"{where} is computed outside the matrix, which only an analysis added "
                    "after the lock may be"
                )
            known(where, "code", [c.computed_by], code_ids)
        elif not c.run_ids:
            problems.append(f"{where} names no runs")
        both = [e.run_id for e in c.excluded if e.run_id in c.run_ids]
        if both:
            problems.append(f"{where} both uses and excludes {', '.join(both)}")
        bounds = [c.ci_low, c.ci_high, c.ci_level]
        if any(b is None for b in bounds) and any(b is not None for b in bounds):
            problems.append(f"{where} gives part of an interval")
        elif c.ci_low is not None and c.ci_high is not None:
            if not c.ci_low <= c.estimate <= c.ci_high:
                problems.append(f"{where}: the estimate lies outside its interval")
        # The estimate is target minus control; a label written the other way round tells the
        # reader the opposite sign.
        if c.label.replace(" ", "") == f"{c.control_treatment_id}−{c.target_treatment_id}":
            problems.append(
                f"{where}: the estimate is target minus control, but its label reads "
                f"{c.control_treatment_id} − {c.target_treatment_id}"
            )
    judged: set[str] = set()
    for v in res.verdicts:
        where = f"verdict of {v.hypothesis_id}"
        known(where, "hypothesis", [v.hypothesis_id], hypotheses)
        if v.hypothesis_id in judged:
            problems.append(f"{where} appears twice")
        judged.add(v.hypothesis_id)
        known(where, "analysis", list(v.analysis_ids), analyses)
        known(where, "comparison", list(v.comparison_ids), comparisons)
    for s in res.confounding_sensitivity:
        where = f"confounding sensitivity of {s.comparison_id}"
        known(where, "comparison", [s.comparison_id], comparisons)
        known(where, "hypothesis", [s.hypothesis_id], hypotheses)
        if s.status == "computed" and (s.evalue_point is None or s.evalue_limit is None):
            problems.append(f"{where} is computed without an E-value")
        if s.status == "not_computed" and not (s.reason or "").strip():
            problems.append(f"{where} is not computed without a reason")
    if res.interpretation is not None:
        for reading in res.interpretation.readings:
            known("interpretation", "hypothesis", [reading.hypothesis_id], hypotheses)
    for c in res.checks:
        known(f"check {c.check_id}", "analysis", [c.analysis_id], analyses)
    for f in res.flags:
        known(f"flag {f.flag_id}", "record", list(f.affected_ids), everything)
    for f in res.failures:
        same_run(f"failure {f.failure_id}", f.run_id, f.attempt_id)
    for d in pkg.protocol.deviations:
        known(f"deviation {d.deviation_id}", "run", list(d.affected_run_ids), runs)
        if d.check:
            known(f"deviation {d.deviation_id}", "artifact", list(d.check.artifact_ids), artifacts)
            known(
                f"deviation {d.deviation_id}",
                "analysis",
                [r.analysis_id for r in d.check.results],
                analyses,
            )

    for a in pkg.artifacts:
        if a.run_id is not None:
            known(f"artifact {a.artifact_id}", "run", [a.run_id], runs)
        known(f"artifact {a.artifact_id}", "deviation", [a.deviation_id], deviations)
        if not a.included and not (a.withheld_reason or "").strip():
            problems.append(f"artifact {a.artifact_id} is withheld without a reason")
    for fig in pkg.figures:
        known(f"figure {fig.figure_id}", "source", list(fig.source_ids), everything)
    for g in pkg.quality.gates:
        known(f"gate {g.gate_id}", "evidence", list(g.evidence_refs), everything)
        if g.status in {"not_applicable", "waived"} and not (g.rationale or "").strip():
            problems.append(f"gate {g.gate_id} is {g.status.replace('_', ' ')} without a rationale")
    known("validation", "artifact", list(pkg.quality.validation.checksum_failures), artifacts)

    # only the texts built from a template: the findings, the interpretation, the next steps and
    # the note of a verdict's next step; a name from the researcher's data is never a template
    left = _unfilled_marks(
        {
            "findings": [f.model_dump(mode="json") for f in res.findings],
            "interpretation": res.interpretation.model_dump(mode="json")
            if res.interpretation
            else None,
            "next_steps": [n.model_dump(mode="json") for n in res.next_steps],
            "verdict_notes": [v.next_step_note for v in res.verdicts],
        },
        "/results",
    )
    if left:
        problems.append(f"a text holds a mark that no fact fills: {', '.join(left[:3])}")

    lock = pkg.protocol.lock
    if lock and lock.ees_version == spec.version and lock.ees_sha256 != spec.sha256:
        problems.append("the lock is bound to another specification")
    if lock and lock.matrix_sha256 != pkg.design.sha256:
        problems.append("the lock is bound to another matrix")

    if pkg.status == "complete":
        q = pkg.quality
        if q.validation.missing_items:
            problems.append("a complete package has no missing items")
        if q.validation.checksum_failures:
            problems.append("a complete package has no checksum failures")
        unverified = [
            a.artifact_id for a in pkg.artifacts if a.included and not a.checksum_verified
        ]
        if unverified:
            problems.append(f"a complete package verifies every checksum: {', '.join(unverified)}")
        if not q.gates:
            problems.append("a complete package carries its quality gates")
        held = [g.gate_id for g in q.gates if g.status not in _GATE_CLEARS]
        if held:
            problems.append(f"a complete package has no pending or failed gate: {', '.join(held)}")
        if q.assurance.achieved is None:
            problems.append("a complete package states the assurance achieved")
        if any(r.status in {"queued", "running"} for r in pkg.execution.runs):
            problems.append("a complete package has no queued or running run")
        if not lock and any(r.phase == "confirmatory" for r in pkg.execution.runs):
            problems.append("confirmatory runs need a protocol lock")
    return problems
