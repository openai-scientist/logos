"""The requirements of earlier stages that failed, read from what execution holds: the snapshot,
and the item of the plan. Each failed requirement lowers the claim of the hypothesis it touches
(the grade and the next step); it never changes a verdict word and never fails the run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from logos_analysis.limits import limits_in_force
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, Fitness
from logos_contract.handoff_dataset import (
    ASSOCIATION,
    CEILING_RANK,
    DESCRIPTIVE,
    INTERNAL_DIMENSIONS,
    MEASURE_ASSUMED,
    NEAR_COPY,
    OUTSIDE_SCOPE,
    SCALE_SHIFT,
    UNIT_BREAK,
    PairFitness,
)
from logos_contract.handoff_decisions import (
    PRIOR_LOOK,
    PRIOR_LOOK_SUBJECT,
    Decision,
    in_force,
)

from logos_execution.data.tables import column_facts

DATASET_FITNESS = "dataset_fitness"
EMULATION_NOT_HELD = "emulation_not_held"
POPULATION_LIMITED = "population_limited"
#: The question names a population through a column and the plan filters no level of it: the
#: result speaks for every row of the table, not for the people the question names.
POPULATION_NOT_FILTERED = "population_not_filtered"
NOT_FILTERED = "not_filtered"
#: The plan keeps rows the question does not name, or other levels than it names: the result
#: speaks for other people than the question asked about.
POPULATION_DIFFERS = "population_differs"
#: The kinds of difference (the plan's ``speaks_for``) after which no filter keeps the people the
#: question names, so the result speaks for every row.
EVERY_ROW = ("unconfirmed", "no_levels", "not_filtered")


def population_musts(hypothesis: dict[str, Any]) -> list[FailedMust]:
    """Each way the rows the plan runs differ from the population the question names, from the
    plan's ``speaks_for``, which code stated from the program. A plan saved before it existed
    gives the not-filtered rows of its population limitations."""
    said = hypothesis.get("speaks_for")
    outcomes = set((hypothesis.get("program") or {}).get("outcome") or [])
    if said is None:
        rows = [
            row
            for row in hypothesis.get("population_limitations") or []
            if row.get("why") == NOT_FILTERED and row["column"] not in outcomes
        ]
        if not rows:
            return []
        words = "; ".join(every_row_words(row) for row in rows)
        return [FailedMust(POPULATION_NOT_FILTERED, "experiment_design", words)]
    differs = said.get("differs") or []
    found = []
    for code, rows in (
        (POPULATION_NOT_FILTERED, [d for d in differs if d["kind"] in EVERY_ROW]),
        (POPULATION_DIFFERS, [d for d in differs if d["kind"] not in EVERY_ROW]),
    ):
        if rows:
            words = f"the result speaks for {said['rows_words']}: " + "; ".join(
                d["words"] for d in rows
            )
            if said.get("reason"):
                words += f" (the agent's reason: {said['reason']})"
            found.append(FailedMust(code, "experiment_design", words))
    return found


def every_row_words(row: dict[str, Any]) -> str:
    """What a result speaks for when the plan did not filter the population the question names."""
    return (
        f"the question names {row['requirement']} through {row['column']} and no level of it "
        "was chosen, so the result speaks for every row of the table"
    )


PRIOR_KNOWLEDGE_NOT_RECORDED = "prior_knowledge_not_recorded"
COVARIATE_WAIVED = "covariate_waived"


#: The next step that can meet a failed requirement, and why, by kind. A requirement that only other
#: rows can meet collects data; one that a plan can meet (the rows it chooses, the covariates it
#: adjusts for, the design it emulates) revises the plan, because a new test of the same plan would
#: fail it again; one that only rows the researcher has not seen can meet is a replication.
MUST_STEPS: dict[str, tuple[str, str]] = {
    DATASET_FITNESS: (
        "collect_more_data",
        "the table cannot carry the claim, so only data that can will settle it",
    ),
    EMULATION_NOT_HELD: (
        "revise_plan",
        "the design does not emulate the target trial, so a new test of the same design would "
        "not either",
    ),
    POPULATION_LIMITED: (
        "collect_more_data",
        "the outcome sets the population the question names and no filter can choose it, so only "
        "rows of that population can settle the claim",
    ),
    POPULATION_NOT_FILTERED: (
        "revise_plan",
        "the question names a population that the plan did not choose, so the next plan chooses "
        "its rows; a new test of the same plan would speak for every row again",
    ),
    POPULATION_DIFFERS: (
        "revise_plan",
        "the plan keeps other rows than the question names, so the next plan keeps the rows the "
        "question names or the question names the rows the agent chose; a new test of the same "
        "plan would speak for the same other rows",
    ),
    COVARIATE_WAIVED: (
        "revise_plan",
        "the estimate is not adjusted for covariates the requirement asks for, so a new test of "
        "the same plan would leave them out again",
    ),
    PRIOR_KNOWLEDGE_NOT_RECORDED: (
        "replicate",
        "what the researcher knew of these rows is not recorded, so only rows they have not seen "
        "can settle the claim",
    ),
}
#: The step of a ``dataset_fitness`` failure that comes from an anomaly of a column the hypothesis
#: reads: a plan can repair the column or read another, and a new test of the same plan meets the
#: anomaly again.
ANOMALY_STEP = (
    "revise_plan",
    "an anomaly of a column the hypothesis reads can be repaired or avoided by the plan, and a new "
    "test of the same plan would meet it again",
)


@dataclass(frozen=True)
class FailedMust:
    """One failed requirement: a stable ``kind``, the ``source`` stage and one plain ``reason``.
    ``step`` is the next step that can meet it with why (``MUST_STEPS`` of its kind when None)."""

    kind: str
    source: str
    reason: str
    step: tuple[str, str] | None = None

    def as_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "source": self.source, "reason": self.reason}

    def next_step(self) -> tuple[str, str]:
        """The step that can meet the requirement, and why."""
        return self.step or MUST_STEPS.get(
            self.kind,
            ("replicate", "only a new test that meets the requirement can settle the claim"),
        )


#: Anomalies of the data that a column of a hypothesis can carry: they can be repaired, or they
#: change what that column measures. Any other limit of the data (self-report, one cross-section)
#: is a note on the grade and fails nothing. A ``near_copy`` is one of them only when the program
#: reads both columns of the pair; with one column read the pair is a note (``assumption_notes``).
_COLUMN_ANOMALIES = (NEAR_COPY, SCALE_SHIFT, UNIT_BREAK, OUTSIDE_SCOPE)
_FIRST_COLUMN = (SCALE_SHIFT, UNIT_BREAK)
#: An anomaly that is an assumption, not a defect: a whole-number column may be the codes of a
#: nominal scale. It is a note on the grade and costs nothing.
_ASSUMED_ANOMALIES = (MEASURE_ASSUMED,)
_CEILING_WORDS = {DESCRIPTIVE: "a description", ASSOCIATION: "an association"}
#: The sides of a pair that limit the data. Its time order is left out: the ceiling of the locked
#: plan states it, after the researcher's answers.
_PAIR_LIMITS = (*(name for name in INTERNAL_DIMENSIONS if name != "timing"), "generalisation")
DATA_LIMITS_NOT_ASSESSED = (
    "The limits of the data were not assessed: this dataset snapshot records no screening findings "
    "and no fitness of the exposure and outcome pairs, so the absence of limits here does not mean "
    "the data have none."
)


def hypothesis_columns(hypothesis: dict[str, Any]) -> set[str]:
    """The columns the program of a hypothesis reads, a derived column through its sources."""
    program = hypothesis.get("program") or {}
    names = {
        *(program.get("exposure") or []),
        *(program.get("outcome") or []),
        *(program.get("covariates") or []),
    }
    for transform in program.get("transforms") or []:
        if transform.get("into") in names:
            names |= set(transform.get("variables") or [])
    return names


def _reads(anomaly: dict[str, Any], columns: set[str]) -> bool:
    """Whether the program that reads ``columns`` meets ``anomaly``: a ``near_copy`` only when it
    reads both columns of the pair, a ``scale_shift`` or a ``unit_break`` through its first column
    (the second only groups or orders the rows), any other kind through any of its columns."""
    named = anomaly.get("columns") or []
    if anomaly.get("kind") == NEAR_COPY:
        return bool(named) and set(named) <= columns
    return bool(columns & set(named[:1] if anomaly.get("kind") in _FIRST_COLUMN else named))


def _named_anomalies(
    snapshot: DatasetSnapshot,
    hypothesis: dict[str, Any],
    kinds: tuple[str, ...] = _COLUMN_ANOMALIES,
) -> list[str]:
    """One line for each anomaly of ``kinds`` that the hypothesis meets (``_reads``)."""
    columns = hypothesis_columns(hypothesis)
    return [
        a.get("text") or f"{a['kind']} on {', '.join(a['columns'])}"
        for a in column_facts(snapshot)
        if a.get("kind") in kinds and _reads(a, columns)
    ]


def ceiling_of(plan: AnalysisPlan, hid: str) -> str | None:
    """How far the locked plan lets the claim of ``hid`` go; None when it states no ceiling."""
    return (plan.robustness.get(hid) or {}).get("claim_ceiling")


def held_claim(claim_type: str, ceiling: str | None) -> str:
    """The claim a hypothesis may state: the lower of its ``claim_type`` and the ``ceiling`` of the
    locked plan. A claim type that has no rank (a prediction) is kept as it is. Every wording check
    and every claim label reads the claim through this function."""
    if ceiling is None or CEILING_RANK.get(claim_type, -1) <= CEILING_RANK[ceiling]:
        return claim_type
    return ceiling


def held_claim_of(plan: AnalysisPlan, hypothesis: dict[str, Any]) -> str:
    """The claim the locked plan lets ``hypothesis`` (its item of the plan) state."""
    return held_claim(hypothesis.get("claim_type", ""), ceiling_of(plan, hypothesis["id"]))


#: The package's claim kind of a held claim, and the objective that goes with it.
_CLAIM_FRAME = {
    "descriptive": ("descriptive", "comparison"),
    "association": ("association", "comparison"),
    "causal": ("causal", "causal_effect"),
    "prediction": ("predictive", "prediction"),
}


def claim_frame(held: str) -> tuple[str, list[str]]:
    """The ``claim_kind`` and the ``classification.objectives`` of a held claim."""
    kind, objective = _CLAIM_FRAME.get(held, ("descriptive", "comparison"))
    return kind, [objective]


def ceiling_notes(claim_type: str, ceiling: str | None) -> list[str]:
    """A note on the grade when the claim type says more than its ceiling: it names the claim the
    text may state instead. The claim is already held at the ceiling, so the note bears on none."""
    if held_claim(claim_type, ceiling) == claim_type:
        return []
    return [f"the {claim_type} claim can go only as far as {_CEILING_WORDS[ceiling]}"]


def computed_strength(estimate: Mapping[str, Any] | None) -> str | None:
    """The rows per parameter of a computed model, from its own numbers: its rows (``n_used``) over
    its parameters (``n_used`` less ``residual_df``). None without both counts."""
    n_used = (estimate or {}).get("n_used")
    residual = (estimate or {}).get("residual_df")
    if not isinstance(n_used, int) or not isinstance(residual, int) or n_used - residual < 1:
        return None
    parameters = n_used - residual
    return (
        f"{n_used / parameters:.1f} complete rows per parameter of the computed model "
        f"({n_used} rows, {parameters} parameters)"
    )


def _pair_limits(pair: PairFitness, strength: bool = True) -> list[str]:
    """The reason of each side of ``pair`` that is not ``ok``; ``strength`` False leaves out the
    sample strength, which a computed model supersedes."""
    sides = (n for n in _PAIR_LIMITS if strength or n != "sample_strength")
    return [
        side.reason
        for side in (getattr(pair, name) for name in sides)
        if side.status != "ok" and side.reason
    ]


def data_limits(
    snapshot: DatasetSnapshot,
    plan: AnalysisPlan | None = None,
    computed: Sequence[tuple[Mapping[str, Any], Mapping[str, Any] | None]] = (),
) -> list[str]:
    """The limits of the data as notes for a grade: the dataset stage's limits of the whole table
    and its reasons for each pair, each shown once in the results. A snapshot whose pairs hold on
    every side and whose table has no limit has none; one that states neither limits nor pairs
    assessed nothing, and says so, because no limit must not read as clean. ``computed`` holds the
    program and the estimate of each main result computed: for its pair the dataset stage's sample
    strength, counted before any covariate was chosen, gives way to the model's own rows per
    parameter."""
    if not snapshot.table_limits and not snapshot.pair_fitness:
        return [DATA_LIMITS_NOT_ASSESSED]
    covered = {
        (e, o)
        for program, estimate in computed
        if computed_strength(estimate)
        for e in program.get("exposure") or []
        for o in program.get("outcome") or []
    }
    of_pairs = (
        r
        for pair in snapshot.pair_fitness
        for r in _pair_limits(pair, (pair.exposure, pair.outcome) not in covered)
    )
    found = [*snapshot.table_limits, *of_pairs]
    if plan is not None:
        # a limit that a later record settles (the plan's covariates, a confirmed measurement)
        # is dropped or reworded from data
        found = [
            text
            for text, _ in limits_in_force(
                snapshot.model_dump(mode="json"),
                plan.model_dump(mode="json"),
                [h["id"] for h in plan.hypotheses],
                found,
            )
        ]
    found += [s for _, estimate in computed if (s := computed_strength(estimate))]
    return list(dict.fromkeys(found))


def _not_testable(snapshot: DatasetSnapshot, hypothesis: dict[str, Any]) -> list[str]:
    """Why the pairs of the hypothesis can only be described, one line per reason; empty when the
    dataset stage lets every pair it reads carry an association."""
    columns = hypothesis_columns(hypothesis)
    return [
        reason
        for pair in snapshot.pair_fitness
        if pair.claim_ceiling == "descriptive" and {pair.exposure, pair.outcome} <= columns
        for reason in _pair_limits(pair) or [f"{pair.exposure} and {pair.outcome} cannot be tested"]
    ]


def _table_not_fit(snapshot: DatasetSnapshot) -> list[str]:
    """Why the table can carry no claim at all, read from the verdict the dataset stage published
    for the question (``fitness_verdict``): its reasons when the verdict is not_fit, none otherwise,
    and none when the snapshot holds no verdict."""
    verdict = snapshot.fitness_verdict
    if verdict.get("verdict") != Fitness.not_fit.value:
        return []
    return [str(reason) for reason in verdict.get("reasons") or []] or [
        "the dataset stage found the table not fit for the question"
    ]


def assumption_notes(snapshot: DatasetSnapshot, hypothesis: dict[str, Any]) -> list[str]:
    """One line for each assumption about a column the hypothesis reads (``measure_assumed``), and
    for each near copy of which it reads one column only. These are notes on the grade and fail no
    requirement."""
    columns = hypothesis_columns(hypothesis)
    one_read = [
        a.get("text") or f"near_copy on {', '.join(a['columns'])}"
        for a in column_facts(snapshot)
        if a.get("kind") == NEAR_COPY
        and columns & set(a.get("columns") or [])
        and not _reads(a, columns)
    ]
    return [*_named_anomalies(snapshot, hypothesis, _ASSUMED_ANOMALIES), *one_read]


def declared_prior(
    prior: Mapping[str, Any], records: Sequence[Decision]
) -> Mapping[str, Any]:
    """The prior knowledge of a hypothesis: the locked plan's, or, when the plan holds no
    declaration, the researcher's ``prior_look`` record in force, made after the lock. The locked
    plan is never changed; the declaration is the researcher's word and no system record
    corroborates it."""
    if prior.get("status") == "recorded":
        return prior
    said = in_force(records, PRIOR_LOOK, PRIOR_LOOK_SUBJECT)
    if said is None or said.by != "researcher":
        return prior
    return {
        "status": "recorded",
        "text": said.reason,
        "declared_by": said.by,
        "declared_at_stage": said.stage,
        "verified": False,
    }


def with_declared_prior(plan: AnalysisPlan, records: Sequence[Decision]) -> AnalysisPlan:
    """``plan`` as the claim is judged now: a hypothesis whose locked plan holds no prior-knowledge
    declaration takes the researcher's ``prior_look`` record in force (made after the lock), so the
    claim assessment states the limit. The locked plan, its hash and the verdict are untouched."""
    changed = False
    hypotheses = []
    for h in plan.hypotheses:
        prior = h.get("prior_knowledge") or {}
        found = declared_prior(prior, records)
        changed = changed or found is not prior
        hypotheses.append({**h, "prior_knowledge": found} if found is not prior else h)
    return plan.model_copy(update={"hypotheses": hypotheses}) if changed else plan


def failed_musts(snapshot: DatasetSnapshot, hypothesis: dict[str, Any]) -> list[FailedMust]:
    """The failed requirements of one hypothesis, at most one of each kind. ``hypothesis`` is its
    item of the plan. The data fail a requirement only when the table can carry no claim (too few
    rows, an exposure or outcome no column covers), when a pair the hypothesis reads can only be
    described, or when a finding names a column the hypothesis reads (both columns, for a near
    copy); the other limits of the data are notes (``data_limits``). A requirement that already
    costs a point elsewhere is not counted here: a label limit makes the hypothesis exploratory. The
    requirements of the hypothesis stage do not reach execution (the plan carries none), so none is
    read."""
    found: list[FailedMust] = []
    if reasons := [*_table_not_fit(snapshot), *_not_testable(snapshot, hypothesis)]:
        found.append(FailedMust(DATASET_FITNESS, "dataset", "; ".join(dict.fromkeys(reasons))))
    elif touching := _named_anomalies(snapshot, hypothesis):
        found.append(FailedMust(DATASET_FITNESS, "dataset", "; ".join(touching), ANOMALY_STEP))
    for limit in (hypothesis.get("dag") or {}).get("limitations") or []:
        if limit.get("kind") == EMULATION_NOT_HELD:
            found.append(FailedMust(EMULATION_NOT_HELD, "experiment_design", limit["text"]))
            break
    outcomes = set((hypothesis.get("program") or {}).get("outcome") or [])
    named = [
        row for row in hypothesis.get("population_limitations") or [] if row["column"] in outcomes
    ]
    if named:
        found.append(
            FailedMust(
                POPULATION_LIMITED,
                "experiment_design",
                "the population requirement on the outcome cannot be a filter and stays a "
                "limitation: " + "; ".join(f"{r['column']}: {r['requirement']}" for r in named),
            )
        )
    found += population_musts(hypothesis)
    if waived := hypothesis.get("waived_covariates") or {}:
        found.append(
            FailedMust(
                COVARIATE_WAIVED,
                "experiment_design",
                "the researcher asked to leave covariates out of the adjustment, so the estimate "
                "is not adjusted for them: "
                + "; ".join(f"{name} ({reason})" for name, reason in sorted(waived.items())),
            )
        )
    prior = hypothesis.get("prior_knowledge") or {}
    # a design made on the workbench never asks the question, so its answer cannot be missing
    if prior.get("status") == "not_recorded" and not hypothesis.get("workbench"):
        found.append(
            FailedMust(
                PRIOR_KNOWLEDGE_NOT_RECORDED,
                "experiment_design",
                "the researcher's prior knowledge of the data is not recorded"
                + (f": {prior['reason']}" if prior.get("reason") else ""),
            )
        )
    return found
