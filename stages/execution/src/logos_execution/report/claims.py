"""The requirements of earlier stages that failed, read from what execution holds: the snapshot,
and the item of the plan. Each failed requirement lowers the claim of the hypothesis it touches
(the grade and the next step); it never changes a verdict word and never fails the run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_contract.handoff import DatasetSnapshot, Fitness

DATASET_FITNESS = "dataset_fitness"
EMULATION_NOT_HELD = "emulation_not_held"
POPULATION_LIMITED = "population_limited"
PRIOR_KNOWLEDGE_NOT_RECORDED = "prior_knowledge_not_recorded"
COVARIATE_WAIVED = "covariate_waived"


@dataclass(frozen=True)
class FailedMust:
    """One failed requirement: a stable ``kind``, the ``source`` stage and one plain ``reason``."""

    kind: str
    source: str
    reason: str

    def as_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "source": self.source, "reason": self.reason}


#: Anomalies of the data that a column of a hypothesis can carry: they can be repaired, or they
#: change what that column measures. Any other limit of the data (self-report, one cross-section)
#: is a note on the grade and fails nothing. A ``near_copy`` is one of them only when the program
#: reads both columns of the pair; with one column read the pair is a note (``assumption_notes``).
_COLUMN_ANOMALIES = ("near_copy", "scale_shift", "unit_break", "outside_scope")
#: An anomaly that is an assumption, not a defect: a whole-number column may be the codes of a
#: nominal scale. It is a note on the grade and costs nothing.
_ASSUMED_ANOMALIES = ("measure_assumed",)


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
    reads both columns of the pair, a ``unit_break`` through its first column, any other kind
    through any of its columns."""
    named = anomaly.get("columns") or []
    if anomaly.get("kind") == "near_copy":
        return bool(named) and set(named) <= columns
    return bool(columns & set(named[:1] if anomaly.get("kind") == "unit_break" else named))


def _named_anomalies(
    snapshot: DatasetSnapshot,
    hypothesis: dict[str, Any],
    kinds: tuple[str, ...] = _COLUMN_ANOMALIES,
) -> list[str]:
    """One line for each anomaly of ``kinds`` that the hypothesis meets (``_reads``)."""
    columns = hypothesis_columns(hypothesis)
    return [
        a.get("text") or f"{a['kind']} on {', '.join(a['columns'])}"
        for a in snapshot.profile.get("anomalies") or []
        if a.get("kind") in kinds and _reads(a, columns)
    ]


def data_limits(snapshot: DatasetSnapshot) -> list[str]:
    """The limits of the data as notes for a grade: the dataset stage's reasons, shown once in the
    results. A snapshot that is fit has none."""
    if snapshot.fitness == Fitness.fit:
        return []
    return list(snapshot.fitness_reasons) or [f"the data are {snapshot.fitness.value}"]


def assumption_notes(snapshot: DatasetSnapshot, hypothesis: dict[str, Any]) -> list[str]:
    """One line for each assumption about a column the hypothesis reads (``measure_assumed``), and
    for each near copy of which it reads one column only. These are notes on the grade and fail no
    requirement."""
    columns = hypothesis_columns(hypothesis)
    one_read = [
        a.get("text") or f"near_copy on {', '.join(a['columns'])}"
        for a in snapshot.profile.get("anomalies") or []
        if a.get("kind") == "near_copy"
        and columns & set(a.get("columns") or [])
        and not _reads(a, columns)
    ]
    return [*_named_anomalies(snapshot, hypothesis, _ASSUMED_ANOMALIES), *one_read]


def failed_musts(snapshot: DatasetSnapshot, hypothesis: dict[str, Any]) -> list[FailedMust]:
    """The failed requirements of one hypothesis, at most one of each kind. ``hypothesis`` is its
    item of the plan. The data fail a requirement only when they are not fit, or when an anomaly
    names a column the hypothesis reads (both columns, for a near copy); the other limits of the
    data are notes (``data_limits``). A requirement that already costs a point elsewhere is not
    counted here: a label limit makes the hypothesis exploratory. The requirements of the hypothesis
    stage do not reach execution (the plan carries none), so none is read."""
    found: list[FailedMust] = []
    if snapshot.fitness == Fitness.not_fit:
        reason = "; ".join(snapshot.fitness_reasons) or "the data are not fit for the question"
        found.append(FailedMust(DATASET_FITNESS, "dataset", reason))
    elif touching := _named_anomalies(snapshot, hypothesis):
        found.append(FailedMust(DATASET_FITNESS, "dataset", "; ".join(touching)))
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
    if prior.get("status") == "not_recorded":
        found.append(
            FailedMust(
                PRIOR_KNOWLEDGE_NOT_RECORDED,
                "experiment_design",
                "the researcher's prior knowledge of the data is not recorded"
                + (f": {prior['reason']}" if prior.get("reason") else ""),
            )
        )
    return found
