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


@dataclass(frozen=True)
class FailedMust:
    """One failed requirement: a stable ``kind``, the ``source`` stage and one plain ``reason``."""

    kind: str
    source: str
    reason: str

    def as_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "source": self.source, "reason": self.reason}


def failed_musts(snapshot: DatasetSnapshot, hypothesis: dict[str, Any]) -> list[FailedMust]:
    """The failed requirements of one hypothesis, at most one of each kind. ``hypothesis`` is its
    item of the plan. A requirement that already costs a point elsewhere is not counted here: a
    label limit makes the hypothesis exploratory. The requirements of the hypothesis stage do not
    reach execution (the plan carries none), so none is read."""
    found: list[FailedMust] = []
    if snapshot.fitness != Fitness.fit:
        reason = "; ".join(snapshot.fitness_reasons) or f"the data are {snapshot.fitness.value}"
        found.append(FailedMust(DATASET_FITNESS, "dataset", reason))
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
