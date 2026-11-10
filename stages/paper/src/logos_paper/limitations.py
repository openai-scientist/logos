"""The limitations a paper must discuss, found by code in the inputs.

Each is a point ``L<n>`` that the limitations section covers with ``{{point:L<n>}}``: every reason
a grade lost a point, every limit of the dataset's fitness, every deviation from the plan, a
negative control associated with its exposure, a design with low power, the confounding
sensitivity, the missing-data strategy, a bad model diagnostic, a closed gate, a validation that
reached another verdict and a replication that did not match."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, EvidenceBundle
from pydantic import BaseModel


class Limitation(BaseModel):
    id: str
    text: str  # what the point is, in plain words, for the Scribe and the reviewers
    hypotheses: list[str]
    source: str  # where code found it
    #: Fact ids that carry its numbers, for the Scribe to print.
    facts: list[str] = []


def _join(ids: list[str]) -> str:
    return ", ".join(ids)


def build_limitations(
    bundle: EvidenceBundle, plan: AnalysisPlan, snapshot: DatasetSnapshot, low_power: float
) -> list[Limitation]:
    """``low_power`` is the simulated power below which a design is reported as underpowered."""
    found: list[dict[str, Any]] = []

    def add(key: str, text: str, hid: str | None, source: str, facts: list[str] = ()) -> None:
        for entry in found:
            if entry["key"] == key:
                if hid and hid not in entry["hypotheses"]:
                    entry["hypotheses"].append(hid)
                entry["facts"] += [f for f in facts if f not in entry["facts"]]
                return
        found.append(
            {
                "key": key,
                "text": text,
                "hypotheses": [hid] if hid else [],
                "source": source,
                "facts": list(facts),
            }
        )

    for reason in snapshot.fitness_reasons:
        add(
            f"fitness:{reason}",
            f"The dataset is fit only with this limit: {reason}.",
            None,
            "snapshot:/fitness_reasons",
        )
    for hid, grade in sorted((bundle.grade or {}).items()):
        for reason in grade.get("reasons") or []:
            add(
                f"grade:{reason}",
                f"The evidence grade lost a point: {reason}.",
                hid,
                f"bundle:/grade/{hid}/reasons",
            )
    for verdict in bundle.verdicts:
        if verdict.get("gate") == "closed":
            add(
                "gate",
                "The gatekeeping rule closed the gate of the secondary hypotheses: the "
                "primary hypothesis was not supported, so their p values were not adjusted and "
                "their results are descriptive.",
                verdict.get("hypothesis_id"),
                "bundle:/verdicts",
            )
    for index, deviation in enumerate(bundle.deviation_log):
        add(
            f"deviation:{index}",
            "The analysis departed from the locked plan: "
            f"{deviation.get('text') or deviation.get('reason') or deviation}.",
            deviation.get("hypothesis_id"),
            f"bundle:/deviation_log/{index}",
        )
    for entry in bundle.robustness:
        hid = entry.get("hypothesis_id")
        if entry.get("kind") == "negative_control" and entry.get("associated"):
            add(
                "negative_control",
                "A negative control outcome, which the exposure should not "
                "affect, is associated with the exposure: unmeasured confounding or a reporting "
                "style shared by both answers may bias the estimate.",
                hid,
                "bundle:/robustness",
                [f"{entry['experiment_id']}.estimate", f"{entry['experiment_id']}.p"],
            )
        if entry.get("kind") == "confounding_evalue":
            add(
                "evalue",
                "The estimate rests on no unmeasured confounding; the E-value states how "
                "strong a confounder would need to be to explain it away.",
                hid,
                "bundle:/robustness",
                [f"{hid}.evalue", f"{hid}.evalue_interval"],
            )
        if entry.get("kind") == "validation":
            main = next(
                (
                    v
                    for v in bundle.verdicts
                    if v.get("hypothesis_id") == hid and v.get("gate") != "none"
                ),
                None,
            )
            if main and entry.get("verdict") != main.get("verdict"):
                add(
                    f"validation:{hid}",
                    "The validation source reached a different verdict than the confirmation part.",
                    hid,
                    "bundle:/robustness",
                    [f"{entry['experiment_id']}.estimate", f"{entry['experiment_id']}.interval"],
                )
    for result in bundle.confirmatory_results:
        for diagnostic in result.get("diagnostics") or []:
            if diagnostic.get("bad"):
                add(
                    f"diagnostic:{diagnostic['check']}",
                    f"A model diagnostic is bad: "
                    f"{diagnostic['check'].replace('_', ' ')}; the model standard errors may be "
                    "off.",
                    result.get("hypothesis_id"),
                    "bundle:/confirmatory_results",
                )
    diagnosis = plan.design_diagnosis.get("hypotheses") or {}
    for hid, entry in sorted(diagnosis.items()):
        power = (entry.get("power") or {}).get("value")
        if power is not None and power < low_power:
            add(
                "power",
                "The design had low simulated power at the smallest effect of interest, "
                "so a null result says little.",
                hid,
                f"plan:/design_diagnosis/hypotheses/{hid}",
                [f"{hid}.power"],
            )
    for hid, robustness in sorted(plan.robustness.items()):
        missing = (robustness or {}).get("missing_data") or {}
        if missing.get("strategy") == "complete_case":
            add(
                "missing",
                "Rows with a missing value were dropped (complete cases): "
                + (missing.get("mechanism_note") or "the result holds for complete cases only."),
                hid,
                f"plan:/robustness/{hid}/missing_data",
            )
    for index, hypothesis in enumerate(plan.hypotheses):
        for requirement in hypothesis.get("outcome_requirements") or []:
            add(
                f"requirement:{hypothesis['id']}:{requirement.get('column')}",
                f"The plan records a requirement on the outcome {requirement.get('column')} "
                f"({requirement.get('what')}) that the program did not apply: every answered "
                "value was analysed, so implausible answers may remain in the estimate.",
                hypothesis["id"],
                f"plan:/hypotheses/{index}/outcome_requirements",
            )
    replicator = bundle.replicator_report or {}
    if replicator.get("ran") is False:
        add(
            "replicator",
            "The replication rerun did not run, so the published results were not "
            "reproduced by a second computation.",
            None,
            "bundle:/replicator_report",
        )
    elif replicator and not replicator.get("all_equal", True):
        add(
            "replicator",
            "A rerun of the programs did not reproduce every published result.",
            None,
            "bundle:/replicator_report",
        )
    return [
        Limitation(
            id=f"L{i}",
            text=e["text"],
            hypotheses=e["hypotheses"],
            source=e["source"],
            facts=e["facts"],
        )
        for i, e in enumerate(found, start=1)
    ]


def by_id(limitations: list[Limitation]) -> Mapping[str, Limitation]:
    return {limitation.id: limitation for limitation in limitations}
