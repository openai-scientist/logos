"""The charts a paper may hold.

A figure is drawn only through an entry of ``REGISTRY``, only from the numbers of the evidence
bundle and the plan. Every entry names the question it answers, the reporting standard it follows,
the elements it must show and the rule that decides whether it applies to a slot."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from logos_contract.handoff import AnalysisPlan, EvidenceBundle

from logos_paper.charts.model import Rendered, RenderInput
from logos_paper.charts.render import RENDERERS
from logos_paper.facts import resolve

__all__ = [
    "REGISTRY",
    "ChartEntry",
    "RenderInput",
    "Rendered",
    "figure_problems",
    "render_slot",
]


@dataclass(frozen=True)
class ChartEntry:
    key: str
    question: str  # the question the chart answers
    standard: str  # the reporting standard the chart follows
    standard_doi: str
    required_elements: tuple[str, ...]
    disclosure: str  # the disclosure rule in words
    placements: tuple[str, ...]
    #: None when the chart applies to the slot, else the reason it does not.
    applies: Callable[[dict[str, Any], EvidenceBundle, AnalysisPlan], str | None]
    render: Callable[[RenderInput], Rendered]


def _entry_of(slot: dict[str, Any], bundle: EvidenceBundle) -> tuple[int, dict[str, Any]] | str:
    for index, entry in enumerate(bundle.tables_and_figures):
        if entry.get("slot_id") == slot.get("id"):
            if entry.get("missing") or not entry.get("data"):
                return f"the bundle holds no data for {slot.get('id')}: {entry.get('missing')}"
            if entry.get("chart_key") != slot.get("chart_key"):
                return f"the bundle draws {slot.get('id')} as {entry.get('chart_key')}"
            return index, entry
    return f"the bundle holds no entry for {slot.get('id')}"


def _hypothesis_of(slot: dict[str, Any], plan: AnalysisPlan) -> dict[str, Any] | str:
    for hypothesis in plan.hypotheses:
        if hypothesis.get("id") == slot.get("hypothesis_id"):
            return hypothesis
    return f"the plan holds no hypothesis {slot.get('hypothesis_id')} for {slot.get('id')}"


def _applies_estimate(
    slot: dict[str, Any], bundle: EvidenceBundle, plan: AnalysisPlan
) -> str | None:
    found = _entry_of(slot, bundle)
    if isinstance(found, str):
        return found
    data = found[1]["data"]
    if any(
        data.get(name) is None for name in ("value", "ci_low", "ci_high", "ci90_low", "ci90_high")
    ):
        return f"the estimate of {slot['id']} has no interval"
    hypothesis = _hypothesis_of(slot, plan)
    if isinstance(hypothesis, str):
        return hypothesis
    if (hypothesis.get("decision_rule") or {}).get("sesoi") is None:
        return f"the plan holds no smallest effect of interest for {hypothesis['id']}"
    return None


def _applies_flow(slot: dict[str, Any], bundle: EvidenceBundle, plan: AnalysisPlan) -> str | None:
    found = _entry_of(slot, bundle)
    if isinstance(found, str):
        return found
    programs = found[1]["data"].get("programs") or {}
    if not programs or any(not steps for steps in programs.values()):
        return f"the bundle holds no programs with steps for {slot['id']}"
    return None


def _applies_dag(slot: dict[str, Any], bundle: EvidenceBundle, plan: AnalysisPlan) -> str | None:
    found = _entry_of(slot, bundle)
    if isinstance(found, str):
        return found
    data = found[1]["data"]
    if not data.get("nodes") or not data.get("edges"):
        return f"the diagram of {slot['id']} holds no nodes or no edges"
    hypothesis = _hypothesis_of(slot, plan)
    if isinstance(hypothesis, str):
        return hypothesis
    program = hypothesis.get("program") or {}
    outcome = ((hypothesis.get("estimand") or {}).get("outcome") or {}).get("variable")
    if not program.get("exposure") or not outcome:
        return f"the plan names no exposure or outcome for {hypothesis['id']}"
    return None


def _applies_design(slot: dict[str, Any], bundle: EvidenceBundle, plan: AnalysisPlan) -> str | None:
    found = _entry_of(slot, bundle)
    if isinstance(found, str):
        return found
    if not any(
        isinstance(item, dict) and isinstance(item.get("power"), int | float)
        for item in found[1]["data"].values()
    ):
        return f"the bundle holds no power for {slot['id']}"
    return None


REGISTRY: dict[str, ChartEntry] = {
    "flow_diagram": ChartEntry(
        key="flow_diagram",
        question="How many rows remain after each filter of the programs?",
        standard="STROBE statement, item 13 (von Elm et al., Lancet 2007)",
        standard_doi="10.1016/S0140-6736(07)61602-X",
        required_elements=("counts_each_step", "exclusions_each_step"),
        disclosure=(
            "Every step shows its row count and the rows it excluded; a count below the "
            "disclosure threshold is printed as the threshold, never as a number."
        ),
        placements=("main", "supplement"),
        applies=_applies_flow,
        render=RENDERERS["flow_diagram"],
    ),
    "estimate_interval": ChartEntry(
        key="estimate_interval",
        question="What is the estimated effect of the hypothesis, with its interval?",
        standard="Krzywinski and Altman, Error bars, Nature Methods 2013",
        standard_doi="10.1038/nmeth.2659",
        required_elements=("zero_line", "sesoi_band", "both_intervals", "n_labels", "axis_label"),
        disclosure=(
            "Every estimate shows its intervals and the rows used; the smallest effect of "
            "interest and the line of no difference are labelled."
        ),
        placements=("main", "supplement"),
        applies=_applies_estimate,
        render=RENDERERS["estimate_interval"],
    ),
    "dag": ChartEntry(
        key="dag",
        question="Which causal assumptions does the adjustment set rest on?",
        standard=(
            "Greenland, Pearl and Robins, Causal diagrams for epidemiologic research, "
            "Epidemiology 1999"
        ),
        standard_doi="10.1097/00001648-199901000-00008",
        required_elements=("exposure_marked", "outcome_marked", "adjustment_set_marked"),
        disclosure="The diagram draws no number; it marks the exposure, the outcome and the set.",
        placements=("supplement",),
        applies=_applies_dag,
        render=RENDERERS["dag"],
    ),
    "design_diagnosis": ChartEntry(
        key="design_diagnosis",
        question="How much power does each program have on the twin?",
        standard=(
            "Morris, White and Crowther, Using simulation studies to evaluate statistical "
            "methods, Statistics in Medicine 2019"
        ),
        standard_doi="10.1002/sim.8086",
        required_elements=("full_axis", "values_labelled"),
        disclosure="The power axis spans the whole range and every bar shows its value.",
        placements=("supplement",),
        applies=_applies_design,
        render=RENDERERS["design_diagnosis"],
    ),
}


def render_slot(
    slot: dict[str, Any], bundle: EvidenceBundle, plan: AnalysisPlan, variant: int = 0
) -> Rendered | str:
    """The drawing of a plan figure slot, or the reason it cannot be drawn."""
    entry = REGISTRY.get(str(slot.get("chart_key")))
    if entry is None:
        return f"{slot.get('id')} asks for chart {slot.get('chart_key')}, which the registry lacks"
    if slot.get("placement") not in entry.placements:
        return f"chart {entry.key} is not drawn in the {slot.get('placement')}"
    reason = entry.applies(slot, bundle, plan)
    if reason:
        return reason
    found = _entry_of(slot, bundle)
    assert not isinstance(found, str)  # ``applies`` has checked it
    return entry.render(RenderInput(slot, found[0], bundle, plan, variant))


_FORMULAS: dict[str, Callable[[list[Any]], Any]] = {
    "difference": lambda values: values[0] - values[1],
    "negation": lambda values: -values[0],
}


def figure_problems(
    meta_drawn: list[dict[str, Any]],
    elements: dict[str, bool],
    objects: dict[str, Any],
    required: tuple[str, ...] = (),
) -> list[str]:
    """Every drawn value whose record no longer holds it or no longer exists (a renderer reads
    each value through its record pointer, so this finds a drawing older than its records, not
    a mark drawn at another value), every element the drawing reports missing, and every
    ``required`` element the drawing does not report at all."""
    problems: list[str] = []
    for item in meta_drawn:
        label, pointer, drawn = item.get("label"), item.get("pointer"), item.get("value")
        try:
            if item.get("formula"):
                formula = _FORMULAS[item["formula"]]
                record = formula([resolve(p, objects) for p in item.get("from") or []])
            else:
                record = resolve(str(pointer), objects)
        except (KeyError, IndexError, ValueError, TypeError):
            problems.append(
                f"{label}: the record {pointer} does not exist, so the value {drawn} has no source"
            )
            continue
        if record != drawn:
            problems.append(f"{label}: drawn {drawn} at {pointer} but the record holds {record}")
    for name, found in elements.items():
        if not found:
            problems.append(f"required element {name} is missing from the drawing")
    for name in required:
        if name not in elements:
            problems.append(f"required element {name} is not reported by the drawing")
    return problems
