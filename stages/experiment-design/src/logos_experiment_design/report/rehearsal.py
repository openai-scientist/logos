"""The paper rehearsal: figure and table shells and the STROBE items, built from the plan."""

from collections.abc import Callable
from typing import Any

from logos_contract.handoff import AnalysisPlan

AWAITING_EXECUTION = "awaiting execution"

#: STROBE cross-sectional checklist: item and short title.
STROBE_ITEMS: tuple[tuple[str, str], ...] = (
    ("1a", "Study design in the title or abstract"),
    ("1b", "Informative and balanced abstract"),
    ("2", "Background and rationale"),
    ("3", "Objectives and hypotheses"),
    ("4", "Key elements of the study design"),
    ("5", "Setting, locations and dates"),
    ("6a", "Eligibility criteria and sources of participants"),
    ("7", "Outcomes, exposures, predictors, confounders"),
    ("8", "Data sources and measurement"),
    ("9", "Efforts to address bias"),
    ("10", "Study size"),
    ("11", "Handling of quantitative variables"),
    ("12a", "Statistical methods"),
    ("12b", "Subgroups and interactions"),
    ("12c", "Missing data"),
    ("12d", "Handling of the sampling split"),
    ("12e", "Sensitivity analyses"),
    ("13a", "Numbers of participants at each stage"),
    ("13b", "Reasons for non-participation"),
    ("13c", "Flow diagram"),
    ("14a", "Participant characteristics"),
    ("14b", "Missing data for each variable"),
    ("15", "Outcome data"),
    ("16a", "Main results with precision"),
    ("16b", "Category boundaries for continuous variables"),
    ("16c", "Translating relative risk to absolute risk"),
    ("17", "Other analyses"),
    ("18", "Key results"),
    ("19", "Limitations"),
    ("20", "Interpretation"),
    ("21", "Generalisability"),
    ("22", "Funding"),
)


def _each(plan: AnalysisPlan, getter: Callable[[dict[str, Any]], Any]) -> bool:
    """True when the plan has hypotheses and every one has a non-empty value."""
    return bool(plan.hypotheses) and all(bool(getter(item)) for item in plan.hypotheses)


def _each_robustness(plan: AnalysisPlan, key: str) -> bool:
    return bool(plan.hypotheses) and all(
        bool((plan.robustness.get(item["id"]) or {}).get(key)) for item in plan.hypotheses
    )


def _each_diagnosis(plan: AnalysisPlan, key: str) -> bool:
    found = plan.design_diagnosis.get("hypotheses") or {}
    return bool(plan.hypotheses) and all(
        bool((found.get(item["id"]) or {}).get(key)) for item in plan.hypotheses
    )


#: Plan-time items: item -> (plan field it maps to, test that the field is filled).
PLAN_MAPPING: dict[str, tuple[str, Callable[[AnalysisPlan], bool]]] = {
    "4": ("hypotheses[].claim_type", lambda p: _each(p, lambda h: h.get("claim_type"))),
    "6a": (
        "hypotheses[].estimand.population",
        lambda p: _each(p, lambda h: (h.get("estimand") or {}).get("population")),
    ),
    "7": (
        "hypotheses[].estimand.exposure.variable and outcome.variable",
        lambda p: _each(
            p,
            lambda h: (
                ((h.get("estimand") or {}).get("exposure") or {}).get("variable")
                and ((h.get("estimand") or {}).get("outcome") or {}).get("variable")
            ),
        ),
    ),
    "8": ("pinned", lambda p: bool(p.pinned)),
    "9": ("robustness[].negative_control", lambda p: _each_robustness(p, "negative_control")),
    "10": ("design_diagnosis.hypotheses[].power", lambda p: _each_diagnosis(p, "power")),
    "11": (
        "hypotheses[].decision_rule.metric",
        lambda p: _each(p, lambda h: (h.get("decision_rule") or {}).get("metric")),
    ),
    "12a": ("hypotheses[].program", lambda p: _each(p, lambda h: h.get("program"))),
    "12b": ("robustness[].forks", lambda p: _each_robustness(p, "forks")),
    "12c": ("robustness[].missing_data", lambda p: _each_robustness(p, "missing_data")),
    "12d": ("design_diagnosis.hypotheses[].split", lambda p: _each_diagnosis(p, "split")),
    "12e": (
        "robustness[].negative_control and sensitivity",
        lambda p: _each_robustness(p, "negative_control"),
    ),
    "13a": (
        "figure_slots (flow diagram)",
        lambda p: any(s.get("chart_key") == "flow_diagram" for s in p.figure_slots),
    ),
}

_EXECUTION_ITEMS = {"13b", "13c", "14a", "14b", "15", "16a", "16b", "16c", "17"}
_PAPER_ITEMS = {"1a", "1b", "2", "3", "5", "18", "19", "20", "21", "22"}


def _contrast_groups(plan: AnalysisPlan) -> list[str]:
    primary = next((h for h in plan.hypotheses if h.get("role") == "primary"), None)
    contrast = ((primary or {}).get("estimand", {}).get("exposure") or {}).get("contrast")
    if isinstance(contrast, list) and len(contrast) == 2:
        return [str(contrast[0]), str(contrast[1])]
    return ["all rows"]


def _tables(plan: AnalysisPlan) -> list[dict[str, Any]]:
    primary = next((h for h in plan.hypotheses if h.get("role") == "primary"), None)
    program = (primary or {}).get("program") or {}
    variables = [
        *program.get("outcome", []),
        *program.get("exposure", []),
        *program.get("covariates", []),
    ]
    groups = _contrast_groups(plan)
    table1 = {
        "id": "Table 1",
        "title": "Descriptive statistics by exposure group of the primary hypothesis",
        "columns": ["variable", *groups],
        "rows": [[name, *([AWAITING_EXECUTION] * len(groups))] for name in variables],
        "status": AWAITING_EXECUTION,
    }
    table2 = {
        "id": "Table 2",
        "title": "Main results",
        "columns": ["hypothesis", "estimate", "interval", "p value", "verdict"],
        "rows": [[h["id"], *([AWAITING_EXECUTION] * 4)] for h in plan.hypotheses],
        "status": AWAITING_EXECUTION,
    }
    fork_rows: list[list[str]] = []
    for item in plan.hypotheses:
        for fork in (plan.robustness.get(item["id"]) or {}).get("forks") or []:
            fork_rows.append(
                [item["id"], fork.get("name", ""), AWAITING_EXECUTION, AWAITING_EXECUTION]
            )
    table3 = {
        "id": "Table 3",
        "title": "Robustness forks",
        "columns": ["hypothesis", "fork", "estimate", "interval"],
        "rows": fork_rows,
        "status": AWAITING_EXECUTION,
    }
    return [table1, table2, table3]


def rehearsal(plan: AnalysisPlan) -> dict[str, Any]:
    strobe: list[dict[str, str]] = []
    for item, title in STROBE_ITEMS:
        if item in PLAN_MAPPING:
            field, test = PLAN_MAPPING[item]
            mapped = test(plan)
            strobe.append(
                {
                    "item": item,
                    "title": title,
                    "status": "mapped" if mapped else "awaiting",
                    "source": field,
                }
            )
        else:
            stage = "the execution stage" if item in _EXECUTION_ITEMS else "the writing stage"
            strobe.append({"item": item, "title": title, "status": "awaiting", "source": stage})
    main = [slot for slot in plan.figure_slots if slot.get("placement") == "main"]
    supplement = [slot for slot in plan.figure_slots if slot.get("placement") != "main"]
    return {
        "label": "rehearsal on the twin",
        "figure_slots": [slot["id"] for slot in [*main, *supplement]],
        "main_figure_count": len(main),
        "tables": _tables(plan),
        "strobe": strobe,
    }


def rehearsal_problems(rehearsal: dict[str, Any], min_main_figures: int) -> list[str]:
    problems: list[str] = []
    by_item = {row.get("item"): row for row in rehearsal.get("strobe") or []}
    for item, _ in STROBE_ITEMS:
        row = by_item.get(item)
        if row is None:
            problems.append(f"STROBE item {item} is missing from the rehearsal")
        elif item in PLAN_MAPPING and row.get("status") != "mapped":
            problems.append(
                f"STROBE item {item} is not mapped: the plan field {row.get('source')} is empty"
            )
    if int(rehearsal.get("main_figure_count", 0)) < min_main_figures:
        problems.append(f"the rehearsal has fewer than {min_main_figures} main figure slots")
    return problems
