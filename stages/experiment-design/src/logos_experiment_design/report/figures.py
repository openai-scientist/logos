"""Figure slots: the figures of the paper, named before any result exists."""

from typing import Any

FLOW_STANDARD = "STROBE statement, item 13 (von Elm et al., Lancet 2007)"
INTERVAL_STANDARD = "Krzywinski and Altman, Error bars, Nature Methods 2013"
DAG_STANDARD = (
    "Greenland, Pearl and Robins, Causal diagrams for epidemiologic research, Epidemiology 1999"
)
DIAGNOSIS_STANDARD = (
    "Morris, White and Crowther, Using simulation studies to evaluate statistical methods, "
    "Statistics in Medicine 2019"
)


def _contrast_words(exposure: dict[str, Any]) -> str:
    contrast = exposure.get("contrast")
    name = exposure.get("variable", "the exposure")
    if isinstance(contrast, list) and len(contrast) == 2:
        return f"{contrast[1]} compared with {contrast[0]} in {name}"
    return f"a one-unit change in {name}"


def _question(hypothesis: dict[str, Any]) -> str:
    estimand = hypothesis.get("estimand") or {}
    outcome = (estimand.get("outcome") or {}).get("variable", "the outcome")
    contrast = _contrast_words(estimand.get("exposure") or {})
    return f"What is the estimated difference in {outcome} for {contrast}, with its interval?"


def figure_slots(hypotheses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    slots: list[dict[str, Any]] = [
        {
            "placement": "main",
            "question": "How many rows remain after each filter of the programs?",
            "chart_key": "flow_diagram",
            "standard": FLOW_STANDARD,
            "hypothesis_id": None,
            "data_source": "population counts at each filter of the programs",
            "strobe_item": "13",
        }
    ]
    for item in hypotheses:
        program = item.get("program") or {}
        slots.append(
            {
                "placement": "main",
                "question": _question(item),
                "chart_key": "estimate_interval",
                "standard": INTERVAL_STANDARD,
                "hypothesis_id": item["id"],
                "data_source": f"bundle:{program.get('experiment_id', item['id'] + '-main')}",
                "strobe_item": None,
            }
        )
    for item in hypotheses:
        if item.get("claim_type") == "causal" and item.get("dag"):
            slots.append(
                {
                    "placement": "supplement",
                    "question": (
                        f"Which causal assumptions does the adjustment set of {item['id']} rest on?"
                    ),
                    "chart_key": "dag",
                    "standard": DAG_STANDARD,
                    "hypothesis_id": item["id"],
                    "data_source": f"plan:{item['id']}.dag",
                    "strobe_item": None,
                }
            )
    slots.append(
        {
            "placement": "supplement",
            "question": "How much power and calibration does each program have on the twin?",
            "chart_key": "design_diagnosis",
            "standard": DIAGNOSIS_STANDARD,
            "hypothesis_id": None,
            "data_source": "plan:design_diagnosis",
            "strobe_item": None,
        }
    )
    return [{"id": f"F{number}", **slot} for number, slot in enumerate(slots, start=1)]


def figure_problems(
    slots: list[dict[str, Any]], hypotheses: list[dict[str, Any]], min_main: int
) -> list[str]:
    problems: list[str] = []
    main = [slot for slot in slots if slot.get("placement") == "main"]
    if len(main) < min_main:
        problems.append(f"the plan has {len(main)} main figure slots, it needs at least {min_main}")
    flows = [slot for slot in slots if slot.get("chart_key") == "flow_diagram"]
    if len(flows) != 1:
        problems.append(f"the plan needs exactly one flow diagram, it has {len(flows)}")
    ids = [slot.get("id") for slot in slots]
    if len(set(ids)) != len(ids):
        problems.append("figure slot ids must be distinct")
    for item in hypotheses:
        own = [slot for slot in main if slot.get("hypothesis_id") == item["id"]]
        if len(own) != 1:
            problems.append(
                f"{item['id']}: it needs exactly one main figure slot, it has {len(own)}"
            )
    return problems
