"""What the plan as it stands is likely to conclude, read before the lock from the answers on the
exploration rows: the first answer of the planned design and each design tried beside it, each held
against the direction and the margin of the hypothesis.

It is foresight, not a test: no confirmation row is read, and nothing here decides a verdict. It
says two things while the plan can still change. One, that the planned design's interval lies
wholly inside the margin, so the result will read as smaller than what matters. Two, that the
planned design and a design that differs by a column give different readings while nobody confirmed
the order of that column: the confirmation rows are read once, and a plan that is going to leave
the question open spends them for nothing. It also states the form of an exposure with an order
(per step over every level, or two levels and only their rows) with the rows the test reads and the
sentence the result will be able to say, and, once the power is measured, a power below the plan's
minimum with what would raise it. The agent and the researcher read the same sentences."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_experiment_design import programs
from logos_experiment_design.timing import unconfirmed_columns
from logos_experiment_design.workbench import state
from logos_experiment_design.workspace import (
    agent_orders,
    limits_of,
    mapping,
    population_choice,
    variables_of,
)

BEYOND, INSIDE, AGAINST, UNCLEAR = "beyond", "inside", "against", "unclear"
_WORDS = {
    BEYOND: "the predicted effect",
    INSIDE: "an effect smaller than what matters",
    AGAINST: "an effect opposite to the prediction",
    UNCLEAR: "no clear answer",
}


def reading(answer: dict[str, Any], rule: dict[str, Any]) -> str | None:
    """Where the interval of an exploration answer lies against the rule of the hypothesis:
    wholly beyond the margin on the predicted side (``beyond``), wholly inside the margin
    (``inside``), wholly beyond it on the other side (``against``), or across it (``unclear``).
    With no margin the line is zero and nothing is ``inside``. A prediction of no effect reads
    ``beyond`` when the interval is inside the margin. None for an answer with no estimate."""
    if "estimate" not in answer:
        return None
    low, high = answer["ci_low"], answer["ci_high"]
    margin = rule.get("sesoi") or 0.0
    direction = str(rule.get("direction") or "").replace(" ", "")
    within = margin > 0 and -margin < low and high < margin
    if direction == "≈0":
        return BEYOND if within else AGAINST if low > margin or high < -margin else UNCLEAR
    if within:
        return INSIDE
    sign = -1 if direction == "<0" else 1
    near, far = sorted((sign * low, sign * high))
    if near > margin:
        return BEYOND
    return AGAINST if far < -margin else UNCLEAR


def _moved(planned: list[str], tried: list[str]) -> list[str]:
    """The columns by which a tried adjustment differs from the planned one."""
    return sorted(set(planned) ^ set(tried))


def outlook(ws: Workspace, hid: str) -> dict[str, Any] | None:
    """The outlook of ``hid``: the reading of the planned design, the designs tried beside it
    whose reading is another one, with the columns they move and whether anyone confirmed the
    order of those columns, and the sentences that say it. None when the planned design has no
    answer on the exploration rows."""
    answer = (ws.get(state.FIRST_ANSWERS) or {}).get(hid) or {}
    rule = mapping(ws, "decision_rules").get(hid) or {}
    planned = reading(answer, rule)
    if planned is None:
        return None
    covariates = list((mapping(ws, "programs").get(hid) or {}).get("covariates") or [])
    open_order = set(unconfirmed_columns(ws, hid)) | set(agent_orders(ws, hid))
    differing = []
    for tried in (ws.get(state.TRIED) or {}).get(hid) or []:
        other = reading(tried, rule)
        moved = _moved(covariates, tried["covariates"])
        if other in (None, UNCLEAR, planned) or planned == UNCLEAR or not moved:
            continue
        differing.append(
            {
                "covariates": tried["covariates"],
                "moves": moved,
                "reading": other,
                "estimate": tried["estimate"],
                "order_unconfirmed": sorted(open_order.intersection(moved)),
            }
        )
    lines = []
    if planned == INSIDE:
        lines.append(
            f"{hid}: on the exploration rows the planned design's whole interval lies inside the "
            f"margin of {rule['sesoi']:.4g}. If the confirmation rows agree, the result will read "
            "as smaller than what matters, whether or not it differs from zero. The margin is the "
            "researcher's: it can change before the lock if an effect of this size would matter."
        )
    for other in differing:
        what = ", ".join(other["covariates"]) or "nothing"
        text = (
            f"{hid}: on the exploration rows the planned design shows {_WORDS[planned]} "
            f"({answer['estimate']:.4g}) and the same design adjusting for {what} shows "
            f"{_WORDS[other['reading']]} ({other['estimate']:.4g}). The two answer the question "
            f"differently, and they differ by {', '.join(other['moves'])}."
        )
        if other["order_unconfirmed"]:
            text += (
                f" Nobody confirmed whether {', '.join(other['order_unconfirmed'])} came before "
                "the exposure, so if the confirmation rows agree the result will not settle the "
                "question and the test is spent. What can settle it before the lock: the "
                "researcher placing the column, a plan that states which order it assumes and "
                "why, or a claim that asks only what both designs can answer."
            )
        lines.append(text)
    program = mapping(ws, "programs").get(hid) or {}
    lines += [line for line in (form_line(ws, hid, program, answer), power_line(ws, hid)) if line]
    return {"planned": planned, "differing": differing, "lines": lines}


def _pair_of(ws: Workspace, program: dict[str, Any]) -> tuple[str, str] | None:
    """``(reference, compared)`` when the program compares two levels of an ordered exposure of
    numbers on the rows of those two levels only; None otherwise."""
    exposure = (program.get("exposure") or [""])[0]
    reference = program.get("reference_level")
    kept = next(
        (f["levels"] for f in program.get("population") or [] if f["variable"] == exposure),
        None,
    )
    if reference is None or not kept or not programs.ordered_numbers(ws, exposure):
        return None
    others = [str(x) for x in kept if str(x) != str(reference)]
    return (str(reference), others[0]) if len(others) == 1 else None


def form_line(
    ws: Workspace, hid: str, program: dict[str, Any], answer: dict[str, Any]
) -> str | None:
    """The form of an exposure with an order and more than two levels, with what it costs: the
    rows the test reads, and the sentence the result will be able to say."""
    exposure = (program.get("exposure") or [""])[0]
    if not exposure:
        return None
    rows = (
        f" On the exploration rows the design reads {answer['n_used']} of {answer['n_rows']} rows."
        if "n_used" in answer and "n_rows" in answer
        else ""
    )
    row = variables_of(ws).get(exposure) or {}
    if programs.reads_per_step(program):
        return (
            f"{hid}: {exposure} is read per one step of its scale over every level (a trend), so "
            f"every row counts and the result will say what goes with one more step of "
            f"{exposure}.{rows} It assumes each step adds the same amount; a contrast of two "
            "levels (set_comparison with two_levels) would read only the rows of those two."
        )
    if (pair := _pair_of(ws, program)) is not None:
        reference, compared = pair
        return (
            f"{hid}: {exposure} is compared as {compared} against {reference}: the test reads "
            f"only the rows with {exposure} {reference} or {compared}, and the rows of its other "
            f"levels leave it.{rows} The result will say what goes with {compared} against "
            f"{reference}, not with one more step of {exposure}; one step over every level "
            "(set_comparison with per_step) reads every row."
        )
    if row.get("type") == "numeric" and row.get("measure") == "count":
        unit = str(row.get("unit") or "").strip() or "unit"
        return (
            f"{hid}: {exposure} is a count, read as a number: the result will say what goes with "
            f"one more {unit} of {exposure}, over every row.{rows}"
        )
    return None


def power_line(ws: Workspace, hid: str) -> str | None:
    """When the measured power of the design at the margin is below the plan's minimum: what it
    means for the result, and what would raise it. None before the power is measured."""
    from logos_experiment_design.plan import current_diagnosis  # noqa: PLC0415

    power = ((current_diagnosis(ws, hid) or {}).get("power") or {}).get("value")
    rule = mapping(ws, "decision_rules").get(hid) or {}
    needed = limits_of(ws).min_power
    if power is None or power >= needed or rule.get("sesoi") is None:
        return None
    program = mapping(ws, "programs").get(hid) or {}
    exposure = (program.get("exposure") or [""])[0]
    raise_by = []
    if _pair_of(ws, program) is not None:
        raise_by.append(
            f"reading {exposure} per step over every level, which takes back the rows the pair "
            "sets aside (set_comparison with per_step)"
        )
    if population_choice(ws, hid) is not None:
        raise_by.append("the rows the agent's population filter sets aside")
    raise_by.append("more rows than this table holds")
    return (
        f"{hid}: the power at the margin of {rule['sesoi']:.4g} is {power:.2f}, below the plan's "
        f"minimum of {needed:.2f}: an effect of that size would often go undetected, and the "
        f"result is labelled exploratory. What would raise it: {'; or '.join(raise_by)}. The "
        "margin is the researcher's and is never changed to raise the power."
    )


def lines(ws: Workspace) -> list[str]:
    """The outlook sentences of every hypothesis with a first answer."""
    found: list[str] = []
    for hid in ws.get(state.FIRST_ANSWERS) or {}:
        found += (outlook(ws, hid) or {}).get("lines") or []
    return found
