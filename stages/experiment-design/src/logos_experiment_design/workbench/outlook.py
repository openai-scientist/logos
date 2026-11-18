"""What the plan as it stands is likely to conclude, read before the lock from the answers on the
exploration rows: the first answer of the planned design and each design tried beside it, each held
against the direction and the margin of the hypothesis.

It is foresight, not a test: no confirmation row is read, and nothing here decides a verdict. It
says two things while the plan can still change. One, that the planned design's interval lies
wholly inside the margin, so the result will read as smaller than what matters. Two, that the
planned design and a design that differs by a column give different readings while nobody confirmed
the order of that column: the confirmation rows are read once, and a plan that is going to leave
the question open spends them for nothing. The agent and the researcher read the same sentences."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_experiment_design.timing import unconfirmed_columns
from logos_experiment_design.workbench import state
from logos_experiment_design.workspace import agent_orders, mapping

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
    return {"planned": planned, "differing": differing, "lines": lines}


def lines(ws: Workspace) -> list[str]:
    """The outlook sentences of every hypothesis with a first answer."""
    found: list[str] = []
    for hid in ws.get(state.FIRST_ANSWERS) or {}:
        found += (outlook(ws, hid) or {}).get("lines") or []
    return found
