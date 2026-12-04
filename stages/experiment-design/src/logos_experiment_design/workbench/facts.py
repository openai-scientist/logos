"""The facts an agent that judges a design starts from, as code computed them before the lock.

The first answer, the designs tried on the exploration rows, the support the dataset stage found
for the comparison, each rival's own prediction and the limits of the table are all in the
workspace; a reader who does not open them judges a design that only looks complete. They head the
task and the lock question, with the tools that go on from them. They state what was computed and
order nothing."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_experiment_design import rival_tests
from logos_experiment_design.workbench import state
from logos_experiment_design.workbench.gap_words import say
from logos_experiment_design.workspace import hypotheses_of, mapping

#: The most limits of the table a head of facts names.
_LIMITS = 4


def _number(value: Any) -> str:
    return f"{value:.3g}" if isinstance(value, int | float) else say("facts_not_computed")


def _estimate(entry: dict[str, Any], who: str) -> str:
    metric = entry.get("metric")
    return say(
        "facts_estimate",
        who=f"{who} ({metric})" if metric else who,
        value=_number(entry.get("estimate")),
        low=_number(entry.get("ci_low")),
        high=_number(entry.get("ci_high")),
        n=entry.get("n_used", "?"),
    )


def estimate_lines(ws: Workspace, hid: str) -> list[str]:
    """The estimate of each adjustment tried on the same exploration rows, the plan's own first;
    an adjustment that repeats one already shown is shown once."""
    first = (ws.get(state.FIRST_ANSWERS) or {}).get(hid) or {}
    program = mapping(ws, "programs").get(hid) or {}
    nothing = say("facts_nothing")
    lines = []
    shown: set[str] = set()
    if "estimate" in first:
        main = program.get("covariates") or []
        if key := first.get("program_sha256"):
            shown.add(key)
        lines.append(_estimate(first, say("facts_own", covs=", ".join(main) or nothing)))
    for tried in (ws.get(state.TRIED) or {}).get(hid) or []:
        held = tuple(sorted(tried.get("covariates") or []))
        key = tried.get("program_sha256")
        if tried.get("estimate") is not None and key not in shown:
            if key:
                shown.add(key)
            lines.append(_estimate(tried, say("facts_tried", covs=", ".join(held) or nothing)))
    return lines


def _support(ws: Workspace, hid: str, h: dict[str, Any]) -> list[str]:
    """What the dataset stage found against the comparison of the pair: each part of its fitness
    that is not ``ok``, in its own words."""
    pair = {*(h.get("exposure") or []), *(h.get("outcome") or [])}
    lines = []
    for fit in mapping(ws, "snapshot").get("pair_fitness") or []:
        if {fit.get("exposure"), fit.get("outcome")} != pair:
            continue
        for part in ("positivity", "measurement", "timing", "missing", "generalisation"):
            entry = fit.get(part) or {}
            if entry.get("status") not in (None, "ok") and entry.get("reason"):
                lines.append(f"{part}: {entry['reason']}")
    return lines


def _rivals(ws: Workspace, hid: str, h: dict[str, Any]) -> list[str]:
    lines = []
    for rival in ((h.get("inquiry") or {}).get("rivals")) or []:
        if not rival.get("statement"):
            continue
        said = rival.get("prediction") or say("facts_no_prediction")
        has_test = rival_tests.has_test(ws, hid, rival["statement"])
        tested = say("facts_tested" if has_test else "facts_untested")
        lines.append(say("facts_rival", statement=rival["statement"], said=said, tested=tested))
    return lines


def head(ws: Workspace) -> str:
    """The facts to start from, for each hypothesis, and the tools that go on from them; empty
    when code computed none."""
    blocks = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        parts = [
            (say("facts_estimates"), estimate_lines(ws, hid)),
            (say("facts_support"), _support(ws, hid, h)),
            (say("facts_rivals"), _rivals(ws, hid, h)),
        ]
        shown = [
            f"{title}:\n" + "\n".join(f"  - {x}" for x in lines) for title, lines in parts if lines
        ]
        if shown:
            blocks.append(f"{hid}: {h['statement']}\n" + "\n".join(shown))
    limits = [str(x) for x in (mapping(ws, "snapshot").get("table_limits") or [])][:_LIMITS]
    if limits:
        blocks.append(say("facts_limits") + "\n" + "\n".join(f"  - {x}" for x in limits))
    if not blocks:
        return ""
    return say("facts_head") + "\n\n".join(blocks) + say("facts_tail")
