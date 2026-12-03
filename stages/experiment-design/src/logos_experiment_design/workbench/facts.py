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
from logos_experiment_design.workspace import hypotheses_of, mapping

#: The most limits of the table a head of facts names.
_LIMITS = 4


def _number(value: Any) -> str:
    return f"{value:.3g}" if isinstance(value, int | float) else "not computed"


def _estimate(entry: dict[str, Any], who: str) -> str:
    return (
        f"{who}: {_number(entry.get('estimate'))} "
        f"[{_number(entry.get('ci_low'))}, {_number(entry.get('ci_high'))}], "
        f"{entry.get('n_used', '?')} rows"
    )


def _estimates(ws: Workspace, hid: str) -> list[str]:
    """The estimate of each adjustment tried on the same exploration rows, the plan's own first."""
    first = (ws.get(state.FIRST_ANSWERS) or {}).get(hid) or {}
    program = mapping(ws, "programs").get(hid) or {}
    lines = []
    if "estimate" in first:
        main = ", ".join(program.get("covariates") or []) or "nothing"
        lines.append(_estimate(first, f"adjusting for {main} (the plan's own)"))
    for tried in (ws.get(state.TRIED) or {}).get(hid) or []:
        if tried.get("estimate") is not None:
            held = ", ".join(tried.get("covariates") or []) or "nothing"
            lines.append(_estimate(tried, f"adjusting for {held}"))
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
        said = rival.get("prediction") or "no prediction stated"
        tested = (
            "a test or a reason is in the plan"
            if rival_tests.has_test(ws, hid, rival["statement"])
            else "no test and no reason yet"
        )
        lines.append(f"{rival['statement']} (it predicts: {said}; {tested})")
    return lines


def head(ws: Workspace) -> str:
    """The facts to start from, for each hypothesis, and the tools that go on from them; empty
    when code computed none."""
    blocks = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        parts = [
            (
                "Estimates on the exploration rows, one for each adjustment tried",
                _estimates(ws, hid),
            ),
            ("Support the dataset stage found against this comparison", _support(ws, hid, h)),
            ("Rivals, each with its own prediction", _rivals(ws, hid, h)),
        ]
        shown = [
            f"{title}:\n" + "\n".join(f"  - {x}" for x in lines) for title, lines in parts if lines
        ]
        if shown:
            blocks.append(f"{hid}\n" + "\n".join(shown))
    limits = [str(x) for x in (mapping(ws, "snapshot").get("table_limits") or [])][:_LIMITS]
    if limits:
        blocks.append("Limits of the table:\n" + "\n".join(f"  - {x}" for x in limits))
    if not blocks:
        return ""
    return (
        "What code computed before you start:\n"
        + "\n\n".join(blocks)
        + "\nA jump between two estimates asks which adjustment makes it (try_adjustment fits any "
        "set on these rows). A rival is told from the hypothesis by a fit whose result differs "
        "from the plan's own, or by a reason none can (set_fork gives either). "
        "run_diagnosis rehearses the design on the twin before the lock.\n\n"
    )
