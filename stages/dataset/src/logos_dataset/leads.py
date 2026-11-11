"""Leads for the hypothesis stage: relations found by exploring from the findings.

An agent starts from a finding: it names a column the finding is about as the target, and the
tool ``investigate`` relates every other eligible column with it on the exploration rows of the
split. Code computes each p value and the noise bar from seeded shuffles of the target (the table
operation ``lead_scan``), and keeps as a lead only a column whose p value is below the bar. A lead
is exploratory: it changes no verdict and no value, the confirmation rows never shaped it, and its
call computes it again from the snapshot. The investigation has its own budget: at most
``investigate_max_ops`` searches and ``investigate_budget_seconds`` of computing; the best
``leads_max`` leads by p value are handed on. The seconds of the budget count the time of the
searches and the time of the agent's own turns between them, each wait at most ``WAIT_CAP``
seconds, so a slow agent spends it as a slow search does. The item comes last in the contract, so
it runs after every other item that can run, or while the researcher answers one, and it closes
with the leads found so far when its budget is spent; the card then says what was not searched."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from logos_contract.handoff_dataset import Lead
from logos_engine.harness import CheckResult, Workspace
from logos_engine.harness.tool_rules import ToolRule

from logos_dataset import derived, screen, tables
from logos_dataset.workspace import (
    PRIMARY,
    dictionary_of,
    findings_of,
    limits_of,
    put,
    sources_of,
)

OBJECT = "investigation"
#: Shuffles of the target behind each noise bar; with a level of one in twenty, the bar is the
#: tenth smallest of two hundred family-wise minima.
PERMUTATIONS = 200
LEVEL = 0.05
#: The most seconds the wait between two searches counts for: the researcher may be the one who
#: kept the agent waiting, and that is not the investigation's time.
WAIT_CAP = 30.0
EVENT = "dataset.investigation"
#: The most columns one search relates with its target.
CANDIDATES_MAX = 60


def _kinds(ws: Workspace) -> dict[str, str]:
    """The columns a search may read, with how it reads each: a number, or a categorical column of
    one answer per cell and not too many levels. A key, an identifier, free text and personal data
    are never read."""
    variables = derived.cleaned_card(ws).get("variables", [])
    barred = set(screen.no_value_names(variables))
    found = {
        r["column"]: "numeric"
        for r in dictionary_of(ws)
        if r.get("type") == "numeric" and r.get("role") != "key"
    }
    for v in variables:
        if (
            v.get("type") == "string"
            and v.get("kind") == "single"
            and "many_levels" not in (v.get("flags") or [])
        ):
            found.setdefault(v["name"], "categorical")
    return {c: k for c, k in found.items() if c not in barred}


def targets(ws: Workspace) -> dict[str, str]:
    """Each column a finding is about that a search may start from, with the first such finding."""
    readable = _kinds(ws)
    found: dict[str, str] = {}
    for finding in findings_of(ws):
        for column in finding.get("columns", []):
            if column in readable:
                found.setdefault(column, finding["id"])
    return found


def recorded(ws: Workspace) -> dict[str, Any]:
    return ws.get(OBJECT) or {"runs": [], "leads": []}


def open_targets(ws: Workspace) -> list[str]:
    done = {r["target"] for r in recorded(ws)["runs"]}
    return [t for t in targets(ws) if t not in done]


def seconds_spent(ws: Workspace) -> bool:
    """Whether the seconds of the investigation, the agent's turns between searches included, are
    spent."""
    limits, runs = limits_of(ws), recorded(ws)["runs"]
    return (
        sum(r["seconds"] + r.get("waited", 0.0) for r in runs) >= limits.investigate_budget_seconds
    )


def spent(ws: Workspace) -> str | None:
    """Why the budget of the investigation is spent, or None while some is left."""
    limits, runs = limits_of(ws), recorded(ws)["runs"]
    if len(runs) >= limits.investigate_max_ops:
        return f"the {limits.investigate_max_ops} searches of the investigation are spent"
    if seconds_spent(ws):
        return f"the {limits.investigate_budget_seconds} seconds of the investigation are spent"
    return None


@dataclass
class Call:
    """What ``investigate`` is asked to check: the target and the columns to relate with it
    (none: every column a search may read)."""

    ws: Workspace
    target: str
    candidates: list[str]


def _target(call: Call) -> str | None:
    if call.target in open_targets(call.ws):
        return None
    if call.target in targets(call.ws):
        return f"{call.target} was searched already"
    return f"no finding is about a column {call.target} a search may read"


def _candidates(call: Call) -> str | None:
    readable = _kinds(call.ws)
    stray = [c for c in call.candidates if c not in readable or c == call.target]
    if stray:
        return f"these columns cannot be related with the target: {', '.join(stray)}"
    if len(call.candidates) > CANDIDATES_MAX:
        return f"{len(call.candidates)} columns are more than {CANDIDATES_MAX}"
    return None


def _budget(call: Call) -> str | None:
    return spent(call.ws)


def _split(call: Call) -> str | None:
    return None if screen.exploration_rows(call.ws) else "the split of the rows is not drawn yet"


#: The hard rules of ``investigate``: the tool description prints them and the same list checks
#: the call.
RULES = (
    ToolRule(
        "The target is a column a finding is about, one of the ids the argument offers, not "
        "searched before.",
        _target,
        "choose the target from the ids the argument offers",
    ),
    ToolRule(
        f"The candidates are columns of the table other than the target, at most {CANDIDATES_MAX}; "
        "leave the list empty to relate every column a search may read.",
        _candidates,
        "leave the candidates empty, or name only columns the table holds",
    ),
    ToolRule(
        "The investigation has a budget of searches and seconds, your own turns between searches "
        "counted; when it is spent, stop.",
        _budget,
        "stop searching: the leads found so far are kept",
    ),
    ToolRule(
        "A search reads the exploration rows of the split, so the split must be drawn.",
        _split,
        "wait until the split is drawn",
    ),
)


def _column(name: str, kind: str, codes: dict[str, list[str]]) -> dict[str, Any]:
    return {"name": name, "kind": kind, **({"missing": codes[name]} if name in codes else {})}


def search(ctx: Any, ws: Workspace, target: str, chosen: list[str]) -> dict[str, Any]:
    """Run one search and keep its leads; the answer says what it found, in numbers code wrote."""
    readable = _kinds(ws)
    names = [c for c in (chosen or readable) if c != target][:CANDIDATES_MAX]
    codes = derived.declared_codes(ws, {target, *names})
    sha = next(s["sha256"] for s in sources_of(ws) if s["id"] == PRIMARY)
    limits = limits_of(ws)
    args = {
        "target": _column(target, readable[target], codes),
        "candidates": [_column(c, readable[c], codes) for c in names],
        "rows": screen.exploration_rows(ws),
        "min_cell": limits.min_cell,
        "max_levels": limits.max_levels,
        "permutations": PERMUTATIONS,
        "seed": int(sha[:8], 16),
        "level": LEVEL,
    }
    started = time.monotonic()
    ended = recorded(ws).get("ended")
    waited = 0.0 if ended is None else min(max(time.time() - ended, 0.0), WAIT_CAP)
    (answer,) = tables.ask(
        ctx, ws, PRIMARY, [tables.call("lead_scan", **args)], derived.recipe_of(ws)
    )
    seconds = time.monotonic() - started
    if "error" in answer:
        found, bar, tested = [], None, 0
    else:
        scan = answer["lead_scan"]
        bar, tested = scan["noise_bar"]["p_value"], len(scan["tests"])
        finding = targets(ws)[target]
        found = [
            Lead(
                id=f"lead:{target}:{t['column']}",
                finding_id=finding,
                target=target,
                column=t["column"],
                p_value=t["p_value"],
                noise_bar=bar,
                n=t["n"],
                candidates=tested,
                call={"op": "lead_scan", "args": args},
            ).model_dump(mode="json")
            for t in scan["tests"]
            if bar is not None and t["p_value"] < bar
        ]
    held = recorded(ws)
    run = {
        "target": target,
        "seconds": round(seconds, 3),
        "waited": round(waited, 3),
        "tested": tested,
        "noise_bar": bar,
    }
    kept = sorted([*held["leads"], *found], key=lambda x: (x["p_value"], x["id"]))
    put(
        ws,
        OBJECT,
        {"runs": [*held["runs"], run], "leads": kept[: limits.leads_max], "ended": time.time()},
    )
    _note(ctx, target, seconds + waited, tested, len(found), seconds)
    return {
        "target": target,
        "tested": tested,
        "noise_bar": bar,
        "leads": [x["column"] for x in found],
        **({"error": answer["error"]} if "error" in answer else {}),
    }


def _note(ctx: Any, target: str, counted: float, tested: int, found: int, ran: float) -> None:
    """The event of one search: the milliseconds it ran and the milliseconds the budget counts."""
    payload = {
        "target": target,
        "ms": round(ran * 1000),
        "counted_ms": round(counted * 1000),
        "tested": tested,
        "leads": found,
    }
    try:
        ctx.emit(EVENT, payload, f"investigation of {target}: {found} leads", check=False)
    except (AttributeError, TypeError):  # a context with no engine to speak for
        return


def gaps(ws: Workspace) -> list[str]:
    """What the investigation did not reach because its time ran out: the columns a finding is
    about that were not searched, with the reason. The cap on the number of searches is a limit of
    the design, not a gap: a run that ends on it has nothing to say."""
    left = open_targets(ws)
    if seconds_spent(ws) and left and limits_of(ws).leads_max and screen.exploration_rows(ws):
        return [f"The investigation stopped before it searched {', '.join(left)}: {spent(ws)}."]
    return []


def snapshot(ws: Workspace) -> list[Lead]:
    return [Lead.model_validate(x) for x in recorded(ws)["leads"]]


def lines(ws: Workspace) -> list[str]:
    """One line per lead for the data card, with the numbers code computed."""
    return [
        f"- {x.column} relates to {x.target} (finding {x.finding_id}): p {x.p_value:.3g}, below "
        f"the noise bar {x.noise_bar:.3g} that {PERMUTATIONS} shuffles give the best of "
        f"{x.candidates} columns, over {x.n} exploration rows. Exploratory: it changes no verdict."
        for x in snapshot(ws)
    ]


def check_investigation(ws: Workspace) -> CheckResult:
    """Met when every column a finding is about was searched, or the budget is spent; not
    applicable when no lead may be kept, no finding is about a readable column or the split is not
    drawn."""
    if limits_of(ws).leads_max == 0 or not targets(ws) or not screen.exploration_rows(ws):
        return CheckResult(True, not_applicable=True)
    left = open_targets(ws)
    if not left or spent(ws):
        return CheckResult(True)
    return CheckResult(
        False,
        "search for leads from the findings with investigate, starting from a column a finding is "
        "about: " + ", ".join(left),
    )
