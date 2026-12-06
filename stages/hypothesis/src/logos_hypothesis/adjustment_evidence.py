"""What a claim's estimate does when one column joins it: code computes, on the exploration rows
alone, one table per exposure-outcome pair of the question map, which the agent may read. The
role of a third column is argued in its parts (``ledger.role_fields``), never from this table.

For each column a hypothesis may adjust for (``rivals.adjustable``) the table holds the estimate of
the exposure on the outcome with that one column added, beside the crude estimate, each with its 95%
interval; whether the interval of the first lies wholly outside the interval of the crude one
(``moves``); and whether the column relates to the exposure and to the outcome, by the bar the scan
uses (adjusted p at most ``exploration_fdr``, Benjamini-Hochberg over the columns of that read).

Which rows. Every scan is built from ``exploration.scan_base``, whose ``rows`` always name the
exploration part, so this module has no way to ask for a confirmation or a reserve row, and the
table operation refuses any other rows. Every read is logged like the scan, so the project record
counts its tests.

Which numbers. Each one is a fit of ``exposure_scan`` (least squares, robust standard errors); the
interval is the estimate plus and minus 1.96 standard errors. Code states no cause: only the place
in time and the mechanism say whether a column that moves the estimate is a common cause."""

from __future__ import annotations

from typing import Any

from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace
from logos_tables.fdr import fdr_keep
from scipy import stats

from logos_hypothesis import exploration, snapshot_view
from logos_hypothesis.evidence import rivals
from logos_hypothesis.hypotheses import question_columns

OBJECT = "adjustment_evidence"
#: The most columns the agent reads for one pair, the ones that move the estimate furthest.
MOST_COLUMNS = 10
_Z = float(stats.norm.ppf(0.975))
_HOW = (
    "estimate: the change of the outcome for one unit of the exposure, on the exploration rows, "
    "with its 95% interval; with_column: the same with that one column added; moves: the interval "
    "of with_column lies wholly outside the crude interval"
)


def _estimate(test: dict[str, Any] | None) -> dict[str, float] | None:
    """The signed estimate of a test with its 95% interval, or None for a test with no estimate
    (an exposure of labels) or no test."""
    if test is None or test.get("estimate") is None:
        return None
    size = test["estimate"]["abs"]
    value = -size if test["estimate"]["negative"] else size
    reach = _Z * test["se"]
    return {
        "estimate": value,
        "low": value - reach,
        "high": value + reach,
        "rows": test["n"],
    }


def _relates(found: dict[str, Any], level: float) -> dict[str, bool]:
    """Which exposures of a scan clear the false discovery rate over the tests of that scan."""
    tests = found["tests"]
    kept = fdr_keep([t["p_value"] for t in tests], level)
    return {t["exposure"]: keep for t, keep in zip(tests, kept, strict=True)}


def _pairs(ws: Workspace) -> list[tuple[str, str, list[str]]]:
    """Each exposure-outcome pair the question map names, with the columns a hypothesis on it may
    adjust for."""
    named = question_columns(ws)
    dictionary = snapshot_view.dictionary(ws.get("snapshot") or {})
    found = []
    for exposure in sorted(named["exposure"]):
        for outcome in sorted(named["outcome"]):
            if exposure == outcome:
                continue
            claim = {"variables": {"exposure": [exposure], "outcome": [outcome]}}
            columns = [c for c in dictionary if rivals.adjustable(c, claim, dictionary)]
            found.append((exposure, outcome, columns))
    return found


def _calls(base: dict[str, Any], exposure: str, outcome: str, columns: list[str]) -> list[dict]:
    """The scans of one pair: the crude estimate, the relation of the columns to the outcome and to
    the exposure, and the estimate with each column added."""

    def scan(outcomes: list[str], exposures: list[str], adjust: dict[str, list[str]]) -> dict:
        return {"outcomes": outcomes, "exposures": exposures, "adjust": adjust, **base}

    return [
        scan([outcome], [exposure], {}),
        scan([outcome], columns, {}),
        scan([exposure], columns, {}),
        *(scan([outcome], [exposure], {outcome: [c]}) for c in columns),
    ]


def _table(
    exposure: str, outcome: str, columns: list[str], found: list[dict[str, Any]], level: float
) -> dict[str, Any]:
    """The table of one pair from the answers of its ``_calls``."""
    crude_test = next(iter(found[0]["tests"]), None)
    crude = _estimate(crude_test)
    if crude is None:
        return {
            "exposure": exposure,
            "outcome": outcome,
            "crude": None,
            "reason": "no estimate of the exposure on the outcome could be fitted, or the exposure "
            "is a column of labels",
        }
    to_outcome, to_exposure = _relates(found[1], level), _relates(found[2], level)
    rows = []
    for column, answer in zip(columns, found[3:], strict=True):
        with_column = _estimate(next(iter(answer["tests"]), None))
        if with_column is None:
            continue
        rows.append(
            {
                "column": column,
                "with_column": with_column,
                "moves": with_column["low"] > crude["high"] or with_column["high"] < crude["low"],
                "relates_to_exposure": to_exposure.get(column, False),
                "relates_to_outcome": to_outcome.get(column, False),
            }
        )
    rows.sort(key=lambda r: (-abs(r["with_column"]["estimate"] - crude["estimate"]), r["column"]))
    return {
        "exposure": exposure,
        "outcome": outcome,
        "crude": crude,
        "columns": rows[:MOST_COLUMNS],
        "columns_fitted": len(rows),
    }


def prelude(ctx: RunContext, ws: Workspace) -> None:
    """Compute the object ``adjustment_evidence``. A read that cannot be made is recorded as a gap
    of the stage and never fails the run; a run with no exploration rows gets no object."""
    base = exploration.scan_base(ws, ctx.settings)
    pairs = [p for p in _pairs(ws) if p[2]]
    if base is None or not pairs:
        return
    per_pair = [_calls(base, exposure, outcome, columns) for exposure, outcome, columns in pairs]
    found = exploration.logged_scans(
        ctx,
        ws,
        [call for calls in per_pair for call in calls],
        exploration.ADJUSTMENT_EVIDENCE_CHECK,
    )
    if isinstance(found, str):
        ws.put(OBJECT, {"status": "failed", "reason": found}, Actor.code)
        return
    tables, at = [], 0
    for (exposure, outcome, columns), calls in zip(pairs, per_pair, strict=True):
        mine = found[at : at + len(calls)]
        at += len(calls)
        tables.append(_table(exposure, outcome, columns, mine, ctx.settings.exploration_fdr))
    ws.put(OBJECT, {"status": "answered", "how": _HOW, "pairs": tables}, Actor.code)


def agent_view(_ws: Workspace, value: dict[str, Any]) -> dict[str, Any]:
    """The object as the agent reads it: it holds only computations on the exploration rows."""
    return value


def pairs_shown(value: Any) -> list[tuple[str, str]]:
    """The pairs whose crude estimate the object shows."""
    return [
        (str(p["exposure"]), str(p["outcome"]))
        for p in (value or {}).get("pairs") or []
        if p.get("crude") is not None
    ]


def gaps(ws: Workspace) -> list[str]:
    """The gap of an adjustment table that could not be read."""
    held = ws.get(OBJECT) or {}
    if held.get("status") != "failed":
        return []
    return [f"The adjustment evidence could not be read: {held['reason']}."]
