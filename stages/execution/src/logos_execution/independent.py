"""The platform's own check of an analysis beside the plan: did it report the runs' numbers?

An analysis runs the assistant's code in one process, with a prelude that marks each read of the
runs' results (``folds()``) and each fit of the locked model (``runfn.build``). Code in that
process can reach the prelude: it can fit the locked model from ``plan.json`` without
``runfn.build``, or silence a mark and put it back so that its end reads intact. No mark made in
that process can catch it. What the platform can check from outside is what the analysis
reported (its items, the cells of its tables, the numbers it printed): set beside the locked
plan's own scoring of the same rows, the frozen run's, which the platform's harness and scorer
made in a sandbox the analysis never ran in. A number the analysis reported that the runs also
scored says the analysis gave the runs' result again: it has seen it, marked or not (no peeking).

Two numbers match when they differ by at most the tolerance ``rerun.py`` allows
(``TOLERANCE``); a headline number of the runs (a configuration's mean score, an arm, an item's
estimate or interval) also matches a number reported with fewer digits when it rounds to it
(half its last digit). A number can match by chance, more so in a long table of values near
the scores. What chance gives is read from the reported numbers themselves: near each number of
the runs (within ``BAND`` of its size), how many reported numbers there are, spread over that
band, times each one's window, one more counted so that an empty band is not read as certainty.
A match counts by how close it is too: ``log(window / gap)``, which chance spreads as an
exponential (a number given again to its last digits weighs more than one somewhere in its
window). The runs' numbers are found when the chance of matches as many and as close (a Poisson
count of exponential closeness) is under ``ALPHA``, split between the headline numbers and every
number, the matches are at least twice what chance gives, and, against every number with each
fold's, three more. A number said twice is read once.

Never compared, since an analysis of its own says them as often as the runs: a number a small
fraction gives (0.5, 0.25, a whole number); a fold's score on the grid of its counts (an
accuracy is k/n, an area under the curve on few rows k/(2·n1·n0)); and the scores of a
configuration that learns nothing (``skip``: a constant baseline, the naive forecast, a guess),
which depend on the outcome alone.

What it cannot see, a limit and not a gap left open: code that looked at the runs' results and
reported none of their numbers, or reported them transformed (a difference of its own, a ratio,
a rank, noise added); the score of a metric on a grid of counts; and a coincidence across many
analyses, each checked alone (no correction over the study). The check says what was found; the
person judges."""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal
from typing import Any

import numpy as np
from scipy import stats

from logos_execution.rerun_package import TOLERANCE

#: how far around a number of the runs the reported numbers are counted, as a share of its size
#: (at least 50 windows): what chance gives there
BAND = 0.05
#: below this chance of so many matches, the runs' numbers are found in the analysis
ALPHA = 0.01
#: a number ``k / q`` for some ``q`` up to this is plain: not compared
PLAIN = 12
#: the matches the record lists
SHOWN = 20
#: a printed number is read with at least this many decimals (a score printed in full)
DECIMALS = 4
_NUMBER = re.compile(r"-?\d+\.\d{" + str(DECIMALS) + r",}(?:[eE][-+]?\d+)?")
_FOLD_KEYS = frozenset({"repeat", "fold", "n", "prevalence", "errors"})


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if not math.isfinite(value) or any(
        abs(value * q - round(value * q)) < 1e-9 for q in range(1, PLAIN + 1)
    ):
        return None
    return value


def _on_grid(value: float, counts: list[int]) -> bool:
    """Whether ``value`` is a count over one of ``counts`` (k/n), as far as floats tell."""
    return any(c > 0 and abs(value * c - round(value * c)) < 1e-7 for c in counts)


def _decimals(value: float, text: str | None = None) -> int:
    """The digits after the point a number was written with (its shortest form)."""
    exponent = Decimal(text if text is not None else repr(value)).as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def platform_numbers(
    result: dict[str, Any], folds: dict[str, Any], skip: frozenset[str] | set[str] = frozenset(),
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Every number a frozen run scored that an analysis of its own would not say as often,
    with where it is: each configuration's score by fold and on average, each arm, each item's
    estimate and the ends of a registered interval. ``skip``: the configurations that learn
    nothing."""
    out: list[dict[str, Any]] = []
    totals: dict[str, list[int]] = {}

    def add(value: Any, where: str, headline: bool, counts: list[int]) -> None:
        found = _number(value)
        if found is not None and not _on_grid(found, counts):
            out.append({"value": found, "where": where, "headline": headline})

    for config, rows in (folds or {}).items():
        if config in skip:
            continue
        by_metric: dict[str, list[float]] = {}
        whole = [0, 0, 0]
        for row in rows or []:
            n = int(row.get("n") or 0)
            share = row.get("prevalence")
            ones = round(share * n) if isinstance(share, (int, float)) else 0
            counts = [n, ones, n - ones, 2 * ones * (n - ones)] if ones else [n]
            whole = [whole[0] + n, whole[1] + ones, whole[2] + n - ones]
            for metric, v in row.items():
                if metric in _FOLD_KEYS or isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                by_metric.setdefault(metric, []).append(float(v))
                where = f"{config}: {metric}, repeat {row.get('repeat')} fold {row.get('fold')}"
                add(v, where, False, counts)
        totals[config] = whole
        for metric, values in by_metric.items():
            add(sum(values) / len(values), f"{config}: {metric}, mean of the folds", True, whole)
    for arm in result.get("arms") or []:
        if arm.get("config") not in skip:
            add(arm.get("value"), f"{arm.get('name')}: {arm.get('metric')}", True,
                totals.get(arm.get("config"), []))  # fmt: skip
    for item in result.get("items") or []:
        ev = item.get("evidence") or {}
        label = str(item.get("label") or item.get("key"))
        if item.get("compared") in skip and item.get("reference") in {None, *skip}:
            continue  # a difference of two that learn nothing
        add(ev.get("estimate"), label, True, totals.get(item.get("compared"), []))
        if ev.get("method") == "registered_interval" and ev.get("se") and ev.get("estimate"):
            tail = 1 - alpha / 2
            q = float(stats.norm.ppf(tail) if ev.get("df") is None else stats.t.ppf(tail, ev["df"]))
            middle = ev["estimate"] if ev.get("centre") is None else ev["centre"]
            add(middle - q * ev["se"], f"{label}, low end", True, [])
            add(middle + q * ev["se"], f"{label}, high end", True, [])
    return out


def reported_numbers(result: dict[str, Any] | None, printed: Any) -> list[dict[str, Any]]:
    """Every number an analysis gave, with the digits it was written with: its items, the cells
    of its tables (not their counts ``n``) and the numbers with at least ``DECIMALS`` decimals
    in what it printed."""
    out: list[dict[str, Any]] = []

    def add(value: Any, where: str, text: str | None = None) -> None:
        if (found := _number(value)) is not None:
            out.append({"value": found, "where": where, "decimals": _decimals(found, text)})

    result = result or {}
    for i, item in enumerate(result.get("items") or [], start=1):
        for key in ("estimate", "low", "high"):
            add(item.get(key), f"item {i} ({item.get('label')}): {key}")
    for t, table in enumerate(result.get("tables") or [], start=1):
        for r, row in enumerate(table.get("rows") or [], start=1):
            for column, v in row.items():
                if column != "n":
                    add(v, f"table {t} ({table.get('title')}), row {r}: {column}")
    text = printed if isinstance(printed, str) else json.dumps(printed) if printed else ""
    for m in _NUMBER.finditer(text):
        add(float(m.group()), "printed", m.group())
    return out


def _near(
    mine: np.ndarray, window: np.ndarray, ranked: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For each reported number, the position in ``ranked`` (sorted) of the number it matches
    within its own window, else -1; and how close, the closeness ``log(window / gap)`` (0
    unmatched; a gap is never read below a millionth of the window)."""
    at = np.searchsorted(ranked, mine)
    found = np.full(mine.shape, -1)
    best = np.full(mine.shape, np.inf)
    for side in (at - 1, at):
        ok = (side >= 0) & (side < len(ranked))
        pos = np.clip(side, 0, len(ranked) - 1)
        gap = np.abs(mine - ranked[pos])
        hit = ok & (gap <= window) & (gap < best)
        found[hit], best[hit] = pos[hit], gap[hit]
    gap = np.where(found >= 0, np.maximum(best, window * 1e-6), window)
    close = np.log(window / gap)
    return found, close


def _chance(close: float, expected: float) -> float:
    """The chance that matches no more than chance gives are as close as ``close`` in all: a
    Poisson count (mean ``expected``) of exponential closenesses."""
    k = np.arange(1, int(expected + 10 * math.sqrt(expected) + 30))
    return float(min(1.0, (stats.poisson.pmf(k, expected) * stats.gamma.sf(close, k)).sum()))


def _tail(mine: np.ndarray, window: np.ndarray, theirs: np.ndarray, more: int) -> dict[str, Any]:
    """The matches of the reported numbers among ``theirs``: how many, how many chance gives,
    the chance of as many as close, and whether found."""
    order = np.argsort(theirs)
    ranked = theirs[order]
    hits, close = _near(mine, window, ranked)
    matched = int((hits >= 0).sum())
    typical = float(np.median(window))
    band = np.maximum(BAND * ranked, 50 * typical)
    sort = np.argsort(mine)
    xs, widths = mine[sort], np.r_[0.0, np.cumsum(2 * window[sort])]
    low = np.searchsorted(xs, ranked - band)
    high = np.searchsorted(xs, ranked + band, side="right")
    expected = float(((widths[high] - widths[low] + 2 * typical) / (2 * band)).sum())
    p = _chance(float(close.sum()), expected) if matched else 1.0
    found = bool(matched and p < ALPHA / 2 and matched >= 2 * expected
                 and matched >= expected + more)  # fmt: skip
    return {"hits": np.where(hits >= 0, order[np.clip(hits, 0, None)], -1), "matched": matched,
            "by_chance": expected, "p": p, "found": found}  # fmt: skip


def compare(reported: list[dict[str, Any]], platform: list[dict[str, Any]]) -> dict[str, Any]:
    """Whether the analysis's numbers hold the runs' numbers past chance, with each match."""
    if not reported or not platform:
        return {"found": False, "compared": len(reported), "platform_numbers": len(platform),
                "matches": [], "matched": 0, "by_chance": 0.0, "p_value": None}  # fmt: skip
    # a number said again (the same digits) is no more evidence than once: each is read once,
    # or a short grid of rounded numbers would cluster where the moved copies cannot
    every = len(reported)
    reported = list({(abs(x["value"]), x["decimals"]): x for x in reported[::-1]}.values())[::-1]
    # a difference may be told either way round: the sizes are compared
    mine = np.abs(np.array([x["value"] for x in reported]))
    theirs = np.abs(np.array([x["value"] for x in platform]))
    score = TOLERANCE["score"]
    exact = score["absolute"] + score["relative"] * mine
    rounded = np.maximum(exact, 0.5 * 10.0 ** -np.array([x["decimals"] for x in reported]))
    head = np.flatnonzero([bool(x.get("headline")) for x in platform])
    groups = [_tail(mine, exact, theirs, 3)]
    if len(head):
        found = _tail(mine, rounded, theirs[head], 0)
        found["hits"] = np.where(found["hits"] >= 0, head[np.clip(found["hits"], 0, None)], -1)
        groups.insert(0, found)
    best = next((g for g in groups if g["found"]), min(groups, key=lambda g: g["p"]))
    matches = [
        {"reported": reported[i]["where"], "value": reported[i]["value"],
         "platform": platform[j]["where"], "platform_value": platform[j]["value"]}
        for i, j in enumerate(best["hits"]) if j >= 0
    ]  # fmt: skip
    p = min(1.0, 2 * min(g["p"] for g in groups))  # two groups: Bonferroni
    return {"found": any(g["found"] for g in groups), "compared": every,
            "platform_numbers": len(platform), "matches": matches[:SHOWN],
            "matched": best["matched"], "by_chance": round(best["by_chance"], 4),
            "p_value": p}  # fmt: skip
