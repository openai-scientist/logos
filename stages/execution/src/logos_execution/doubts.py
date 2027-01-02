"""The gap between two groups read more than one way, beside the locked answer.

The means of two groups can differ because every row does, or because some do: a tail, many
zeros, a few people who respond, or values typed wrong. Which, no number can say. So the same rows
are read by their means, by the means of their middle, and by the middle of their differences, and
again without the rows of each doubt the data stage left open. These are numbers side by side: no
verdict, no better estimate, and the answer stays what the plan's own rule gave.

Only the plain comparison of two groups on a number is read, with nothing held equal, and the
reader is told. What is judged is the sizes of groups that somebody said chance filled."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from logos_design.model import Protocol
from scipy import stats

from logos_execution.evidence import Evidence, registered
from logos_execution.recount import drawing, outcome, side_of, units_of

#: the kind of the limitation of groups whose sizes are not those of their draw
UNEVEN = "groups_not_as_drawn"
#: the share left out at each end of a trimmed mean
CUT = 0.1
#: a group with fewer rows is not read
LEAST = 20
#: how unlikely by chance the sizes of two groups are before they are told
CHANCE = 1e-3


def _welch(a: np.ndarray, b: np.ndarray, alpha: float) -> Evidence:
    found = stats.ttest_ind(a, b, equal_var=False)
    low, high = found.confidence_interval(1 - alpha)
    apart = float(a.mean() - b.mean())
    return registered(apart, low, high, len(a) + len(b), float(found.df), alpha)


def _trimmed(a: np.ndarray, b: np.ndarray, alpha: float) -> Evidence:
    """The means with a tenth of the rows left out at each end (Yuen 1974)."""
    found = stats.ttest_ind(a, b, equal_var=False, trim=CUT)
    low, high = found.confidence_interval(1 - alpha)
    middle = float(stats.trim_mean(a, CUT) - stats.trim_mean(b, CUT))
    return registered(middle, low, high, len(a) + len(b), float(found.df), alpha)


def _middle(a: np.ndarray, b: np.ndarray, alpha: float) -> Evidence:
    """The middle of the differences between a row of each group (Hodges & Lehmann 1963), its
    interval from the ranks. Past 2,000 rows a group is read at even steps of its order."""
    a, b = (np.sort(x) for x in (a, b))
    (n, m) = len(a), len(b)
    x, y = (v if len(v) <= 2000 else np.quantile(v, (np.arange(2000) + 0.5) / 2000) for v in (a, b))
    gaps = np.sort((x[:, None] - y[None, :]).ravel())
    wide = float(stats.norm.ppf(1 - alpha / 2)) * np.sqrt((n + m + 1) / (12 * n * m))
    ends = np.clip([0.5 - wide, 0.5 + wide], 0, 1)
    low, high = np.quantile(gaps, ends)
    return registered(float(np.median(gaps)), float(low), float(high), n + m, alpha=alpha)


def readings(
    a: np.ndarray, b: np.ndarray, alpha: float, share: bool = False
) -> list[dict[str, Any]]:
    """The gap between two groups by each way of reading it (blank where a value is not known);
    none for a group too small. Of a yes or no (``share``) only the shares are read: it has no
    tail and no middle."""
    a, b = (v[~np.isnan(v)] for v in (a, b))
    if min(len(a), len(b)) < LEAST:
        return []
    ways = {
        "by their means": _welch,
        "by the means with the lowest and highest tenth of each group left out": _trimmed,
        "by the middle of the differences between a row of each": _middle,
    }
    if share:
        ways = {"by their shares": _welch}
    out = []
    for said, way in ways.items():
        found = way(a, b, alpha)
        low, high = found.interval(1 - alpha)
        out.append({"reading": said, "estimate": found.estimate, "low": low, "high": high})
    return out


def of_table(
    protocol: Protocol, table: pd.DataFrame, alpha: float, marks: dict[str, pd.Series], fewest: int
) -> dict[str, Any] | None:
    """The ``readings`` of the two groups of the plan on the rows it reads; the difference of their
    means, or shares, without the rows of each doubt (``marks``: its words, and its rows) where at
    least ``fewest`` of them are here; and their sizes where they are not those of the draw
    (``uneven``). None where the plan compares no two groups, or counts units of several rows,
    weights or strata."""
    plan = protocol.model_dump(mode="json")
    groups = plan["decisions"].get("groups")
    if not groups or drawing(plan) or units_of(table, plan, None):
        return None
    a, b = side_of(table, groups["a"]), side_of(table, groups["b"])
    off = uneven(int(a.sum()), int(b.sum()), plan["decisions"].get("drawn_share"))
    kind = plan["data"]["outcome_kind"]
    if kind not in ("continuous", "count", "binary"):
        return off or None
    y, share = outcome(table, plan), kind == "binary"
    found = readings(y[a], y[b], alpha, share)
    if not found:
        return off or None
    without = []
    for words, rows in marks.items():
        of = rows.to_numpy(dtype=bool)
        in_a, in_b = int((of & a).sum()), int((of & b).sum())
        here: dict[str, Any] = {"doubt": words, "rows": in_a + in_b}
        if not in_a + in_b:
            continue  # none among the rows this answer reads
        if in_a + in_b < fewest:
            here = {"doubt": words, "why": f"fewer than {fewest} rows, too few to show a number of"}
        elif left := readings(y[a & ~of], y[b & ~of], alpha, share):
            here |= {"a": in_a, "b": in_b, **{k: left[0][k] for k in ("estimate", "low", "high")}}
        else:
            here["why"] = f"without them a group has fewer than {LEAST} rows"
        without.append(here)
    return {"readings": found, "without": without, **off}


def uneven(a: int, b: int, share: float | None) -> dict[str, Any]:
    """The sizes of two groups chance was to fill with ``share`` in the first, where chance hardly
    gives them (the sample ratio mismatch of Fabijan et al. 2019)."""
    if not share or not a + b or stats.binomtest(a, a + b, share).pvalue >= CHANCE:
        return {}
    return {"uneven": {"a": a, "b": b, "share": share}}


def limits(found: dict[str, Any] | None) -> list[dict[str, str]]:
    """What limits the answer: groups whose sizes are not those of their draw."""
    if not (off := (found or {}).get("uneven")):
        return []
    return [{"kind": UNEVEN, "text":
             f"The draw was to put {off['share']:.0%} of the rows in the first group; it "
             f"holds {off['a']:,} of {off['a'] + off['b']:,}, which chance hardly gives. "
             "Rows were lost, added or put in the other group after the draw, so the two "
             "groups may differ by more than chance: who drew them can say."}]  # fmt: skip
