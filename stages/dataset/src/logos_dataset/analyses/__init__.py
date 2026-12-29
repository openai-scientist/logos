"""The analyses of a table as numbers ready to draw (``common`` says their shape).

``describe`` reads no outcome: every column, every pair, every part of the rows, groups of rows and
shared directions, before and after cleaning. ``beside`` adds an outcome that its gate opened. To
give a reader more, write a function and put it in a list."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from logos_dataset import mining
from logos_dataset.suite import number_outcome

from . import columns, common, outcome, pairs
from .common import Table, analysis, failed, readable
from .outcome import Beside
from .pairs import pair

__all__ = ["Beside", "Table", "beside", "crossed", "describe", "pair", "table_of"]


def table_of(
    before: pd.DataFrame,
    after: pd.DataFrame,
    min_cell: int,
    roles: Mapping[str, str] | None = None,
    day_first: Mapping[str, bool] | None = None,
) -> Table:
    """Neither frame may hold an outcome. What could not be read as it is (an infinite number,
    a list in a cell) is read as ``common.readable`` says; the ``unreadable`` analysis names it."""
    before, _ = readable(before)
    after, changed = readable(after.reset_index(drop=True))
    return Table(before, after, min_cell, dict(roles or {}), changed, dict(day_first or {}))


def _made(key: str, question: str, make: Any, *args: Any) -> list[dict[str, Any]]:
    """One analysis (or a list of them); one that fails leaves the others standing."""
    try:
        out = make(*args)
    except Exception as error:  # noqa: BLE001 - one analysis failing must leave the rest readable
        return [failed(key, question, error)]
    return out if isinstance(out, list) else [out]


def unreadable(t: Table) -> dict[str, Any]:
    rows = t.changed
    return analysis(
        "unreadable", "Which cells could not be read as they are?", rows, {"kind": "table"},
        len(t.after), empty="every cell was read as it is",
        notes=["an infinite number is read as empty; a list in a cell is read as its text"],
    )  # fmt: skip


#: The settings of the mining methods here: every rule and every loading is given back. The groups
#: of rows are judged against 39 tables with no structure, the fewest that still read a p value
#: under 0.05 with room to spare: 199 cost a minute on a small table.
MINING = mining.MiningParams(nulls=39, shown=10_000, loadings=10_000)


def _mined(t: Table, seed: int) -> list[dict[str, Any]]:
    """Groups of rows, shared directions and rules, each judged against chance."""
    out = []
    n = len(t.after)
    numbers = t.of("number")
    # a level of few rows is folded first: a profile would name it
    words = [c for c in t.of("category") if c in t.groups]
    frame = t.after[numbers].assign(
        **{c: np.array(t.groups[c].names, dtype=object)[t.groups[c].codes] for c in words}
    )
    everything = [*numbers, *words]
    # a number empty on more than half the rows would leave clusters and components to the few
    # rows that hold it: read without it, and said
    sparse = [c for c in numbers if t.after[c].isna().mean() > 0.5]
    left = [{"column": c, "why": f"empty on {t.after[c].isna().mean():.0%} of the rows"}
            for c in sparse]  # fmt: skip
    dense = [c for c in everything if c not in sparse]
    asked = {
        "clusters": ("Do the rows fall into kinds?", dense, {}),
        "components": (
            "How many directions do the numbers really hold?",
            [c for c in numbers if c not in sparse],
            {},
        ),  # fmt: skip
        "rules": ("Which values tend to come together?", everything, {"q": 0.05}),
    }
    rows_of = {"clusters": "clusters", "components": "components", "rules": "rules"}
    for method, (question, read, more) in asked.items():
        draw = {"kind": "table"}
        try:
            if len(read) < 2:
                raise mining.MiningRefused("fewer than two columns to read together")
            found = getattr(mining, method)(
                frame[read], read, seed=seed, min_cell=t.min_cell, p=MINING, **more
            )
        except (mining.MiningRefused, ValueError, np.linalg.LinAlgError) as error:
            skipped = left if method != "rules" else []
            out.append(analysis(method, question, [], draw, n, empty=str(error), skipped=skipped))
            continue
        rows = found.get(rows_of[method]) or []
        about = {k: v for k, v in found.items() if k != rows_of[method]}
        used = int(found.get("rows_used") or n)
        cut = [f"read on {used:,} of the {n:,} rows: those filled in every column it reads"]
        if (part := found.get("check_sample")) and part["rows"] < part["of_rows"]:
            cut.append(
                f"the kinds are read on all of them; the tables with no kinds they are judged "
                f"against and the draws their stability is read on hold {part['rows']:,} rows each"
            )
        if (part := found.get("silhouette_sample")) and part["rows"] < part["of_rows"]:
            cut.append(
                f"the silhouette, which picks how many kinds, is read on {part['rows']:,} of "
                f"those rows drawn at random (seed {part['seed']}): it compares every pair of "
                "rows, and on all of them would not fit in memory"
            )
        if found.get("repeated_columns_left_out"):
            cut.append("a column that repeats another is read once: "
                       + ", ".join(f"{a} as {b}" for a, b in
                                   found["repeated_columns_left_out"].items()))  # fmt: skip
        most = found.get("found", len(rows))
        cut += [f"the {len(rows):,} strongest of {most:,}"] if most > len(rows) else []
        out.append(
            analysis(
                method, question, rows, draw, used, result=about,
                skipped=left if method != "rules" else [],
                empty="nothing stands out beyond chance",
                notes=["each is judged against tables where there is nothing to find", *cut],
            )
        )  # fmt: skip
    return out


def describe(t: Table, opened: np.ndarray | None = None, seed: int = 0) -> list[dict[str, Any]]:
    """Every analysis that reads no outcome. ``opened``: the rows not kept aside."""
    made = [unreadable(t)]
    for f in (*columns.ALL, *pairs.ALL):
        made += _made(f.__name__, (f.__doc__ or "").split("\n")[0], f, t)
    linked = next((a for a in made if a["key"] == "associations" and a["rows"]), None)
    if linked is not None:
        made += _made("collinear_groups", "Which columns say nearly the same thing?",
                      pairs.together, linked)  # fmt: skip
    made += _made("along_time", "Do the data change over time?", pairs.along_time, t)
    made += _made("mining", "Groups of rows, shared directions and rules", _mined, t, seed)
    everyone = np.ones(len(t.after), dtype=bool)
    return [
        *made,
        *_made(
            "open_and_sealed",
            "Do the open rows look like the sealed ones?",
            pairs.open_and_sealed,
            t,
            everyone if opened is None else opened,
        ),
    ]


def _beside(
    t: Table,
    y: pd.Series,
    positive: str | None,
    rows: np.ndarray,
    part: str,
    known: Mapping[str, bool | None],
) -> Beside:
    """``rows``: those the gate allows; a row whose outcome is empty or infinite is left out, and
    so is one with a word such as "?" in a text outcome that is numbers in most of its cells."""
    if (pd.api.types.is_string_dtype(y) or y.dtype == object) and number_outcome(y[rows]):
        read = pd.to_numeric(y, errors="coerce")
        if 2 * read[rows].count() > y[rows].count():
            y = read
    if pd.api.types.is_float_dtype(y.dtype):
        y = y.mask(np.isinf(y.to_numpy(dtype=float, na_value=np.nan)))
    held = rows & y.notna().to_numpy()
    inside = replace(t, after=t.after.loc[held].reset_index(drop=True))
    return Beside(inside, y[held].reset_index(drop=True), positive, part, dict(known))


def beside(
    t: Table,
    y: pd.Series,
    positive: str | None,
    rows: np.ndarray,
    part: str,
    known: Mapping[str, bool | None],
    ordered: bool,
) -> list[dict[str, Any]]:
    if y.map(lambda v: isinstance(v, (list, dict, set, tuple))).any():
        y = y.map(lambda v: str(v) if isinstance(v, (list, dict, set, tuple)) else v)
    b = _beside(t, y, positive, rows, part, known)
    return _told(outcome.everything(b, ordered), b, y, rows)


def _told(made: list[dict[str, Any]], b: Beside, y: pd.Series, rows: np.ndarray) -> list:
    """The analyses with the rows ``_beside`` left out of an outcome of numbers said on each."""
    if unread := int((rows & y.notna().to_numpy()).sum()) - len(b.y):
        for a in made:
            a["notes"] = [*a["notes"], f"{unread:,} rows hold a word or an infinite value in "
                          f"{y.name}, an outcome of numbers: they are not read here"]  # fmt: skip
    return made


def outcomes_together(ys: Mapping[str, pd.Series], rows: np.ndarray, min_cell: int) -> dict:
    """Every pair of the declared outcomes, on the rows the gate allows where both are known: two
    numbers by their rank correlation, a number and classes by the correlation ratio, two sets of
    classes by Cramér's V. Read only once the outcomes are opened: each is a result."""
    out = []
    names = list(ys)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            both = rows & ys[a].notna().to_numpy() & ys[b].notna().to_numpy()
            x, y = ys[a][both], ys[b][both]
            row: dict[str, Any] = {"a": a, "b": b, "n": int(both.sum())}
            if row["n"] < min_cell:
                out.append({**row, "how": None, "value": None,
                            "few_cases": f"fewer than {min_cell}"})  # fmt: skip
                continue
            numeric = [common.is_number(v) and v.nunique() > common.FEW_VALUES for v in (x, y)]
            if all(numeric):
                r = stats.spearmanr(x.astype(float), y.astype(float)).statistic
                low, high = pairs.fisher_interval(r, len(x))
                row.update(how="spearman", value=common.num(r, 4), low=common.num(low, 4),
                           high=common.num(high, 4))  # fmt: skip
            elif any(numeric):
                number, classes = (x, y) if numeric[0] else (y, x)
                codes, levels = pd.factorize(classes.astype(str))
                row.update(how="correlation ratio", value=common.num(
                    common.ratio(codes, len(levels), number.to_numpy(dtype=float)), 4))  # fmt: skip
            else:
                table = pd.crosstab(x.astype(str), y.astype(str)).to_numpy()
                row.update(how="cramers_v", value=common.num(common.cramers_v(table), 4))
            out.append(row)
    return analysis(
        "outcomes_together", "How do the outcomes go with one another?", out,
        {"kind": "heatmap", "x": "a", "y": "b", "color": "value"}, int(rows.sum()),
        empty="fewer than two outcomes", outcome=None, comparisons=len(out),
        notes=["each outcome is read beside the columns on its own, in the analyses that name it",
               "two numbers: Spearman's rank correlation with its 95% interval; a number and "
               "classes: the correlation ratio; two sets of classes: Cramér's V, bias-corrected"],
    )  # fmt: skip


def crossed(
    t: Table,
    y: pd.Series,
    positive: str | None,
    rows: np.ndarray,
    part: str,
    known: Mapping[str, bool | None],
    a: str,
    b: str,
) -> dict[str, Any]:
    read = _beside(t, y, positive, rows, part, known)
    return _told([outcome.crossed_outcome(read, a, b)], read, y, rows)[0]
