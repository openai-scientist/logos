"""Table 1 of a hypothesis as the execution stage described it: the rows of each exposure group with
its cut points, and for every column its mean and spread or the share of each level, with the
role the column has in the analysis. The numbers are the stage's own; here they are laid out."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from management.research.package.common import (
    as_dict,
    as_list,
    chart_data,
    is_number,
    num,
    signed,
)

_TERTILES = ("low", "middle", "high")
_ROLE_WORDS = {
    "outcome": "outcome",
    "planned_covariate": "adjusted for in the plan",
    "comparison_covariate": "adjusted for in a comparison only",
}


def found_for(bundle: Mapping[str, Any], hid: Any) -> dict[str, Any]:
    found = as_dict(as_dict(chart_data(bundle, "table_one").get("hypotheses")).get(hid))
    return found if as_list(found.get("groups")) else {}


def gaps_for(bundle: Mapping[str, Any], hid: Any) -> list[str]:
    return [
        str(g)
        for g in as_list(chart_data(bundle, "table_one").get("gaps"))
        if str(g).startswith(f"{hid}:")
    ]


def _cut(group: Mapping[str, Any]) -> str:
    above, up_to = signed(group.get("above")), signed(group.get("up_to"))
    if above is None and up_to is None:
        return ""
    if above is None:
        return f"up to {num(up_to)}"
    if up_to is None:
        return f"above {num(above)}"
    return f"above {num(above)}, up to {num(up_to)}"


def _numeric(column: Mapping[str, Any]) -> str:
    mean, sd = signed(column.get("mean")), column.get("sd")
    if mean is None:
        return "not shown"
    spread = f" (SD {num(sd)})" if is_number(sd) else ""
    return f"{num(mean)}{spread}, n {num(column.get('n'))}"


def table(found: Mapping[str, Any]) -> tuple[list[str], list[list[str]], str]:
    """The header, the rows and the caption of Table 1: one column per group in the order of
    the exposure, one row per numeric column and one per level of a categorical column."""
    groups = [g for g in as_list(found.get("groups")) if isinstance(g, dict)]
    ranked = [g.get("label") for g in groups]
    if all(w in _TERTILES for w in ranked):  # a table saved with its groups in another order
        groups.sort(key=lambda g: _TERTILES.index(g.get("label")))
    header = ["Column", "Role", "Statistic"]
    for g in groups:
        cut = _cut(g)
        header.append(f"{g.get('label')} (n {num(g.get('n'))}{'; ' + cut if cut else ''})")
    order: list[tuple[str, str]] = []
    roles: dict[str, str] = {}
    cells: dict[tuple[str, str], dict[int, str]] = {}
    for i, g in enumerate(groups):
        for column in as_list(g.get("columns")):
            name = str(column.get("column"))
            roles.setdefault(name, _ROLE_WORDS.get(str(column.get("role")), "not recorded"))
            if column.get("kind") == "numeric":
                key = (name, "mean (SD), n")
                cells.setdefault(key, {})[i] = _numeric(column)
                if key not in order:
                    order.append(key)
                continue
            for level in as_list(column.get("levels")):
                share = level.get("share")
                if not is_number(share):
                    continue
                key = (name, f"level {level.get('label')}: share (n)")
                count = level.get("count")
                said = f"{share * 100:.1f}%" + (f" ({num(count)})" if is_number(count) else "")
                cells.setdefault(key, {})[i] = said
                if key not in order:
                    order.append(key)
    names = list(dict.fromkeys(n for n, _ in order))
    rows = [
        [n, roles[n], s, *[cells[(n, s)].get(i, "not listed") for i in range(len(groups))]]
        for n in names
        for k, s in order
        if k == n
    ]
    left = found.get("suppressed")
    caption = (
        f"Table 1. Who is in each group of {found.get('exposure')}, the groups in the order of "
        "the exposure with the cut points that bound each. A group or a level with too few "
        "rows is not listed"
        + (f" ({num(left)} group(s) left out)" if is_number(left) and left else "")
        + "."
    )
    return header, rows, caption
