"""A column with many labels, grouped by meaning. Code finds the columns of the question that list
many levels. An agent proposes, with the tool ``group_labels``, a table from the labels of the
column to a few groups (tools to a family of tools, countries to a region). Code keeps the table
only when every listed label goes into exactly one group, no label is new, the groups really
merge labels, and every group reaches ``min_cell`` rows by the counts of the table. Labels too rare
to list (each below ``min_cell``) are never shown to a model: code puts them in a group of its own,
``RARE_GROUP``, whose rows it does not show. The table is a proposal on the data card: no column is
created and the data are not changed."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from logos_engine.harness import CheckResult, Workspace
from logos_engine.harness.tool_rules import ToolRule

from logos_dataset import derived
from logos_dataset.card import listed_levels, rare_levels
from logos_dataset.workspace import dictionary_of, limits_of, put, question_columns

PROPOSALS = "label_groups"
MAX_NAME = 40
RARE_GROUP = "other (rare)"  # the group code makes of the labels too rare to list


@dataclass
class Call:
    """What ``group_labels`` is asked to check."""

    ctx: Any
    ws: Workspace
    column: str
    groups: list[dict[str, Any]]
    counted: dict[str, int] = field(default_factory=dict)


def _variables(ws: Workspace) -> dict[str, dict[str, Any]]:
    return {v["name"]: v for v in (ws.get("data_card") or {}).get("variables", [])}


def levels_of(ws: Workspace, column: str) -> list[str]:
    found = _variables(ws).get(column)
    return [] if found is None else listed_levels(found)


def candidates(ws: Workspace) -> list[str]:
    """The columns of the question with at least ``group_levels_min`` listed levels, that are text,
    hold one answer in a cell and are not keys."""
    keys = {r["column"] for r in dictionary_of(ws) if r.get("role") == "key"}
    wanted = limits_of(ws).group_levels_min
    held = _variables(ws)
    return [
        c
        for c in question_columns(ws)
        if c not in keys
        and c in held
        and held[c].get("type") == "string"
        and not held[c].get("delimiter")
        and len(levels_of(ws, c)) >= wanted
    ]


def proposals(ws: Workspace) -> dict[str, Any]:
    return dict(ws.get(PROPOSALS) or {})


def open_columns(ws: Workspace) -> list[str]:
    held = proposals(ws)
    return [c for c in candidates(ws) if c not in held]


def _known(call: Call) -> str | None:
    if call.column in candidates(call.ws):
        return None
    return f"{call.column} is not offered; the columns are: {', '.join(candidates(call.ws))}"


def _named(call: Call) -> list[tuple[str, list[str]]]:
    return [(str(g.get("name", "")).strip(), list(g.get("labels") or [])) for g in call.groups]


def _names(call: Call) -> str | None:
    names = [n for n, _ in _named(call)]
    if RARE_GROUP in names:
        return f"{RARE_GROUP!r} is the group code makes of the rare labels; name yours otherwise"
    if all(n and len(n) <= MAX_NAME for n in names) and len(set(names)) == len(names):
        return None
    return f"each group has its own name of 1 to {MAX_NAME} characters"


def _each_once(call: Call) -> str | None:
    if _known(call):
        return None
    held = levels_of(call.ws, call.column)
    given = [x for _, labels in _named(call) for x in labels]
    new = sorted({x for x in given if x not in held})
    if new:
        return f"these labels are not in {call.column}: {', '.join(new)}"
    twice = sorted({x for x in given if given.count(x) > 1})
    if twice:
        return f"these labels are in more than one group: {', '.join(twice)}"
    left = [x for x in held if x not in given]
    return f"these labels are in no group: {', '.join(left)}" if left else None


def _merges(call: Call) -> str | None:
    if _known(call) or _each_once(call):
        return None
    if 2 <= len(call.groups) < len(levels_of(call.ws, call.column)):
        return None
    return "the groups must be at least two and fewer than the labels"


def _counts(call: Call) -> str | None:
    if _known(call) or _each_once(call) or not _named(call):
        return None
    labels = levels_of(call.ws, call.column)
    answer = derived.complete_counts(
        call.ctx,
        call.ws,
        derived.recipe_of(call.ws),
        [[call.column]],
        level_rows={call.column: labels},
        min_cell=limits_of(call.ws).min_cell,
    )
    if "error" in answer:
        return f"the table cannot be counted: {answer['error']}"
    rows = answer["level_rows"][call.column]["counts"]
    floor = limits_of(call.ws).min_cell
    small = []
    for name, members in _named(call):
        total = sum(rows.get(x) or 0 for x in members)
        call.counted[name] = total
        if total < floor:
            small.append(name)
    return f"these groups hold fewer than {floor} rows: {', '.join(small)}" if small else None


#: The hard rules of ``group_labels``: the tool description prints them and the same list checks
#: the call.
RULES = (
    ToolRule(
        "Name a column by its id, one of those the argument offers.",
        _known,
        "choose the column from the ids the argument offers",
    ),
    ToolRule(
        f"Each group has its own name of 1 to {MAX_NAME} characters.",
        _names,
        "name each group once, in few words",
    ),
    ToolRule(
        "Every label the column lists goes into exactly one group, and no label is new. Labels too "
        f"rare to list go into a group code makes, {RARE_GROUP!r}; do not name it.",
        _each_once,
        "list each label of the column in one group, spelled as the column spells it",
    ),
    ToolRule(
        "There are at least two groups and fewer groups than labels.",
        _merges,
        "merge labels into fewer groups",
    ),
    ToolRule(
        "Every group holds at least min_cell rows of the table; code counts them.",
        _counts,
        "put the rare labels into a group with others",
    ),
)


def record(
    ws: Workspace, column: str, groups: list[dict[str, Any]], counted: dict[str, int]
) -> None:
    """Keep the proposal with the rows code counted for each group and the number of labels too
    rare to list, which go into the group code makes."""
    kept = [
        {"name": g["name"].strip(), "labels": list(g["labels"]), "rows": counted[g["name"].strip()]}
        for g in groups
    ]
    rare = rare_levels(_variables(ws).get(column))
    put(ws, PROPOSALS, {**proposals(ws), column: {"groups": kept, "rare_levels": rare}})


def lines(held: dict[str, Any] | None) -> list[str]:
    """The proposals as lines of the data card: each is a proposal; no column exists."""
    out = []
    for column, entry in (held or {}).items():
        shown = "; ".join(
            f"{g['name']} ({len(g['labels'])} labels, at least {g['rows']} rows)"
            for g in entry["groups"]
        )
        if rare := entry.get("rare_levels"):
            shown += f"; {RARE_GROUP} ({rare} labels too rare to list, made by code)"
        out.append(
            f"- {column}: proposal, no column was made: {shown}. The researcher decides whether "
            "to use it."
        )
    return out


def check_label_groups(ws: Workspace) -> CheckResult:
    """Met when every column that lists many labels has a proposal; not applicable when none."""
    if not limits_of(ws).group_labels or not candidates(ws):
        return CheckResult(True, not_applicable=True)
    left = open_columns(ws)
    if not left:
        return CheckResult(True)
    return CheckResult(
        False,
        "these columns list many labels; propose groups with group_labels: " + ", ".join(left),
    )
