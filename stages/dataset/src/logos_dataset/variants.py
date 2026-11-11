"""Variants of the question, for a table where most rows cannot answer it. When the rows that fill
every column of the question are fewer than ``variant_share_below`` of the table, an agent may
propose up to three variants with the tool ``propose_variant``: the question with one of its
columns replaced by another column the table already has. Code counts the rows that fill the
variant's columns and keeps the proposal only when every variant has more of them than the
question as it stands. The variants are options on the data card: the question of the researcher
is not rewritten and nothing is applied."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from logos_engine.harness import CheckResult, Workspace
from logos_engine.harness.tool_rules import ToolRule

from logos_dataset import derived
from logos_dataset.workspace import (
    complete_columns,
    dictionary_of,
    limits_of,
    put,
    question_columns,
)

PROPOSALS = "question_variants"
MAX_VARIANTS = 3
MAX_WHY = 160


@dataclass
class Call:
    """What ``propose_variant`` is asked to check."""

    ctx: Any
    ws: Workspace
    variants: list[dict[str, Any]]
    counted: list[int] = field(default_factory=list)  # rows complete on each variant
    base: int = 0  # rows complete on the question as it stands


def share(ws: Workspace) -> float | None:
    """The share of the table's rows that fill every column of the question."""
    split = ws.get("split") or {}
    rows, complete = split.get("n_rows"), split.get("n_complete")
    return None if not rows or complete is None else complete / rows


def due(ws: Workspace) -> bool:
    found = share(ws)
    return bool(
        limits_of(ws).propose_variants
        and found is not None
        and found < limits_of(ws).variant_share_below
        and complete_columns(ws)
    )


def held(ws: Workspace) -> list[dict[str, Any]] | None:
    return ws.get(PROPOSALS)


def usable(ws: Workspace) -> list[str]:
    """The columns a variant may bring in: a column of the table that is not a key and not in the
    question."""
    asked = set(question_columns(ws))
    return [
        r["column"]
        for r in dictionary_of(ws)
        if r.get("role") != "key" and r["column"] not in asked
    ]


def _shape(call: Call) -> str | None:
    if all(isinstance(v, dict) for v in call.variants) and len(call.variants) <= MAX_VARIANTS:
        return None
    return f"send at most {MAX_VARIANTS} variants"


def _columns(call: Call) -> str | None:
    if _shape(call):
        return None
    kept, offered = complete_columns(call.ws), usable(call.ws)
    for v in call.variants:
        if v.get("replace") not in kept:
            return f"{v.get('replace')} is not a column the question needs: {', '.join(kept)}"
        if v.get("with") not in offered:
            return f"{v.get('with')} is not offered; the columns are: {', '.join(offered)}"
    return None


def _why(call: Call) -> str | None:
    if _shape(call):
        return None
    for v in call.variants:
        text = str(v.get("why", "")).strip()
        if not text or len(text) > MAX_WHY or not text.endswith("."):
            return f"each reason is one sentence of at most {MAX_WHY} characters with a period"
        if any(ch.isdigit() for ch in text):
            return "a reason holds no number; code counts the rows"
    return None


def _more_rows(call: Call) -> str | None:
    if _shape(call) or _columns(call) or not call.variants:
        return None
    base = complete_columns(call.ws)
    groups = [base] + [[v["with"] if c == v["replace"] else c for c in base] for v in call.variants]
    answer = derived.complete_counts(
        call.ctx, call.ws, derived.recipe_of(call.ws), groups, min_cell=1
    )
    if "error" in answer:
        return f"the table cannot be counted: {answer['error']}"
    call.base, *call.counted = answer["complete"]
    worse = [
        f"{v['with']} for {v['replace']}"
        for v, n in zip(call.variants, call.counted, strict=True)
        if n <= call.base
    ]
    return (
        f"these variants fill no more rows than the question: {', '.join(worse)}" if worse else None
    )


#: The hard rules of ``propose_variant``: the tool description prints them and the same list
#: checks the call.
RULES = (
    ToolRule(
        f"Send at most {MAX_VARIANTS} variants, or none when no column can stand in.",
        _shape,
        f"send at most {MAX_VARIANTS} variants",
    ),
    ToolRule(
        "A variant replaces one column the question needs with a column the argument offers: a "
        "column of the table that is neither a key nor in the question.",
        _columns,
        "choose both columns from the lists given",
    ),
    ToolRule(
        f"Each reason is one sentence of at most {MAX_WHY} characters that ends with a period and "
        "holds no number.",
        _why,
        "say why the column can stand for the other, in one sentence without numbers",
    ),
    ToolRule(
        "Every variant fills more rows than the question as it stands; code counts them.",
        _more_rows,
        "drop the variants that fill no more rows",
    ),
)


def record(call: Call) -> None:
    """Keep the variants with the rows code counted."""
    put(
        call.ws,
        PROPOSALS,
        [
            {
                "replace": v["replace"],
                "with": v["with"],
                "why": v["why"].strip(),
                "rows": n,
                "question_rows": call.base,
            }
            for v, n in zip(call.variants, call.counted, strict=True)
        ],
    )


def lines(found: list[dict[str, Any]] | None) -> list[str]:
    """The variants as lines of the data card: options; the question is not changed."""
    return [
        f"- Use {v['with']} in place of {v['replace']}: {v['why']} At least {v['rows']} rows "
        f"fill it, against {v['question_rows']} for your question. This is an option; your "
        "question is not changed."
        for v in found or []
    ]


def check_variants(ws: Workspace) -> CheckResult:
    """Met when a table where most rows cannot answer the question has its variants; not
    applicable when the rows suffice, no question exists or the setting is off."""
    if not due(ws):
        return CheckResult(True, not_applicable=True)
    if held(ws) is not None:
        return CheckResult(True)
    return CheckResult(
        False,
        "most rows do not fill every column of the question; propose variants with propose_variant",
    )
