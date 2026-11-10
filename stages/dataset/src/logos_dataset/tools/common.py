"""What several tools and guards share."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace
from logos_tables.checks import level_text
from logos_tables.profiling import is_merged
from logos_tables.quality import suppress_counts
from logos_tables.screening.registry import CHECKS as SCREENING_CHECKS

from logos_dataset.data.recipe import VALUE_CUTS
from logos_dataset.documents import documents_of
from logos_dataset.workspace import dictionary_of

_SHOWN_VALUES = 5  # values named in a refusal of a rule marked file
#: The names under which code publishes a finding, besides the screening checks: a finding of a
#: numeric oddity or of a column is named by its anomaly kind, and ``shapes`` and ``screening`` name
#: a screening that could not run. A later stage reads a finding by this name.
_CODE_FINDINGS = (
    "shapes",
    "screening",
    "suspect_code",
    "extreme_values",
    "near_copy",
    "scale_shift",
    "unit_break",
    "measure_assumed",
    "outside_scope",
    "possible_pii",
    "duplicate_rows",
    "duplicate_keys",
    "order_candidate",
    "structured_missingness",
    "text_variants",
    "token_as_missing",
    "validity",
    "plausibility",
    "unconfirmed_rule",
    "missing",
)
CODE_CHECK_IDS = frozenset({c.id for c in SCREENING_CHECKS} | set(_CODE_FINDINGS))


def check_name_refusal(check_id: str | None) -> str | None:
    """Why a rule of the model cannot carry this name: the finding of a failing rule is published
    under it, and a name that code uses for its own checks would let a rule stand in for one."""
    if check_id in CODE_CHECK_IDS:
        return (
            f"{check_id} is the name of a check of code, whose findings a later stage reads under "
            "that name: use another id"
        )
    return None


def refuse(reason: str) -> dict[str, Any]:
    """The result of a tool call that changed nothing; the agent reads the reason and fixes it."""
    return {"error": reason}


def refusal_of(entry: str, reason: str) -> dict[str, Any]:
    """One refused entry of a batch call: which entry, why, and what to do."""
    return {"entry": entry, "error": reason, "next": "correct this entry and send it again"}


def batch_outcome(accepted: list[dict[str, Any]], refused: list[dict[str, Any]]) -> dict[str, Any]:
    """The result of a batch call: what was stored and, for each refused entry, its reason. A
    call that stored nothing is an error that names every reason."""
    if refused and not accepted:
        reasons = "; ".join(f"{r['entry']}: {r['error']}" for r in refused)
        return {**refuse(reasons), "accepted": [], "refused": refused}
    return {"ok": True, "accepted": accepted, "refused": refused}


def has_codebook(ws: Workspace) -> bool:
    """Whether the run read any documentation: a rule marked codebook has a text to quote."""
    return bool(documents_of(ws))


def _held_levels(found: dict[str, Any]) -> str:
    """The levels a column holds as the data card publishes them: each listed value with its
    label and its row count, and the merged entry of the rare levels as it stands."""
    parts = []
    for x in found.get("values") or []:
        if x.get("missing"):
            continue
        text = f"{x['value']}={x['label']}" if x.get("label") else x["value"]
        parts.append(f"{text} ({x['count']} rows)" if x.get("count") is not None else text)
    return ", ".join(parts)


def _range_refusal(found: dict[str, Any], low: float | None, high: float | None) -> str | None:
    """Why the file contradicts a range rule: half of the column or more lies outside it."""
    summary = found.get("summary") or {}
    median = summary.get("median")
    if median is None or (low is None and high is None):
        return None
    if (low is not None and low > median) or (high is not None and high < median):
        return (
            f"this range leaves out most rows of {found['name']}: the file holds values from "
            f"{summary.get('min'):g} to {summary.get('max'):g}; give a range that fits the column"
        )
    return None


def rule_refusal(
    ws: Workspace,
    column: str,
    source: str,
    *,
    low: float | None = None,
    high: float | None = None,
    levels: list[Any] | None = None,
) -> str | None:
    """Why the file contradicts a range or a levels rule on ``column``. Code may later cut what a
    rule leaves out and the analysis treats a value outside the levels as missing, so a wrong
    rule silently drops rows. A rule marked file lists every value the file holds; a rule that
    leaves out most rows needs a codebook, and a codebook may rule out most of a column. A level
    matches a value as a levels check reads it, so a label in place of its value matches
    nothing. A range on a column the profile read no number in reads no row, whatever its source:
    it would cover nothing, and no tool takes a dictionary rule back."""
    variables = (ws.get("data_card") or {}).get("variables") or []
    found = next((v for v in variables if v["name"] == column), {})
    if not found:
        return None
    if (low is not None or high is not None) and (found.get("summary") or {}).get("median") is None:
        return (
            f"a range reads no row of {column}: the file holds no numbers there, so the rule "
            "covers nothing and is not kept; a categorical column takes levels"
        )
    if source == "codebook":
        return None
    if reason := _range_refusal(found, low, high):
        return reason
    if not levels:
        return None
    allowed = {level_text(v) for v in levels}
    held = [x for x in found.get("values") or [] if not x.get("missing")]
    listed = [x for x in held if not is_merged(x["value"])]
    if source == "file" and (not listed or len(listed) < len(held)):
        return (
            f"the data card does not list every value of {column}, so code cannot show that a "
            "rule marked file holds: mark it model"
        )
    outside = [x for x in listed if level_text(x["value"]) not in allowed]
    if not outside:
        return None
    if source == "file":
        names = ", ".join(x["value"] for x in outside[:_SHOWN_VALUES])
        return f"the file also holds {names}: a rule marked file lists every value the file holds"
    lost = sum(x.get("count") or 0 for x in outside)
    if lost * 2 > sum(x.get("count") or 0 for x in listed):
        return (
            f"these levels leave out most rows of {column}, and the analysis would treat them as "
            f"missing; the file holds {_held_levels(found)}: list the values the column holds, "
            "as the file spells them, or give no levels"
        )
    return None


def cut_columns(ws: Workspace) -> set[str]:
    """Columns of which a recipe step can turn a value into missing."""
    steps = (ws.get("cleaning_recipe") or {}).get("steps", [])
    return {s["column"] for s in steps if s["kind"] in VALUE_CUTS}


def unknown_columns(ws: Workspace, columns: list[str]) -> list[str]:
    known = {r["column"] for r in dictionary_of(ws)}
    return [c for c in columns if c not in known]


#: Counts for the agent: a count between 1 and ``min_cell - 1`` is not shown.
small_counts_hidden = suppress_counts


__all__ = [
    "batch_outcome",
    "cut_columns",
    "has_codebook",
    "refusal_of",
    "refuse",
    "rule_refusal",
    "small_counts_hidden",
    "unknown_columns",
]
