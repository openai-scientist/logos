"""What several tools and guards share."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

from logos_engine.harness import Workspace
from logos_engine.harness.tool_rules import ToolRule, observation
from logos_tables.checks import level_text
from logos_tables.profiling import is_merged
from logos_tables.quality import suppress_counts
from logos_tables.screening.registry import CHECKS as SCREENING_CHECKS
from pydantic import BaseModel, ValidationError

from logos_dataset.data.recipe import VALUE_CUTS
from logos_dataset.documents import documents_of
from logos_dataset.workspace import (
    CROSS_PREFIX,
    PRIMARY,
    dictionary_of,
    limits_of,
    variable_shown,
)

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
    "mixed_unit",
    "blank_meaning",
    "measure_assumed",
    "scale_outside",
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
    if check_id in CODE_CHECK_IDS or str(check_id).startswith(CROSS_PREFIX):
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


def on(model: type[BaseModel], read: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """``read`` for the arguments of a call whose tool has a schema of its own: they arrive as a
    dict. Arguments that do not parse give ``None``, which the loop shows as plain JSON."""

    def parsed(args: Any) -> Any:
        try:
            return read(args if isinstance(args, model) else model.model_validate(args))
        except ValidationError:
            return None

    return parsed


def enum_of(node: dict[str, Any], values: Iterable[str]) -> None:
    """Close the choice a schema property offers to ``values``; with none, it stays open."""
    if listed := list(values):
        node["enum"] = listed


def refused_entry(
    entry: str, found: Sequence[tuple[ToolRule, str]], note: str | None = None
) -> dict[str, Any]:
    """One refused entry of a batch call: which entry, each broken rule with its fix. A note says
    why the entry stands as it does (a rule its passage cannot back is marked model)."""
    seen = observation(found)
    return {"entry": entry, **seen, "error": f"{note}; {seen['error']}" if note else seen["error"]}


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


def _held_levels(found: dict[str, Any], min_cell: int) -> str:
    """The levels a column holds as the data card publishes them: each listed value with its
    label and its row count when the card shows one, and the merged entry of the rare levels as
    it stands."""
    parts = []
    for x in variable_shown(found, min_cell).get("values") or []:
        if x.get("missing"):
            continue
        text = f"{x['value']}={x['label']}" if x.get("label") else x["value"]
        parts.append(f"{text} ({x['count']} rows)" if x.get("count") is not None else text)
    return ", ".join(parts)


def _holds_numbers(found: dict[str, Any]) -> bool:
    """Whether a range reads any row of the column: the profile read numbers in it, or a value
    the card lists is a number, as a range check reads a cell."""
    summary = found.get("summary") or {}
    if summary.get("median") is not None or (
        "levels_withheld" in found.get("flags", [])
        and any(summary.get(key) is not None for key in ("mean", "sd"))
    ):
        return True
    for x in found.get("values") or []:
        if x.get("missing"):
            continue
        try:
            float(str(x["value"]))
        except ValueError:
            continue
        return True
    return False


def _range_refusal(found: dict[str, Any], low: float | None, high: float | None) -> str | None:
    """Why the file contradicts a range rule: half of the column or more lies outside it."""
    summary = found.get("summary") or {}
    median = summary.get("median")
    if median is None or (low is None and high is None):
        return None
    if (low is not None and low > median) or (high is not None and high < median):
        # the lowest and highest value of an identifier are one row each
        held = (
            ""
            if found.get("kind") == "identifier"
            else f": the file holds values from {summary.get('min'):g} to {summary.get('max'):g}"
        )
        return (
            f"this range leaves out most rows of {found['name']}{held}; give a range that fits "
            "the column"
        )
    return None


def _label_refusal(found: dict[str, Any], levels: list[Any] | None, min_cell: int) -> str | None:
    """Why the levels of a codebook rule are not values of the column: a level is the label of a
    value and no value itself, or the card lists every value and the rule names none of them. A
    codebook may rule out most of a column, but only by naming values the file can hold."""
    if not levels:
        return None
    entries = found.get("values") or []
    spelled = {level_text(x["value"]) for x in entries} | {
        level_text(v) for v in found.get("missing_values") or []
    }
    allowed = {level_text(v) for v in levels}
    labels = {level_text(x["label"]) for x in entries if x.get("label")}
    listed_all = bool(entries) and not any(is_merged(x["value"]) for x in entries)
    if ((allowed & labels) - spelled) or (listed_all and not allowed & spelled):
        return (
            f"these levels are not values of {found['name']}; the file holds "
            f"{_held_levels(found, min_cell)}: list the values as the file spells them, not "
            "their labels"
        )
    return None


#: The marks of a rule no passage backs. Such a rule that fails on more than
#: ``check_fail_share_max`` of the rows it reads is not kept: a wrong rule is far likelier than
#: that many wrong values, and a rule left standing keeps the data checks open.
UNBACKED_MARKS = ("model", "file")


def wide_rule_refusal(held: str, mark: str) -> str:
    """Why a rule marked ``mark`` is not kept when ``held`` (a count from code) fail it."""
    return (
        f"{held} fail this rule, more than check_fail_share_max of the rows it reads, so a rule "
        f"marked {mark} is not kept: a column that many rows leave empty takes no not_missing "
        "check, a range or levels holds the values the file holds, and a rule the documentation "
        "states is marked codebook with its quote"
    )


LEVELS_WITHHELD_GAP = "Not computed on the Local Node: value_labels (levels withheld)."


def withheld_levels(ws: Workspace, columns: list[str]) -> bool:
    return any(
        v["name"] in columns and "levels_withheld" in v.get("flags", [])
        for v in (ws.get("data_card") or {}).get("variables", [])
    )


def rule_refusal(
    ws: Workspace,
    column: str,
    source: str,
    *,
    low: float | None = None,
    high: float | None = None,
    levels: list[Any] | None = None,
) -> str | None:
    """Why the file contradicts a range or a levels rule on ``column``. Code cuts what a rule
    the researcher confirmed leaves out, so a wrong rule can drop rows. A rule marked file lists
    every value the file holds; a rule that leaves out most rows needs a codebook, and a codebook
    may rule out most of a column. A level matches a value as a levels check reads it, so a label
    in place of its value matches nothing and is refused whatever the source. A level the column
    does not hold is refused unless a codebook states it (a level nobody chose is still a level of
    the scale) or the card merges rare values, which may hide it. A range on a column
    the profile read no number in reads no row, whatever its source: it would cover nothing, and
    no tool takes a dictionary rule back. A text column whose values are numbers but for a few
    labels ("Less than 1 year") holds numbers, and a range reads them."""
    variables = (ws.get("data_card") or {}).get("variables") or []
    found = next((v for v in variables if v["name"] == column), {})
    if not found:
        return None
    if levels and "levels_withheld" in found.get("flags", []):
        return LEVELS_WITHHELD_GAP
    if (low is not None or high is not None) and not _holds_numbers(found):
        return (
            f"a range reads no row of {column}: the file holds no numbers there, so the rule "
            "covers nothing and is not kept; a categorical column takes levels"
        )
    min_cell = limits_of(ws).min_cell
    if source == "codebook":
        return _label_refusal(found, levels, min_cell)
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
    if outside and source == "file":
        names = ", ".join(x["value"] for x in outside[:_SHOWN_VALUES])
        return f"the file also holds {names}: a rule marked file lists every value the file holds"
    lost = sum(x.get("count") or 0 for x in outside)
    if lost * 2 > sum(x.get("count") or 0 for x in listed):
        return (
            f"these levels leave out most rows of {column}, so most of its values would be "
            f"reported as breaking the rule; the file holds {_held_levels(found, min_cell)}: list "
            "the values the column holds, as the file spells them, or give no levels"
        )
    spelled = {level_text(x["value"]) for x in found.get("values") or []} | {
        level_text(v) for v in found.get("missing_values") or []
    }
    absent = [str(v) for v in levels if level_text(v) not in spelled]
    if absent and listed and len(listed) == len(held):
        return (
            f"{column} holds no value {', '.join(absent[:_SHOWN_VALUES])}; the file holds "
            f"{_held_levels(found, min_cell)}: list the values as the file spells them"
        )
    return None


def cut_columns(ws: Workspace) -> set[str]:
    """Columns of which a recipe step can turn a value into missing."""
    steps = (ws.get("cleaning_recipe") or {}).get("steps", [])
    return {s["column"] for s in steps if s["kind"] in VALUE_CUTS}


def already_cut(columns: Iterable[str]) -> str:
    """Why these columns cannot be a question variable, and how their cut is taken back."""
    return (
        f"the recipe already cuts values of {', '.join(sorted(columns))}; a question column is "
        "never cut. To ask about it, take the cut back first: for a cast, or a set_missing_codes "
        "step for a word read as missing, send that step to write_recipe_step with withdraw true; "
        "any other cut leaves the recipe when the rule it cuts by is corrected"
    )


def owned_by_researcher(ws: Workspace, check: dict[str, Any]) -> bool:
    """Whether only the researcher may change this rule: the researcher confirmed it, or it is a
    codebook rule that fails, which stays a proposal and a limit until the researcher answers."""
    mark = check.get("source_mark")
    if mark == "researcher":
        return True
    if mark != "codebook":
        return False
    run = ((ws.get("data_checks") or {}).get("runs") or {}).get(check["id"]) or {}
    return run.get("status") == "fail"


OWNED_RULE = (
    "the researcher owns this rule (they confirmed it, or a codebook states it and the data "
    "break it), so only the researcher changes it. Leave it, or propose a check under another id "
    "and ask the researcher with confirm_rule"
)


def key_columns(ws: Workspace) -> set[str]:
    """The columns of the primary table that identify rows: the ones code found to be identifiers,
    and a column whose key role the researcher confirmed. A role the model typed counts for
    nothing."""
    found = set((ws.get("identifiers") or {}).get(PRIMARY, []))
    return found | {
        r["column"] for r in dictionary_of(ws) if r.get("role") == "key" and r.get("key_confirmed")
    }


def profiled_type(ws: Workspace, column: str) -> str | None:
    """The type the profile gave ``column``; none for an identifier, whose numbers are labels with
    no unit or range."""
    variables = (ws.get("data_card") or {}).get("variables", [])
    found = next((v for v in variables if v["name"] == column), {})
    return None if found.get("kind") == "identifier" else found.get("type")


def numeric_columns(ws: Workspace) -> set[str]:
    """The dictionary columns the unit, range and cut rules read as numbers: typed numeric, or
    typed ordinal while the file holds numbers there, since calling a scale ordered leaves its
    values and what they can get wrong as they are."""
    return {
        r["column"]
        for r in dictionary_of(ws)
        if r.get("type") == "numeric"
        or (r.get("type") == "ordinal" and profiled_type(ws, r["column"]) == "numeric")
    }


def unknown_columns(ws: Workspace, columns: list[str]) -> list[str]:
    known = {r["column"] for r in dictionary_of(ws)}
    return [c for c in columns if c not in known]


#: Counts for the agent: a count between 1 and ``min_cell - 1`` is not shown.
small_counts_hidden = suppress_counts


__all__ = [
    "OWNED_RULE",
    "batch_outcome",
    "cut_columns",
    "enum_of",
    "on",
    "has_codebook",
    "key_columns",
    "owned_by_researcher",
    "refusal_of",
    "refused_entry",
    "refuse",
    "rule_refusal",
    "small_counts_hidden",
    "unknown_columns",
]
