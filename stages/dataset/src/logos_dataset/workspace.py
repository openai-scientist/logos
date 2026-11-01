"""Typed reads of the workspace objects of a run, and the one way to write them.

The objects: ``intent``, ``limits``, ``sources``, ``columns``, ``identifiers``, ``profile``,
``table_model``, ``anomalies``, ``data_card``, ``dictionary``, ``source_attributes``,
``repeated_units``, ``data_checks``, ``cleaning_recipe``, ``plan_requirements``, ``questions``,
``question_map``, ``outcome``, ``leakage``, ``split``, ``harmonisation``, ``fitness`` and
``public_data``. Every value is JSON-able aggregates; no row of a table is ever in one."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Actor, Workspace

from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.settings import DatasetSettings

PRIMARY = "primary"

ROLES = ("key", "exposure", "outcome", "covariate", "filter", "other")
EXPLANATORY = ("exposure", "covariate")
MARKS = ("file", "codebook", "code", "model", "researcher")
TIME_AXES = ("before", "concurrent", "after", "unknown")
KEY_SCOPES = ("within_source", "across_sources")
REQUIREMENT_KINDS = ("population", "exposure", "outcome", "covariate")
COVERAGES = ("exact", "proxy", "derived", "gap")
ATTRIBUTE_CHOICES = {
    "measurement": ("self_report", "instrument", "administrative"),
    "design": ("cross_section", "panel", "repeated_cross_section"),
    "sampling": ("probability", "self_selected", "census", "unknown"),
}
#: The statements of the source attributes; each has a source mark.
ATTRIBUTE_KEYS = ("measurement", "design", "sampling", "larger_set", "represents")
LIMIT_FIELDS = (
    "min_cell",
    "max_levels",
    "exploration_fraction",
    "reserve_fraction",
    "split_min_rows",
    "split_effect_size",
    "split_alpha",
    "split_power",
    "missing_pattern_high",
    "missing_pattern_low",
    "leakage_threshold",
    "harmonise_min_overlap",
    "order_violation_max",
    "ordinal_max_levels",
    "discover",
    "discover_passes",
    "discover_per_source",
    "discover_max_shown",
    "discover_max_bytes",
)


def put(ws: Workspace, name: str, value: Any, actor: Actor = Actor.agent) -> None:
    """Write a new version of ``name``; the value goes through ``to_jsonable``."""
    ws.put(name, to_jsonable(value), actor)


def limits_of(ws: Workspace) -> DatasetSettings:
    """The thresholds the prelude copied from the settings; a missing one has its default."""
    return DatasetSettings.model_validate(ws.get("limits") or {})


def sources_of(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get("sources") or [])


def source_ids(ws: Workspace, role: str | None = None) -> list[str]:
    return [s["id"] for s in sources_of(ws) if role is None or s["role"] == role]


def columns_of(ws: Workspace, source_id: str = PRIMARY) -> list[str]:
    """The column names of a source, in file order."""
    return list((ws.get("columns") or {}).get(source_id, []))


def dictionary_of(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get("dictionary") or [])


def row_of(ws: Workspace, column: str) -> dict[str, Any] | None:
    return next((r for r in dictionary_of(ws) if r["column"] == column), None)


def roles_of(ws: Workspace) -> dict[str, str]:
    return {r["column"]: r.get("role") or "other" for r in dictionary_of(ws)}


DESIGN_ROLES = ("weight", "cluster", "strata")
#: The profile flag that makes a column a candidate for each design role.
DESIGN_FLAGS = {
    "possible_weight": "weight",
    "possible_cluster": "cluster",
    "possible_strata": "strata",
}


def survey_answers(ws: Workspace) -> dict[str, str]:
    """What the researcher said each column is: a design role, or ``none``. No answer, no entry."""
    return dict((ws.get("survey_design") or {}).get("answers", {}))


def survey_design(ws: Workspace) -> dict[str, str]:
    """The survey design the researcher's answers describe: role -> column."""
    return {role: c for c, role in survey_answers(ws).items() if role in DESIGN_ROLES}


def anomalies_of(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get("anomalies") or [])


def put_anomalies(ws: Workspace, found: list[dict[str, Any]], drop_prefix: str = "") -> None:
    """Replace the anomalies whose id starts with ``drop_prefix`` by ``found``; others stay."""
    kept = [a for a in anomalies_of(ws) if not (drop_prefix and a["id"].startswith(drop_prefix))]
    by_id = {a["id"]: a for a in kept}
    by_id.update({a["id"]: a for a in found})
    put(ws, "anomalies", list(by_id.values()), Actor.code)


def is_exploring(ws: Workspace) -> bool:
    return bool((ws.get("intent") or {}).get("exploring"))


def question_rows(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get("question_map") or [])


def question_columns(ws: Workspace) -> list[str]:
    """Columns the question map names, in order of first mention."""
    return list(dict.fromkeys(r["column"] for r in question_rows(ws) if r.get("column")))


def outcome_column(ws: Workspace) -> str | None:
    return (ws.get("outcome") or {}).get("column")


def short_list(names: list[str], shown: int = 6) -> str:
    """Names for a reason text: the first few, then how many are left."""
    head = ", ".join(names[:shown])
    return head + (f" and {len(names) - shown} more" if len(names) > shown else "")
