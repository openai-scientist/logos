"""Typed reads of the workspace objects of a run, and the one way to write them.

The objects: ``intent``, ``limits``, ``sources``, ``columns``, ``identifiers``, ``profile``,
``table_model``, ``anomalies``, ``data_card``, ``dictionary``, ``source_attributes``,
``repeated_units``, ``data_checks``, ``cleaning_recipe``, ``plan_requirements``, ``questions``,
``question_map``, ``sensitive``, ``outcome``, ``leakage``, ``split``, ``pair_complete``,
``harmonisation``, ``fitness``, ``findings``, ``dispositions``, ``investigations``,
``skipped_checks`` and ``public_data``. Every value
is JSON-able aggregates; no row of a table is ever in one."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from logos_contract.handoff_dataset import Finding
from logos_engine.harness import Actor, Workspace

from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.settings import DatasetSettings

PRIMARY = "primary"

ROLES = ("key", "exposure", "outcome", "covariate", "filter", "other")
MARKS = ("file", "codebook", "code", "model", "researcher")
TIME_AXES = ("before", "concurrent", "after", "unknown")
TIME_TIERS = ("before", "concurrent", "after")  # earliest first
REQUIREMENT_KINDS = ("population", "exposure", "outcome", "covariate")
COVERAGES = ("exact", "proxy", "derived", "gap")
#: The statements of the source attributes; each has a source mark.
ATTRIBUTE_KEYS = ("measurement", "design", "sampling", "larger_set", "represents")
LIMIT_FIELDS = tuple(DatasetSettings.model_fields)
#: The category of the finding each kind of anomaly becomes; any other kind is plausibility.
_ANOMALY_CATEGORY = {
    "missing": "completeness",
    "suspect_code": "conformance",
    "text_variants": "conformance",
    "outside_scope": "conformance",
    "measure_assumed": "conformance",
    "possible_pii": "conformance",
    "token_as_missing": "conformance",
    "duplicate_keys": "conformance",
}
#: The anomaly written from a finding of the check ``missing_model``: that finding is its record.
_FOUND_BY_SCREENING = "structured_missingness"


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


def _anomaly_finding(anomaly: dict[str, Any]) -> Finding:
    kind = anomaly["kind"]
    return Finding(
        id=anomaly["id"],
        check_id=kind,
        category=_ANOMALY_CATEGORY.get(kind, "plausibility"),
        columns=anomaly.get("columns") or [],
        counts=anomaly.get("counts") or {},
    )


def put_anomalies(ws: Workspace, found: list[dict[str, Any]], drop_prefix: str = "") -> None:
    """Replace the anomalies whose id starts with ``drop_prefix`` by ``found``; others stay. Each
    becomes a finding of the same id, in the same replacement."""
    kept = [a for a in anomalies_of(ws) if not (drop_prefix and a["id"].startswith(drop_prefix))]
    by_id = {a["id"]: a for a in kept}
    by_id.update({a["id"]: a for a in found})
    put(ws, "anomalies", list(by_id.values()), Actor.code)
    findings = [_anomaly_finding(a) for a in found if a["kind"] != _FOUND_BY_SCREENING]
    put_findings(ws, findings, drop_prefix)


def findings_of(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get("findings") or [])


def put_findings(ws: Workspace, found: Sequence[Finding], drop_prefix: str = "") -> None:
    """The one way to record findings: replace those whose id starts with ``drop_prefix`` by
    ``found``, others stay. A count between 1 and ``min_cell - 1`` is stored as None."""
    min_cell = limits_of(ws).min_cell
    by_id = {
        f["id"]: f for f in findings_of(ws) if not (drop_prefix and f["id"].startswith(drop_prefix))
    }
    for finding in found:
        counts = {
            k: None if v is None or 0 < v < min_cell else v for k, v in finding.counts.items()
        }
        by_id[finding.id] = finding.model_copy(update={"counts": counts}).model_dump(mode="json")
    put(ws, "findings", list(by_id.values()), Actor.code)


def is_exploring(ws: Workspace) -> bool:
    return bool((ws.get("intent") or {}).get("exploring"))


def question_rows(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get("question_map") or [])


def question_columns(ws: Workspace) -> list[str]:
    """Columns the question map names, in order of first mention."""
    return list(dict.fromkeys(r["column"] for r in question_rows(ws) if r.get("column")))


def outcome_column(ws: Workspace) -> str | None:
    return (ws.get("outcome") or {}).get("column")


def declared_outcomes(ws: Workspace, source_id: str = PRIMARY) -> list[str]:
    """The outcome columns of the run that the table of ``source_id`` has: the outcome
    requirements of the question map, then the outcome the researcher approved."""
    present = set(columns_of(ws, source_id))
    found = [r["column"] for r in question_rows(ws) if r["kind"] == "outcome" and r["column"]]
    chosen = outcome_column(ws)
    return [c for c in dict.fromkeys([*found, chosen]) if c in present]


def dispositions_of(ws: Workspace) -> list[dict[str, Any]]:
    """The dispositions recorded for a finding that still exists."""
    ids = {f["id"] for f in findings_of(ws)}
    return [d for d in (ws.get("dispositions") or []) if d["finding_id"] in ids]


def short_list(names: list[str], shown: int = 6) -> str:
    """Names for a reason text: the first few, then how many are left."""
    head = ", ".join(names[:shown])
    return head + (f" and {len(names) - shown} more" if len(names) > shown else "")
