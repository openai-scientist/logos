"""Data issues an Explore Workspace sends the data Workspace, with the evidence LOGOS measured.

The researcher picks an effect of a cell (rows the code dropped that only some values mark, or
cells it blanked) and says what is wrong. The request goes to the Workspace that published the
version, as a ``data_issue`` request of the Study (``objects.create_request``): it carries the
column, the values and how many rows hold them, never the rows, which the data Workspace has.
The same column and values sent again while the first request is open is counted on it, not sent
twice.

An open issue reaches a cell when the cell read the same version, its code names the column and
the code did not drop or blank those values there: the cell may count values the data Workspace
was told are wrong.
"""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any
from uuid import UUID

from logos_data.objects import Finding
from logos_dataset.cleaning import current
from logos_dataset.findings import CODE_KINDS
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.workspace import objects
from management.workspace.data.lifecycle import core_items
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import append_record

ISSUE = "data_issue"
SEEN = "issue.seen_in"
#: A request still waiting for, or given, the data Workspace's approval.
OPEN = ("proposed", "approved")


def issue_key(column: str, values: Iterable[Any]) -> str:
    """The same column and values, in any order, give the same key."""
    shown = sorted(json.dumps(v, sort_keys=True, ensure_ascii=False) for v in values)
    return hashlib.sha256(json.dumps([column, shown]).encode()).hexdigest()


def evidence_of(cell: Mapping[str, Any], effect_index: int) -> dict[str, Any]:
    """The column, the values and the rows of one effect of ``cell``: rows dropped that only
    some values mark, or cells blanked. 422 for another effect."""
    effects = (cell.get("effects") or {}).get("effects") or []
    if not 0 <= effect_index < len(effects):
        raise APIError(422, "EXPLORE_EFFECT_NOT_FOUND", "The cell has no such effect")
    effect = effects[effect_index]
    if effect.get("kind") == "rows_dropped" and effect.get("marks"):
        mark = effect["marks"][0]
        column, counted, rows = mark["column"], mark.get("values") or [], effect.get("dropped")
    elif effect.get("kind") == "cells_blanked":
        column = effect.get("source") or effect.get("column")
        counted, rows = effect.get("values") or [], effect.get("count")
    else:
        raise APIError(
            422,
            "EXPLORE_EFFECT_NOT_REPORTABLE",
            "Only rows dropped that some values mark, or cells blanked, name the data at fault",
        )
    values = [v["value"] for v in counted]
    if not column or not values:
        raise APIError(422, "EXPLORE_EFFECT_NOT_REPORTABLE", "The effect names no value")
    return {
        "column": str(column),
        "values": values,
        "counts": [{"value": v["value"], "count": int(v.get("count") or 0)} for v in counted],
        "rows": int(rows or 0),
        "effect_kind": effect["kind"],
        "code_line": effect.get("code"),
        "dataset_version_id": cell.get("dataset_version_id"),
        "issue_key": issue_key(str(column), values),
    }


def preview(target: Workspace, body: Mapping[str, Any]) -> dict[str, Any]:
    """What the data Workspace is shown of a data issue: its evidence, as a key and params."""
    evidence = body.get("evidence") or {}
    return {
        "available": True,
        "key": "data_issue.preview",
        "params": {k: evidence.get(k) for k in ("column", "values", "rows")},
    }


objects.register_impact_preview("data", ISSUE, preview)


async def _requests(db: AsyncSession, workspace: Workspace) -> list[StudyRecord]:
    """The data issues ``workspace`` sent, as first written."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.study_id == workspace.project_id,
            StudyRecord.object_kind == ISSUE,
            StudyRecord.version == 1,
        )
        .order_by(StudyRecord.seq)
    )
    sent = str(workspace.id)
    return [
        r for r in rows if ((r.payload or {}).get("data") or {}).get("from_workspace_id") == sent
    ]


async def _seen(db: AsyncSession, workspace: Workspace) -> dict[str, int]:
    """How many more cells showed each issue after it was sent."""
    rows = await db.scalars(
        select(StudyRecord).where(
            StudyRecord.workspace_id == workspace.id, StudyRecord.kind == SEEN
        )
    )
    counted: dict[str, int] = {}
    for row in rows:
        issue = str((row.payload or {}).get("issue_object_id"))
        counted[issue] = counted.get(issue, 0) + 1
    return counted


async def open_issues(db: AsyncSession, workspace: Workspace) -> list[dict[str, Any]]:
    """The data issues ``workspace`` sent that are still open, oldest first."""
    seen = await _seen(db, workspace)
    out = []
    for row in await _requests(db, workspace):
        status = await objects.status_of(db, workspace.project_id, row.object_id, 1)
        if status not in OPEN:
            continue
        data = (row.payload or {}).get("data") or {}
        out.append(
            {
                "object_id": row.object_id,
                "status": status,
                "message": data.get("message"),
                "evidence": data.get("evidence") or {},
                "seen_in": 1 + seen.get(row.object_id, 0),
            }
        )
    return out


async def report(
    db: AsyncSession,
    workspace: Workspace,
    user_id: UUID,
    cell_row: StudyRecord,
    effect_index: int,
    message: str,
) -> dict[str, Any]:
    """Send the data Workspace a data issue from one effect of a cell, or count the cell on the
    issue already open for the same column and values."""
    cell = (cell_row.payload or {}).get("data") or {}
    if cell.get("status") != "ok":
        raise APIError(409, "EXPLORE_PARENT_UNANSWERED", "Report from an answered cell")
    evidence = evidence_of(cell, effect_index)
    cell_ref = objects.ref(cell_row.object_kind, cell_row.object_id, cell_row.version)
    for item in await open_issues(db, workspace):
        if item["evidence"].get("issue_key") == evidence["issue_key"]:
            await append_record(
                db,
                workspace.id,
                kind=SEEN,
                payload={"issue_object_id": item["object_id"], "cell": cell_row.object_id},
                actor_kind="user",
                actor_user_id=user_id,
                refs=[objects.ref(ISSUE, item["object_id"], 1), cell_ref],
            )
            return {**item, "seen_in": item["seen_in"] + 1, "sent": False}
    version = await db.get(DatasetVersion, UUID(str(cell.get("dataset_version_id"))))
    owner = ((version.source_details or {}) if version is not None else {}).get("workspace_id")
    target = None if owner is None else await db.get(Workspace, UUID(str(owner)))
    if target is None or target.project_id != workspace.project_id:
        raise APIError(
            409,
            "EXPLORE_NO_DATA_WORKSPACE",
            "No data Workspace of this Study published the version",
        )
    made = await objects.create_request(
        db,
        workspace,
        target,
        kind=ISSUE,
        message=message.strip(),
        based_on=[cell_ref],
        actor_user_id=user_id,
        extra={"evidence": evidence},
    )
    return {
        "object_id": made.object_id,
        "status": "proposed",
        "message": message.strip(),
        "evidence": evidence,
        "seen_in": 1,
        "sent": True,
    }


def _names(code: str) -> set[str]:
    """The strings the code writes: the columns it names."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return set()
    return {
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }


def _handled(cell: Mapping[str, Any], column: str, values: list[Any]) -> bool:
    """The cell's code dropped or blanked some of ``values`` in ``column``."""
    wanted = {json.dumps(v, sort_keys=True) for v in values}
    for effect in (cell.get("effects") or {}).get("effects") or []:
        if effect.get("kind") == "rows_dropped":
            marked = [m for m in effect.get("marks") or [] if m.get("column") == column]
            counted = [v["value"] for m in marked for v in m.get("values") or []]
        elif effect.get("kind") == "cells_blanked" and column in (
            effect.get("source"),
            effect.get("column"),
        ):
            counted = [v["value"] for v in effect.get("values") or []]
        else:
            continue
        if wanted & {json.dumps(v, sort_keys=True) for v in counted}:
            return True
    return False


def reaching(cell: Mapping[str, Any], issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The open issues that reach ``cell``."""
    if cell.get("status") != "ok":
        return []
    named = _names(str(cell.get("code") or ""))
    out = []
    for item in issues:
        evidence = item["evidence"]
        column = evidence.get("column")
        if (
            evidence.get("dataset_version_id") == cell.get("dataset_version_id")
            and column in named
            and not _handled(cell, column, list(evidence.get("values") or []))
        ):
            out.append(
                {
                    "object_id": item["object_id"],
                    "status": item["status"],
                    "column": column,
                    "values": evidence.get("values"),
                    "rows": evidence.get("rows"),
                    "seen_in": item["seen_in"],
                }
            )
    return out


# ---- the findings a version was published with --------------------------------------------


async def version_findings(db: AsyncSession, version_ids: Iterable[str]) -> dict[str, list[dict]]:
    """For each version, the findings its label lists as limitations, as the data Workspace that
    published it holds them: what was found and left undecided when the version was made."""
    out: dict[str, list[dict]] = {}
    for version_id in set(version_ids):
        try:
            version = await db.get(DatasetVersion, UUID(str(version_id)))
        except ValueError:
            version = None
        label = (version.quality_label or {}) if version is not None else {}
        listed = {
            str(f): str(item.get("code"))
            for item in label.get("limitations") or []
            for f in item.get("findings") or []
        }
        source = (version.source_details or {}).get("workspace_id") if version else None
        if not listed or not source:
            out[str(version_id)] = []
            continue
        held = current(
            [i for i in await core_items(db, UUID(str(source))) if isinstance(i, Finding)]
        )
        out[str(version_id)] = [
            {
                "finding_id": f.id,
                "kind": f.kind,
                "columns": list(f.columns),
                "limitation": listed[f.id],
                "statistic": {
                    k: f.statistics[k] for k in ("name", "value") if k in (f.statistics or {})
                },
                "rows": (f.counts or {}).get("n_rows"),
                "readings": list((f.statistics or {}).get("readings") or []),
                **_ask_again(f),
            }
            for f in held
            if f.id in listed
        ]
    return out


def _ask_again(finding: Finding) -> dict[str, Any]:
    """For a code the data Workspace found (``CODE_KINDS``): the ``missing_values`` a question
    asked again would carry to read it as missing. The researcher decides; nothing is sent."""
    if finding.kind not in CODE_KINDS or not finding.columns:
        return {}
    stats = finding.statistics or {}
    if "value" in stats:
        value = stats["value"]
        values = [int(value) if float(value).is_integer() else value]
    else:
        values = list(stats.get("words") or [])
    if not values:
        return {}
    return {"ask_again": {"missing_values": [{"column": finding.columns[0], "values": values}]}}


def findings_reaching(cell: Mapping[str, Any], findings: list[dict[str, Any]]) -> list[dict]:
    """The findings of the cell's version on a column its code names and did not drop or blank
    anything of."""
    if cell.get("status") != "ok":
        return []
    named = _names(str(cell.get("code") or ""))
    touched = _touched(cell)
    return [
        {**item, "column": column}
        for item in findings
        for column in item["columns"][:1]
        if column in named and column not in touched
    ]


def _touched(cell: Mapping[str, Any]) -> set[str]:
    """The columns of which the cell's code dropped rows by a value or blanked cells."""
    out: set[str] = set()
    for effect in (cell.get("effects") or {}).get("effects") or []:
        if effect.get("kind") == "rows_dropped":
            out |= {str(m.get("column")) for m in effect.get("marks") or []}
        elif effect.get("kind") == "cells_blanked":
            out |= {str(effect.get(k)) for k in ("source", "column") if effect.get(k)}
    return out
