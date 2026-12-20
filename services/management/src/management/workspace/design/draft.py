"""A first draft of the design fields of an approved Hypothesis handoff.

``POST /design/handoff/{link_id}/designs`` takes the fields the Design Input Standard asks of the
stages before the design (the data part, each hypothesis's design fields, what the researcher
knew). Most of them are already said by the handoff and the Data Card it pins; this reads them
there so the researcher reviews a draft instead of typing the standard by hand. Nothing here is
decided: every value is a suggestion the researcher can change, and ``build_input`` still checks
the result against the snapshot and the publication."""

from __future__ import annotations

import re
from typing import Any
from uuid import UUID

from logos_question.handoff import read_snapshot
from logos_question.objects import Handed
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.models import DatasetVersion
from management.workspace import objects
from management.workspace.design import intake
from management.workspace.models import Workspace

#: the hypothesis column that names the outcome, by question family (as ``design_input.build``)
OUTCOME_ROLE = {"associate": "y", "compare": "measure", "predict": "target", "effect": "outcome"}
QUESTION_TYPE = {
    "predict": "predict",
    "compare": "compare_groups",
    "describe": "describe",
    "associate": "explore",
    "effect": "explore",
}
CLAIM = {
    "predict": "predictive",
    "describe": "descriptive",
    "associate": "associational",
    "compare": "associational",
}
DATA_ROLE = {
    "outcome": "outcome",
    "unit": "unit_key",
    "identifier": "id",
    "time": "time",
    "other": "other",
}


async def drafts(db: AsyncSession, workspace: Workspace, link_id: str) -> list[dict[str, Any]]:
    """For each snapshot of an accepted link: its hash, its hypotheses and a draft of the fields."""
    _, snapshots = await intake.received(db, workspace, link_id)
    out = []
    for snapshot in snapshots:
        document = read_snapshot(snapshot)
        out.append(
            {
                "sha256": snapshot.document_sha256,
                "hypotheses": [
                    {
                        "id": h["id"],
                        "statement": h.get("statement"),
                        "look": h.get("look"),
                        "prediction": h.get("prediction"),
                        "refuted_if": h.get("refuted_if"),
                    }
                    for h in document.get("hypotheses") or []
                ],
                "fields": await draft_fields(db, workspace, snapshot, document),
            }
        )
    return out


async def draft_fields(
    db: AsyncSession, workspace: Workspace, snapshot: Handed, document: dict[str, Any]
) -> dict[str, Any]:
    question = document.get("question") or {}
    family = question.get("family")
    data, contract = await _data_part(db, workspace, snapshot, family)
    return {
        "data": data,
        "hypotheses": [
            _hypothesis(h, question, document, contract) for h in document.get("hypotheses") or []
        ],
        "researcher": _researcher(document),
    }


async def _data_part(
    db: AsyncSession, workspace: Workspace, snapshot: Handed, family: str | None
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    binding = snapshot.data_handoff
    if binding is None:
        return None, {}
    row = await objects.creation(db, workspace.project_id, binding.object_id, binding.version)
    if row is None:
        return None, {}
    payload = (row.payload or {}).get("data") or {}
    published_id = payload.get("dataset_version_id")
    version = await db.get(DatasetVersion, UUID(published_id)) if published_id else None
    if version is None:
        return None, {}
    contract = payload.get("research_contract") or {}
    facts = contract.get("facts") or payload.get("facts") or {}
    described = {d.get("column"): d for d in contract.get("dictionary") or []}
    roles = {**(facts.get("roles") or {}), **{k: v.get("role") for k, v in described.items()}}
    known_before = facts.get("known_before") or {}
    distinct = facts.get("distinct") or {}
    forbidden = {
        column: ((c.get("value") or {}).get("reason") or c.get("rule"))
        for c in contract.get("constraints") or []
        if c.get("kind") == "forbidden_column"
        for column in c.get("columns") or []
    }
    rows = int(version.row_count)
    dictionary = [
        _column(name, described.get(name) or {}, roles.get(name), known_before.get(name),
                distinct.get(name), forbidden.get(name), family,
                binary_outcome=contract.get("positive_class") is not None)
        for name in version.column_names or []
    ]  # fmt: skip
    unit_keys = [c["name"] for c in dictionary if c["role"] == "unit_key"]
    times = [c["name"] for c in dictionary if c["role"] == "time"]
    time_order = next((t for t in times if (distinct.get(t) or 0) > 1), None)
    datasheet = (contract.get("context") or {}).get("datasheet") or {}
    seal = facts.get("seal") or {}
    data: dict[str, Any] = {
        "workspace_id": binding.workspace_id,
        "clean_version_id": published_id,
        "sha256": version.sha256,
        "rows": rows,
        "source": _text(
            f"{payload.get('dataset') or 'Dataset'} v{payload.get('version_number') or '?'}, "
            "the published Data Card"
        ),
        "unit": _text(datasheet.get("unit_of_observation"), "one row of the dataset"),
        "unit_keys": unit_keys,
        "one_row_per_unit": (distinct.get(unit_keys[0]) == rows) if len(unit_keys) == 1 else None,
        "time_zero": f"The snapshot recorded in {times[0]}" if times else None,
        "time_order_column": time_order,
        "dictionary": dictionary,
    }
    if seal.get("method"):
        data["sealed"] = {
            "method": str(seal["method"]),
            "rows": int(seal.get("confirmation_rows") or 0),
            "opened": bool(seal.get("rows_seen")),
        }
    return data, contract


def _column(
    name: str,
    described: dict[str, Any],
    role: str | None,
    known_before: bool | None,
    distinct: int | None,
    forbidden: str | None,
    family: str | None,
    *,
    binary_outcome: bool = False,
) -> dict[str, Any]:
    design_role = DATA_ROLE.get(role or "") or (
        ("candidate_predictor" if family == "predict" else "covariate")
        if role == "measure"
        else "other"
    )
    if design_role == "time":
        kind = "date"
    elif design_role in ("unit_key", "id"):
        kind = "id"
    elif distinct == 2 or (design_role == "outcome" and binary_outcome):
        kind = "binary"
    elif described.get("unit") or distinct is None or distinct > 10:
        kind = "numeric"
    else:
        kind = "categorical"
    if design_role == "outcome":
        measured = "at_outcome"
    elif design_role == "time":
        measured = "at_time_zero"
    elif known_before is True:
        measured = "before_time_zero"
    elif known_before is False:
        measured = "after_time_zero"
    else:
        measured = "unknown"
    column: dict[str, Any] = {
        "name": name,
        "meaning": _text(described.get("meaning"), f"The column {name}"),
        "kind": kind,
        "unit": described.get("unit"),
        "role": design_role,
        "measured": measured,
        "sensitive": role == "identifier",
    }
    if forbidden:
        column["forbidden_reason"] = forbidden
    return column


def _hypothesis(
    h: dict[str, Any], question: dict[str, Any], document: dict[str, Any], contract: dict
) -> dict[str, Any]:
    family = question.get("family")
    columns = h.get("columns") or {}
    named = columns.get(OUTCOME_ROLE.get(family or ""), []) if family else []
    outcome = (named[0] if named else None) or contract.get("outcome")
    question_type = QUESTION_TYPE.get(family or "", "explore")
    predictors = columns.get("predictors") or columns.get("x") or []
    if question_type == "predict":
        contrast = {
            "kind": "models",
            "text": _text(
                f"A model with {', '.join(predictors)} against a baseline without them"
                if predictors
                else None,
                "The proposed model against a baseline",
            ),
        }
    elif question_type == "compare_groups":
        contrast = {"kind": "groups", "text": "The groups the hypothesis compares"}
    else:
        contrast = {"kind": "none", "text": "No comparison"}
    chain = h.get("chain") or {}
    if h.get("look") == "after":
        origin = {"kind": "exploration"}
    elif chain.get("theory_grounds"):
        origin = {"kind": "literature"}
    else:
        origin = {"kind": "theory"}
    test = h.get("test") or {}
    prediction = h.get("prediction") or test.get("supports") or test.get("direction")
    spec: dict[str, Any] = {
        "id": h["id"],
        "question_type": question_type,
        "claim": CLAIM.get(family or "", "exploratory"),
        "population": {
            "text": _text(
                question.get("population"),
                ((document.get("intake") or {}).get("scope") or "The units of the dataset"),
            )
        },
        "contrast": contrast,
        "direction": _direction(prediction, question_type),
        "origin": origin,
    }
    if outcome and question_type not in ("explore", "cluster"):
        spec["outcome"] = {"column": outcome, "positive_class": contract.get("positive_class")}
        if horizon := _horizon(outcome):
            spec["outcome"]["horizon"] = horizon
    if isinstance(chain.get("mechanism"), str) and chain["mechanism"].strip():
        spec["mechanism"] = chain["mechanism"].strip()
    return spec


_UNITS = {"d": "days", "w": "weeks", "m": "months", "y": "years"}


def _horizon(column: str) -> str | None:
    """When an outcome named for a window is read: ``churn_next_30d`` is read within 30 days."""
    found = re.search(r"next_?(\d+)\s*([dwmy])", column.lower())
    return f"Within {found[1]} {_UNITS[found[2]]} of the snapshot" if found else None


def _direction(prediction: Any, question_type: str) -> str:
    text = str(prediction or "").lower()
    if re.search(r"(>|increase|higher|improv|raise|gain|better)", text):
        return "increase"
    if re.search(r"(<|decrease|lower|reduc|declin|worse|drop)", text):
        return "decrease"
    if re.search(r"(differ|!=|≠)", text):
        return "differ"
    return "increase" if question_type == "predict" else "none"


def _researcher(document: dict[str, Any]) -> dict[str, Any]:
    intake_ = document.get("intake") or {}
    purpose = document.get("purpose") or {}
    looked = any(h.get("look") == "after" for h in document.get("hypotheses") or [])
    known = (
        "The published Data Card and the exploration recorded in the Data and Hypothesis stages"
        if looked
        else "The published Data Card and the hypothesis handoff; no outcome was looked at"
    )
    out: dict[str, Any] = {"prior_knowledge": known}
    if isinstance(purpose.get("if_a"), str) and purpose["if_a"].strip():
        out["intended_use"] = purpose["if_a"].strip()
    elif isinstance(intake_.get("problem"), str) and intake_["problem"].strip():
        out["intended_use"] = intake_["problem"].strip()
    return out


def _text(value: Any, fallback: str = "") -> str:
    text = " ".join(str(value).split()) if isinstance(value, str) else ""
    return text if len(text) >= 3 else fallback
