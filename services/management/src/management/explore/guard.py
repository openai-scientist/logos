"""Project Explore integration for the independent data checks."""

import hashlib
import io
import json

import pandas as pd

from management.core.errors import APIError
from management.explore import data_checks


def data_tables(tables, reads):
    return [
        data_checks.DataTable(
            source_id=table["source_id"],
            frame=pd.read_parquet(io.BytesIO(read.parquet)),
            metadata=table,
            complete=True,
        )
        for table, read in zip(tables, reads, strict=True)
    ]


def result_data(answer):
    rows = answer.get("rows")
    count = answer.get("row_count")
    frame = pd.DataFrame(rows) if isinstance(rows, list) and count == len(rows) else None
    return data_checks.DataResult(frame=frame, used_sources=None)


def metadata(result, tables, *, outcome, df_version=None):
    return {
        "outcome": outcome,
        "clarification": {
            "kind": "metric_definition"
            if any(
                c.get("code") == "metric" and c.get("status") == "blocked" for c in result.checks
            )
            else "rephrase",
            "question": result.clarification,
            "choices": [],
        }
        if result.clarification
        else None,
        "verification": {
            "status": result.status,
            "reasons": result.reasons,
            "checks": result.checks,
        },
        "provenance": {
            "selected_sources": [
                {k: v for k, v in t.items() if k not in {"_explore", "hidden_columns"}}
                for t in tables
            ],
            "loaded_sources": [
                {k: v for k, v in t.items() if k not in {"_explore", "hidden_columns"}}
                for t in tables
            ],
            "used_sources": None,
            "execution_source_evidence": "unavailable",
            "constraints": result.constraints,
            "df_version": df_version,
        },
    }


def store(tables, value):
    if tables:
        tables[0]["_explore"] = value


def confirmation(parent, body, tables):
    previous = (parent.tables or [{}])[0].get("_explore", {}) if parent else {}
    supplied = body.clarification_confirmation
    if supplied is None:
        if previous.get("outcome") == "clarification":
            raise APIError(
                422, "CONFIRMATION_REQUIRED", "Confirm the requested definition explicitly."
            )
        return body.question, None
    expected_kind = "report" if body.__class__.__name__ == "SessionAnalyze" else "answer"
    if (
        not parent
        or parent.kind != expected_kind
        or previous.get("outcome") != "clarification"
        or (previous.get("clarification") or {}).get("kind") != "metric_definition"
        or not supplied.confirmed
    ):
        raise APIError(422, "INVALID_CONFIRMATION", "Confirmation requires a clarification step.")
    constraints = dict(previous.get("provenance", {}).get("constraints") or {})
    if not constraints.get("metric"):
        raise APIError(
            422, "INVALID_CONFIRMATION", "This clarification does not request a metric definition."
        )
    source = next((t for t in tables if t["source_id"] == supplied.source_id), None)
    if not source or supplied.metric_column not in source["columns"]:
        raise APIError(422, "INVALID_CONFIRMATION", "The selected source or column is unavailable.")
    constraints.update(
        source_id=supplied.source_id, metric_column=supplied.metric_column, metric_confirmed=True
    )
    return parent.question, constraints


def engine_question(question, constraints, tables):
    if constraints and constraints.get("metric_confirmed"):
        question += (
            f"\nUser-confirmed definition: {constraints['metric']} is column "
            f"{constraints['metric_column']} in source {constraints['source_id']}."
        )
    if (
        constraints
        and constraints.get("source_mode") == "compare"
        and constraints.get("comparison_column")
    ):
        labels = [f"{table['name']}: {table['source_id']}" for table in tables]
        question += (
            "\nFor this separate-source comparison, return one row per source with a "
            "source column containing exactly the corresponding source ID and one numeric "
            "column containing that source's result. Source IDs by input table: "
            + "; ".join(labels)
            + ". Do not combine the sources."
        )
    return question


def follow_up(question, parent_question):
    """A follow-up as the engine reads it: what the earlier question settled stays settled."""
    return (
        f"{question}\n\nThis follows up on the question: {json.dumps(parent_question)}\n"
        "Keep every definition and rule of the previous code that this question does not change: "
        "the same rows and filters, the same formula, and the same treatment of dates (a "
        "comparison made by calendar date stays by calendar date), of missing values and of "
        "thresholds. Keep the names of columns that mean the same thing. If this question needs "
        "another definition, use a different column name and say in the instruction what changed."
    )


def verify(question, frames, answer, constraints):
    checked = data_checks.verify(question, frames, result_data(answer), constraints)
    if constraints.get("source_mode") == "compare" and constraints.get("comparison_column"):
        output = next((c for c in checked.checks if c.get("code") == "output"), None)
        if not output or output.get("status") != "pass":
            checked.status = "blocked"
            reason = (
                "A complete, independently checked value with a unique label "
                "for each source is required."
            )
            if reason not in checked.reasons:
                checked.reasons.append(reason)
            checked.checks.append(
                {"code": "comparison_publication", "status": "blocked", "reason": reason}
            )
    return checked


def require_rollout(settings, project_id):
    """EXPLORE_DATA_PROJECT_IDS: comma-separated project ids, or "*" for every project."""
    enabled = {value.strip().lower() for value in settings.explore_data_project_ids.split(",")}
    if "*" not in enabled and str(project_id).lower() not in enabled:
        raise APIError(
            403, "EXPLORE_DATA_DISABLED", "Data exploration is not enabled for this project."
        )


def report_fingerprint(body, session):
    payload = {
        "question": body.question,
        "parent_step_id": str(body.parent_step_id) if body.parent_step_id else None,
        "max_steps": body.max_steps,
        "clarification_confirmation": body.clarification_confirmation.model_dump()
        if body.clarification_confirmation
        else None,
        "dataset_version_ids": session.dataset_version_ids,
        "dataset_resources": session.dataset_resources or {},
        "reference_document_ids": [str(value) for value in body.reference_document_ids],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
