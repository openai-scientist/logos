"""The words read as missing that still need an answer. The file reader already read each of them
as an empty cell, so closing a column changes no cell: only a kept word does, and only the
researcher keeps one."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Actor, Workspace
from logos_tables.masks import TOKEN_ANOMALY

from logos_dataset.anomalies import word_text
from logos_dataset.workspace import anomalies_of, put_anomalies


def open_words(ws: Workspace) -> list[tuple[dict[str, Any], list[str]]]:
    """Each word that still needs an answer, with its columns that have none: no recipe step and
    no plan requirement answers them yet."""
    steps = (ws.get("cleaning_recipe") or {}).get("steps", [])
    requirements = ws.get("plan_requirements") or []
    answered = {(s["cites"], s["column"]) for s in steps} | {
        (p["anomaly_id"], p["column"]) for p in requirements
    }
    found = []
    for anomaly in anomalies_of(ws):
        if anomaly["kind"] != TOKEN_ANOMALY:
            continue
        columns = [c for c in anomaly.get("open_columns", []) if (anomaly["id"], c) not in answered]
        if columns:
            found.append((anomaly, columns))
    return found


def close_columns(
    ws: Workspace,
    anomaly: dict[str, Any],
    columns: list[str],
    confirmed: bool,
    actor: Actor = Actor.code,
    **given: Any,
) -> None:
    """Take ``columns`` out of the open columns of ``anomaly``. ``confirmed`` says the researcher
    answered, and the columns are then listed as answered; otherwise they are kept as unconfirmed,
    and the text of the word says so. ``given`` is the answer a write as the researcher rests on."""
    left = [c for c in anomaly["open_columns"] if c not in columns]
    unconfirmed = [*anomaly.get("unconfirmed_columns", []), *([] if confirmed else columns)]
    text = word_text(
        anomaly["levels"][0], anomaly["columns"], left, unconfirmed, anomaly["counts"]["n_cells"]
    )
    answered = [*anomaly.get("answered_columns", []), *(columns if confirmed else [])]
    updated = {
        **anomaly,
        "open_columns": left,
        "unconfirmed_columns": unconfirmed,
        "answered_columns": answered,
        "text": text,
    }
    put_anomalies(ws, [updated], actor=actor, **given)


def leave_open_words(ws: Workspace) -> bool:
    """Close every word still open, with nobody's answer: its cells stay empty as the file reader
    read them. A run never waits for this answer. True when a word was closed."""
    found = open_words(ws)
    for anomaly, columns in found:
        close_columns(ws, anomaly, columns, confirmed=False)
    return bool(found)
