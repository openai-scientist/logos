"""The anomalies the prelude records: what the profile flags and the table operations found, each
as a record with a plain reason. A reason names columns and counts, and a value only when at least
the minimum cell of rows hold it."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from logos_contract.artifacts import Variable
from logos_contract.handoff_dataset import (
    MEASURE_ASSUMED,
    MIXED_UNIT,
    NEAR_COPY,
    OUTSIDE_SCOPE,
    SCALE_OUTSIDE,
    SCALE_SHIFT,
    UNIT_BREAK,
)
from logos_engine.harness import Workspace
from logos_tables.masks import TOKEN_ANOMALY
from logos_tables.quality import suppress_counts

from logos_dataset.workspace import anomalies_of, put_anomalies, short_list

_COLUMN_REASONS = {
    OUTSIDE_SCOPE: "{name} holds free text, which is outside the supported scope: the stage "
    "reads categorical and numeric columns, so do not use it as a variable of the analysis",
    MEASURE_ASSUMED: "{name} holds whole numbers, read as an ordered scale: the file alone cannot "
    "show that they are ordered and not codes of a nominal scale, so confirm the measure before "
    "you use it",
    SCALE_OUTSIDE: "{name} reads as an ordered scale from its labels, and some answers (a refusal "
    "or a don't know) stand outside that order: an analysis that uses the order leaves their "
    "rows out, so say whether any of them belongs in it",
    "possible_pii": "{name} may identify a person (its name or values look like personal data), "
    "so check that you may use it and leave it out of the analysis unless you need it",
}


def column_anomalies(variables: list[Variable]) -> list[dict[str, Any]]:
    """One anomaly per column that the profile flagged as free text, as an assumed measure or as
    possible personal data."""
    return [
        {
            "id": f"{kind}:{v.name}",
            "kind": kind,
            "columns": [v.name],
            "text": reason.format(name=v.name),
            "source": "code",
        }
        for v in variables
        for kind, reason in _COLUMN_REASONS.items()
        if kind in v.flags
    ]


#: What each reading of whole numbers means for the analysis.
_MEASURE_MEANS = {
    "ordinal": "an ordered scale of labels: the analysis compares its levels with each other, "
    "and reads one step per level only when the plan says so",
    "count": "a count or amount: the analysis uses it as a number, so an effect reads per one more",
    "scale": "a score in points within bounds: the analysis uses it as a number, so an effect "
    "reads per point, and the bounds can limit what it shows",
    "nominal": "codes with no order: the analysis compares its groups, and no order counts",
}


def restate_measures(ws: Workspace, variables: list[dict[str, Any]]) -> None:
    """The ``measure_assumed`` anomaly of each of ``variables`` whose measure a model judged,
    restated: the model's reading with its reason, what it means for the analysis, and that the
    researcher has not confirmed it. Nothing for another variable."""
    judged = {
        v["name"]: v
        for v in variables
        if v.get("measure_source") == "llm" and v.get("measure_reason")
    }
    found = [
        {
            **a,
            "text": (
                f"{name} holds whole numbers, which the agent reads as "
                f"{_MEASURE_MEANS.get(judged[name]['measure'], judged[name]['measure'])} (the "
                f"agent's reason: {judged[name]['measure_reason']}). Code read them from the "
                "values alone as an ordered scale; the researcher has not confirmed either "
                "reading, so confirm the measure before you use it"
            ),
        }
        for a in anomalies_of(ws)
        if a["kind"] == MEASURE_ASSUMED and (name := a["columns"][0]) in judged
    ]
    if found:
        put_anomalies(ws, found)


def _value_text(item: dict[str, Any]) -> str:
    value = float(item["value"])
    shown = str(int(value)) if value == int(value) else repr(value)
    return f"-{shown}" if item.get("negative") else shown


def duplicate_anomalies(
    quality: dict[str, Any], share_max: float, min_cell: int
) -> list[dict[str, Any]]:
    """One anomaly when the share of rows identical to an earlier row is above ``share_max``.
    The count shows only from ``min_cell`` rows; the share is never shown."""
    rows, duplicates = quality.get("rows") or 0, quality.get("duplicate_rows") or 0
    if not rows or duplicates / rows <= share_max:
        return []
    shown = suppress_counts({"n_rows": duplicates}, min_cell)["n_rows"]
    held = f"{shown} rows" if shown is not None else "some rows"
    return [
        {
            "id": "duplicate_rows",
            "kind": "duplicate_rows",
            "columns": [],
            "counts": {"n_rows": shown},
            "text": f"{held} repeat an earlier row in every column but the row identifiers, more "
            f"than chance explains and more than {share_max:.0%} of the table: the same record "
            "may be entered twice, which counts it twice in every analysis",
            "source": "code",
        }
    ]


def word_text(
    word: str, columns: list[str], open_columns: list[str], unconfirmed: list[str], cells: int
) -> str:
    """What a word read as missing is, in plain words, once its columns are sorted."""
    plural = "s" if len(columns) > 1 else ""
    text = (
        f"{word} fills {cells} cells of {len(columns)} text column{plural} "
        f"({short_list(columns)}) and was read as an empty cell"
    )
    if open_columns:
        return (
            f"{text}: it may be an answer in {short_list(open_columns)}, so the researcher says "
            "whether it is an answer there or means no answer"
        )
    if unconfirmed:
        return (
            f"{text}: nobody said whether it is an answer in {short_list(unconfirmed)}, so those "
            "cells stay empty and an answer they hold is lost to the analysis"
        )
    return f"{text}: it counts as no answer in these columns and no step is needed"


def token_anomalies(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One anomaly per word such as ``None`` or ``NA`` that at least ``min_cell`` rows of a text
    column hold and that was read as missing, whatever the number of columns: a word is one
    decision. ``open_columns`` are the columns where the word may be an answer (a sleep disorder
    named "None"); elsewhere nothing makes it one, so code settles them. No value of a row is
    named."""
    by_word: dict[str, list[dict[str, Any]]] = {}
    for found in words:
        by_word.setdefault(found["levels"][0], []).append(found)
    anomalies = []
    for word, held in by_word.items():
        columns = [w["column"] for w in held]
        open_columns = [w["column"] for w in held if w["may_be_answer"]]
        cells = sum(w["counts"]["n_rows"] for w in held)
        anomalies.append(
            {
                "id": f"{TOKEN_ANOMALY}:{word}",
                "kind": TOKEN_ANOMALY,
                "columns": columns,
                "open_columns": open_columns,
                "counts": {"n_cells": cells},
                "levels": [word],
                "text": word_text(word, columns, open_columns, [], cells),
                "source": "code",
            }
        )
    return anomalies


def numeric_anomalies(
    answer: dict[str, Any], identifiers: Collection[str] = ()
) -> tuple[list[dict[str, Any]], list[str]]:
    """The anomalies of the suspect codes, near-copies, unit shifts and extreme values that the
    table op found (an identifier column has no extreme values), and the gaps to record when a
    suspect code is held by too few rows to name or the comparison of columns was limited. An older
    runner answers none of them."""
    found: list[dict[str, Any]] = []
    gaps: list[str] = []
    for item in answer.get("suspect_codes", []):
        column, value, rows = item["column"], _value_text(item), item["n_rows"]
        if rows is None:  # a count under the minimum cell: its value would describe those rows
            gaps.append(
                f"{column}: a value far from the rest of the column may be a code for a missing "
                "or invalid answer; too few rows hold it for it to be named"
            )
            continue
        found.append(
            {
                "id": f"code:{column}:{value}",
                "kind": "suspect_code",
                "columns": [column],
                "value": value,
                "counts": {"n_rows": rows},
                "text": f"{column} holds the value {value} in {rows} rows, far from the rest of "
                "the column: it may be a code for a missing or invalid answer",
                "source": "code",
            }
        )
    copies = answer.get("near_copies", {})
    for first, second in copies.get("pairs", []):
        found.append(
            {
                "id": f"near_copy:{first}+{second}",
                "kind": NEAR_COPY,
                "columns": [first, second],
                "text": f"{first} and {second} move almost together: one may be derived from the "
                "other or recorded after it, so it may be leakage",
                "source": "code",
            }
        )
    for item in answer.get("scale_shifts", []):
        column, by, levels = item["column"], item["by"], item["levels"]
        found.append(
            {
                "id": f"scale:{column}:by:{by}",
                "kind": SCALE_SHIFT,
                "columns": [column, by],
                "levels": levels,
                "power": item["power"],
                "text": f"{column} looks recorded in another unit where {by} is "
                f"{', '.join(levels)}: the groups differ by about a power of ten ({item['power']})",
                "source": "code",
            }
        )
    for item in answer.get("unit_breaks", []):
        column, by, cut = item["column"], item["by"], item["cut"]
        found.append(
            {
                "id": f"break:{column}:by:{by}",
                "kind": UNIT_BREAK,
                "columns": [column, by],
                "cut": cut,
                "text": f"{column} changes sharply where {by} reaches {cut:.0f}, and its spread "
                "changes with it: this looks like a unit change, so values on the two sides are "
                "not comparable until you know the unit of each",
                "source": "code",
            }
        )
    for item in answer.get("mixed_units", []):
        column, by = item["column"], item["by"]
        found.append(
            {
                "id": f"units:{column}:by:{by}",
                "kind": MIXED_UNIT,
                "columns": [column, by],
                "ratio": item["ratio"],
                "text": f"{column} may not be in one unit: its typical value differs about "
                f"{item['ratio']:.0f} times between the currencies of {by}. The table suggests it, "
                "and no currency was converted or dropped. Choose a converted column, keep one "
                "currency, or accept the limit",
                "source": "code",
            }
        )
    for item in answer.get("extremes", []):
        column, rows = item["column"], item["n_beyond"]
        if column in identifiers:
            continue
        parts = []
        if item.get("n_beyond") != 0:
            held = f"{rows} values" if rows is not None else "some values"
            parts.append(f"{held} lie very far from the middle of the column")
        if item["lopsided"]:
            side = "left" if item.get("negative") else "right"
            parts.append(f"its middle is lopsided, with a long {side} tail")
        found.append(
            {
                "id": f"extreme:{column}",
                "kind": "extreme_values",
                "columns": [column],
                "counts": {"n_rows": rows},
                "skew": item["skew"],
                "text": f"{column}: {' and '.join(parts)}; a mean or a regression on it may follow "
                "a few rows, so read it with a robust measure or state the limit",
                "source": "code",
            }
        )
    if copies.get("limited"):
        gaps.append(
            f"near-copies, unit shifts and extreme values were read in the first "
            f"{copies['compared']} numeric columns only"
        )
    return found, gaps
