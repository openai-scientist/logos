"""The words of an Explore cell.

A cell holds keys and numbers only (``logos_dataset.answer``, ``logos_data.effects``, the error of
a step). ``present`` adds a ``text`` beside each key and its params, and never changes a key or a
param.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from management.datasets.personal_columns import NOT_SENT_AGAIN
from management.workspace.data.formulator import NOTHING_TO_READ, left_out

TEXTS: dict[str, str] = {
    "answer.distribution": ("{x}: {rows} values, median {median}, from {min} to {max}."),
    "answer.extremes": (
        "Across {groups} groups of {x}, {y} is highest for {top[label]} ({top[value]}) and "
        "lowest for {low[label]} ({low[value]})."
    ),
    "answer.single": "{y} is {value}.",
    "answer.shape": "The result has {rows} rows and {columns} columns.",
    "rows_dropped": (
        "Line {line} dropped {dropped} of {before} rows of {source_frame}; {after} are left."
    ),
    "rows_dropped.marks": "Only the dropped rows hold {marks}.",
    "cells_blanked": (
        "Line {line} left {count} of {of} cells of {column} empty where {source} had a value."
    ),
    "flag.per_unit": (
        "Each row of the result is one unit: a unit has few rows by nature, so no group is "
        "flagged small."
    ),
    "flag.small": "Groups with fewer rows than the disclosure minimum: {groups}.",
    "flag.small_left_out": (
        "Groups with fewer rows than the disclosure minimum, left out of the table and the "
        "chart: {groups}."
    ),
    "flag.n_disagrees": (
        "The n the code wrote is not the number of rows counted again behind each group."
    ),
    "flag.no_n": "The result groups rows but does not say how many rows are behind each group.",
    "error.explorer_unreachable": "The explorer could not be reached.",
    "error.explorer_timeout": "The question timed out.",
    "error.explorer_failed": "The explorer gave no answer: {message}",
    "error.nothing_to_read": NOTHING_TO_READ,
    "error.no_code": "The explorer returned no code to run again.",
    "error.sandbox_failed": "The code could not be run again in the sandbox ({error}).",
    "error.code_failed": "The code failed when run again on the table: {error}",
    "error.result_unreadable": "The result of the code could not be read ({error}).",
    "part.exploration": "Read the exploration rows of a sealed version.",
    "part.all_opened": "Read every row: the confirmation part was opened with a reason.",
    "part.all_unsealed": "Read every row of a version that was never sealed.",
    "part.all_untraced": (
        "Read every row: the version was sealed, but its part cannot be traced, so what rests "
        "on this cell is exploratory."
    ),
    "issue.here": (
        "An open data issue reaches this answer: {column} holds {values} in {rows} rows, and "
        "the code does not handle them."
    ),
    "data_issue.preview": "{column} holds {values} in {rows} rows of the published version.",
    "finding.here": (
        "The data Workspace found {kind} in {column}{statistic} and published the version "
        "without deciding it{readings}. The code reads {column} as it is."
    ),
    "finding.readings": ": {readings}",
    "finding.rows": " on {rows} rows",
    "replay.answer_same": "Run again on the new version: the answer is the same.",
    "replay.answer_changed": "Run again on the new version: the answer changed.",
    "replay.rows_read": "Rows read: {before} then {after}.",
    "replay.effect": "{kind} on {column}: {before} rows, now {after}.",
    "replay.data_changed": (
        "What the code had to handle in the data changed, even where the answer did not."
    ),
}


def _number(value: float) -> str:
    """A value of the table as the data write it: a year stays 2019, a code -1."""
    if value != value:  # NaN
        return "NaN"
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    if abs(value) >= 1:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.4g}"


def _shown(value: Any) -> Any:
    """``value`` as a text shows it: a number rounded for reading, a list joined, None a dash."""
    if isinstance(value, Mapping):
        return {k: _shown(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return ", ".join(str(_shown(v)) for v in value)
    if isinstance(value, bool) or value is None:
        return "-" if value is None else str(value)
    if isinstance(value, float):
        return _number(value)
    return value


def text(key: str, params: Mapping[str, Any] | None) -> str:
    """The words of ``key`` with ``params``; the key itself when it has none."""
    template = TEXTS.get(key)
    if template is None:
        return key
    try:
        return template.format(**_shown(dict(params or {})))
    except (KeyError, IndexError, ValueError, TypeError):
        return key


def _marks(marks: list[dict[str, Any]]) -> str:
    parts = []
    for mark in marks:
        values = ", ".join(f"{v['value']} ({v['count']})" for v in mark.get("values") or [])
        parts.append(f"{mark['column']} = {values}")
    return "; ".join(parts)


def _effect_text(effect: Mapping[str, Any]) -> str:
    kind = str(effect.get("kind"))
    params = {k: v for k, v in effect.items() if k not in ("sample", "code")}
    if params.get("source_frame") is None:
        params["source_frame"] = params.get("frame")
    words = text(kind, params)
    if kind == "rows_dropped" and effect.get("marks"):
        words += " " + text("rows_dropped.marks", {"marks": _marks(effect["marks"])})
    return words


def _flag_params(flag: str, reading: Mapping[str, Any]) -> dict[str, Any]:
    if flag in ("small", "small_left_out"):
        return {"groups": list(reading.get("small") or [])}
    return {}


def _finding_text(item: Mapping[str, Any]) -> str:
    stat = {k: _shown(v) for k, v in (item.get("statistic") or {}).items()}
    if "name" in stat and "value" in stat:
        statistic = f" ({stat['name']} = {stat['value']})"
    elif "value" in stat:
        statistic = f" ({stat['value']})"
    else:
        statistic = ""
    if item.get("rows") is not None and "value" in stat and "name" not in stat:
        statistic += text("finding.rows", {"rows": item["rows"]})
    readings = list(item.get("readings") or [])
    said = text("finding.readings", {"readings": " / ".join(readings)}) if readings else ""
    params = {
        "kind": str(item.get("kind")).replace("_", " "),
        "column": item.get("column"),
        "statistic": statistic,
        "readings": said,
    }
    return text("finding.here", params)


def present(cell: Mapping[str, Any]) -> dict[str, Any]:
    """``cell`` with the words of each key beside it. The dialog with the model
    stays on the record, where a follow-up reads it: it holds the explorer's whole prompt."""
    out = copy.deepcopy({k: v for k, v in cell.items() if k != "dialog"})
    reading = out.get("reading")
    if isinstance(reading, dict):
        summary = reading.get("summary")
        if isinstance(summary, dict) and summary.get("key"):
            summary["text"] = text(summary["key"], summary.get("params"))
        reading["flag_notes"] = [
            {
                "key": f"flag.{flag}",
                "params": _flag_params(flag, reading),
                "text": text(f"flag.{flag}", _flag_params(flag, reading)),
            }
            for flag in reading.get("flags") or []
        ]
    effects = out.get("effects")
    if isinstance(effects, dict):
        for effect in effects.get("effects") or []:
            effect["text"] = _effect_text(effect)
    if out.get("part"):
        out["part_text"] = text(f"part.{out['part']}", {})
        if out.get("unread_columns"):
            out["part_text"] += " " + left_out(out["unread_columns"])
        if out.get("parent_left_out"):
            out["part_text"] += " " + NOT_SENT_AGAIN
    for item in out.get("issues_here") or []:
        item["text"] = text("issue.here", item)
    for item in out.get("findings_here") or []:
        item["text"] = _finding_text(item)
    change = out.get("diff")
    if isinstance(change, dict):
        key = "replay.answer_changed" if change.get("answer_changed") else "replay.answer_same"
        before, after = (list(change.get("rows_read") or []) + [None, None])[:2]
        notes = [text(key, {})]
        if before != after:
            notes.append(text("replay.rows_read", {"before": before, "after": after}))
        for item in change.get("effects_change") or []:
            item["text"] = text("replay.effect", item)
            notes.append(item["text"])
        if change.get("data_changed") and not change.get("answer_changed"):
            notes.append(text("replay.data_changed", {}))
        change["text"] = " ".join(notes)
    if out.get("error_key"):
        out["error_text"] = text(out["error_key"], out.get("error_params"))
    return out
