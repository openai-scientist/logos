"""Independent, conservative checks over data already authorized by Explore.

These checks do not load data, execute generated code, or return computed answers.
Constraints describe the intended operation; an unresolved operation is unverified.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

Status = Literal["pass", "blocked", "unverified"]


@dataclass
class DataTable:
    source_id: str
    frame: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)
    complete: bool = True


@dataclass
class DataResult:
    frame: pd.DataFrame | None
    used_sources: list[str] | None = None


@dataclass
class GuardResult:
    status: Status
    clarification: str | None = None
    constraints: dict[str, Any] = field(default_factory=dict)
    checks: list[dict[str, str]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def _add(result: GuardResult, code: str, status: Status, reason: str) -> None:
    result.checks.append({"code": code, "status": status, "reason": reason})
    if status != "pass":
        result.reasons.append(reason)
    if status == "blocked" or (status == "unverified" and result.status == "pass"):
        result.status = status


def _metric(question: str) -> str | None:
    # Only aliases with a defined meaning: unknown terms must not be guessed.
    if re.search(r"\bprofit\b|lợi\s+nhuận", question, re.IGNORECASE):
        return "profit"
    return None


def preflight(
    question: str, tables: list[DataTable], confirmed_constraints: dict[str, Any] | None = None
) -> GuardResult:
    c = dict(confirmed_constraints or {})
    result = GuardResult("pass", constraints=c)
    by_id = {table.source_id: table for table in tables}
    if len(by_id) != len(tables) or not tables:
        _add(result, "sources", "blocked", "Sources must be present and uniquely identified.")
        return result
    source_id = c.get("source_id")
    if source_id is not None and source_id not in by_id:
        _add(result, "sources", "blocked", "The requested source is unavailable.")
        return result
    metric = c.get("metric") or _metric(question)
    if (
        not metric
        and not c.get("metric_column")
        and not c.get("column")
        and c.get("operation") != "count"
    ):
        _add(result, "metric", "unverified", "The requested metric has not been resolved.")
    if metric:
        c["metric"] = metric
        relevant = [by_id[source_id]] if source_id else tables
        column = c.get("metric_column")
        aliases = {"profit": {"profit", "lợi nhuận", "loi_nhuan"}}
        if column:
            exists = all(column in t.frame.columns for t in relevant)
            matches = str(column).casefold() in aliases.get(
                str(metric).casefold(), {str(metric).casefold()}
            )
            if not exists or (not matches and not c.get("metric_confirmed")):
                result.clarification = (
                    "Which column represents the metric, or what is its definition? / "
                    "Cột nào biểu thị chỉ số này, hoặc công thức là gì?"
                )
                _add(
                    result, "metric", "blocked", "The metric mapping needs an explicit definition."
                )
            else:
                _add(result, "metric", "pass", "The metric mapping is defined.")
        elif not all(
            any(
                str(col).casefold() in aliases.get(str(metric).casefold(), {str(metric).casefold()})
                for col in t.frame.columns
            )
            for t in relevant
        ):
            result.clarification = (
                "Which column represents the metric, or what is its definition? / "
                "Cột nào biểu thị chỉ số này, hoặc công thức là gì?"
            )
            _add(
                result,
                "metric",
                "blocked",
                "The requested metric is not defined in every requested source.",
            )
        else:
            _add(result, "metric", "pass", "The metric is present in the requested sources.")
    mode = c.get("source_mode")
    if mode is None and re.search(
        r"side.by.side|separately|each (?:file|source|table)|từng (?:file|bảng|nguồn)|riêng từng",
        question,
        re.IGNORECASE,
    ):
        mode = "compare"
        c["source_mode"] = mode
    relevant_tables = [by_id[source_id]] if source_id else tables
    observed_units = set()
    supplied_units = c.get("units", {})
    if isinstance(supplied_units, dict):
        observed_units.update(
            str(supplied_units[t.source_id]).upper()
            for t in relevant_tables
            if supplied_units.get(t.source_id)
        )
    for table in relevant_tables:
        unit = table.metadata.get("unit")
        if unit:
            observed_units.add(str(unit).upper())
        for name in table.frame.columns:
            if str(name).casefold() in {"currency", "currency_code", "đơn vị tiền tệ"}:
                observed_units.update(
                    str(value).upper() for value in table.frame[name].dropna().unique()
                )
            match = re.search(r"_(usd|eur|gbp|vnd)$", str(name), re.IGNORECASE)
            if match:
                observed_units.add(match.group(1).upper())
    currency_groups = set(c.get("group_by") or []) & {"currency", "currency_code", "đơn vị tiền tệ"}
    grouped_by_currency = any(
        all(group in table.frame.columns for table in relevant_tables) for group in currency_groups
    )
    if (
        len(observed_units) > 1
        and mode != "compare"
        and not grouped_by_currency
        and c.get("operation") != "count"
    ):
        result.clarification = (
            "How should the units be converted, or should the values be compared separately?"
        )
        _add(
            result,
            "units",
            "blocked",
            "Combining incompatible units requires a defined conversion.",
        )
    if len(tables) > 1 and not source_id and mode not in {"compare", "union", "join"}:
        _add(
            result,
            "source_mode",
            "unverified",
            "Whether sources are compared, combined, or joined is unspecified.",
        )
    if mode == "union":
        units = c.get("units")
        if not isinstance(units, dict) or any(
            t.source_id not in units or not units[t.source_id] for t in tables
        ):
            _add(result, "units", "unverified", "Units for combined sources are not established.")
        elif len({str(units[t.source_id]).casefold() for t in tables}) > 1:
            result.clarification = (
                "How should the units be converted, or should the sources be compared separately?"
            )
            _add(
                result,
                "units",
                "blocked",
                "Combining incompatible units requires a defined conversion.",
            )
        else:
            _add(result, "units", "pass", "Combined sources use the same unit.")
    if mode == "join":
        join = c.get("join", {})
        if (
            not isinstance(join, dict)
            or join.get("left") not in by_id
            or join.get("right") not in by_id
            or not join.get("left_key")
            or not join.get("right_key")
        ):
            _add(result, "join", "blocked", "Join sources and keys must be specified explicitly.")
        else:
            _check_join(result, by_id[join["left"]], by_id[join["right"]], join)
    if c.get("operation") in {"ratio", "mean_per_entity"} and not c.get("denominator"):
        result.clarification = (
            "What population belongs in the denominator? / Mẫu số gồm những đối tượng nào?"
        )
        _add(result, "denominator", "blocked", "The denominator population is not defined.")
    return result


def _check_join(
    result: GuardResult, left: DataTable, right: DataTable, spec: dict[str, Any]
) -> None:
    lk, rk = spec["left_key"], spec["right_key"]
    if lk not in left.frame or rk not in right.frame:
        _add(result, "join", "blocked", "A join key is missing.")
        return
    if not left.complete or not right.complete:
        _add(result, "join", "unverified", "Join cardinality requires complete authorized tables.")
        return
    a, b = left.frame[lk], right.frame[rk]
    if not pd.api.types.is_dtype_equal(a.dtype, b.dtype):
        _add(result, "join", "blocked", "Join key types differ.")
        return
    if a.isna().any() or b.isna().any():
        _add(
            result,
            "join_nulls",
            "unverified",
            "Join keys include nulls; their treatment is unspecified.",
        )
    ac, bc = a.dropna().value_counts(), b.dropna().value_counts()
    common = ac.index.intersection(bc.index)
    if len(common) == 0:
        _add(result, "join_match", "blocked", "No non-null join keys match.")
    elif len(common) < len(ac) or len(common) < len(bc):
        _add(
            result,
            "join_match",
            "unverified",
            "Some join keys do not match; confirm the intended coverage.",
        )
    else:
        _add(result, "join_match", "pass", "All non-null join keys match.")
    many_many = any(ac.loc[k] > 1 and bc.loc[k] > 1 for k in common)
    if many_many and not spec.get("multiplicity_confirmed"):
        result.clarification = (
            "How should matching duplicate keys be handled? / Xử lý các khóa trùng như thế nào?"
        )
        _add(result, "join_cardinality", "blocked", "The join can multiply rows on both sides.")
    elif any(ac.loc[k] > 1 or bc.loc[k] > 1 for k in common):
        _add(
            result,
            "join_cardinality",
            "unverified",
            "Duplicate keys can multiply contributions; validate the aggregation rule.",
        )
    else:
        _add(result, "join_cardinality", "pass", "Matching join keys are unique on both sides.")


def verify(
    question: str, tables: list[DataTable], result: DataResult, constraints: dict[str, Any]
) -> GuardResult:
    checked = preflight(question, tables, constraints)
    if checked.status == "blocked":
        return checked
    selected = {t.source_id for t in tables}
    if result.used_sources is None:
        _add(checked, "source_usage", "unverified", "Execution source usage is not evidenced.")
    elif not set(result.used_sources).issubset(selected):
        _add(
            checked,
            "source_usage",
            "blocked",
            "Execution reported an unauthorized or unselected source.",
        )
    elif set(
        constraints.get(
            "required_sources",
            [constraints["source_id"]] if constraints.get("source_id") else selected,
        )
    ) - set(result.used_sources):
        _add(checked, "source_usage", "blocked", "A required source was not used.")
    else:
        _add(checked, "source_usage", "pass", "Required execution sources were reported.")
    if result.frame is None:
        _add(checked, "output", "unverified", "No structured output is available for verification.")
        return checked
    op = constraints.get("operation")
    source_id = constraints.get("source_id")
    table = next((t for t in tables if t.source_id == source_id), None)
    if table is None or not table.complete or op not in {"count", "sum", "mean", "ratio"}:
        _add(
            checked,
            "output",
            "unverified",
            "No supported complete-scope independent check is specified.",
        )
        return checked
    if (
        constraints.get("source_mode") in {"join", "union"}
        or constraints.get("filters")
        or constraints.get("group_by")
    ):
        _add(
            checked,
            "output",
            "unverified",
            "This output scope requires a check not supported here.",
        )
        return checked
    column = constraints.get("column") or constraints.get("metric_column")
    output_column = constraints.get("output_column")
    if not output_column or output_column not in result.frame or len(result.frame) != 1:
        _add(
            checked,
            "output",
            "unverified",
            "A single named result value is required for this check.",
        )
        return checked
    try:
        if op == "count":
            expected = len(table.frame) if column is None else table.frame[column].count()
        elif op == "ratio":
            denominator = constraints["denominator"]
            if (
                not isinstance(denominator, dict)
                or denominator.get("kind") != "row_count"
                or column not in table.frame
            ):
                raise ValueError
            expected = table.frame[column].sum(min_count=1) / len(table.frame)
        else:
            values = table.frame[column]
            expected = values.sum(min_count=1) if op == "sum" else values.mean()
        actual = result.frame[output_column].iloc[0]
        tolerance = float(constraints.get("tolerance", 1e-9))
        if tolerance < 0 or pd.isna(expected) or pd.isna(actual):
            raise ValueError
        if abs(float(expected) - float(actual)) <= tolerance:
            _add(checked, "output", "pass", "The reported value matches the independent check.")
        else:
            _add(
                checked,
                "output",
                "blocked",
                "The reported value does not match the independent check.",
            )
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        _add(
            checked,
            "output",
            "unverified",
            "The specified output could not be independently checked.",
        )
    return checked
