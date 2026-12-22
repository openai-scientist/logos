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
    for metric, pattern in {
        "profit": r"\bprofit\b|lợi\s+nhuận",
        "revenue": r"\brevenue\b|doanh\s+thu",
        "cost": r"\bcost\b|chi\s+phí",
    }.items():
        if re.search(pattern, question, re.IGNORECASE):
            return metric
    return None


_METRIC_ALIASES = {
    "profit": {"profit", "lợi nhuận", "loi_nhuan"},
    "revenue": {"revenue", "doanh thu", "doanh_thu"},
    "cost": {"cost", "chi phí", "chi_phi"},
}


def _source_labels(table: DataTable) -> set[str]:
    labels = {table.source_id.casefold()}
    for key in ("name", "dataset_name", "filename", "resource_name"):
        value = table.metadata.get(key)
        if isinstance(value, str) and value.strip():
            labels.add(value.strip().replace("\\", "/").split("/")[-1].casefold())
    return labels


def _words(text: str) -> set[str]:
    return {word for word in re.split(r"[^\w]+|_", text.casefold()) if len(word) > 2}


def _named_join(text: str, tables: list[DataTable]) -> dict[str, Any] | None:
    """The join a question states: the two tables it means and the key it names that both hold.

    A key it does not name is used only when the two tables share exactly one column. Anything
    else stays unresolved, so the researcher is asked."""
    tokens = set(re.findall(r"\w+", text))
    pair = tables
    if len(tables) > 2:
        # the key alone may settle which tables are meant; otherwise their names do
        keyed = {
            tuple(t.source_id for t in tables if key in t.frame.columns)
            for key in tokens
            if sum(key in t.frame.columns for t in tables) == 2
        }
        if len(keyed) == 1:
            pair = [t for t in tables if t.source_id in next(iter(keyed))]
        else:
            labels = {t.source_id: _words(" ".join(_source_labels(t))) for t in tables}
            shared = set.intersection(*labels.values())
            pair = [t for t in tables if (labels[t.source_id] - shared) & tokens]
    if len(pair) != 2:
        return None
    left, right = pair
    both = [str(c) for c in left.frame.columns if c in right.frame.columns]
    named = [c for c in both if c.casefold() in tokens]
    keys = named or both
    if len(keys) != 1:
        return None
    return {
        "left": left.source_id,
        "right": right.source_id,
        "left_key": keys[0],
        "right_key": keys[0],
    }


def _join_question(tables: list[DataTable]) -> str:
    """What to ask when a join is not settled, with the columns that could be its key."""
    shared = sorted(
        {
            str(c)
            for i, a in enumerate(tables)
            for b in tables[i + 1 :]
            for c in a.frame.columns
            if c in b.frame.columns
        }
    )
    if not shared:
        return "The selected tables share no column to join on. Which column of each table matches?"
    names = ", ".join(shared[:8])
    return f"Which two tables should be joined, and on which column? They share: {names}."


def _resolve(question: str, tables: list[DataTable], constraints: dict[str, Any]) -> None:
    """Resolve a deliberately small grammar, never invent relationships or definitions."""
    original = question.strip().rstrip("?.! ")
    text = original.casefold()
    if len(tables) > 1 and not re.search(r"\bcompare\b|so sánh|\bjoin\b|\bnối\b", text):
        matches = []
        for table in tables:
            for label in _source_labels(table):
                suffix = re.search(r"(?:\bfor|của)\s+[`\"]?" + re.escape(label) + r"[`\"]?$", text)
                if suffix:
                    matches.append((table, suffix.start()))
        unique = {table.source_id: (table, start) for table, start in matches}
        if len(unique) == 1:
            table, start = next(iter(unique.values()))
            _resolve(original[:start], [table], constraints)
            return
    text = re.sub(r"^how many\s+", "count ", text)
    text = re.sub(r"^có bao nhiêu\s+", "đếm ", text)
    if re.fullmatch(
        r"compare (?:the )?(?:row counts|number of rows)(?: for each file separately)?"
        r"|so sánh số (?:dòng|bản ghi)(?: của từng bảng)?",
        text,
    ):
        constraints.setdefault("source_mode", "compare")
        constraints.setdefault("operation", "count")
        return
    reverse = re.fullmatch(r"(.+?)\s+(trung bình|tổng)(?:\s+là bao nhiêu)?", text)
    if reverse:
        text = f"{reverse.group(2)} {reverse.group(1)}"
    if re.search(
        r"\b(?:per|each)\s+(?:customer|client|user)\b(?!\s+(?:state|city|region|country|segment|group|type))"
        r"|mỗi\s+khách\s+hàng",
        text,
    ):
        constraints.setdefault("operation", "mean_per_entity")
        return
    # one table has nothing left to join: a collection's files may already be combined into it
    if len(tables) > 1 and re.search(r"\bjoin\b|\bnối\b", text):
        constraints.setdefault("source_mode", "join")
        raw_count = re.fullmatch(
            r"(?:count (?:the )?rows (?:in|after) (?:the )?raw inner join on|"
            r"đếm (?:số )?dòng (?:sau khi )?nối inner theo)\s+[`\"]?([\w]+)[`\"]?",
            text,
        )
        if raw_count and len(tables) == 2:
            key = raw_count.group(1)
            if all(key in table.frame.columns for table in tables):
                constraints.setdefault("operation", "count")
                constraints.setdefault(
                    "join",
                    {
                        "left": tables[0].source_id,
                        "right": tables[1].source_id,
                        "left_key": key,
                        "right_key": key,
                        "type": "inner",
                        "raw_rows": True,
                    },
                )
                return
        if re.search(r"\b(?:sum|total)\b|\btổng\b", text):
            constraints.setdefault("operation", "sum")
        named = _named_join(text, tables)
        if named:
            constraints.setdefault("join", named)
        return
    if len(tables) > 1:
        compare = re.fullmatch(
            r"(?:compare (?:the )?(?:mean|average)\s+([\w]+) "
            r"(?:for each (?:file|source|table|dataset) separately|"
            r"by (?:file|source|table|dataset)|per (?:file|source|table|dataset))"
            r"|so sánh trung bình\s+([\w]+) "
            r"(?:của từng (?:file|bảng|nguồn|bộ dữ liệu)(?: riêng)?|"
            r"theo (?:từng )?(?:file|bảng|nguồn|bộ dữ liệu)))",
            text,
        )
        if compare:
            constraints.setdefault("source_mode", "compare")
            constraints.setdefault("operation", "mean")
            constraints.setdefault("comparison_column", compare.group(1) or compare.group(2))
            constraints.setdefault("required_sources", [table.source_id for table in tables])
            return
    if len(tables) != 1:
        return
    if re.match(r"^(?:compare|so sánh)\s+", text) and re.search(r"(?:\bby|theo)\s+[\w]+$", text):
        text = re.sub(r"^(?:compare|so sánh)\s+", "", text)
    # Matching the whole question prevents silently dropping an unknown filter or condition.
    pattern = (
        r"^(?:(?:what is|what's|calculate|show|find|give me|how many|"
        r"hãy tính|tính|cho biết|có bao nhiêu)\s+(?:the\s+)?)?"
        r"(?P<operation>average|mean|sum|total|count|number of|trung bình|tổng|số lượng|đếm)"
        r"(?:\s+(?:of|của))?\s+(?P<column>[\w ]+?)"
        r"(?:\s+(?:where|với)\s+(?P<filter>[\w]+)\s*=\s*['\"](?P<value>[^'\"]+)['\"])?"
        r"(?:\s+(?:by|theo)\s+(?P<group>[\w]+))?"
        r"(?:\s+(?:là bao nhiêu|là bao nhiêu vậy))?$"
    )
    match = re.fullmatch(pattern, text)
    if not match:
        return
    raw_op, raw_column = match.group("operation"), match.group("column").strip()
    operation = (
        "mean"
        if raw_op in {"average", "mean", "trung bình"}
        else "sum"
        if raw_op in {"sum", "total", "tổng"}
        else "count"
    )
    table = tables[0]
    columns = {str(col).casefold(): col for col in table.frame.columns}
    metric = _metric(question)
    aliases = _METRIC_ALIASES.get(metric, set())
    choices = aliases if raw_column in aliases else {raw_column}
    found = [column for key, column in columns.items() if key in choices]
    if not found and constraints.get("metric_confirmed") and constraints.get("metric_column"):
        candidate = constraints["metric_column"]
        if candidate in table.frame.columns:
            found = [candidate]
    is_rows = raw_column in {"rows", "row", "records", "record", "dòng", "bản ghi"}
    if not (operation == "count" and is_rows) and len(found) != 1:
        return
    group = match.group("group")
    filter_column = match.group("filter")
    if group and group not in columns or filter_column and filter_column not in columns:
        return
    constraints.setdefault("source_id", table.source_id)
    constraints.setdefault("operation", operation)
    if found and not (operation == "count" and is_rows):
        constraints.setdefault("column", found[0])
    if group:
        constraints.setdefault("group_by", [columns[group]])
    if filter_column:
        literal = re.search(
            r"(?:where|với)\s+[\w]+\s*=\s*['\"]([^'\"]+)['\"]", original, re.IGNORECASE
        )
        if literal is None:
            return
        constraints.setdefault(
            "filters", [{"column": columns[filter_column], "value": literal.group(1)}]
        )


def preflight(
    question: str, tables: list[DataTable], confirmed_constraints: dict[str, Any] | None = None
) -> GuardResult:
    c = dict(confirmed_constraints or {})
    result = GuardResult("pass", constraints=c)
    by_id = {table.source_id: table for table in tables}
    if len(by_id) != len(tables) or not tables:
        _add(result, "sources", "blocked", "Sources must be present and uniquely identified.")
        return result
    _resolve(question, tables, c)
    if c.get("group_by") and not re.search(r"\bby\b|\btheo\b", question, re.IGNORECASE):
        _add(result, "group_scope", "unverified", "The question does not establish grouping.")
    source_id = c.get("source_id")
    if source_id is not None and source_id not in by_id:
        _add(result, "sources", "blocked", "The requested source is unavailable.")
        return result
    metric = c.get("metric") or _metric(question)
    if (
        not metric
        and not c.get("metric_column")
        and not c.get("column")
        and not c.get("comparison_column")
        and c.get("operation") != "count"
    ):
        _add(result, "metric", "unverified", "The requested metric has not been resolved.")
    if metric:
        c["metric"] = metric
        relevant = [by_id[source_id]] if source_id else tables
        column = c.get("metric_column")
        aliases = _METRIC_ALIASES
        if column:
            exists = all(column in t.frame.columns for t in relevant)
            matches = str(column).casefold() in aliases.get(
                str(metric).casefold(), {str(metric).casefold()}
            )
            if not exists or (not matches and not c.get("metric_confirmed")):
                result.clarification = (
                    "Which column represents the metric, or what is its definition?"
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
            result.clarification = "Which column represents the metric, or what is its definition?"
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
    if mode == "compare" and c.get("comparison_column"):
        requested = c["comparison_column"].casefold()
        for table in tables:
            matches = [col for col in table.frame.columns if str(col).casefold() == requested]
            if len(matches) != 1:
                result.clarification = (
                    "The requested column is missing from a selected source; "
                    "which comparable column should be used?"
                )
                _add(
                    result,
                    "comparison_columns",
                    "blocked",
                    "The requested column is missing from a required source.",
                )
                break
        else:
            _add(
                result,
                "comparison_columns",
                "pass",
                "Every required source contains the requested column.",
            )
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
            result.clarification = _join_question(tables)
            _add(result, "join", "blocked", "Join sources and keys must be specified explicitly.")
        else:
            _check_join(result, by_id[join["left"]], by_id[join["right"]], join)
    if c.get("operation") in {"ratio", "mean_per_entity"} and not c.get("denominator"):
        result.clarification = "What population belongs in the denominator?"
        _add(result, "denominator", "blocked", "The denominator population is not defined.")
    if not c.get("operation"):
        _add(result, "operation", "unverified", "The requested operation is not resolved.")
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
    if (
        spec.get("raw_rows") is True
        and spec.get("type") == "inner"
        and result.constraints.get("operation") == "count"
    ):
        if a.isna().any() or b.isna().any():
            _add(result, "join_nulls", "unverified", "Join key null semantics are unspecified.")
        else:
            _add(
                result,
                "join_cardinality",
                "pass",
                "Raw inner join rows include all key multiplicities.",
            )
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
        result.clarification = "How should matching duplicate keys be handled?"
        _add(result, "join_cardinality", "blocked", "The join can multiply rows on both sides.")
    elif any(ac.loc[k] > 1 or bc.loc[k] > 1 for k in common):
        if result.constraints.get("operation") == "sum" and not spec.get("multiplicity_confirmed"):
            result.clarification = "How should duplicated join contributions be counted?"
            _add(result, "join_cardinality", "blocked", "The join may multiply the requested sum.")
            return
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
    constraints = checked.constraints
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
    if constraints.get("source_mode") == "compare":
        _verify_comparison(checked, tables, result.frame)
        return checked
    if constraints.get("source_mode") == "join":
        _verify_raw_join_count(checked, tables, result.frame)
        return checked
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
    if constraints.get("source_mode") in {"join", "union"}:
        _add(
            checked,
            "output",
            "unverified",
            "This output scope requires a check not supported here.",
        )
        return checked
    column = constraints.get("column") or constraints.get("metric_column")
    output_column = constraints.get("output_column")
    groups = constraints.get("group_by") or []
    if not output_column:
        candidates = [
            name
            for name in result.frame.columns
            if name not in groups and pd.api.types.is_numeric_dtype(result.frame[name])
        ]
        if len(candidates) == 1:
            output_column = candidates[0]
    if (
        not output_column
        or output_column not in result.frame
        or (not groups and len(result.frame) != 1)
    ):
        _add(
            checked,
            "output",
            "unverified",
            "A single named result value is required for this check.",
        )
        return checked
    try:
        frame = table.frame
        for condition in constraints.get("filters") or []:
            field, value = condition["column"], condition["value"]
            if field not in frame or not pd.api.types.is_string_dtype(frame[field]):
                raise ValueError
            frame = frame[frame[field] == value]
        if column is not None and column in frame and frame[column].isna().any():
            if constraints.get("null_policy") != "exclude":
                _add(
                    checked, "output", "unverified", "The treatment of null values is unspecified."
                )
                return checked
        if groups:
            if len(groups) != 1 or groups[0] not in frame or groups[0] not in result.frame:
                raise ValueError
            group = groups[0]
            if frame[group].isna().any() or result.frame[group].isna().any():
                raise ValueError
            if result.frame[group].duplicated().any() or op == "ratio":
                raise ValueError
            grouped = frame.groupby(group, dropna=False)
            if op == "count":
                expected_groups = grouped.size() if column is None else grouped[column].count()
            elif op == "sum":
                expected_groups = grouped[column].sum(min_count=1)
            else:
                expected_groups = grouped[column].mean()
            actual_groups = result.frame.set_index(group)[output_column]
            if set(expected_groups.index) != set(actual_groups.index):
                _add(checked, "output", "blocked", "Reported groups do not match the input scope.")
                return checked
            tolerance = float(constraints.get("tolerance", 1e-9))
            if tolerance < 0 or expected_groups.isna().any() or actual_groups.isna().any():
                raise ValueError
            matches = all(
                abs(float(expected_groups[k]) - float(actual_groups[k])) <= tolerance
                for k in expected_groups.index
            )
            _add(
                checked,
                "output",
                "pass" if matches else "blocked",
                "Reported groups match the independent check."
                if matches
                else "Reported groups do not match the independent check.",
            )
            return checked
        if op == "count":
            expected = len(frame) if column is None else frame[column].count()
        elif op == "ratio":
            denominator = constraints["denominator"]
            if (
                not isinstance(denominator, dict)
                or denominator.get("kind") != "row_count"
                or column not in frame
            ):
                raise ValueError
            expected = frame[column].sum(min_count=1) / len(frame)
        else:
            values = frame[column]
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


def compare_with_previous(
    checked: GuardResult, previous: list[dict[str, Any]], result: DataResult
) -> None:
    """Say where a follow-up gives another number than the answer it follows, for the same column
    and the same group. A narrower question may mean it to; a definition that slipped (a late
    delivery by the hour, no longer by the day) looks the same, so the reader is told of both."""
    if result.frame is None or not previous or result.frame.empty:
        return
    before, after = pd.DataFrame(previous), result.frame
    shared = [c for c in after.columns if c in before.columns]
    values = [
        c
        for c in shared
        if all(
            pd.api.types.is_numeric_dtype(f[c]) and not pd.api.types.is_bool_dtype(f[c])
            for f in (before, after)
        )
    ]
    keys = [c for c in shared if c not in values]
    if not keys or not values or before.duplicated(keys).any() or after.duplicated(keys).any():
        return
    joined = after.merge(before, on=keys, suffixes=("", "__before"))
    differing = []
    for column in values:
        for _, row in joined.iterrows():
            now, then = row[column], row[f"{column}__before"]
            if pd.notna(now) and pd.notna(then) and abs(now - then) > 1e-6 * max(1, abs(then)):
                group = ", ".join(str(row[key]) for key in keys)
                differing.append(f"{column} for {group} is {now:.6g} here and {then:.6g} before")
                break
    if differing:
        _add(
            checked,
            "previous_answer",
            "unverified",
            "Some numbers differ from the previous answer ("
            + "; ".join(differing[:3])
            + "). Check that both use the same definition and rows before comparing them.",
        )


def _verify_comparison(checked: GuardResult, tables: list[DataTable], output: pd.DataFrame) -> None:
    c = checked.constraints
    required = c.get("required_sources", [table.source_id for table in tables])
    if len(required) < 2:
        _add(checked, "output", "unverified", "The comparison source scope is unresolved.")
        return
    if len(output) != len(required):
        _add(
            checked,
            "output",
            "blocked",
            "The result does not contain one value per requested source.",
        )
        return
    label_columns = [
        col
        for col in output
        if str(col).casefold()
        in {"source", "source_id", "file", "filename", "dataset", "table", "nguồn", "bảng"}
    ]
    values = [
        col
        for col in output
        if col not in label_columns and pd.api.types.is_numeric_dtype(output[col])
    ]
    if len(label_columns) != 1 or len(values) != 1:
        _add(checked, "output", "unverified", "A labeled value for each source is required.")
        return
    by_id = {table.source_id: table for table in tables}
    if any(source not in by_id for source in required):
        _add(checked, "output", "blocked", "A required source is unavailable.")
        return
    mapped = {}
    for _, row in output.iterrows():
        matches = [
            source
            for source in required
            if str(row[label_columns[0]]).casefold() in _source_labels(by_id[source])
        ]
        if len(matches) != 1 or matches[0] in mapped:
            _add(
                checked,
                "output",
                "blocked",
                "Result source labels are missing, ambiguous or duplicated.",
            )
            return
        mapped[matches[0]] = row[values[0]]
    column = c.get("comparison_column")
    if not column or c.get("operation") != "mean":
        _add(checked, "output", "unverified", "The comparison calculation is unresolved.")
        return
    try:
        tolerance = float(c.get("tolerance", 1e-9))
        if tolerance < 0:
            raise ValueError
        for source in required:
            table = by_id[source]
            matches = [col for col in table.frame if str(col).casefold() == column.casefold()]
            if not table.complete or len(matches) != 1 or table.frame[matches[0]].isna().any():
                raise ValueError
            expected = table.frame[matches[0]].mean()
            actual = mapped[source]
            if pd.isna(expected) or pd.isna(actual):
                raise ValueError
            if abs(float(expected) - float(actual)) > tolerance:
                _add(
                    checked,
                    "output",
                    "blocked",
                    "A source value does not match the independent check.",
                )
                return
        _add(checked, "output", "pass", "All source values match the independent check.")
    except (TypeError, ValueError, KeyError, OverflowError):
        _add(checked, "output", "unverified", "The comparison cannot be independently checked.")


def _verify_raw_join_count(
    checked: GuardResult, tables: list[DataTable], output: pd.DataFrame
) -> None:
    spec = checked.constraints.get("join", {})
    if not (
        checked.constraints.get("operation") == "count"
        and spec.get("raw_rows") is True
        and spec.get("type") == "inner"
    ):
        _add(checked, "output", "unverified", "This join calculation is not independently checked.")
        return
    by_id = {table.source_id: table for table in tables}
    numeric = [col for col in output if pd.api.types.is_numeric_dtype(output[col])]
    if len(output) != 1 or len(numeric) != 1:
        _add(checked, "output", "unverified", "A single numeric join count is required.")
        return
    try:
        left, right = by_id[spec["left"]], by_id[spec["right"]]
        a, b = left.frame[spec["left_key"]], right.frame[spec["right_key"]]
        if not left.complete or not right.complete or a.isna().any() or b.isna().any():
            raise ValueError
        ac, bc = a.value_counts(), b.value_counts()
        expected = sum(int(ac[key]) * int(bc[key]) for key in ac.index.intersection(bc.index))
        actual = output[numeric[0]].iloc[0]
        if pd.isna(actual):
            raise ValueError
        _add(
            checked,
            "output",
            "pass" if float(actual) == expected else "blocked",
            "The raw join row count matches."
            if float(actual) == expected
            else "The raw join row count does not match.",
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        _add(checked, "output", "unverified", "The raw join row count cannot be checked.")
