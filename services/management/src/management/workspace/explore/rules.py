"""The rules the explorer's model writes code under, said once from the research contract the data
Workspace published with the version: what each column means, its unit and role, the outcome, and
how the code must treat counts, empty cells and missing codes.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

#: The name the explorer gives the pinned table.
TABLE_NAME = "data"
#: What the code reads back, sent as the explorer's ``language_instruction``.
NAMES = (
    "Keep in English everything the code reads back: variable names, new column names and the "
    "output variable name. Keep column names as the data writes them and every number exact."
)


def units(contract: Mapping[str, Any]) -> list[str]:
    """The columns the dictionary gives the role ``unit``: each names the unit a row belongs to."""
    return [
        str(item["column"])
        for item in contract.get("dictionary") or []
        if item.get("role") == "unit" and item.get("column")
    ]


def _column(item: Mapping[str, Any]) -> str:
    named = f"`{item['column']}` ({item.get('role') or 'role not settled'}"
    if item.get("unit"):
        named += f"; unit {item['unit']}"
    meaning = str(item.get("meaning") or "").strip()
    return f"  - {named}): {meaning or 'meaning not recorded'}"


def _values(values: Sequence[Any]) -> str:
    return ", ".join(json.dumps(v, ensure_ascii=False) for v in values)


def coding_rules(
    contract: Mapping[str, Any],
    missing_values: Sequence[Mapping[str, Any]] = (),
    keep_values: Sequence[Mapping[str, Any]] = (),
) -> str:
    """The coding rules of ``contract`` as lines the explorer adds to its prompt. The researcher
    may ask again with values of a column to treat as missing (``missing_values``) or to keep
    (``keep_values``), such as the values of an open data issue."""
    lines = [f"- The table `{TABLE_NAME}` is a published version of the researcher's dataset."]
    domain = str(((contract.get("context") or {}).get("domain")) or "").strip()
    if domain:
        lines.append(f"- The data comes from: {domain}")
    dictionary = [i for i in contract.get("dictionary") or [] if i.get("column")]
    if dictionary:
        lines.append("- What each column means, from the data preparation (role; unit): meaning:")
        lines += [_column(item) for item in dictionary]
    for unit in units(contract):
        lines.append(f"- `{unit}` names the unit a row belongs to; a unit may have several rows.")
    if contract.get("outcome"):
        lines.append(f"- The outcome column is `{contract['outcome']}`.")
    lines += [
        "- Whenever the result groups rows, put the number of source rows of each group in a "
        "column named `n`.",
        "- Keep empty cells empty unless the question says otherwise.",
        "- When the code runs a test, put its p value in a column named `p_value`: one test, one "
        "row (a test over all groups is one test, not one per group).",
        "- Never guess which values code a missing value. Every filter and every replacement of a "
        "value must be written in the code.",
    ]
    for item in missing_values:
        lines.append(
            f"- In `{item['column']}`, treat the values {_values(item['values'])} as missing "
            "(empty): the researcher asked so."
        )
    for item in keep_values:
        lines.append(
            f"- In `{item['column']}`, keep the rows whose value is one of "
            f"{_values(item['values'])}; do not drop or blank them: the researcher asked so."
        )
    return "\n".join(lines)
