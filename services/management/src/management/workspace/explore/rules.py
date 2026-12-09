"""The rules the explorer's model writes code under, said once from the research contract the data
Workspace published with the version: what each column means, its unit and role, the outcome, and
how the code must treat counts, empty cells and missing codes. English only: the language the
researcher reads is the explorer's ``language_instruction``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: The name the explorer gives the pinned table.
TABLE_NAME = "data"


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


def coding_rules(contract: Mapping[str, Any]) -> str:
    """The coding rules of ``contract`` as lines the explorer adds to its prompt."""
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
        "- Never guess which values code a missing value. Every filter and every replacement of a "
        "value must be written in the code.",
    ]
    return "\n".join(lines)
