"""The answer from outside: which question of a public survey was asked only of which group.

``fixtures/utility_bench/so_routing_key.json`` holds, for the Stack Overflow Developer Survey of
2024 and 2025, the columns that the published questionnaire says were put to one group of
respondents only, with the sentence of the document, its page and the document's SHA-256. The
project did not write it and no check of the stage was read to write it. It is thin: the
questionnaires print no display logic, so a column appears only where the question's own words
state who it was asked of; most columns are in ``not_stated``, and nothing is scored for them.

A fact is met when the snapshot of the stage says something about the blank of the column: it names
the column in a finding about missing cells (``reported``), says that the column is empty at levels
of another column (``gated``), and, where the key names the gate, names that column
(``gate_named``) and lists only levels outside the gate's answer (``levels_ok``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

KEY = Path(__file__).resolve().parents[3] / "fixtures" / "utility_bench" / "so_routing_key.json"
BLANK_CHECKS = frozenset(
    {"gated_missing", "break_off", "blank_kinds", "missing_model", "missing_pattern", "co_missing"}
)
GATED = "gated_missing"
_RANGE = re.compile(r"^(?P<prefix>.+?)(?P<a>\d+)\.\.(?P=prefix)(?P<b>\d+)$")
_LIST = re.compile(r"^(?P<prefix>.+?_)(?P<first>\d+)(?P<rest>(?:,\s*_\d+)+)$")


def load_key(path: Path = KEY) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def expand(spec: str) -> list[str]:
    """The columns a fact names: a column, ``Prefix_1..Prefix_9`` or ``Prefix_1, _4, _5``."""
    if match := _RANGE.match(spec):
        prefix = match["prefix"]
        return [f"{prefix}{i}" for i in range(int(match["a"]), int(match["b"]) + 1)]
    if match := _LIST.match(spec):
        numbers = [match["first"], *re.findall(r"_(\d+)", match["rest"])]
        return [f"{match['prefix']}{n}" for n in numbers]
    return [spec]


def facts_of(key: Mapping[str, Any], year: str) -> list[dict[str, Any]]:
    """One fact per column, for ``year``."""
    out = []
    for fact in key["facts"]:
        if fact["year"] != year:
            continue
        out += [{**fact, "column": column} for column in expand(fact["column"])]
    return out


def score(
    facts: Sequence[Mapping[str, Any]], snapshot: Mapping[str, Any], columns: Sequence[str]
) -> dict[str, Any]:
    """How the snapshot meets each fact whose column is in the table."""
    findings = [f for f in snapshot.get("findings") or [] if f["check_id"] in BLANK_CHECKS]
    rows = []
    for fact in facts:
        column = fact["column"]
        if column not in columns:
            rows.append({"column": column, "in_table": False})
            continue
        about = [f for f in findings if column in f["columns"]]
        gate, gate_levels = fact.get("gate_column"), set(fact.get("gate_levels") or ())
        gated = [f for f in about if f["check_id"] == GATED]
        named = bool(gate) and any(gate in f["columns"] for f in about)
        levels_ok = bool(gate_levels) and any(
            f.get("levels") and not (set(f["levels"]) & gate_levels) for f in gated
        )
        rows.append(
            {
                "column": column,
                "in_table": True,
                "reported": bool(about),
                "gated": bool(gated),
                "gate_named": named if gate else None,
                "levels_ok": levels_ok if gate_levels else None,
                "checks": sorted({f["check_id"] for f in about}),
            }
        )
    present = [r for r in rows if r["in_table"]]
    return {
        "facts": len(rows),
        "in_table": len(present),
        "reported": sum(r["reported"] for r in present),
        "gated": sum(r["gated"] for r in present),
        "gate_named": sum(bool(r["gate_named"]) for r in present),
        "levels_ok": sum(bool(r["levels_ok"]) for r in present),
        "rows": rows,
    }
