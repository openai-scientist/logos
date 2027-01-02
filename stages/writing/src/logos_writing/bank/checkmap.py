"""The two-way table between logos's checks and the bank entries they rest on (logos spec 11,
WB-631 to WB-633; table 11a). ``check_map.json`` is built from table 11a by ``parse_doc`` and kept
with the code, so a run never reads the document.

Style checks (group A) are matched one by one, each with how well the bank entry matches; the
correctness checks (group B) are matched by cluster. A bank rule matched to a logos check that
blocks is placed first among the rules of its prompt (WB-611b), wins a conflict (WB-615), and is
enforced with the logos check's own words and level (WB-617).
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

MAP_FILE = Path(__file__).with_name("check_map.json")
#: How well a bank entry matches a logos check, in table 11a's words.
MATCHES = ("khớp", "một phần")
_IDS = re.compile(r"`((?:rule|lex|oc|voc|sty|pf|std|dt)\.[a-z0-9.\-]+)`")
_CODE = re.compile(r"`([^`]+)`")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_doc(text: str, source: str) -> dict[str, Any]:
    """Table 11a's rows: group A one per check, group B per cluster with each cluster's entries."""
    style: list[dict[str, Any]] = []
    correctness: list[dict[str, Any]] = []
    clusters: dict[str, list[str]] = {}
    part = cluster = None
    for line in text.split("\n"):
        if line.startswith("## 3."):
            part = "A"
        elif line.startswith("## 4."):
            part = "B0"
        elif line.startswith("### B"):
            part, cluster = "B", line.split("·")[0].replace("###", "").strip()
        elif line.startswith("## 5"):
            part = None
        if re.match(r"^\| B\d \|", line):
            c = _cells(line)
            clusters[c[0]] = _IDS.findall(c[4])
            continue
        if not line.startswith("| `") or part is None:
            continue
        c = _cells(line)
        if part == "A" and len(c) >= 8:
            style.append(
                {
                    "check": c[0].strip("`"),
                    "where": c[1],
                    "level": c[2],
                    "status": c[3],
                    "codes": _CODE.findall(c[4]),
                    "bank": _IDS.findall(c[5]),
                    "match": c[6],
                }
            )
        elif part == "B" and len(c) >= 4:
            correctness.append(
                {
                    "check": c[0].strip("`"),
                    "where": c[1],
                    "status": c[2],
                    "codes": _CODE.findall(c[3]),
                    "cluster": cluster,
                }
            )
    return {"source": source, "style": style, "correctness": correctness, "clusters": clusters}


@cache
def check_map() -> dict[str, Any]:
    return json.loads(MAP_FILE.read_text(encoding="utf-8"))


def blocks(status: str) -> bool:
    """A logos check that blocks: by itself, through the fix rounds, or as the word list of the
    claim-strength check."""
    return "chặn" in status or "kiểm tra mức khẳng định" in status


@cache
def enforced_by() -> dict[str, list[str]]:
    """Each bank entry matched (fully or in part) to a logos check that blocks: the checks, with
    the rule codes they rest on."""
    out: dict[str, list[str]] = {}
    for row in check_map()["style"]:
        # A check built from the bank itself (spec 11, "11 WB-…") is not a logos rule a bank
        # rule could rest on: counted, it would let the bank's own rules win their conflicts.
        if row["codes"] and all(c.startswith("11 ") for c in row["codes"]):
            continue
        if row["match"] in MATCHES and blocks(row["status"]):
            for entry in row["bank"]:
                out.setdefault(entry, []).append(row["check"])
    return out
