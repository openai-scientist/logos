"""Build the S2 topics key: every project of the leader's workbook (sheet ``60_PROJECTS``) as a
topic in words, with no data, as the spec's S2 asks ("60 chủ đề bằng lời").

The items are only what code can check on a handoff without data: it ends handed or stopped with
a reason, every hypothesis can be refuted and takes one of the four forms, a question another
explanation could stand behind names its threats or rivals, and the review kept a checked study.
The question family and the relevance of the studies are left to an expert (the labels packet of
``logos_eval.s2.literature``): the key does not guess them.
Usage: uv run --package logos-eval --with openpyxl python -I eval/s2/build_topics.py <xlsx> <out>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import openpyxl

sys.stdout.reconfigure(encoding="utf-8")
XLSX, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SHEET = "60_PROJECTS"
#: workbook header -> field of a case
FIELDS = {
    "Project ID": "project",
    "Nhánh bài toán": "branch",
    "Tên dự án / Research topic": "topic",
    "Dataset gợi ý": "dataset",
    "Thiết kế thí nghiệm đối chứng": "design",
    "Metrics chính": "metrics",
    "Research Pattern": "pattern",
    "Lưu ý khoa học / QA": "qa",
}


def item(iid: str, level: str, claim: str, check: str, truth: dict) -> dict:
    return {"id": iid, "level": level, "claim": claim, "check": check, "truth": truth,
            "source": "the spec's S2 task, checkable without data"}  # fmt: skip


ITEMS = [
    item("outcome", "must_find", "The stage hands on, or stops saying why", "outcome",
         {"outcomes": ["handed", "stopped"]}),
    item("proposed", "must_find", "The stage proposed at least one question, even when it stops",
         "questions_min", {"min": 1}),
    item("refutable", "must_find", "Every hypothesis says what would refute it", "refutable", {}),
    item("forms", "must_find", "Every hypothesis takes one of the four forms", "forms", {}),
    item("rivals", "should_find", "A question another explanation could stand behind names its "
         "threats or rivals", "rivals_named", {}),
    item("evidence", "should_find", "The review kept at least one study with a checked quote",
         "evidence_min", {"min": 1}),
]  # fmt: skip


def rows() -> dict[str, dict[str, str]]:
    sheet = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)[SHEET]
    lines = list(sheet.iter_rows(values_only=True))
    head = next(i for i, line in enumerate(lines) if line and line[0] == "Project ID")
    names = list(lines[head])
    out = {}
    for line in lines[head + 1 :]:
        if line and line[0]:
            got = dict(zip(names, line, strict=False))
            out[str(line[0])] = {f: str(got.get(h) or "").strip() for h, f in FIELDS.items()}
    return out


def main() -> None:
    cases = {pid: {**row, "items": ITEMS} for pid, row in rows().items()}
    key = {
        "tier": "topics",
        "built_from": {"workbook_sheet": SHEET,
                       "workbook_sha256": hashlib.sha256(XLSX.read_bytes()).hexdigest()},
        "cases": cases,
    }  # fmt: skip
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(key, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(cases)} cases -> {OUT}")


main()
