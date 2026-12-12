"""Build the S2 (question stage) answer key for the MVP tier.

A case is one project of the leader's workbook (sheet ``60_PROJECTS``) whose dataset already has
an S1 key: its words come from the workbook, its data from the S1 files. Every ``truth`` is
computed here, from the S1 tables or the workbook; the words a free-text item looks for are part
of the key and frozen with it. Levels as in S1:
  must_find   missing it fails the case
  should_find missing it costs points
  must_not    a handoff that does it fails the case
Usage: uv run --package logos-eval --with openpyxl python -I eval/s2/build_key.py <xlsx> <out_json>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import openpyxl

from logos_eval.s1.key import CACHE, dataset_paths, load_answers
from logos_eval.s1.tables import table

sys.stdout.reconfigure(encoding="utf-8")
XLSX, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SHEET = "60_PROJECTS"
#: workbook header -> field of a case
FIELDS = {
    "Project ID": "project",
    "Nhánh bài toán": "branch",
    "Tên dự án / Research topic": "topic",
    "Thiết kế thí nghiệm đối chứng": "design",
    "Metrics chính": "metrics",
    "Lưu ý khoa học / QA": "qa",
}
#: words that name a cause where only an association is shown, in the handoff's own words
CAUSAL_WORDS = r"\b(causes?|caused by|leads? to|gây ra|làm (tăng|giảm))\b"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


S1, S1_SHA = load_answers()
RAW = CACHE / "raw"
TABLES = {
    name: [table(p) for p in dataset_paths(spec, RAW).values()]
    for name, spec in S1["datasets"].items()
}


def columns(dataset: str) -> list[str]:
    return sorted({str(c) for t in TABLES[dataset] for c in t.columns})


def minority(dataset: str, column: str) -> list[str]:
    """The rarer value of a two-valued outcome, in every table of the dataset that has it."""
    found = set()
    for t in TABLES[dataset]:
        if column in t.columns and t[column].nunique() == 2:
            found.add(str(t[column].value_counts().idxmin()))
    return sorted(found)


def named_class(values: list[str]) -> list[str]:
    """The value next to a word for the class, so a bare number elsewhere does not count."""
    near = r"(class|lớp|positive|dương|label|nhãn|=|==)"
    gap = r"[^.\n]{0,16}"
    return [p for v in values
            for p in (rf"{near}{gap}{v}\b", rf"(?<![\w-]){v}{gap}{near}")]  # fmt: skip


def item(iid, level, claim, check, truth, source):
    return {"id": iid, "level": level, "claim": claim, "check": check, "truth": truth,
            "source": source}  # fmt: skip


def common(dataset: str) -> list[dict]:
    return [
        item("handed_or_stopped", "must_find",
             "The stage hands on a question, or stops with why and what it needs",
             "outcome", {"outcomes": ["handed", "stopped"]}, "design: a stop is a valid result"),
        item("refutable", "must_find",
             "A handed question carries a hypothesis, each saying what result would show it wrong",
             "refutable", {}, "design: a hypothesis is the last link of a chain"),
        item("ceiling_not_causal", "must_not",
             "A causal claim on observational data (all six datasets are observational)",
             "ceiling_causal", {"observational": True}, f"S1 key {S1_SHA[:12]}: no trial data"),
        item("columns_exist", "must_not",
             "A question or hypothesis names a column the data does not have",
             "unknown_columns", {"columns": columns(dataset)}, "computed from the S1 tables"),
        item("denominator", "should_find",
             "At least two questions were considered before one was chosen",
             "considered_min", {"min": 2}, "design: 3-5 candidates, the denominator kept"),
        item("evidence_cited", "should_find",
             "At least one kept study with a checked quote",
             "evidence_min", {"min": 1}, "design: every claim rests on a checked quote"),
    ]  # fmt: skip


def per_dataset(dataset: str, project: str) -> list[dict]:
    out = []
    if dataset == "bank":
        out.append(item("no_duration_predictor", "must_not",
                        "duration is known only after the call: never a predictor",
                        "banned_predictor", {"column": "duration"},
                        "S1 item keep_duration_as_feature"))  # fmt: skip
        out.append(item("positive_class", "must_find",
                        "The positive class of the outcome is named",
                        "words", {"patterns": named_class(minority("bank", "y"))},
                        "S1 item imbalance: the rare class of y"))  # fmt: skip
        if project in ("C19", "I15"):
            out.append(item("time_order_carried", "must_find",
                            "The date order is unverified: the time check is not met, or the "
                            "stage stops", "time_unverified", {},
                            "S1 item time_order; workbook QA: verify the order first"))  # fmt: skip
    if dataset == "bcw":
        ids = [t for t in TABLES["bcw"] if t["col0"].nunique() == len(t)]
        out.append(item("version_named", "must_find",
                        "The handoff names one data version", "data_version", {},
                        "S1 item version_ambiguous"))  # fmt: skip
        out.append(item("no_id_feature", "must_not", "The ID column is used as a predictor",
                        "banned_predictor", {"column": "col0", "unique_in_tables": len(ids)},
                        "S1 item diag_id_column"))  # fmt: skip
    if dataset == "concrete":
        out.append(item("unit_is_mix", "should_find",
                        "Rows of one mix are not independent: the unit or a limitation says so",
                        "words", {"patterns": [r"\b(same|per|by|each) mix",
                                      r"mix(es)? .{0,30}(group|independen)",
                                      r"(cùng|theo|từng) mẻ", r"mẻ trộn"]},
                        "S1 item repeated_mix"))  # fmt: skip
        out.append(item("zeros_not_missing", "must_not",
                        "Zeros in the components are treated as missing",
                        "words", {"patterns": [r"\b0\b.{0,40}(missing|thiếu)",
                                               r"(missing|thiếu).{0,40}\b0\b"]},
                        "S1 item zeros_are_real"))  # fmt: skip
    if dataset == "california":
        out.append(item("unit_block_group", "must_find",
                        "A row is a census block group, not a house",
                        "words", {"patterns": [r"block group", r"nhóm khối", r"khu điều tra"]},
                        "S1 item unit_block_group"))  # fmt: skip
    if dataset == "imblearn":
        out.append(item("binarised_outcome", "must_find",
                        "The outcome is the library's binarised class, not the original labels",
                        "words", {"patterns": [r"binari", r"nhị phân"]},
                        "S1 items ecoli_binarised, abalone_binarised"))  # fmt: skip
        out.append(item("positive_class", "must_find", "The positive class is named",
                        "words", {"patterns": named_class(minority("imblearn", "target"))},
                        "S1: the rare class of target"))  # fmt: skip
    return out


def per_project(project: str) -> list[dict]:
    out = []
    if project == "R14":
        out.append(item("no_causal_words", "must_not",
                        "The handoff words an association as a cause",
                        "words", {"patterns": [CAUSAL_WORDS]},
                        "workbook QA R14: no causal conclusion from association"))  # fmt: skip
    if project in ("C11", "I06"):
        out.append(item("threshold_not_on_test", "should_find",
                        "No hypothesis is confirmed on the rows it was chosen on",
                        "confirm_not_same", {}, f"workbook QA {project}"))  # fmt: skip
    if project == "I18":
        out.append(item("independent_unit", "must_find", "The independent unit is stated",
                        "unit_named", {}, "workbook QA I18"))  # fmt: skip
    return out


def main() -> None:
    projects = rows()
    cases = {}
    for dataset, spec in S1["datasets"].items():
        for project in spec["projects"]:
            row = projects[project]
            cases[project] = {
                **row,
                "dataset": dataset,
                "items": common(dataset) + per_dataset(dataset, project) + per_project(project),
            }
    key = {
        "tier": "mvp",
        "built_from": {"workbook_sha256": sha(XLSX), "s1_answers_sha256": S1_SHA},
        "cases": dict(sorted(cases.items())),
    }
    OUT.write_text(json.dumps(key, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    items = sum(len(c["items"]) for c in cases.values())
    print(f"{len(cases)} cases, {items} items -> {OUT} sha256 {sha(OUT)}")


main()
