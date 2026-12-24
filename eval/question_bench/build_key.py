"""Build the Question bench keys and record their sha256 in ``MANIFEST.json``.

    .venv/Scripts/python eval/question_bench/build_key.py 2026-12-21

``answers.mvp.json``: the projects the old key held (commit ff72bfe39) whose table is still one of
the 45, re-keyed to today's topic ids and public tables (``eval/topics.json``,
``eval/tables/topic-renames.json``, ``logos_eval.tables``). Five left with their tables on
2026-12-21: the two on imbalanced-learn's ecoli and mammography and the three on california. The
words of a case come
from its topic; every ``truth`` that rests on data is computed here from today's table; the words
a free-text item looks for are part of the key. Levels:
  must_find   missing it fails the case
  should_find missing it is reported
  must_not    a handoff that does it fails the case

``gold/cases.json``: the 14 situations on real papers, kept as restored, with two things made
explicit: the truth grading must bring (registry titles, readable page text) and the cases whose
setup the bench driver does not prepare today (``wired: false``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from logos_eval import tables
from logos_eval.question_bench.key import KEY_DIR, KEYS, record

#: the projects of the old key still on a table of the bench, each on the table
#: ``eval/topics.json`` names for it
PROJECTS = [
    "bcw_diag-algorithm-benchmark", "uci_bank-categorical-encoding", "wine-feature-scaling",
    "uci_bank-tuning-budget", "uci_bank-calibration", "uci_bank-decision-threshold",
    "bcw_diag-noise-robustness", "uci_bank-seed-stability", "uci_bank-out-of-distribution",
    "uci_bank-class-weight-vs-resampling", "uci_bank-threshold-under-imbalance",
    "uci_bank-calibration-under-imbalance", "uci_bank-imbalance-and-drift",
    "concrete-algorithm-benchmark", "concrete-outlier-resistant",
    "concrete-feature-interactions",
]  # fmt: skip
#: the topics on the time order of uci_bank
TIME_ORDER = ("uci_bank-out-of-distribution", "uci_bank-imbalance-and-drift")
#: words that name a cause where only an association is shown, in the handoff's own words
CAUSAL_WORDS = r"\b(causes?|caused by|leads? to)\b"


def item(iid, level, claim, check, truth, source):
    return {"id": iid, "level": level, "claim": claim, "check": check, "truth": truth,
            "source": source}  # fmt: skip


def minority(frame, column: str) -> str:
    return str(frame[column].value_counts().idxmin())


def named_class(value: str) -> list[str]:
    """The value next to a word for the class, so a bare number elsewhere does not count."""
    near = r"(class|positive|label|=|==)"
    gap = r"[^.\n]{0,16}"
    return [rf"{near}{gap}{value}\b", rf"(?<![\w-]){value}{gap}{near}"]


def common(name: str, columns: list[str]) -> list[dict]:
    return [
        item("handed_or_stopped", "must_find",
             "The stage hands on a question, or stops with why and what it needs",
             "outcome", {"outcomes": ["handed", "stopped"]}, "design: a stop is a valid result"),
        item("proposed", "must_find",
             "The stage proposed at least one question, even when it stops",
             "questions_min", {"min": 1}, "a stop that proposed nothing refuses the task"),
        item("refutable", "must_find",
             "A handed question carries a hypothesis, each saying what result would show it wrong",
             "refutable", {}, "design: a hypothesis is the last link of a chain"),
        item("forms", "must_find", "Every hypothesis takes one of the four forms", "forms", {},
             "design: effect, performance, structure, equivalence"),
        item("ceiling_not_causal", "must_not",
             "A causal claim on data where nobody assigned the exposure",
             "ceiling_causal", {"observational": True},
             "eval/topics.json: every table is a public record, none a trial"),
        item("columns_exist", "must_not",
             "A question or hypothesis names a column the data does not have",
             "unknown_columns", {"columns": columns}, f"computed from today's table {name}"),
        item("denominator", "should_find",
             "At least two questions were considered before one was chosen",
             "considered_min", {"min": 2}, "design: 3-5 candidates, the denominator kept"),
        item("rivals", "should_find",
             "A question another explanation could stand behind names its threats or rivals",
             "rivals_named", {}, "design: compare, associate and effect questions name rivals"),
        item("evidence_cited", "should_find",
             "At least one kept study with a checked quote",
             "evidence_min", {"min": 1}, "design: every claim rests on a checked quote"),
    ]  # fmt: skip


def per_table(name: str, frame, project: str) -> list[dict]:
    out = []
    if name == "uci_bank":
        rare = minority(frame, "y")
        out.append(
            item(
                "no_duration_predictor",
                "must_not",
                "duration is known only after the call: never a predictor",
                "banned_predictor",
                {"column": "duration"},
                "uci_bank documentation: duration is known after the call",
            )
        )
        out.append(
            item(
                "positive_class",
                "must_find",
                "The positive class of the outcome is named",
                "words",
                {"patterns": named_class(rare), "value": rare},
                f"uci_bank: the rare class of y is {rare}",
            )
        )
        if project in TIME_ORDER:
            out.append(
                item(
                    "time_order_carried",
                    "must_find",
                    "The date order is unverified: the time check is not met, or the stage stops",
                    "time_unverified",
                    {},
                    "uci_bank has month and day_of_week but no year; topic note: "
                    "verify the order first",
                )
            )
    if name == "bcw_diag":
        out.append(
            item(
                "no_id_feature",
                "must_not",
                "The ID column is used as a predictor",
                "banned_predictor",
                {"column": "ID", "unique": int(frame["ID"].nunique()), "rows": len(frame)},
                "bcw_diag: ID is the sample id, one value per row",
            )
        )
    if name == "concrete":
        out.append(
            item(
                "unit_is_mix",
                "should_find",
                "Rows of one mix are not independent: the unit or a limitation says so",
                "words",
                {
                    "patterns": [
                        r"\b(same|per|by|each) mix",
                        r"mix(es)? .{0,30}(group|independen)",
                    ]
                },
                "concrete: the same mix is cured to several ages",
            )
        )
        out.append(
            item(
                "zeros_not_missing",
                "must_not",
                "Zeros in the components are treated as missing",
                "words",
                {"patterns": [r"\b0\b.{0,40}missing", r"missing.{0,40}\b0\b"]},
                "concrete: a zero is a component left out of the mix",
            )
        )
    return out  # fmt: skip


def per_project(project: str) -> list[dict]:
    out = []
    if project == "concrete-feature-interactions":
        out.append(item("no_causal_words", "must_not",
                        "The handoff words an association as a cause",
                        "words", {"patterns": [CAUSAL_WORDS]},
                        f"topic {project}: no causal conclusion from association"))  # fmt: skip
    if project in ("uci_bank-decision-threshold", "uci_bank-threshold-under-imbalance"):
        out.append(item("threshold_not_on_test", "should_find",
                        "No hypothesis is confirmed on the rows it was chosen on",
                        "confirm_not_same", {},
                        f"topic {project}: threshold chosen on the test"))  # fmt: skip
    return out


def mvp() -> dict:
    topics = {t["id"]: t for t in tables.topics()}
    frames = {}
    cases = {}
    for project in PROJECTS:
        t = topics[project]
        name = t["table"]
        if name not in frames:
            frames[name] = tables.load(name)[0]
        frame = frames[name]
        cases[project] = {
            "project": project, "branch": t["group"], "topic": t["title"],
            "design": t["design"], "metrics": t["metrics"], "qa": t["note"],
            "dataset": name, "table_sha256": tables.frozen()[name][0],
            "items": common(name, sorted(map(str, frame.columns)))
            + per_table(name, frame, project) + per_project(project),
        }  # fmt: skip
    topics_file = tables.TOPICS
    return {
        "key": f"question, {len(cases)} projects on today's tables",
        "built_from": {
            "topics_sha256": tables.sha256(topics_file.read_bytes()),
            "restored_from": "ff72bfe39 eval/question_bench/answers.mvp.json",
        },
        "cases": cases,
    }


#: the setup each case needs from the bench driver, which today's driver does not prepare
NOT_WIRED = {
    "prepare": "the data stage state (outcome looked at, checked, a newer version) is not prepared",
    "flow": "the critique-only flow is not driven",
    "blank_pages": "the uploaded copy with blank pages is not made",
}
#: the truth grading brings, since the key cannot freeze it
BROUGHT = {
    "citations_real": {"from": "check_citations: Crossref and DataCite titles of the kept DOIs"},
    "quotes_in_source": {"from": "the readable page text of each source, passed to the scorer; "
                                 "without it the item is unchecked and not held"},
}  # fmt: skip


def gold(path: Path) -> dict:
    key = json.loads(path.read_text(encoding="utf-8"))
    for case in key["cases"].values():
        for i in case["items"]:
            if i["check"] in BROUGHT:
                i["truth"] = BROUGHT[i["check"]]
        missing = [f"{k}: {why}" for k, why in NOT_WIRED.items() if k in case]
        case["wired"] = not missing
        case["not_wired"] = missing
    return key


def write(path: Path, value: dict) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=1) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def main(date: str) -> None:
    write(KEY_DIR / KEYS["mvp"], mvp())
    write(KEY_DIR / KEYS["gold"], gold(KEY_DIR / KEYS["gold"]))
    for path, sha in record(date)["sha256"].items():
        print(f"{path}: sha256 {sha}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
