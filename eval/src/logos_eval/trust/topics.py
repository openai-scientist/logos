"""The sixty research topics as data, and the split into a development set and a held-out set.

``python -m logos_eval.trust.topics build --xlsx FILE`` turns the workbook into ``topics.json``
once; ``... split`` draws and seals the held-out set; ``... split --check`` compares the sealed
file with the hash written in ``eval/BENCHMARKS.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

EVAL = Path(__file__).resolve().parents[3]
TOPICS_PATH = EVAL / "trust" / "topics.json"
SPLIT_PATH = EVAL / "trust" / "split.json"
SEEN_PATH = EVAL / "s1" / "answers.mvp.json"
BENCHMARKS_PATH = EVAL / "BENCHMARKS.md"
SHA_LINE = re.compile(r"^- trust held-out sha256: `?([0-9a-f]{64})`?\s*$", re.MULTILINE)

SHEETS = {
    "classification": "CLASSIFICATION_20",
    "regression": "REGRESSION_20",
    "imbalanced": "IMBALANCED_20",
}
HEADER_ROW = 4

# The text of the rule. Its sha256 is the seed: change a word and the draw changes.
RULE_TEXT = """\
The held-out set is drawn once from the sixty topics.
A dataset that an answer key has already shown a system is seen, and its topics are development.
The four suite topics are development; their dataset lists use development datasets only.
A generator is not a shared dataset: a topic that only generates data is a component of its own;
a topic that mixes a generator with a real dataset follows the real dataset.
Two topics that share a dataset are one component; a component with a seen dataset is development.
Components are ordered by sha256 of the seed and the lowest topic id, then taken whole while the
held-out set holds fewer than 20 topics, at most 22 topics and at most 8 of one type.
The draw must give 18 to 22 topics, at least 8 components and at least 4 topics of each type.
If it does not, it stops and says why.
"""
TARGET, MIN_TOPICS, MAX_TOPICS = 20, 18, 22
MIN_COMPONENTS, MIN_PER_TYPE, MAX_PER_TYPE = 8, 4, 8
TYPES = ("classification", "regression", "imbalanced")

# Seen datasets: the keys of eval/s1/answers.mvp.json, in the names of this catalog.
SEEN_KEYS = {
    "bcw": ("breast_cancer_wisconsin",),
    "wine": ("wine",),
    "bank": ("bank_marketing",),
    "concrete": ("concrete_strength",),
    "california": ("california_housing",),
    "imblearn": ("ecoli", "abalone"),
}


class TopicsError(Exception):
    """The catalog or the split cannot be built or does not hold."""


@dataclass(frozen=True)
class Label:
    datasets: tuple[str, ...]
    generator: bool = False
    suite: bool = False


def _l(*datasets: str, generator: bool = False, suite: bool = False) -> Label:
    return Label(datasets, generator, suite)


# Every dataset label of the workbook, as written, to the datasets of this catalog.
# A label with no real dataset has none here; the topic then gets its own synthetic one.
LABELS: dict[str, Label] = {
    "UCI Breast Cancer Wisconsin": _l("breast_cancer_wisconsin"),
    "UCI Wine": _l("wine"),
    "UCI Adult Income": _l("adult_income"),
    "UCI Bank Marketing": _l("bank_marketing"),
    "UCI Bank Marketing (nếu có thứ tự hợp lệ)": _l("bank_marketing"),
    "UCI German Credit": _l("german_credit"),
    "UCI Wine Quality (quality bands)": _l("wine_quality"),
    "UCI Wine Quality": _l("wine_quality"),
    "UCI Wine Quality Red + White": _l("wine_quality"),
    "sklearn make_classification (synthetic)": _l(generator=True),
    "UCI Mushroom": _l("mushroom"),
    "OpenML Electricity": _l("electricity"),
    "OpenML-CC18 (subset)": _l("breast_cancer_wisconsin", "wine", "bank_marketing", suite=True),
    "UCI Concrete Compressive Strength": _l("concrete_strength"),
    "UCI Energy Efficiency": _l("energy_efficiency"),
    "UCI Energy Efficiency (heating/cooling)": _l("energy_efficiency"),
    "Synthetic monotonic + UCI Energy Efficiency": _l("energy_efficiency", generator=True),
    "sklearn Diabetes": _l("diabetes"),
    "UCI Auto MPG": _l("auto_mpg"),
    "California Housing": _l("california_housing"),
    "UCI Yacht Hydrodynamics": _l("yacht_hydrodynamics"),
    "UCI Airfoil Self-Noise": _l("airfoil_self_noise"),
    "Synthetic heteroscedastic tabular": _l(generator=True),
    "OpenML/PMLB regression suite": _l("concrete_strength", "california_housing", suite=True),
    "imblearn Ecoli; Abalone": _l("ecoli", "abalone"),
    "imblearn Satimage; Ecoli": _l("satimage", "ecoli"),
    "imblearn Ecoli; Satimage": _l("ecoli", "satimage"),
    "imblearn Ecoli": _l("ecoli"),
    "imblearn Satimage": _l("satimage"),
    "imblearn Abalone": _l("abalone"),
    "imblearn Optical Digits (minority 8)": _l("optical_digits"),
    "imblearn Pen Digits": _l("pen_digits"),
    "imblearn Spectrometer": _l("spectrometer"),
    "ULB Credit Card Fraud": _l("credit_card_fraud"),
    "sklearn make_classification + imblearn Satimage": _l("satimage", generator=True),
    "imblearn benchmark (10 datasets)": _l("ecoli", "abalone", "satimage", suite=True),
    "imblearn benchmark (10–15 datasets)": _l("ecoli", "abalone", "satimage", suite=True),
}


def resolve(label: str, topic_id: str) -> tuple[list[str], bool, bool]:
    """Datasets, generator flag and suite flag of one label; a pure generator gets its own."""
    entry = LABELS.get(label.strip())
    if entry is None:
        raise TopicsError(f"{topic_id}: the dataset label {label!r} has no entry in LABELS")
    datasets = list(entry.datasets) or [f"synthetic:{topic_id}"]
    return datasets, entry.generator, entry.suite


def _text(cell: object) -> str:
    return "" if cell is None else str(cell).strip()


def build_topics(xlsx: Path) -> dict:
    """The catalog of the workbook: sixty topics, each with its datasets."""
    from openpyxl import load_workbook

    sha = hashlib.sha256(xlsx.read_bytes()).hexdigest()
    workbook = load_workbook(xlsx, read_only=True, data_only=True)
    topics = []
    for kind, sheet in SHEETS.items():
        rows = list(workbook[sheet].iter_rows(values_only=True))
        header = [_text(c) for c in rows[HEADER_ROW - 1]]
        column = {name: header.index(name) for name in header if name}
        for row in rows[HEADER_ROW:]:
            if not _text(row[column["ID"]]):
                continue
            topic_id = _text(row[column["ID"]])
            label = _text(row[column["Dataset"]])
            datasets, generator, suite = resolve(label, topic_id)
            topics.append(
                {
                    "id": topic_id,
                    "name": _text(row[column["Dự án"]]),
                    "type": kind,
                    "dataset_label": label,
                    "datasets": datasets,
                    "generator": generator,
                    "suite": suite,
                    "pattern": _text(row[column["Research Pattern"]]),
                    "comparison": _text(row[column["Thí nghiệm so sánh"]]),
                    "metric": _text(row[column["Metrics"]]),
                }
            )
    return {"source": {"file": xlsx.name, "sha256": sha}, "topics": topics}


def load_topics(path: Path = TOPICS_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["topics"]


def seen_datasets(path: Path = SEEN_PATH) -> set[str]:
    """The datasets an answer key has shown a system, read from the key itself."""
    keys = json.loads(path.read_text(encoding="utf-8"))["datasets"]
    unknown = sorted(set(keys) - set(SEEN_KEYS))
    if unknown:
        raise TopicsError(f"{path.name} has datasets with no catalog name: {unknown}")
    return {name for key in keys for name in SEEN_KEYS[key]}


def components(topics: list[dict]) -> list[list[dict]]:
    """Topics joined when they share a dataset; a suite topic joins nothing."""
    parent = {t["id"]: t["id"] for t in topics}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner: dict[str, str] = {}
    for topic in topics:
        if topic["suite"]:
            continue
        for dataset in topic["datasets"]:
            if dataset in owner:
                parent[find(topic["id"])] = find(owner[dataset])
            else:
                owner[dataset] = topic["id"]
    groups: dict[str, list[dict]] = {}
    for topic in topics:
        groups.setdefault(find(topic["id"]), []).append(topic)
    return sorted(groups.values(), key=lambda g: min(t["id"] for t in g))


def seed_of(rule_text: str = RULE_TEXT) -> str:
    return hashlib.sha256(rule_text.encode("utf-8")).hexdigest()


def draw(topics: list[dict], seen: set[str], rule_text: str = RULE_TEXT) -> dict:
    """The held-out set. Raises TopicsError, with the reason, when the rule cannot be met."""
    seed = seed_of(rule_text)
    groups = components(topics)

    def is_development(group: list[dict]) -> bool:
        return any(t["suite"] or seen.intersection(t["datasets"]) for t in group)

    pool = [g for g in groups if not is_development(g)]
    pool.sort(
        key=lambda g: hashlib.sha256(f"{seed}:{min(t['id'] for t in g)}".encode()).hexdigest()
    )
    chosen: list[list[dict]] = []
    per_type: Counter[str] = Counter()
    total = 0
    for group in pool:
        if total >= TARGET:
            break
        add = Counter(t["type"] for t in group)
        if total + len(group) > MAX_TOPICS:
            continue
        if any(per_type[k] + n > MAX_PER_TYPE for k, n in add.items()):
            continue
        chosen.append(group)
        per_type.update(add)
        total += len(group)
    problems = []
    if not MIN_TOPICS <= total <= MAX_TOPICS:
        problems.append(f"{total} held-out topics, wanted {MIN_TOPICS} to {MAX_TOPICS}")
    if len(chosen) < MIN_COMPONENTS:
        problems.append(f"{len(chosen)} components, wanted at least {MIN_COMPONENTS}")
    for kind in TYPES:
        if per_type[kind] < MIN_PER_TYPE:
            problems.append(f"{per_type[kind]} {kind} topics, wanted at least {MIN_PER_TYPE}")
    if problems:
        raise TopicsError("the draw does not meet the rule: " + "; ".join(problems))
    held = sorted((t for g in chosen for t in g), key=lambda t: t["id"])
    return {
        "rule_sha256": seed,
        "topics": [t["id"] for t in held],
        "datasets": sorted({d for t in held for d in t["datasets"]}),
        "components": len(chosen),
        "per_type": {k: per_type[k] for k in TYPES},
    }


def split_digest(split: dict) -> str:
    """sha256 of the split in one canonical form, so line endings never change it."""
    canonical = json.dumps(split, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def recorded_digest(path: Path = BENCHMARKS_PATH) -> str | None:
    found = SHA_LINE.search(path.read_text(encoding="utf-8"))
    return found.group(1) if found else None


def check(split_path: Path = SPLIT_PATH, benchmarks: Path = BENCHMARKS_PATH) -> str:
    actual = split_digest(json.loads(split_path.read_text(encoding="utf-8")))
    recorded = recorded_digest(benchmarks)
    if recorded is None:
        raise TopicsError(f"{benchmarks.name} has no '- trust held-out sha256:' line")
    if actual != recorded:
        raise TopicsError(f"split.json is {actual}, {benchmarks.name} records {recorded}")
    return actual


def _write_json(path: Path, data: dict) -> None:
    text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _record(digest: str, path: Path = BENCHMARKS_PATH) -> None:
    text = path.read_text(encoding="utf-8")
    line = f"- trust held-out sha256: `{digest}`"
    if SHA_LINE.search(text):
        text = SHA_LINE.sub(line, text)
    else:
        heading = "## Trust: the sixty topics and the held-out set"
        text = text.rstrip("\n") + f"\n\n{heading}\n\n{line}\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench:trust", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="topics.json from the workbook (once)")
    build.add_argument("--xlsx", type=Path, required=True)
    split = commands.add_parser("split", help="draw and seal the held-out set")
    split.add_argument("--check", action="store_true", help="compare split.json with the hash")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            data = build_topics(args.xlsx)
            _write_json(TOPICS_PATH, data)
            print(
                f"{TOPICS_PATH} {len(data['topics'])} topics, source sha256 "
                f"{data['source']['sha256']}"
            )
        elif args.check:
            print(f"split.json matches sha256 {check()}")
        else:
            result = draw(load_topics(), seen_datasets())
            _write_json(SPLIT_PATH, result)
            digest = split_digest(result)
            _record(digest)
            print(
                f"{SPLIT_PATH}\n{len(result['topics'])} topics, {result['components']} "
                f"components, {result['per_type']}\nsha256 {digest}"
            )
    except TopicsError as error:
        print(f"bench:trust: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
