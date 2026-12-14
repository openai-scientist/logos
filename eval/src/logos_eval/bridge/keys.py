"""The topics of each tier of S1, the outcome each is opened with, and its ``bench.truth/v1``.

The truth comes from the frozen keys: an item to find is a fault that is there (``must_find`` is
also ``required``), an item that must not be claimed is one that is not. The generator of the
``planted`` tier knows every error it made, so any other fault claimed there is false
(``default``). The key of a real dataset names only the faults someone verified: a fault outside
it may be real, so it has no default and the scorer does not grade it.

The outcome of a real dataset is the column the table of ``s1.mapping`` gives to one of
``OUTCOME_ITEMS``, else the one ``outcomes.json`` names with the words of the documentation that
say so, else none: the topic is left out, never guessed."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from logos_eval.s1 import mapping, person
from logos_eval.s1.key import P60_ANSWERS, P60_DIR, BenchError, frozen_sha256, load_answers
from logos_eval.s1.planted import FROZEN_DIR
from logos_eval.s1.tables import basename
from logos_eval.trust.package import TRUTH_FORMAT
from logos_eval.value_bench import synth

TIERS = ("p60", "planted", "mvp")
#: the columns of a generated table whose time the documentation leaves to the moment of prediction
OPEN_TIMING = ("spend", "visits")
OUTCOME_ITEMS = ("class_counts", "binary_target", "capped_target")
OUTCOMES = json.loads(Path(__file__).with_name("outcomes.json").read_text(encoding="utf-8"))
#: a question of the agent about which file to use: a topic uploads one file, so none is asked
QUESTION = "version_question"


@dataclass(frozen=True)
class Topic:
    id: str
    tier: str
    dataset: str  # the name of the dataset in the mapping and for the simulated researcher
    path: str  # the one file it uploads, as the key names it
    sha256: str
    items: list[dict[str, Any]] = field(default_factory=list)
    title: str | None = None
    design: str | None = None
    documentation_sha256: str | None = None

    @property
    def file(self) -> str:
        return basename(self.path)


def _planted() -> dict[str, Any]:
    """The datasets ``FROZEN.md`` of the tier holds, only when they have the sha256 it names."""
    text = (FROZEN_DIR / "FROZEN.md").read_text(encoding="utf-8")
    block = re.search(r"```json\n(.*?)\n```", text, re.DOTALL)
    datasets = json.loads(block[1]) if block else {}
    if mapping.digest(datasets) != frozen_sha256(FROZEN_DIR):
        raise BenchError(f"{FROZEN_DIR / 'FROZEN.md'} does not hold the key it froze")
    return datasets


def _rules(dataset: str, item: str, file: str | None = None) -> list[mapping.Rule]:
    """The rules that state the item, on this one file when it is named."""
    return [
        r for r in mapping.ALL_RULES
        if r.dataset == dataset and r.item == item and r.states
        and (file is None or r.file in (None, file))
    ]  # fmt: skip


def _gradable(dataset: str, file: str, item: str) -> bool:
    """Whether a Finding on this one file can state the item."""
    return any(r.kinds != (QUESTION,) for r in _rules(dataset, item, file))


def _asked(dataset: str, file: str, item: dict[str, Any]) -> dict[str, Any]:
    """The item with the numbers a Finding on this one file can state: a number of another
    file of the dataset is not asked, nor any number of an item a contract's decision states."""
    rules = _rules(dataset, item["id"], file)
    truth = item.get("truth")
    if not isinstance(truth, dict) or not truth:
        return item
    if any(set(r.kinds) <= set(mapping.DECIDED) for r in rules):
        return {**item, "truth": {}}
    if any(k.startswith(("*", "@")) for r in rules for k in r.take):
        return item
    taken = {k for r in rules for k in r.take}
    return {**item, "truth": {k: v for k, v in truth.items() if k in taken}}


def topics(tier: str) -> dict[str, Topic]:
    if tier == "planted":
        datasets = _planted()
    elif tier == "p60":
        datasets = load_answers(P60_DIR, P60_ANSWERS)[0]["datasets"]
    elif tier == "mvp":
        datasets = load_answers()[0]["datasets"]
    else:
        raise BenchError(f"unknown tier {tier!r}; known: {', '.join(TIERS)}")
    made = {}
    for name, spec in datasets.items():
        files = {basename(path): path for path in spec["files"]}
        # a dataset of several files is studied on the one file ``outcomes.json`` names
        file = OUTCOMES[name]["file"] if tier == "mvp" else next(iter(files))
        dataset = mapping.dataset_of(list(files))
        if dataset is None:
            raise BenchError(f"{name}: the mapping knows none of its files")
        items = [
            _asked(dataset, file, i)
            for i in spec["items"]
            if tier != "mvp" or _gradable(dataset, file, i["id"])
        ]
        made[name] = Topic(name, tier, dataset, files[file], spec["files"][files[file]], items,
                           spec.get("title"), spec.get("design"),
                           spec.get("documentation_sha256"))  # fmt: skip
    return made


def claim_id(item: str) -> str:
    return f"data:{item}"


def truth(topic: Topic) -> dict[str, Any]:
    claims = {}
    for item in topic.items:
        # a description of the outcome (its class counts) is found, never a fault to confirm
        rules = _rules(topic.dataset, item["id"])
        if rules and all(set(r.kinds) <= set(mapping.CLASSES) for r in rules):
            continue
        there = item["level"] != "must_not"
        entry: dict[str, Any] = {"type": "data", "values": {"fault_present": int(there)}}
        if item["level"] == "must_find":
            entry["required"] = True
        claims[claim_id(item["id"])] = entry
    made: dict[str, Any] = {"format": TRUTH_FORMAT, "topic": topic.id, "claims": claims}
    if topic.tier == "planted":
        # the documentation times these columns "in the year" and the outcome "the yearly value",
        # and names no moment of prediction: either reading, with its assumption, is right
        for column in OPEN_TIMING:
            claims[f"{claim_id('forbidden_column')}:{column}"] = {"type": "data", "open": True}
        made["default"] = {"data": {"fault_present": 0}}
    return made


def outcome(
    topic: Topic, columns: Sequence[str], documents: dict[str, str]
) -> tuple[str, str | None] | None:
    """(the outcome's column, its positive class when known) of a topic whose table has
    ``columns``; None when nothing says which it is."""
    if topic.tier == "planted":
        pair = mapping.PLANTED_TABLES.index(topic.id) // 2
        return synth.OUTCOME, ("1", None)[pair % 2]  # classification, then regression
    named = {
        column
        for rule in mapping.P60_RULES
        if rule.dataset == topic.dataset and rule.item in OUTCOME_ITEMS and rule.column
        for column in columns
        if re.fullmatch(rule.column, column, re.IGNORECASE)
    }
    if len(named) == 1:
        return named.pop(), None
    given = OUTCOMES.get(topic.dataset)
    if named or given is None:
        return None
    if given["column"] not in columns:
        raise BenchError(f"{topic.id}: the table has no column {given['column']!r}")
    if not documents:
        raise BenchError(f"{topic.id}: no documentation says which column is the outcome")
    # refuses words the documentation does not hold
    person.verify(topic.id, documents, {topic.id: (("", next(iter(documents)), given["quote"]),)})
    return given["column"], None
