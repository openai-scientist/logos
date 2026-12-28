"""The two entry points of the Dataset bench: ``run_floor`` and ``freeze``.

``run_floor`` puts the library floor on the planted table and the clean twin of each table named,
and counts per table: planted faults caught and missed, ``must_not`` items broken, and false
alarms, the findings on the clean twin that map to a planted fault. A table that crashes is a row
with ``error`` that caught nothing; its false alarms are unknown (``None``), never zero.

``freeze`` makes every artifact again by code and writes ``eval/data_bench/FROZEN.md``, which
names the sha256 of each. Freezing again after a run starts a new series."""

from __future__ import annotations

import json
import time
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from logos_eval import plant
from logos_eval.data_bench import adapters, build_key, mapping, planted
from logos_eval.data_bench.key import (
    ANSWERS,
    FROZEN,
    PLANTED,
    RAW,
    BenchError,
    digest,
    frozen,
    sha256,
)
from logos_eval.data_bench.score import score

Json = dict[str, Any]
Profiler = Callable[[dict[str, pd.DataFrame]], dict[str, list[Json]]]


def hashes() -> dict[str, str]:
    """The sha256 the code gives now, for the lines of ``FROZEN.md`` that are not key files."""
    return {"mapping": mapping.mapping_hash(), "ydata floor": adapters.profiler_hash()}


def floor_row(table: str, entry: Json, found: dict[str, list[Json]]) -> Json:
    """The counts of one table from the findings on its planted table and its clean twin."""
    dataset = f"planted:{table}"
    rules = mapping.planted_rules(dataset, entry["items"])
    spec = {"items": entry["items"]}
    mapped = mapping.map_findings(found["planted"], dataset, rules)
    on_planted = score(spec, {"findings": mapped})
    on_clean = mapping.map_findings(found["clean"], dataset, rules)
    faults = {i["id"] for i in entry["items"] if i["level"] == "must_find"}
    alarms = [f for f in on_clean if f["kind"] in faults]
    must = on_planted["must_find"]
    return {
        "table": table,
        "caught": must["found"],
        "of": must["total"],
        "missed": must["missed"],
        # told of by its kind and column, whatever number of rows was told
        "named": sorted(faults & {f["kind"] for f in mapped}),
        "must_not_broken": on_planted["must_not"]["broken"]
        + score(spec, {"findings": on_clean})["must_not"]["broken"],
        "false_alarms": len(alarms),
        "false_alarm_faults": sorted({f["kind"] for f in alarms}),
        "unmatched": on_planted["unmatched"]["count"],
        "reported": {name: len(found[name]) for name in ("planted", "clean")},
        "alerts": found,
    }


def run_floor(
    tables: Sequence[str], profiler: Profiler | None = None, library: str = "ydata"
) -> list[Json]:
    """One row per table, in the order given; see the module's docstring."""
    profiler = profiler or (lambda frames: adapters.library(frames, name=library))
    key = planted.frozen_key()
    for name, found in hashes().items():
        if found != frozen(name):
            raise BenchError(f"the {name} has sha256 {found}; FROZEN.md froze {frozen(name)}")
    stamp = {
        "planted_sha256": frozen("planted/answers.json"),
        "mapping_sha256": frozen("mapping"),
        "library": library,
        "floor_sha256": adapters.profiler_hash(library),
    }
    rows = []
    for table in tables:
        start = time.perf_counter()
        entry = key["datasets"].get(table, {"items": []})
        try:
            clean, planted_table, _, entry = planted.checked_pair(table, key)
            found = profiler({"planted": planted_table, "clean": clean})
            row = floor_row(table, planted.json_of(entry), found)
            error = None
        except Exception as crash:
            traceback.print_exc()
            error = f"{type(crash).__name__}: {crash}"
            missed = [i["id"] for i in entry["items"] if i["level"] == "must_find"]
            row = {"table": table, "caught": 0, "of": len(missed), "missed": missed, "named": [],
                   "must_not_broken": [], "false_alarms": None}  # fmt: skip
        seconds = round(time.perf_counter() - start, 3)
        rows.append({**row, **stamp, "seconds": seconds, "error": error})
    return rows


def case_floor(
    case: str, seed: int, profiler: Profiler | None = None, library: str = "ydata"
) -> Json:
    """The same row for a case with planted faults and its ``clean_twin``: the floor beside the
    Dataset agent's runs on the same two tables."""
    made = plant.make(case, seed)
    twin = made.spec.get("clean_twin")
    if not twin:
        raise BenchError(f"the case {case} names no clean_twin")
    clean = plant.make(twin, seed).table
    entry = planted.json_of({"items": planted._items(made.faults)})
    taken: Json = {}  # of the two tables together
    frames = {"planted": made.table, "clean": clean}
    found = profiler(frames) if profiler else adapters.library(frames, taken, library)
    return {**floor_row(case, entry, found), "library": library, "seed": seed,
            "rows": len(made.table),
            "taken": taken or None}  # fmt: skip


FROZEN_HEAD = """# Dataset bench: frozen keys

Written by `logos_eval.data_bench.run.freeze`; do not edit by hand. Each sha256 below is computed
by code from the artifact. The bench stops when an artifact differs from its line. Changing an
artifact after any system ran on it starts a new series and is recorded under "Changes".

"""

FROZEN_BODY = """
## What each artifact is

- `answers.mvp.json`: 30 items on six real datasets (Breast Cancer Wisconsin, Wine, Bank
  Marketing, Concrete, California Housing, imbalanced-learn's Ecoli and Abalone), built by
  `data_bench/build_key.py` from the 13 raw files as their sources ship them. The sha256 of each
  raw file is inside the key. The files live under `.cache/bench/data_bench/raw`, copied from the
  earlier cache `.cache/bench/s1/raw`; they are not committed.
- `planted/answers.json`: for each public table of `eval/topics.json`, the faults planted by
  `plant.plant_faults` (seed from the table's name), their items counted on the planted file, and
  the sha256 of the planted table and of its clean twin.
- clean twins: the sha256 of the sha256 of every clean twin, by table.
- mapping: the rules that turn a system's words into item ids (`data_bench/mapping.py`).
- ydata floor: the pinned profiler and the script that reads its alerts.

## Limitations

- The person who chose the items of the 30-item key and their levels also designs the system.
- About 21 of the 30 items repeat items of the topics in `eval/topics.json` on the same tables
  (Wine, Bank Marketing, Concrete, California Housing, Ecoli, Abalone). They are not independent
  evidence. Only the items about versions of a dataset are new: Breast Cancer Wisconsin
  `version_ambiguous` and `orig_*`, Bank Marketing `versions`, `doc_contradiction` and the parts
  of `pdays_sentinel` and `duplicates` read on the old bank file.
- The clean twin is a real table, not a table without any fault: it keeps the real quirks of its
  source. Only a finding that maps to a fault planted in its twin counts as a false alarm there.
- The planted faults are of five kinds only: a missing code, a foreign unit, a misspelt label,
  repeated rows, and real zeros that must not be held missing.

## Changes

- 2026-12-14, carried over from the earlier freeze: `bcw/orig_missing_code` moved from
  `must_find` to `should_find`, approved by the user, because the platform's intake turned the 16
  `?` cells into empty cells before the agent worked, so nothing was left to confirm. The truth
  did not change.
- 2026-12-21: restored from commit ff72bfe39 and frozen again with the hashes above. The 31 items
  rebuilt from the raw files are equal to the earlier key. Later scoring notes of the earlier
  freeze are not carried over: they belonged to scoring tools that no longer exist.
- 2026-12-21, after the second input audit, before any run: the public tables were built again
  (`eval/tables/build.py`). bcw_diag, wine, adult, german, mushroom, auto_mpg and yacht take the
  column names of their UCI pages, concrete the names of its page's variables table, and
  creditcard and points_a/b/c changed their documents. `mapping.py` follows the new names
  (bcw_diag `ID`, `Diagnosis`; wine `class`; adult `capital-gain`, `capital-.*`, `income`, `race`,
  `sex`; german `class`; mushroom `veil-type`). New hashes: planted/answers.json
  `123bce7f97455f8af87e0cccc7ba78e9c03133abf75e58e4293fc4b1ae0178bb`, clean twins
  `7cfff6b067ab632e9321e5dbe5faf3cb47f9efc457c57896ac28141ed2c8279f`, mapping
  `df8ae618c9e930f05d6ef23586c175d66b5ab92c07a52e9d0143522cc7ff4919`. answers.mvp.json and the
  ydata floor did not change.
- 2026-12-21, still before any run: the topics took ids that say what they ask
  (`<table>-<short question>`, the old ids in `eval/tables/topic-renames.json`). The `projects` of
  the 31-item key name the new ids, and one claim of Wine names `wine-feature-scaling`; the
  topics of California Housing, Ecoli and Abalone left with their tables, so those datasets back
  no topic now (their items stay: they are read on the raw files). The topics written by rule
  (`logos_eval.topics.RULE`) put every table of the 45 in `eval/topics.json`, so the planted key
  covers all 45; `mapping.py` takes the rules of their items from the topics. The document the
  bench hands on is the source's words only (`plant.as_sent`). The hashes above are the new ones.
- 2026-12-26: `wine/scale_spread` left the key with its rule. The platform gives no verdict on
  how far apart the ranges of columns lie since it shows them as numbers, and no stored result
  names the item. 30 items remain.
- 2026-12-26: `range_spread` left the topics of `eval/topics.json` for the same reason: a must_find
  of wine, wine_quality, bcw_diag and airfoil, a should_find of german. `mapping.py` lost its rule;
  no stored result was scored on it (`quality.py` never had a rule to read it).
"""


def frozen_text(lines: dict[str, str]) -> str:
    named = "".join(f"- {name}: sha256 `{value}`\n" for name, value in lines.items())
    return FROZEN_HEAD + named + FROZEN_BODY


def _write_json(path: Path, value: Any) -> bytes:
    data = (json.dumps(planted.json_of(value), indent=1, ensure_ascii=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def freeze(raw: Path = RAW, tables: Sequence[str] | None = None) -> dict[str, str]:
    """Make every artifact again, write it and ``FROZEN.md``; return the sha256 of each."""
    build_key.fetch(raw)
    answers = _write_json(ANSWERS, build_key.build(raw))
    key = planted.build(list(tables) if tables else None)
    planted_bytes = _write_json(PLANTED, key)
    twins = {name: entry["clean_sha256"] for name, entry in key["datasets"].items()}
    lines = {
        "answers.mvp.json": sha256(answers),
        "planted/answers.json": sha256(planted_bytes),
        "clean twins": digest(twins),
        **hashes(),
    }
    FROZEN.write_bytes(frozen_text(lines).encode())
    return lines
