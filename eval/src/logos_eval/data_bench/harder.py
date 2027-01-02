"""A second series of planted tables: six kinds of fault at three levels of difficulty.

The first series (``planted``) is frozen and has one level of four kinds. Here each public table
is made three times, ``easy``, ``medium`` and ``hard``: fewer rows are touched and each fault looks
more like real data from one level to the next. The columns are drawn by a seed made of the
table's name and are the same at every level, so only the difficulty differs. Levels and rules
were written before any tool read these tables.

``caught`` is one rule for every tool: a finding of a kind that speaks of the fault (``SPEAKS``)
and names its column counts the planted rows; one about two columns names both. The count is what
the planted table has more than its clean twin, for the same kind of finding, and it may be off by
a fifth. ``exact`` asks the very number.

``run`` puts one tool on the tables of ``eval/topics.json``, the ones the platform is developed
on; tables held out for a verdict have no place here. ``alarms`` counts what the tool says of the
clean twin in the same kinds: the twin is a real table, so an alarm there may be a real quirk, and
the number is read against another tool's or another version's."""

from __future__ import annotations

import os
import time
import warnings
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from logos_eval import tables
from logos_eval.data_bench import adapters, planted
from logos_eval.data_bench.key import BenchError, sha256

Json = dict[str, Any]

LEVELS = ("easy", "medium", "hard")
#: what can be put on the tables, by name
TOOLS: dict[str, Callable[..., dict[str, list[Json]]]] = {
    "logos": adapters.core,
    "simple": adapters.simple,
    **{name: partial(adapters.library, name=name) for name in adapters.LIBRARIES},
}
#: a fixed few tables that hold every kind of fault, for about a minute's look
SMALL = ("seoul_bike", "garment_productivity", "german", "student_performance", "cirrhosis",
         "auto_mpg", "real_estate_valuation", "wine")  # fmt: skip
#: share of the rows each fault touches
SHARES = {"easy": 0.04, "medium": 0.01, "hard": 0.002}
FACTORS = {"easy": 1000, "medium": 100, "hard": 10}
FEWEST = 3  # rows, on a small table
MANY = 20  # distinct values of a measured column
DATE = r"^\d{1,4}[-/]\d{1,2}[-/]\d{1,4}"
#: the number of a finding that says how many rows it is about, by its kind
COUNTS = {
    "cross_rule": ("n_violations",),
    "end_code": ("n_rows",),
    "exact_duplicates": ("n_duplicates",),
    "extreme_values": ("n_apart", "n_beyond"),
    "floor_ceiling": ("n_at_end",),
    "label_variant": ("n_in_variants",),
    "out_of_range": ("n_out_of_range",),
    "rare_event": ("n_minor",),
    "odd_length": ("n_rows",),
    "sparse_levels": ("n_in_sparse",),
    "unit_scale": ("n_scaled",),
}
#: the kinds of finding, of any tool, that tell a reader of each fault. Without this a finding
#: about something else that happens to count as many rows would earn it.
SPEAKS = {
    "contradiction": ("cross_rule",),
    "label_variant": ("label_variant", "odd_length", "rare_event", "sparse_levels"),
    "missing_code": ("end_code", "extreme_values", "floor_ceiling", "missing_word",
                     "out_of_range"),
    "repeated_rows": ("exact_duplicates",),
    "unit_mix": ("extreme_values", "out_of_range", "unit_scale"),
    "wrong_date": ("extreme_values", "odd_length", "out_of_range"),
}  # fmt: skip


def _code(values: pd.Series, level: str) -> str:
    """The missing code: far below every value, then a run of nines ever nearer the largest."""
    if level == "easy":
        return "-9999" if (values == -999).any() else "-999"
    top = float(values.max())
    digits = max(2, len(str(int(abs(top)))) + (level == "medium"))
    code = int("9" * digits)
    while code <= top or (values == code).any():
        code = code * 10 + 9
    return str(code)


def _spelling(label: str, level: str) -> str:
    """The same label: in capitals with a space, with a space only, with two letters swapped."""
    if level == "easy":
        return f"{label.upper()} " if label.upper() != label else f"{label.lower()} ."
    if level == "medium":
        return f"{label} "
    middle = max(1, len(label) // 2)
    typed = label[: middle - 1] + label[middle] + label[middle - 1] + label[middle + 1 :]
    return typed if typed != label else label + label[-1]


def _ordered(numbers: dict[str, pd.Series], free: list[str]) -> list[tuple[str, str]]:
    """Pairs of columns where the first is never above the second and often close to it."""
    names = free[:40]
    out = []
    for low in names:
        for high in names:
            a, b = numbers[low], numbers[high]
            if low == high or not (a <= b).all() or (a < b).mean() < 0.1:
                continue  # the same column twice cannot contradict itself
            if a.quantile(0.9) > b.quantile(0.1):
                out.append((low, high))
    return out


def plan(table: str, clean: pd.DataFrame, outcome: set[str] | None = None) -> Json:
    """fault -> the column or columns it is planted in, the same at every level."""
    rng = np.random.default_rng(int(sha256(f"harder:{table}".encode())[:8], 16))
    outcome = planted.outcomes(table, clean) if outcome is None else outcome
    numbers = {c: v for c, v in planted._numbers(clean).items() if c not in outcome}
    free = sorted(c for c, v in numbers.items() if v.nunique() > MANY)
    chosen: Json = {}
    if pairs := _ordered(numbers, free):
        chosen["contradiction"] = list(pairs[int(rng.integers(len(pairs)))])
        free = [c for c in free if c not in chosen["contradiction"]]
    if free:
        chosen["missing_code"] = [free.pop(int(rng.integers(len(free))))]
    if positive := [c for c in free if (numbers[c] > 0).all()]:
        chosen["unit_mix"] = [positive[int(rng.integers(len(positive)))]]
    text = [c for c in clean.columns if c not in outcome and c not in numbers]
    if dates := [c for c in text if clean[c].astype(str).head(200).str.match(DATE).mean() > 0.9]:
        chosen["wrong_date"] = dates[:1]
    if labels := sorted(
        c for c in text
        if c not in dates and 2 <= clean[c].nunique() <= MANY
        and len(str(clean[c].value_counts().index[0])) >= 4
    ):  # fmt: skip
        chosen["label_variant"] = [labels[int(rng.integers(len(labels)))]]
    if not clean.duplicated().any():
        chosen["repeated_rows"] = []
    return chosen


def _later(date: str, level: str) -> str:
    """The date a century on, ten years on, or one year on."""
    years = {"easy": 100, "medium": 10, "hard": 1}[level]
    parts = date.replace("/", "-").split("-")
    year = next((p for p in parts if len(p) >= 4), None)
    if year is None:
        return date
    return date.replace(year[:4], str(int(year[:4]) + years), 1)


def make(table: str, level: str, clean: pd.DataFrame, chosen: Json) -> tuple[Any, list[Json]]:
    """(the planted table, its faults with the rows each touches)."""
    rng = np.random.default_rng(int(sha256(f"harder:{table}:{level}".encode())[:8], 16))
    frame, n = clean.copy(), len(clean)
    many = max(FEWEST, round(SHARES[level] * n))
    marks: dict[str, np.ndarray] = {}
    said: dict[str, Any] = {}

    def rows(among: np.ndarray | None = None) -> np.ndarray:
        pool = np.arange(n) if among is None else np.flatnonzero(among)
        return np.sort(rng.choice(pool, min(many, max(1, len(pool) // 2)), replace=False))

    for fault, columns in chosen.items():
        if fault == "missing_code":
            values = pd.to_numeric(frame[columns[0]])
            said[fault] = _code(values, level)
            marks[fault] = rows()
            frame.loc[marks[fault], columns[0]] = said[fault]
        elif fault == "unit_mix":
            said[fault] = FACTORS[level]
            marks[fault] = rows()
            real = frame.loc[marks[fault], columns[0]].astype(float) * FACTORS[level]
            frame.loc[marks[fault], columns[0]] = real.map(lambda v: f"{v:.10g}")
        elif fault == "label_variant":
            label = str(frame[columns[0]].value_counts().index[0])
            said[fault] = _spelling(label, level)
            marks[fault] = rows((frame[columns[0]] == label).to_numpy())
            frame.loc[marks[fault], columns[0]] = said[fault]
        elif fault == "wrong_date":
            marks[fault] = rows()
            frame.loc[marks[fault], columns[0]] = [
                _later(str(v), level) for v in frame.loc[marks[fault], columns[0]]
            ]
        elif fault == "contradiction":
            low, high = columns
            apart = (pd.to_numeric(frame[low]) < pd.to_numeric(frame[high])).to_numpy()
            marks[fault] = at = rows(apart)
            frame.loc[at, [low, high]] = frame.loc[at, [high, low]].to_numpy()
    order = np.arange(n)
    if "repeated_rows" in chosen:
        order = np.concatenate([order, rows()])
        frame = frame.iloc[order].reset_index(drop=True)
    faults = [
        {"fault": f, "columns": chosen[f], "said": said.get(f),
         "rows": int(np.isin(order, at).sum())}
        for f, at in marks.items()
    ]  # fmt: skip
    if "repeated_rows" in chosen:
        faults.append({"fault": "repeated_rows", "columns": [], "said": None,
                       "rows": int(frame.duplicated().sum())})  # fmt: skip
    return frame, faults


def load(table: str) -> tuple[pd.DataFrame, Json]:
    clean, _ = tables.load(table)
    return clean, plan(table, clean)


def _counted(findings: list[Json], fault: Json) -> dict[Any, float]:
    """(kind, what it names) -> the rows the findings about this fault's column count."""
    out: dict[Any, float] = {}
    for f in findings:
        numbers = f.get("numbers") or {}
        if f["kind"] not in SPEAKS[fault["fault"]] or not set(fault["columns"]) <= set(
            f["columns"]
        ):
            continue
        if f["kind"] == "missing_word":
            counts = {(f["kind"], w): v for w, v in (numbers.get("levels") or {}).items()}
        else:
            names = numbers.get("family") or (
                numbers.get("value") if f["kind"] == "end_code" else ""
            )
            counts = {
                (f["kind"], str(names), key): numbers[key]
                for key in COUNTS.get(f["kind"], ())
                if isinstance(numbers.get(key), (int, float))
            }
        for key, value in counts.items():
            out[key] = max(out.get(key, 0), value)
    return out


def alarms(findings: list[Json], fault: str, columns: Sequence[str] = ()) -> int:
    """How many findings speak of ``fault`` with rows to show, on ``columns`` or anywhere."""
    at = {"fault": fault, "columns": columns}
    return sum(any(v > 0 for v in _counted([f], at).values()) for f in findings)


def judge(fault: Json, on_planted: list[Json], on_clean: list[Json]) -> Json:
    now, before = _counted(on_planted, fault), _counted(on_clean, fault)
    gained = {k: v - before.get(k, 0) for k, v in now.items()}
    n = fault["rows"]
    near = {k[0]: v for k, v in gained.items() if abs(v - n) <= 0.2 * n}
    return {
        "caught": bool(near),
        "exact": any(v == n for v in near.values()),
        "by": sorted(near),
        "gained": {str(k): v for k, v in gained.items() if v},
    }


def _table(tool: str, table: str) -> Json:
    warnings.simplefilter("ignore")
    started = time.perf_counter()
    clean, chosen = load(table)
    frames, faults = {"clean": clean}, {}
    for level in LEVELS:
        frames[level], faults[level] = make(table, level, clean, chosen)
    line: Json = {"table": table, "rows": len(clean)}
    try:
        found, error = TOOLS[tool](frames), None
    except Exception as crash:  # noqa: BLE001 - a table that breaks caught nothing, and says so
        found, error = {name: [] for name in frames}, f"{type(crash).__name__}: {crash}"[:300]
    line["faults"] = [
        {"level": level, **f, **judge(f, found[level], found["clean"])}
        for level in LEVELS for f in faults[level]
    ]  # fmt: skip
    line["failed_checks"] = sorted({f["numbers"]["check"] for each in found.values() for f in each
                                    if f["kind"] == "check_failed"})  # fmt: skip
    # on the very columns a fault is planted in, and over the whole table
    line["alarms"] = None if error else {
        "on_planted_columns": {f: alarms(found["clean"], f, c) for f, c in chosen.items()},
        "whole_table": dict(Counter(f["kind"] for f in found["clean"]
                                    if any(alarms([f], fault) for fault in SPEAKS))),
    }  # fmt: skip
    return line | {"error": error, "seconds": round(time.perf_counter() - started, 1)}


def run(names: Sequence[str], tool: str = "logos", workers: int = 2) -> Iterator[Json]:
    """One line a table, in the order given. Nothing is written."""
    if other := sorted(set(names) - set(planted.public_tables())):
        raise BenchError(f"not a development table: {', '.join(other)}")
    os.environ |= {f"{k}_NUM_THREADS": "1" for k in ("OMP", "OPENBLAS", "MKL")}
    with ProcessPoolExecutor(workers) as pool:
        yield from pool.map(partial(_table, tool), names)


def summary(lines: Sequence[Json]) -> Json:
    """The caught of every fault by kind and level, and the alarms of the clean twins. A table
    that broke caught nothing; its alarms are unknown and it is named."""
    faults = [f for line in lines for f in line["faults"]]
    read = [line["alarms"] for line in lines if line["alarms"] is not None]
    whole = Counter()
    for one in read:
        whole.update(one["whole_table"])

    def caught(**same: str) -> str:
        of = [f["caught"] for f in faults if all(f[k] == v for k, v in same.items())]
        return f"{sum(of)}/{len(of)}"

    return {
        "tables": len(lines),
        "broken": [line["table"] for line in lines if line["error"]],
        "failed_checks": {
            line["table"]: line["failed_checks"] for line in lines if line["failed_checks"]
        },
        "caught": caught(),
        "by_fault": {
            kind: {level: caught(fault=kind, level=level) for level in LEVELS}
            for kind in sorted({f["fault"] for f in faults})
        },
        "alarms_on_clean_twins": {
            "planted_columns": {
                kind: f"{sum(bool(a[kind]) for a in on)}/{len(on)}"
                for kind in sorted(SPEAKS)
                if (
                    on := [a["on_planted_columns"] for a in read if kind in a["on_planted_columns"]]
                )
            },
            "whole_table": sum(whole.values()),
            "by_kind": dict(sorted(whole.items())),
        },
    }
