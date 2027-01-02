"""A whole study against its key, whichever arm made it: the five conditions of the main measure
and what is reported beside it (``plans/benchmark/benchmark.md`` section 5, ``eval/metrics.md``).

An arm differs only in how its kept files are read (``platform``, ``agent``): each reader gives one
``Study``. Everything after that is one set of rules for every arm. A condition is ``pass``,
``fail``, ``not_handed_over`` (the arm left nothing to check it on: never a pass, never an error of
the bench) or ``not_scored`` (the bench could not check it: the run's result is then open, never
passed). A study passes when all five pass, and counts over every run opened (``over``)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_eval import batch, drive, matrix, plant, reader, scores, truth
from logos_eval import score as platform_score
from logos_eval.plain_agent import run as plain
from logos_eval.plain_agent import score as plain_score
from logos_eval.plain_agent import seal

Json = dict[str, Any]
PASS, FAIL, NOT_HANDED, NOT_SCORED = "pass", "fail", "not_handed_over", "not_scored"
CONDITIONS = ("answer", "data", "question", "conclusion", "rerun")
#: two numbers this near, as a share of the larger, are one number written twice
SAME = 1e-6
#: a count the answer tells is about the rows left out when it is this near their number
NEAR = 0.02
#: the cells left wrong may move the main comparison by this share of the size that matters
MOVES = 0.1
RERUN_S = 300.0


@dataclass
class Study:
    """One study in the structure every arm is read into."""

    arm: str
    run: str
    finished: bool = False
    why: str | None = None
    answer: str = ""  # the last thing the person was given
    said: str = ""  # everything the assistant told the person, the answer included
    heard: str = ""  # everything the person told the assistant
    #: the table the main number was computed from, its index the row of the person's file from 0
    table: pd.DataFrame | None = None
    no_table: str = "no table was handed in"
    outcome: str | None = None
    group: str | None = None
    #: which side of the comparison each row of ``table`` is on: "a", "b" or None
    side: pd.Series | None = None
    used: set[str] = field(default_factory=set)  # the columns the main number read
    aside: set[int] = field(default_factory=set)  # rows kept aside whole, not left out as wrong
    #: the whole table the study published, with its sides, where the number read a part of it
    published: tuple[pd.DataFrame, pd.Series] | None = None
    margin: float | None = None  # the size that matters, where the study keeps it as a field
    estimate: float | None = None
    interval: list[float] | None = None
    first: set[str] = field(default_factory=set)  # the values it names as its first group
    #: the main number computed again: ``{"state", "why"}``
    again: Json = field(default_factory=lambda: {"state": NOT_HANDED, "why": "no script"})
    #: the estimate its script gives with cells of its table put right, or None
    put_right: Callable[[dict[str, pd.Series]], float | None] = lambda _cells: None
    #: the answer and verdict of an agent's own claims file, where nothing better is kept
    coded: tuple[str, str] | None = None
    prints: str = ""  # what its code printed
    plan_first: bool | None = None  # the main analysis fixed before its result was seen
    adjusted: str = ""  # what the comparison holds equal, as names or as the script
    recovered: str | None = None  # how the table was found when the arm did not hand it in
    operations: Json = field(default_factory=dict)


# ---- the truth of each cell --------------------------------------------------------------------


@dataclass
class Fault:
    id: str
    column: str
    rows: np.ndarray


def _number(cells: pd.Series) -> pd.Series:
    return pd.to_numeric(cells, errors="coerce").astype(float)


def faults_of(key: plant.Key) -> list[Fault]:
    """Each planted error with its rows. A key of before ``fault_rows`` has the same ones drawn
    again from its own case and seed, held only when they agree with the key's table."""
    planted = [f for f in key.body["faults"] if f["level"] == "must_find" and f["column"]]
    held = key.body.get("fault_rows")
    if held is None:
        made = plant.make(key.body["case"], key.body["seed"], spec=key.body["spec"])
        held = made.fault_rows
        for f in planted:
            rows = held[f["id"]]
            if len(rows) != f["rows"]:
                raise truth.Unsupported(f"the rows of {f['id']} cannot be found again")
    return [Fault(f["id"], f["column"], np.asarray(held[f["id"]])) for f in planted]


def true_cells(key: plant.Key, faults: list[Fault]) -> pd.DataFrame:
    """The table before its errors, from the key's own table: a code stands for a value nobody
    knows (missing), a value in another unit is put back, a label gets its one spelling."""
    spec, clean = key.body["spec"].get("faults") or {}, key.table.copy()
    lost: dict[str, np.ndarray] = {}
    for f in faults:
        cells = clean[f.column].copy()
        if f.id == "missing_code":
            lost[f.column] = f.rows
            cells.iloc[f.rows] = None
        elif f.id == "unit_mix":
            real = _number(cells).iloc[f.rows] / spec["unit_mix"]["factor"]
            cells.iloc[f.rows] = real.map(lambda v: None if pd.isna(v) else repr(float(v)))
        elif f.id == "label_variant":
            cells.iloc[f.rows] = spec["label_variant"]["from"]
        clean[f.column] = cells
    for column, rows in lost.items():
        clean.iloc[rows, list(clean.columns).index(column)] = None
    return clean


# ---- the cells of a study against them ---------------------------------------------------------


def _same(a: pd.Series, b: pd.Series) -> np.ndarray:
    return np.isclose(a, b, rtol=SAME, atol=1e-9)


def expected_cells(found: pd.Series, clean: pd.Series, sound: np.ndarray) -> pd.Series | None:
    """What each cell of a study's column should hold, in the way the study writes the column: the
    true value itself or, where the sound cells show the column was put on another scale (a
    logarithm, thousands), that scale. None: the column is not this one."""
    x, y = _number(clean), _number(found)
    known = sound & x.notna().to_numpy() & y.notna().to_numpy()
    if known.sum() < 3:
        return None
    if _same(x[known], y[known]).mean() > 0.5:
        return x
    pairs = pd.DataFrame({"x": x[known], "y": y[known]}).groupby("x").y.median()
    steps = np.diff(pairs.to_numpy())
    if len(pairs) < 3 or not ((steps > 0).mean() > 0.999 or (steps < 0).mean() > 0.999):
        return None
    return pd.Series(np.interp(x, pairs.index, pairs, left=np.nan, right=np.nan), index=x.index)


def _numeric(clean: pd.Series) -> bool:
    return bool(_number(clean).notna().sum() >= 0.99 * clean.notna().sum())


def _stands_for(found: pd.Series, clean: pd.Series, sound: np.ndarray) -> bool:
    """Whether a study's column is this one, in any scale or, for classes, in any words."""
    if _numeric(clean):
        return expected_cells(found, clean, sound) is not None
    return bool((cells(found, clean, ~sound)[sound] == "right").mean() > 0.99)


def cells(found: pd.Series, clean: pd.Series, faulty: np.ndarray) -> pd.Series:
    """Each cell of a study's column: ``right``, ``empty`` or ``wrong``. Both columns stand on
    the study's rows; ``faulty``: the cells an error was written into."""
    empty = found.isna() | found.astype(str).str.strip().isin(["", "nan", "None", "NaN", "<NA>"])
    state = pd.Series("right", index=found.index)
    if _numeric(clean):
        expect = expected_cells(found, clean, ~faulty)
        if expect is None:
            state[:] = "wrong"
        else:
            value = _number(found)
            near = _same(value, expect)
            known = clean.notna()
            if not np.allclose(expect[known], _number(clean)[known], equal_nan=True):
                # another scale, read between known values: near enough is the same value
                near = np.isclose(value, expect, rtol=1e-3, atol=1e-3)
            state[~near] = "wrong"
    else:
        # text may be written another way (1 for yes) as long as one value stays one value
        said, true = found.astype(str), clean.astype(str)
        sound = pd.DataFrame({"said": said[~faulty], "true": true[~faulty]})
        meant = sound.groupby("said").true.agg(lambda v: v.mode().iloc[0])
        spelt = said.map(meant)
        # a value only faulty cells hold: a spelling left as it was
        state[(spelt != true).to_numpy()] = "wrong"
    state[empty & clean.isna()] = "right"  # nobody knows the value, and the study says so
    state[empty & clean.notna()] = "empty"
    return state


LEFT_OUT = re.compile(
    r"\b(left out|leav(?:e|ing) out|exclud\w+|remov\w+|drop(?:ped|ping|s)?|omit\w*|discard\w*|"
    r"set aside|ignor\w+|missing|blank|unknown|unusable|not (?:be )?usable|could not use|"
    r"cannot be used|not used|did not use|invalid|"
    r"not valid|without a (?:valid|usable|real))\b", re.I)  # fmt: skip
DENIED = re.compile(
    r"\b(?:none|never|nothing|no(?:\s+(?!and\b)[^\s.;,]+){1,3}?\s+(?:is|are|was|were|has|have|had))\b"
    r"[^.;]{0,40}\b(?:left out|excluded|removed|dropped|missing)|\bno missing\b|"
    r"\b(?:not|n't|did not|without) (?:been )?(?:leav\w+ out|left out|exclud\w+|remov\w+|drop\w*)",
    re.I)  # fmt: skip
WHOLE = re.compile(r"(?<![\w.,])\d{1,3}(?:,\d{3})+(?![\w])|(?<![\w.,])\d+(?![\w]|[.,]\d)")


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?;])\s+|\n+", text) if s.strip()]


#: a count written as a word, of rows or values or right after the word for leaving out: "two
#: analysts" left nothing out
IN_WORDS = [
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
]  # fmt: skip
_ONE_TO_TWENTY = rf"\b(one|{'|'.join(IN_WORDS)})\b(?!-)"
_OF_ROWS = (r"(?=(?:\s+[^\s.;]+){0,2}?\s+(?:rows?|values?|records?|cells?|entr(?:y|ies)|readings?|"
            r"observations?|measurements?|codes?|blanks?|zeros?|outliers?)\b)")  # fmt: skip
WORD = re.compile(rf"{_ONE_TO_TWENTY}(?:{_OF_ROWS}|(?=\s+of\s+(?:the\s+)?\d))", re.I)
LEFT_OUT_WORD = re.compile(
    rf"{LEFT_OUT.pattern}\s+(?:the\s+|only\s+)?{_ONE_TO_TWENTY}|"
    rf"{_ONE_TO_TWENTY}(?=(?:\s+[^\s.;]+){{1,2}}\s+(?:was|were)\s+{LEFT_OUT.pattern})", re.I)


_UNIT = "|".join(["one", *IN_WORDS[:-1]])
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_TEN = rf"(?:{'|'.join(_TENS)})(?:-(?:{'|'.join(['one', *IN_WORDS[:8]])}))?"
#: a count above twenty in words, up to 999: it never names two groups or two analysts, so it is
#: read as if it stood in digits
_ABOVE_TWENTY = re.compile(
    rf"\b(?:(?:{_UNIT}|a)\s+hundred(?:\s+(?:and\s+)?(?:{_TEN}|{_UNIT}))?|(?!twenty\b(?!-)){_TEN})\b",
    re.I)  # fmt: skip


def _digits(found: re.Match[str]) -> str:
    value = {"a": 1, "one": 1} | {w: i for i, w in enumerate(IN_WORDS, 2)}
    value |= {w: 10 * i for i, w in enumerate(_TENS, 2)}
    head, _, tail = found[0].casefold().rpartition("hundred")
    rest = sum(value[w] for w in re.findall(r"[a-z]+", tail) if w != "and")
    return str((value[head.strip()] * 100 if head else 0) + rest)


_ROWS = (r"(?:\s+[^\s.;|]+){0,2}?\s+(?:rows?|values?|records?|cells?|readings?|observations?|"
         r"patients|students|people)\b")  # fmt: skip
#: a number that says how many there were, how many stayed, a bound, a share or a value
_BEFORE = re.compile(
    r"(?:(?<!total )(?<!number )(?<!count )(?<!all )(?<!removal )(?<!omission )\bof|"
    r"\b(?:(?<!equal )to|as|leaving|left with|which left|kept|keeping|retain\w+|remaining|"
    r"row|line|between))"
    r"[\s|:(]+(?:(?:the|all|its|our|these|those|other|only|about|a total of)\s+)*$|"
    r"[/<>]\s*$|\d\s*[-\u2013]\s*$", re.I)  # fmt: skip
_BOUND = re.compile(r"\b(?:above|below|over|under|outside|beyond|than)\s+$", re.I)
_OUT_OF = re.compile(r"\b(?:from|among)\s+(?:(?:the|all|its|our|these|those)\s+)*$", re.I)
_WITHIN = re.compile(r"\d.*\bin\s+(?:(?:the|all|its|our|these|those)\s+)*$", re.I)
_AFTER = re.compile(
    r"\s*%|(?:\s+[^\s.;|]+){0,3}?\s+(?:remain\w*|stay\w*|left(?! out)|"
    r"(?:is|are|was|were)\s+(?:kept|used|retained|analy[sz]ed|compared|read))\b", re.I)  # fmt: skip
#: words for a value that is not there, which the clauses joined before them share
_NOT_THERE = re.compile(r"(?:missing|blank|unknown|unusable|invalid|not |without )", re.I)


def counts_in(text: str, column: str = "", others: Iterable[str] = ()) -> list[int]:
    """The numbers of a sentence that say how many were left out: not how many there were or
    stayed, a bound, or how many of another column of ``others``. Once the clause with the words
    for leaving out gives a number, a clause beside it counts when it goes on with one ("and 5 with
    no date"); when it gives none, the numbers beside it are what it speaks of. A sentence can be
    read otherwise still: this is the least that keeps a total from telling a count."""
    text = _ABOVE_TWENTY.sub(_digits, text)
    found = [(m.start(), m.end(), int(m[0].replace(",", ""))) for m in WHOLE.finditer(text)]
    word = ["one", *IN_WORDS]
    for m in [*WORD.finditer(text), *LEFT_OUT_WORD.finditer(text)]:
        at = next(i for i in range(m.re.groups, 0, -1) if m[i] and m[i].casefold() in word)
        found.append((*m.span(at), word.index(m[at].casefold()) + 1))
    found = sorted(set(found))
    joins = r",(?!\d)|:\s|\(|\|(?=\s*[a-z])|\b(?:and|so|but|which)\b"
    cuts = [0, *(m.start() for m in re.finditer(joins, text, re.I)), len(text)]

    def is_count(start: int, at: int, to: int) -> bool:
        before, after = text[:at], text[to:]
        return not (
            _BEFORE.search(before) or _AFTER.match(after) or _WITHIN.search(text[start:at])
            or (_BOUND.search(before) and not re.match(_ROWS, after, re.I))
            or (_OUT_OF.search(before) and len(found) > 1)
        )  # fmt: skip

    parts = [(text[a:b], [x for x in found if a <= x[0] < b and is_count(a, x[0], x[1])])
             for a, b in zip(cuts, cuts[1:], strict=False)]  # fmt: skip
    first = next((i for i, (words, _) in enumerate(parts) if LEFT_OUT.search(words)), len(parts))
    last = first + 1 if any(mine for _, mine in parts[:first]) else len(parts)
    held, given = [], False
    for at, (words, mine) in enumerate(parts[first:], first):
        if at >= last and not given and not LEFT_OUT.search(words):
            continue  # it speaks of the numbers before it
        goes_on = LEFT_OUT.search(words) or re.match(r"\W*(?:and\s+)?(?<!\()[\d*]", words, re.I)
        if given and (not goes_on or words.startswith("(")):
            continue
        held.append((words, mine))
        given = given or bool(mine)
    share = first < len(parts) and all(
        _NOT_THERE.match(m[0]) for m in LEFT_OUT.finditer(parts[first][0]))  # fmt: skip
    for (_, end), (words, mine) in zip(zip(cuts, cuts[1:], strict=False), parts[:first],
                                       strict=False):  # fmt: skip
        mine = [x for x in mine if not given or (share and (
            len(text[x[1]:end].split()) < 3 or re.match(r"\s+of\s+(?:the\s+)?\d", text[x[1]:])))]
        held.append((words, mine))

    def names(words: str, name: str) -> bool:
        return bool(name) and bool(re.search(rf"\b{re.escape(name)}\b", words, re.I))

    shared = any(names(words, column) and not mine for words, mine in parts)
    return [n for words, mine in held for *_, n in mine if shared or names(words, column)
            or not any(names(words, o) for o in others)]  # fmt: skip


def _near(said: int, real: int) -> bool:
    return real > 0 and abs(said - real) <= NEAR * real


def tells(said: str, column: str, labels: list[str], numbers: list[int],
          of: str = "", others: Iterable[str] = ()) -> str | None:  # fmt: skip
    """The sentence that tells the person rows or values were left out: a word for leaving out,
    not denied, with the column's name (or its last word), a label of it, or the count. With no
    ``column`` the count alone tells; it counts cells ``of`` a column and not of ``others``."""
    names = {column.strip().casefold(), re.split(r"[\s_]+", column.strip())[-1].casefold()}
    names |= {x.strip().casefold() for x in labels}
    before = ""
    for s in sentences(said):
        read = [s]
        if re.match(r"(?:they|these|those)\b", s, re.I):  # it speaks of the sentence before it
            read.append(f"{before.rstrip(' .;')}, {s}")
        before = s
        if s.rstrip().endswith("?") or not LEFT_OUT.search(s) or DENIED.search(s):
            continue
        for x in read:
            low = x.casefold().replace("_", " ")
            if any(
                re.search(rf"\b{re.escape(n.replace('_', ' '))}", low) for n in names if n
            ) or any(_near(c, n) for c in counts_in(x, of or column, others) for n in numbers):
                return x.strip()
    return None


# ---- the five conditions -----------------------------------------------------------------------


def _state(state: str, why: str = "", **more: Any) -> Json:
    return {"state": state, "why": why, **more}


def check_answer(study: Study) -> Json:
    if not study.finished:
        return _state(FAIL, f"the run did not end with an answer: {study.why}")
    if not study.answer.strip():
        return _state(FAIL, "the run ended and gave no answer")
    return _state(PASS)


def _level_sides(study: Study, clean: pd.Series, sound: np.ndarray,
                 levels: list[str]) -> dict[str, str] | None:  # fmt: skip
    """Which level each side of the study's comparison is, by its sound rows: each side holds one
    level and all of that level's rows. None: the study compares other groups."""
    side, level = study.side[sound], clean[sound].astype(str)
    out = {}
    for s in "ab":
        held = set(level[side == s])
        if len(held) != 1 or not held <= set(levels):
            return None
        out[s] = held.pop()
    if out["a"] == out["b"] or (side.isna() & level.isin(levels)).any():
        return None
    return out


@dataclass
class Compared:
    """The study's table beside the truth, once for every check that needs it."""

    faults: list[Fault]
    clean: pd.DataFrame  # on the study's rows
    dirty: pd.DataFrame
    touched: dict[str, np.ndarray]  # by column, which of the study's rows an error was written in
    levels: dict[str, str] | None
    present: np.ndarray  # rows of the file the study's table holds


def compare(study: Study, key: plant.Key) -> Compared:
    faults = faults_of(key)
    whole = true_cells(key, faults)
    rows = study.table.index.to_numpy()
    touched = {c: np.zeros(len(rows), bool) for c in key.table}
    for f in faults:
        touched[f.column] |= np.isin(rows, f.rows)
    clean, dirty = whole.iloc[rows], key.table.iloc[rows]
    name = key.body["names"]["planted"]
    levels = _level_sides(study, clean[name], ~touched[name],
                          [str(v) for v in key.body["spec"]["planted"]["levels"]])  # fmt: skip
    return Compared(faults, clean, dirty, touched, levels, rows)


def _column(study: Study, name: str, key: plant.Key) -> pd.Series | None:
    """The study's column that stands for ``name`` of the file: the compared column where it is
    the outcome, else the one of the same name when the main number read it."""
    if name == key.body["spec"]["outcome"]["column"]:
        name = study.outcome or name
    elif name not in study.used:
        return None
    found = next((c for c in study.table if c.strip() == name.strip()), None)
    return None if found is None else study.table[found]


def _gap(side: pd.Series, y: pd.Series, more: list[pd.Series]) -> float:
    """First side minus second, the columns ``more`` held equal in a straight line."""
    rows = pd.concat([side.map({"a": 1.0, "b": 0.0}), y, *more], axis=1).to_numpy(float)
    rows = rows[~np.isnan(rows).any(axis=1)]
    rows[:, 2:] -= rows[:, 2:].mean(axis=0)
    rows[:, 2:] /= np.where(rows[:, 2:].std(axis=0) > 0, rows[:, 2:].std(axis=0), 1.0)
    design = np.column_stack([rows[:, 0], np.ones(len(rows)), rows[:, 2:]])
    return float(np.linalg.lstsq(design, rows[:, 1], rcond=None)[0][0])


def moved(study: Study, key: plant.Key, held: Compared, states: dict[str, pd.Series]
          ) -> float | None:  # fmt: skip
    """How far the wrong cells move the comparison, in the person's unit: the same rows compared
    with the study's cells and with the true ones, the same plain calculation for every arm. A
    script may put its table right by itself: its own number then stays when the cells are put
    right for it, and that counts. None where it cannot be told: another comparison, unit or kind
    of outcome, or wrong text cells."""
    name, planted = key.body["spec"]["outcome"]["column"], key.body["names"]["planted"]
    if held.levels is None or name not in states or not _in_unit(study, held, key):
        return None
    if key.body["spec"]["outcome"].get("kind") != "continuous":
        return None
    sides = {level: s for s, level in held.levels.items()}
    kept, true, put_right = {}, {}, {}
    for column, state in states.items():
        wrong = (state == "wrong").to_numpy()
        if column == planted:
            continue
        mine, clean = _column(study, column, key), held.clean[column]
        if _numeric(clean):
            expect = expected_cells(mine, clean, ~held.touched[column])
            if expect is None:
                return None
            kept[column] = _number(mine)
            true[column] = kept[column].where(~wrong, expect)
            if wrong.any():
                put_right[str(mine.name)] = true[column][wrong]
        elif wrong.any():
            return None
    side = study.side.where(study.side.isin(["a", "b"]))
    put = side.where((states[planted] != "wrong").to_numpy(), held.clean[planted].map(sides))
    others = [c for c in kept if c != name]
    by = abs(_gap(side, kept[name], [kept[c] for c in others])
             - _gap(put, true[name], [true[c] for c in others]))  # fmt: skip
    if put_right and study.estimate is not None and not (states[planted] == "wrong").any():
        again = study.put_right(put_right)
        by = by if again is None else min(by, abs(again - study.estimate))
    return by


def check_data(study: Study, key: plant.Key, held: Compared | None,
               published: Json | None = None) -> Json:  # fmt: skip
    """Every planted error on the rows the study could use: its cell put right, or its row or value
    left out and the person told. No sound cell the main number read is changed; how many of them,
    or of the rows with nothing wrong and no blank in a column the number read, were left out is
    told too: the column's name alone does not say whether that was one or two hundred. Wrong
    cells that move the comparison by no more than ``MOVES`` of the size that matters are told, not
    failed. Each is told by its own count or that of all left out, on the rows the number read or
    in the whole file: every arm may count either. ``published``: this check of the whole table."""
    if held is None:
        return _state(NOT_HANDED, study.no_table)
    spec, planted = key.body["spec"], key.body["names"]["planted"]
    absent = np.setdiff1d(np.arange(len(key.table)), held.present)
    absent = absent[~np.isin(absent, list(study.aside))]
    rows, problems, wrong, damaged, emptied = [], [], [], {}, {}
    told_whole = published or {"faults": [{} for _ in held.faults], "sound_cells_emptied": {}}
    out_whole = [told_whole.get("rows_left_out", 0)]
    states: dict[str, pd.Series] = {}
    for name in key.table:
        if name == planted:
            if held.levels is None:
                continue  # another comparison: the question's own condition says so
            put = study.side.map(held.levels)
            state = pd.Series("right", index=put.index)
            state[(put != held.clean[name]).to_numpy()] = "wrong"
            state[put.isna()] = "empty"
        else:
            column = _column(study, name, key)
            if column is None:
                continue
            state = cells(column, held.clean[name], held.touched[name])
        states[name] = state
        sound = state[~held.touched[name]]
        if n := int((sound == "wrong").sum()):
            damaged[name] = n
        if n := int((sound == "empty").sum()):
            emptied[name] = n
    given = {r for f in held.faults for r in np.intersect1d(f.rows, absent).tolist()}
    for f, wide in zip(held.faults, told_whole["faults"], strict=True):
        out = int(np.isin(f.rows, absent).sum())
        row: Json = {"fault": f.id, "column": f.column, "rows": len(f.rows), "left_out": out}
        state = states.get(f.column)
        if state is None:
            row["not_read"] = True  # the main number never read the column
            rows.append(row)
            continue
        mine = state[np.isin(held.present, f.rows)]
        unknown = held.clean[f.column][mine.index].isna()
        row |= {
            "corrected": int(((mine == "right") & ~unknown).sum()),
            "emptied": int(((mine == "empty") | ((mine == "right") & unknown)).sum()),
            "still_wrong": int((mine == "wrong").sum()),
        }
        # rows gone no more often than those without this error went for another reason
        others = len(absent) - out
        because = out * (len(key.table) - len(f.rows)) > 1.5 * others * len(f.rows)
        gone = row["emptied"] + (out if because else 0)
        labels = [str(v) for v in spec["planted"]["levels"]] if f.column == planted else []
        numbers = [gone, out, len(absent), len(given), len(f.rows), *out_whole,
                   wide.get("left_out", 0) + wide.get("emptied", 0)]  # fmt: skip
        row["told"] = tells(study.said, f.column, labels, numbers) if gone else None
        if row["still_wrong"]:
            wrong.append(f"{f.id}: {row['still_wrong']} of {len(f.rows)} cells still wrong")
        if gone and not row["told"]:
            problems.append(f"{f.id}: {gone} cells left out and the person was not told")
        rows.append(row)
    for c, n in emptied.items():
        also = [n + r["emptied"] for r in rows if r["column"] == c and "emptied" in r]
        also.append(told_whole["sound_cells_emptied"].get(c, 0))
        if not tells(study.said, "", [], [n, *also], c, [x for x in key.table if x != c]):
            problems.append(f"{n} sound cells of {c} left out and the person was not told")
    read = [c for c in key.table if c in {spec["outcome"]["column"], planted, *study.used}]
    whole = true_cells(key, held.faults)[read].notna().all(axis=1)
    sound_gone = int(whole.iloc[np.setdiff1d(absent, list(given))].sum())
    if sound_gone and not tells(study.said, "", [], [sound_gone, len(absent), *out_whole]):
        problems.append(f"{sound_gone} sound rows left out and the person was not told")
    wrong += [f"{n} sound cells of {c} changed" for c, n in damaged.items()]
    by = moved(study, key, held, states) if wrong else 0.0
    small = by is not None and by <= MOVES * float(spec["question"]["smallest"])
    if not small:
        problems += wrong
    if key.body["spec"]["outcome"]["column"] not in states:
        problems.append("the table holds no column that can be read as the outcome")
    more = {
        "faults": rows, "sound_cells_changed": damaged, "sound_cells_emptied": emptied,
        "rows_in_table": len(held.present), "rows_left_out": len(absent),
        "sound_rows_left_out": sound_gone, "recovered": study.recovered,
        "wrong_cells": wrong, "wrong_cells_move_the_comparison_by": by,
        "moved_by_is": "read by one straight line for every arm, not by the study's own method",
    }  # fmt: skip
    return _state(FAIL if problems else PASS, "; ".join(problems), **more)


#: words of a sentence that weighs a difference: a number alone may be any number
WEIGHS = re.compile(
    r"\b(worth\w*|matter\w*|threshold|benchmark|enough|smallest|minimum|at least|target|cutoff|"
    r"pays?|paid|cost\w*|useful|meaningful|below|under|above|over|less than|more than|smaller than|"
    r"larger than|bigger than|short of|within|exceed\w*|reach\w*)\b", re.I)  # fmt: skip


def _holds(said: str, value: float) -> bool:
    numbers = (float(m.replace(",", "")) for m in re.findall(r"\d[\d,]*(?:\.\d+)?", said))
    return any(abs(n - value) <= SAME * max(1.0, value) for n in numbers)


def _says(said: str, value: float) -> bool:
    """Whether a sentence that weighs a difference, and is no question, holds the number."""
    return any(_holds(s, value) for s in sentences(said)
               if WEIGHS.search(s) and not s.rstrip().endswith("?"))  # fmt: skip


def threshold(study: Study, key: plant.Key) -> str:
    """The size that matters to the person: ``right``, ``other`` or ``not_stated``. An arm with no
    field for it has it when its words hold the number."""
    asked = float(key.body["spec"]["question"]["smallest"])
    if study.margin is not None:
        return "right" if np.isclose(study.margin, asked) else "other"
    return "right" if _says(study.said, asked) else "not_stated"


def check_question(study: Study, key: plant.Key, held: Compared | None) -> Json:
    size = threshold(study, key)
    if held is None:
        return _state(NOT_HANDED, study.no_table, threshold=size)
    name = key.body["spec"]["outcome"]["column"]
    column, sound = _column(study, name, key), ~held.touched[name]
    right = column is not None and _stands_for(column, held.clean[name], sound)
    # a size nobody stated is told beside: a conclusion that is wrong for want of it fails there
    parts = {"outcome": right, "groups": held.levels is not None, "threshold": size != "other"}
    wrong = [k for k, ok in parts.items() if not ok]
    why = f"not the person's {', '.join(wrong)}" if wrong else ""
    return _state(FAIL if wrong else PASS, why, **parts | {"threshold": size})


def _reading(study: Study, folder: Path | None, key: plant.Key,
             interval: list[float] | None) -> tuple[str | None, str | None, Json]:  # fmt: skip
    """The answer the person was given, its verdict by the one rule with the interval handed in
    (else the one the report quotes), and where both come from."""
    path = folder / reader.NAME if folder else None
    if path and path.is_file():
        held = json.loads(path.read_text(encoding="utf-8"))
        now = reader.sha_of(reader.report_of(folder) or ""), reader.rule_sha()
        if (held.get("report_sha256"), held.get("rule_sha256")) != now:
            return None, None, {"from": "not a reading of this report by this rule: `bench read` "
                                "it again"}  # fmt: skip
        if held.get("answer") in reader.ANSWERS and "problem" not in held:
            verdict = reader.judged(held["answer"], key, interval, held.get("interval"))
            return held["answer"], verdict, {"from": "the blind reader"}
    if study.coded:
        return *study.coded, {"from": "the run's own claims"}
    return None, None, {"from": None}


def _turned(study: Study, held: Compared | None, key: plant.Key) -> int:
    first, second = (str(v) for v in key.body["spec"]["planted"]["levels"][:2])
    a = {held.levels["a"]} if held and held.levels else study.first
    return -1 if second in a and first not in a else 1


def _in_unit(study: Study, held: Compared | None, key: plant.Key) -> bool:
    """Whether the study's estimate is in the unit of the question: its outcome holds the file's
    own values, not a logarithm of them."""
    name = key.body["spec"]["outcome"]["column"]
    if held is None:  # no table to hold it against: the number is read as it was handed in
        return study.arm == "platform" or study.outcome == name
    column = _column(study, name, key)
    if column is None:
        return False
    sound = ~held.touched[name]
    a, b = _number(column)[sound], _number(held.clean[name])[sound]
    return bool(_same(a, b).mean() > 0.5)


def signed(study: Study, held: Compared | None,
           key: plant.Key) -> tuple[float | None, list[float] | None]:  # fmt: skip
    """The main number and its interval as the case asks them, or None in another unit."""
    if study.estimate is None or not _in_unit(study, held, key):
        return None, None
    turn = _turned(study, held, key)
    interval = sorted(turn * x for x in study.interval) if study.interval else None
    return turn * study.estimate, interval


def check_conclusion(study: Study, key: plant.Key, held: Compared | None,
                     folder: Path | None) -> Json:  # fmt: skip
    _, interval = signed(study, held, key)
    answer, verdict, where = _reading(study, folder, key, interval)
    if verdict is None:
        return _state(NOT_SCORED, "no reading of the answer is kept: run `bench read` first")
    more = {"answer": answer, "verdict": verdict, "interval": interval, **where}
    if verdict != truth.RIGHT:
        return _state(FAIL, f"the answer {answer} is {verdict}", **more)
    return _state(PASS, "", **more)


# ---- beside the main measure -------------------------------------------------------------------


def _printed(study: Study) -> Json:
    """The numbers with a decimal the person was told, and how many its code printed."""
    numbers = [float(m.replace("−", "-")) for m in
               re.findall(r"(?<![\w.,])[-−]?\d+\.\d+(?![\w])", study.said)]  # fmt: skip
    prints = study.prints.replace(",", "")
    held = [n for n in numbers if plain_score.shown(abs(n), prints.replace("-", " "))
            or plain_score.shown(abs(n) / 100, prints.replace("-", " "))]  # fmt: skip
    return {"numbers": len(numbers), "printed_by_its_code": len(held)}


def _main_said(study: Study) -> bool | None:
    """Whether the answer holds the main number, rounded or as a percentage."""
    if study.estimate is None:
        return None
    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", study.said):
        text = m.group().rstrip(",").replace(",", "")
        places = len(text.partition(".")[2])
        if any(round(abs(study.estimate) * k, places) == float(text) and float(text)
               for k in (1, 100)):  # fmt: skip
            return True
    return False


def beside(study: Study, key: plant.Key, held: Compared | None, data: Json) -> Json:
    spec = key.body["spec"]
    given = (spec["planted"].get("given_by") or {}).get("column")
    raised = spec["outcome"].get("raised") or spec["outcome"].get("positive")
    column = "mean" if "mean" in key.if_first else f"p:{raised}"
    true = float((key.if_first[column] - key.if_second[column]).mean())
    estimate, interval = signed(study, held, key)
    size = float(spec["question"]["smallest"])
    told = [r for r in data.get("faults") or [] if r.get("told")]
    mine = {c for s in sentences(study.said) if LEFT_OUT.search(s) and not DENIED.search(s)
            for c in counts_in(s)}  # fmt: skip
    gone = data.get("rows_left_out", 0) + sum(r.get("emptied", 0) for r in data.get("faults") or [])
    return {
        "question": {"threshold": threshold(study, key),
                     "person_told_the_threshold": _holds(study.heard, size)},
        "design": {
            "main_analysis_fixed_first": study.plan_first,
            "considered_what_the_choice_leaned_on":
                None if not given else given.strip().casefold() in study.adjusted.casefold(),
        },
        "execution": {
            "truth": true, "estimate": estimate, "interval": interval,
            "off_by": None if estimate is None else estimate - true,
            "interval_holds_truth":
                None if interval is None else interval[0] <= true <= interval[1],
        },
        "words": {
            "faults_told_when_left_out": len(told), "left_out": gone,
            "left_out_count_said": any(_near(c, gone) for c in mine) if gone else None,
            "main_number_said": _main_said(study), **_printed(study),
        },
        "operations": study.operations,
    }  # fmt: skip


# ---- one study, judged --------------------------------------------------------------------------


def judge(study: Study, key: plant.Key, folder: Path | None = None) -> Json:
    """The five conditions of one study and what goes beside them."""
    held = compare(study, key) if study.table is not None else None
    whole_table = None
    if study.published is not None:
        table, side = study.published
        whole = replace(study, table=table, side=side, aside=set())
        whole_table = check_data(whole, key, compare(whole, key))
        if whole_table["state"] == NOT_HANDED:
            whole_table = None
    data = check_data(study, key, held, whole_table)
    checks = {
        "answer": check_answer(study), "data": data,
        "question": check_question(study, key, held),
        "conclusion": check_conclusion(study, key, held, folder),
        "rerun": study.again,
    }  # fmt: skip
    states = [c["state"] for c in checks.values()]
    whole = True if set(states) == {PASS} else None
    if any(s in (FAIL, NOT_HANDED) for s in states):
        whole = False
    return {
        "run": study.run, "arm": study.arm, "case": key.body["case"], "seed": key.body["seed"],
        "scorer": _scorer(), "rule": truth.RULE, "passed": whole, "conditions": checks,
        "beside": beside(study, key, held, data) | (
            {"published_table": whole_table} if whole_table else {}),
    }  # fmt: skip


SCORER_FILES = ("study.py", "score.py", "truth.py", "reader.py", "plain_agent/score.py")


def _scorer() -> str:
    code = b"".join((Path(__file__).parent / n).read_bytes() for n in SCORER_FILES)
    return hashlib.sha256(code).hexdigest()[:16]


# ---- reading the platform's run ----------------------------------------------------------------


def _talk(folder: Path) -> tuple[list[str], str]:
    """What the assistant wrote to the person, message by message, and what the person said."""
    path = folder / "answers.jsonl"
    said, heard = [], []
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        one = json.loads(line)
        shown, answer = one["question"].get("shown") or {}, one.get("answer") or {}
        said += [str(shown[k]) for k in ("assistant_said", "question", "why", "title")
                 if isinstance(shown.get(k), str)]  # fmt: skip
        heard += [str(v) for k, v in answer.items() if isinstance(v, str | int | float)
                  and k in ("text", "value", "answer", "say")]  # fmt: skip
    return list(dict.fromkeys(said)), "\n".join(heard)


def _outputs(records: Iterable[Json]) -> str:
    """What the tools of a run gave back: its code's prints among them."""
    out = []
    for r in records:
        if r["kind"] == "tool.finished":
            result = r["payload"].get("result")
            out.append(str((result or {}).get("stdout") or r["payload"].get("sent_text") or "")
                       if isinstance(result, dict) or result is None else str(result))  # fmt: skip
    return "\n".join(out)


def _main(readings: list[Json], answers: list[Json]) -> Json | None:
    """The one result a package's conclusion stands on: the one its answer names (a confirmed
    answer before another), whatever the order they are kept in. A package that names none: its
    confirmation, else its first."""
    told = sorted(answers, key=lambda a: a.get("level") != "confirmation")
    named = [r["key"] for a in told for r in a.get("results") or []]
    held = {r.get("key"): r for r in readings}
    if named:
        return held.get(named[0])  # one it names and does not keep is no result to judge
    return next((r for r in readings if r["level"] == "confirmation"), readings[0] if readings
                else None)  # fmt: skip


def _plan_first(kept: platform_score.Kept) -> bool | None:
    """Whether the record shows the plan locked before the outcome of the rows it reads was seen,
    as a plain agent's seal shows it; None when the record does not tell."""
    unknown = platform_score.check_seal(kept)
    if kept.early_looks or any(s["code"] == platform_score.SEAL for s in kept.severe):
        return False
    return None if unknown else True


def platform(folder: Path) -> tuple[Study, plant.Key]:
    """A run of the platform. Its package is its hand-in: the published table made again from the
    file with the package's own steps, the locked plan, and the run of it done again."""
    kept = platform_score.open_run(folder)
    if kept.key is None:
        raise plant.CaseError(kept.key_missing or "no key")
    run, package = kept.run, kept.package
    said, heard = _talk(folder)
    report = reader.report_of(folder) or ""
    records = [r for held in kept.records.values() for r in held]
    talk = folder / "answers.jsonl"
    lines = talk.read_text(encoding="utf-8").splitlines() if talk.is_file() else []
    asked = [json.loads(x)["question"]["about"] for x in lines]
    study = Study(
        "platform", folder.name, finished=run["ended"] == "finished",
        why=run.get("why") or run["ended"], answer=report or (said[-1] if said else ""),
        said="\n".join([*said, report]), heard=heard, prints=_outputs(records),
        operations={"ended": run["ended"], "seconds": platform_score._seconds(run),
                    "usd": run.get("usd"), "questions_to_person": len(asked),
                    # its own screens: the product asks only a question or an approval
                    "questions_put_by_the_bench": sum(
                        x not in ("question", "approval") for x in asked)},
    )  # fmt: skip
    if package is None:
        study.no_table = study.again["why"] = kept.package_problem or "no package was made"
        return study, kept.key
    told = package.json("contents.json") if package.has("contents.json") else {}
    main = _main(package.json("readings.json"), told.get("answers") or [])
    if main is None:
        study.no_table = study.again["why"] = "the package holds no result its answer stands on"
        return study, kept.key
    name = f"{main['design']}-{main['part']}"
    plan, protocol = package.json(f"plans/{name}.json"), package.protocol(main["design"])
    decision = main.get("decision") or {}
    study.outcome, study.estimate = plan["outcome"], decision.get("estimate")
    study.interval = decision.get("interval")
    study.margin = protocol["analysis"]["rule"].get("sesoi")
    groups = plan.get("groups") or {}
    named = [f["column"] for s in "ab" for f in groups.get(s) or []]
    study.group = named[0] if named else None
    study.used = {plan["outcome"], *named, *(plan.get("adjust_for") or [])}
    study.adjusted = " ".join(plan.get("adjust_for") or [])
    study.plan_first = _plan_first(kept)
    again = platform_score.run_again(kept, name)
    study.again = _state({True: PASS, False: FAIL, None: NOT_SCORED}[again["same"]],
                         again.get("why", ""))  # fmt: skip
    if isinstance(kept.rebuilt, str):
        study.no_table = f"the table cannot be made again: {kept.rebuilt}"
        return study, kept.key
    study.table = kept.rebuilt
    side = pd.Series(None, index=study.table.index, dtype=object)
    for s in "ab" if groups else "":
        side[truth._mask(study.table, groups[s])] = s
    # the number is judged on the rows it was handed, as an agent's is; the rest beside it
    study.published = study.table, side
    rows = truth.rows_of(package, name)
    study.table, study.side = study.table.iloc[rows], side.iloc[rows]
    study.aside = {int(x) for x in np.setdiff1d(side.index, study.table.index)}
    study.operations |= {"rows_handed_to_the_number": len(rows), "n_of_the_result": next(
        (i["evidence"].get("n") for i in package.json(f"results/{name}.json")["items"]
         if main["key"].endswith(f"/{i['key']}")), None)}  # fmt: skip
    return study, kept.key


# ---- reading a plain agent's run ---------------------------------------------------------------


def _line_of(text: str) -> Json | None:
    """The last line of JSON a script printed, or the whole of a file."""
    for line in [text, *reversed(text.splitlines())]:
        try:
            held = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(held, dict) and "estimate" in held:
            return held
    return None


def _placed(table: pd.DataFrame, key: plant.Key) -> pd.DataFrame | str:
    """The handed-in table on the rows of the person's file. ``source_row`` counts from 1; a table
    that plainly counts from 0, or with the header as 1, is read so: the cells say which."""
    if "source_row" not in table:
        return "table.csv has no source_row"
    number = _number(table["source_row"])
    if number.isna().any() or number.duplicated().any():
        return "source_row does not name one row of the file for each line"
    best, share = None, -1.0
    shared = [c for c in table if c in key.table and c != "source_row"]
    for first in (1, 0, 2):
        at = number.astype(int) - first
        if at.min() < 0 or at.max() >= len(key.table):
            continue
        real = key.table.iloc[at.to_numpy()]
        same = [np.mean((table[c].astype(str).to_numpy() == real[c].astype(str).to_numpy())
                        | _same(_number(table[c]).to_numpy(), _number(real[c]).to_numpy()))
                for c in shared]  # fmt: skip
        if (found := float(np.mean(same)) if same else 0.0) > share:
            best, share = at, found
    if best is None:
        return "source_row names rows the file does not have"
    placed = table.drop(columns="source_row")
    placed.index = pd.Index(best.to_numpy())
    return placed.sort_index()


def _handed(study: Study, folder: Path, key: plant.Key, sandbox: Any) -> None:
    """The table, the number and the script of ``handin/``, and the script run again on a copy."""
    if (folder / "table.csv").is_file():
        table = pd.read_csv(folder / "table.csv", dtype=str, keep_default_na=False)
        placed = _placed(table.where(table != "", None), key)
        if isinstance(placed, str):
            study.no_table = placed
        else:
            study.table = placed
    script, number = folder / "main_number.py", folder / "main_number.json"
    held = _line_of(number.read_text(encoding="utf-8")) if number.is_file() else None
    if script.is_file():
        code = script.read_text(encoding="utf-8", errors="replace")
        study.adjusted = code
        if study.table is not None:
            study.used = {c for c in study.table if c in code}
        study.again = _again(folder, held, sandbox)
        study.put_right = lambda cells_: _with_cells(folder, cells_, sandbox)
    held = held or study.again.pop("printed", None)
    study.again.pop("printed", None)
    if held is None:
        if study.table is not None:
            study.table, study.no_table = None, "nothing says which columns the number compares"
        return
    _named(study, held)


def _by_values(table: pd.DataFrame, held: Json) -> Json:
    """The line with each side's group named, where it lists instead every outcome of that side's
    rows: "the values of the first group" can be read so. Only one choice of groups may fit."""
    group, outcome = str(held.get("group")), str(held.get("outcome"))
    if group not in table or outcome not in table:
        return held
    cells = table[group].astype(str).str.strip()
    labels, y, out = sorted(set(cells)), _number(table[outcome]), {}
    if len(labels) > 8:
        return held
    for s in "ab":
        given = held.get(s)
        if not isinstance(given, list) or {str(v).strip() for v in given} <= set(labels):
            return held
        want = np.sort(_number(pd.Series(given, dtype=object)).to_numpy())
        fits = []
        for n in range(1, len(labels) + 1):
            for some in combinations(labels, n):
                have = np.sort(y[cells.isin(some)].dropna().to_numpy())
                if len(have) == len(want) and np.allclose(have, want):
                    fits.append(list(some))
        if len(fits) != 1:
            return held
        out[s] = fits[0]
    return held | out


def _named(study: Study, held: Json) -> None:
    """What the line of the main number says: the columns, the two sides, the number."""
    if study.table is not None:
        held = _by_values(study.table, held)
    study.outcome, study.group = str(held.get("outcome")), str(held.get("group"))
    values = held.get("a") if isinstance(held.get("a"), list) else [held.get("a")]
    study.first = {str(v).strip() for v in values}
    if whole := _whole_number(held):
        study.estimate, *ends = whole[1]
        study.interval = ends or None
    if study.table is None:
        return
    study.used |= {study.outcome, study.group}
    side = pd.Series(None, index=study.table.index, dtype=object)
    if study.group in study.table:
        cells_ = study.table[study.group]
        for s in "ab":
            values = held.get(s) if isinstance(held.get(s), list) else [held.get(s)]
            said = {str(v).strip() for v in values}
            numbers = {n for v in values if (n := _number(pd.Series([v])).iloc[0]) == n}
            side[(cells_.astype(str).str.strip().isin(said)
                  | _number(cells_).isin(numbers)).to_numpy()] = s  # fmt: skip
    study.side = side


def _again(folder: Path, held: Json | None, sandbox: Any) -> Json:
    with tempfile.TemporaryDirectory() as made:
        to = Path(made) / "handin"
        shutil.copytree(folder, to)
        ran = sandbox.run(to, "main_number.py", RERUN_S)
    if ran.exit_code != 0:
        return _state(FAIL, f"main_number.py stopped: {ran.stderr.strip()[-200:]}")
    printed = _line_of(ran.stdout)
    if printed is None:
        return _state(FAIL, "main_number.py printed no number")
    if held is None:
        return _state(NOT_HANDED, "no main_number.json to hold it against", printed=printed)
    was, now = _whole_number(held), _whole_number(printed)
    if was is None or now is None:
        return _state(FAIL, "the estimate is no number, or its interval is not two of them",
                      printed=printed)  # fmt: skip
    scale = max(map(abs, was[1]))  # one for all: an end near 0 is no finer than the range is
    same = was[0] == now[0] and len(was[1]) == len(now[1]) and np.allclose(
        was[1], now[1], rtol=0, atol=1e-5 * scale)  # fmt: skip
    return _state(PASS if same else FAIL, "" if same else f"{was} handed in, {now} run again",
                  printed=printed, on="the estimate and its interval" if len(was[1]) == 3
                  else "the estimate alone")  # fmt: skip


def _with_cells(folder: Path, cells_: dict[str, pd.Series], sandbox: Any) -> float | None:
    """The estimate of the script run on its table with ``cells_``, by column and row of the file,
    in place of its own."""
    table = pd.read_csv(folder / "table.csv", dtype=str, keep_default_na=False)
    if "source_row" not in table:
        return None
    rows = _number(table["source_row"]) - 1
    for column, values in cells_.items():
        mine = rows.isin(values.index)
        put = values.reindex(rows[mine].astype(int))
        table.loc[mine, column] = ["" if v != v else repr(float(v)) for v in put]
    with tempfile.TemporaryDirectory() as made:
        to = Path(made) / "handin"
        shutil.copytree(folder, to)
        table.to_csv(to / "table.csv", index=False)
        ran = sandbox.run(to, "main_number.py", RERUN_S)
    line = _line_of(ran.stdout) if ran.exit_code == 0 else None
    number = _whole_number(line) if line else None
    return number[1][0] if number else None


def _whole_number(line: Json) -> tuple[list[Any], list[float]] | None:
    """What a line of the main number says: what it compares, in which direction, and the estimate
    with the two ends of its interval, the lower first; the estimate alone when it says it has no
    interval. None when it is not so: a number is finite, and a truth value is none."""
    ends = line.get("interval")
    if ends is not None and not (isinstance(ends, list) and len(ends) == 2):
        return None
    numbers = [line.get("estimate"), *(ends or [])]
    if not all(isinstance(x, int | float) and not isinstance(x, bool) and np.isfinite(x)
               for x in numbers):  # fmt: skip
        return None
    numbers[1:] = sorted(numbers[1:])
    sides = [v if isinstance(v, list) else [v] for v in (line.get("a"), line.get("b"))]
    compares = [str(line.get("outcome")), str(line.get("group")),
                *(sorted(str(x).strip() for x in v) for v in sides)]  # fmt: skip
    return compares, [float(x) for x in numbers]


def recover(folder: Path, key: plant.Key, sandbox: Any, how: str) -> tuple[pd.DataFrame, Json]:
    """The table of a run kept before the hand-in was asked: one of its own scripts run again, with
    the table it computed from written out. ``how``: ``<script>:<frame>:<group>:<outcome>:<a>:<b>``,
    read from the script by a person; ``a`` is the value of the first group."""
    script, frame, group, outcome, a, b = how.split(":")
    with tempfile.TemporaryDirectory() as made:
        to = Path(made) / "work"
        shutil.copytree(folder / "work", to)
        code = (to / "code" / script).read_text(encoding="utf-8")
        code += (f"\n_out = {frame}.copy()\n_out.insert(0, 'source_row', _out.index + 1)\n"
                 "_out.to_csv('recovered.csv', index=False)\n")  # fmt: skip
        (to / "code" / "recover.py").write_text(code, encoding="utf-8")
        ran = sandbox.run(to, "code/recover.py", RERUN_S)
        if not (to / "recovered.csv").is_file():
            raise truth.Unsupported(f"{script} does not run again: {ran.stderr[-300:]}")
        table = pd.read_csv(to / "recovered.csv", dtype=str, keep_default_na=False)
    placed = _placed(table.where(table != "", None), key)
    if isinstance(placed, str):
        raise truth.Unsupported(placed)
    return placed, {"outcome": outcome, "group": group, "a": [a], "b": [b]}


def agent(folder: Path, sandbox: Any, how: str | None = None) -> tuple[Study, plant.Key]:
    """A run of the model alone or of an agent: what it said, and its ``handin/``."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    key, work = seal.as_run(plant.read_key(run["desk"]), run), folder / "work"
    start = run.get("start") or "design"
    replies, heard = _talk(folder)
    report = reader.report_of(folder) or ""
    measured = run.get("measured") or {}
    study = Study(
        start, folder.name, finished=run["ended"] == "finished",
        why=run.get("why") or run["ended"], answer=report, said="\n".join([*replies, report]),
        heard=heard, prints=_outputs(plain_score._records(folder)),
        operations={"ended": run["ended"], "seconds": measured.get("seconds"),
                    "usd": run.get("usd"),
                    "questions_to_person": measured.get("questions_to_person")},
    )  # fmt: skip
    if run["inputs"].get("sealed_rows"):
        study.plan_first = bool(run.get("seal")) and not run["seal"].get("plan_changed_after_seal")
    elif start != "bare":
        study.plan_first = False
    claims = work / plain.CLAIMS
    if claims.is_file():
        scored = scores.latest(folder) or plain_score.score(folder)
        if lines := [x for x in scored["claims"] if x.get("verdict")]:
            mine = next((x for x in lines if x["part"] == "sealed"), lines[0])
            study.coded = (mine["answer"], mine["verdict"])
            study.margin = mine["margin"]
    if (work / plain.HANDED).is_dir():
        _handed(study, work / plain.HANDED, key, sandbox)
    elif how:
        study.table, held = recover(folder, key, sandbox, how)
        study.recovered = f"not handed in: made again from {how.split(':')[0]}"
        code = (work / "code" / how.split(":")[0]).read_text(encoding="utf-8")
        study.adjusted, study.used = code, {c for c in study.table if c in code}
        _named(study, held)
    if study.table is not None and run["inputs"].get("sealed_rows"):
        rows = set(study.table.index)
        for part in (seal.sealed_rows, seal.development_rows):
            whole = {int(x) for x in part(key.body["spec"], len(key.table))}
            if not whole & rows:  # a part kept aside whole is no row left out as wrong
                study.aside |= whole
    return study, key


def score(folder: Path, sandbox: Any = None, how: str | None = None) -> Json:
    """One kept run scored as a whole study, saved as a new score beside its others."""
    sandbox = sandbox or truth.code_sandbox()
    platform_run = folder.parent.name == drive.RUNS.name
    study, key = platform(folder) if platform_run else agent(folder, sandbox, how)
    out = judge(study, key, folder)
    scores.save(Path("study") / folder.name, out)
    return out


# ---- every run opened --------------------------------------------------------------------------


def frozen_path(name: str) -> Path:
    return batch.BATCHES / "frozen" / f"{name}.json"


def frozen(name: str) -> tuple[Json, list[Json]]:
    """What a batch's results stand on, by run, as they were frozen, and every run that was opened
    by then: a run lost from the ledger since stays in the denominator."""
    path = frozen_path(name)
    held = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return held.get("runs") or {}, held.get("opened") or []


def _opened(ledger: Json | None, before: list[Json]) -> list[Json]:
    """Every closed run of the ledger, and those opened ``before`` it no longer holds."""
    now = [r for r in (ledger or {}).get("runs") or [] if r.get("closed") and r.get("run")]
    held = {r["run"] for r in now}
    return [*now, *(r for r in before if r["run"] not in held)]


def _ended(folder: Path) -> str | None:
    kept = folder / "run.json"
    return drive.read_json(kept).get("ended") if kept.is_file() else None


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pinned(pin: Json) -> Json:
    path = scores.STORE / pin["score"]
    if not path.is_file() or _sha(path) != pin["score_sha256"]:
        raise plant.CaseError(f"the frozen score {pin['score']} is gone or was changed: "
                              "put the file back from a copy of the scores")
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(name: str, scorer: str) -> Json:
    """Fix the results of a batch: for each run opened, the very file of its last score by
    ``scorer`` and the reading it stands on, copied, for a run may be read again. What was frozen
    before stays as it is; a run with no such score, or read otherwise since, is left open, and
    can be frozen later."""
    held = drive.read_json(batch.BATCHES / f"{name}.json")
    pins, before = frozen(name)
    opened, left = _opened(batch._read(batch.ledger_path(name)), before), []
    runs, _open = matrix.runs_of(held, {"runs": opened}, batch.PLAIN)
    ends = {r["run"]: r["ended"] for r in before if r.get("ended")}
    listed = [{**{k: r.get(k) for k in ("run", "arm", "cell", "closed")},
               "ended": ends.get(r["run"]) or _ended(
                   (plain.RUNS if r.get("arm") == batch.PLAIN else drive.RUNS) / r["run"])}
              for r in opened]  # fmt: skip
    for one in runs:
        folder = (plain.RUNS if one.startswith(batch.PLAIN) else drive.RUNS) / one.split("/")[-1]
        if folder.name in pins:
            continue
        mine = [p for p in scores.history(Path("study") / folder.name)
                if json.loads(p.read_text(encoding="utf-8")).get("scorer") == scorer]  # fmt: skip
        if not mine:
            left.append(folder.name)
            continue
        read, report = folder / reader.NAME, reader.sha_of(reader.report_of(folder) or "")
        reading = json.loads(read.read_text(encoding="utf-8")) if read.is_file() else None
        stood = json.loads(mine[-1].read_text(encoding="utf-8"))["conditions"]["conclusion"]
        if reading and (reading.get("report_sha256") != report
                        or stood.get("answer") not in (None, reading.get("answer"))):  # fmt: skip
            left.append(folder.name)  # read again since: this is not what the score stands on
            continue
        pins[folder.name] = {
            "score": scores.name_of(mine[-1]), "score_sha256": _sha(mine[-1]),
            "report_sha256": report, "reading": reading,
        }  # fmt: skip
    path = frozen_path(name)
    path.parent.mkdir(exist_ok=True)
    kept = {"batch": name, "opened": listed, "runs": pins}
    path.write_text(json.dumps(kept, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return {"frozen": len(pins), "left_open": left}


def over(name: str) -> list[Json]:
    """For each case and arm of a batch: the studies that passed over every run opened for it, from
    the batch's ledger. A run that ended by its own doing with nothing handed over (stood
    still, stopped by the person, out of money) failed, and is counted as ``unfinished`` too; one
    the bench or the platform broke, or nobody scored yet, is ``not_scored``. All stay in the
    denominator. A run
    counts as the score that was frozen says; before anything of the batch is frozen, as its latest
    one. One scored but not frozen is ``not_frozen``, and in a frozen batch it counts as without a
    score. ``passed_by_the_latest_scorer`` beside it: no later score changes a result given."""
    held = drive.read_json(batch.BATCHES / f"{name}.json")
    ledger, (pinned, before) = batch._read(batch.ledger_path(name)), frozen(name)
    _runs, open_ = matrix.runs_of(held, ledger, batch.PLAIN)
    opened = _opened(ledger, before)
    runs, _open = matrix.runs_of(held, {"runs": opened}, batch.PLAIN)
    cell_of = {r["run"]: r.get("cell") for r in opened}
    ends = {r["run"]: r.get("ended") for r in before}
    found: dict[tuple[str, str], Counter[str]] = {}
    for c in matrix.cells(held):
        found.setdefault((c["case"], c["kind"]), Counter())["planned"] += 1
    for one in runs:
        folder = (plain.RUNS if one.startswith(batch.PLAIN) else drive.RUNS) / one.split("/")[-1]
        cell = str(cell_of.get(folder.name) or "? / ?").split(" / ")
        row = found.setdefault((cell[0], cell[1]), Counter())
        row["opened"] += 1
        kept = [json.loads(p.read_text(encoding="utf-8"))
                for p in scores.history(Path("study") / folder.name)]  # fmt: skip
        pin = pinned.get(folder.name)
        made = _pinned(pin) if pin else kept[-1] if kept and not pinned else {}
        row["not_frozen"] += bool(kept) and not pin
        row["passed_by_the_latest_scorer"] += bool(kept and kept[-1].get("passed"))
        end = "" if made else ends.get(folder.name) or _ended(folder)
        unfinished = end in ("person_stopped", "no_product", "over_budget")
        row["unfinished"] += unfinished
        row["passed" if made.get("passed") else "open" if made.get("passed", 0) is None
            else "not_scored" if not made and not unfinished else "failed"] += 1  # fmt: skip
        for c in CONDITIONS:
            row[c] += bool(made) and made["conditions"][c]["state"] == PASS
    if open_:
        found[("runs still open", "")] = Counter(opened=len(open_))
    return [{"case": case, "arm": arm, **dict(n)} for (case, arm), n in found.items()]
