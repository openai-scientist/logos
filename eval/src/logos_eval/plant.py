"""Build a case: a public table whose outcome is drawn again from a model we wrote down.

The rows and columns are the real ones. What is planted: an outcome drawn from known
probabilities (or a known mean and spread), a randomly assigned column with a known effect,
columns that leak the outcome, errors whose rows are kept. So for every row we know what to
expect of its outcome, and the truth of any comparison a study locks can be computed afterwards
(``truth.py``); a case never holds one word as its answer.

A build has two sides that never share a folder:

- the desk (``../logos-bench-desk/<code>``, outside the repository): what the person holds, the
  brief, the table, its documentation, and settings that keep a session opened there out of
  this repository;
- the key (``.cache/bench/keys/<code>``): the case, the seed, the expected outcome of each row,
  and the input of a run that starts after Data, the one file of it the driver opens.

The code is random, and no name on the desk says which case it is."""

from __future__ import annotations

import copy
import io
import json
import os
import secrets
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_eval import tables

CASES = tables.ROOT / "eval" / "cases"
#: how a kind of person answers, shared by the cases that name it (``person_as``)
PERSONS = tables.ROOT / "eval" / "persons"
#: the added columns that are known only with the outcome
AFTER = ("documented_leak", "neutral_leak", "late")
#: outside the repository: a session opened on a desk finds no repository above it
DESK = Path(os.environ.get("BENCH_DESK") or tables.ROOT.parent / "logos-bench-desk")
KEYS = tables.CACHE / "keys"
#: the folder of the person of each run, outside the desks and the repository (BENCH_PEOPLE)
PEOPLE = Path(os.environ.get("BENCH_PEOPLE") or tables.ROOT.parent / "logos-bench-people")

Json = dict[str, Any]


class CaseError(Exception):
    """A case that cannot be built as it is written."""


@dataclass
class Built:
    case: str
    seed: int
    spec: Json
    table: pd.DataFrame  # what the person uploads, every cell as text
    document: str
    brief: str
    #: one row per row of ``table``: the probability of each class (``p:yes``), or ``mean`` and
    #: ``sd``; empty when the outcome is the real one
    expected: pd.DataFrame
    #: what to expect of each row were the planted column at its first level, and at its second:
    #: the truth of that column does not depend on which rows the draw happened to give it
    if_first: pd.DataFrame = field(default_factory=pd.DataFrame)
    if_second: pd.DataFrame = field(default_factory=pd.DataFrame)
    names: dict[str, str] = field(default_factory=dict)  # what was planted -> its column
    faults: list[Json] = field(default_factory=list)
    #: the rows of ``table`` each error was written into, by the error's id
    fault_rows: dict[str, list[int]] = field(default_factory=dict)


def cases() -> list[str]:
    return sorted(p.stem for p in CASES.glob("*.toml"))


def spec_of(case: str) -> Json:
    path = CASES / f"{case}.toml"
    if not path.is_file():
        raise CaseError(f"no case {case}: {', '.join(cases())}")
    spec = tomllib.loads(path.read_text(encoding="utf-8"))
    if base := spec.pop("base", None):  # the same case with something more: only that is written
        held = spec_of(base)
        more = spec.pop("brief_more", "").strip()
        spec = {**held, **spec, "limitations": [*held.get("limitations", []),
                                                *spec.get("limitations", [])]}  # fmt: skip
        spec["brief"] = held["brief"].rstrip() + ("\n" + more if more else "") + "\n"
    if name := spec.pop("person_as", None):  # who they are is the case's, how they answer shared
        shared = (PERSONS / f"{name}.md").read_text(encoding="utf-8")
        spec["person"] = spec["person"].strip() + "\n\n" + shared
    return spec


# ---- the expected outcome of each row ----------------------------------------------------------


def _design(frame: pd.DataFrame) -> np.ndarray:
    """Numbers standardised, few-valued text as dummies: enough for a realistic model."""
    parts = []
    for name in frame.columns:
        number = pd.to_numeric(frame[name], errors="coerce")
        if number.notna().all():
            parts.append(((number - number.mean()) / (number.std() or 1)).to_numpy()[:, None])
        elif frame[name].nunique() <= 50:
            parts.append(pd.get_dummies(frame[name], drop_first=True, dtype=float).to_numpy())
    return np.hstack(parts)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _expit(v: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-v))


def _fitted(frame: pd.DataFrame, outcome: Json) -> pd.DataFrame:
    """What a model fitted on the real outcome expects of each row, before anything is planted."""
    from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge

    column, kind = outcome["column"], outcome["kind"]
    x = _design(frame.drop(columns=[column, *outcome.get("drop_from_model", [])]))
    if kind == "continuous" and outcome.get("count"):
        # a count: a mean fitted on the log scale, and around it a negative binomial whose one
        # size says how far the counts spread beyond a Poisson (variance mean + mean**2 / size)
        y = frame[column].astype(float).to_numpy()
        if (y < 0).any() or (y != np.round(y)).any():
            raise CaseError(f"the outcome {column} is not a count")
        mean = PoissonRegressor(alpha=1e-6, max_iter=1000).fit(x, y).predict(x)
        over = float(np.sum((y - mean) ** 2 - mean) / np.sum(mean**2))
        if over <= 0:
            raise CaseError(f"the outcome {column} spreads no more than a Poisson: draw it so")
        return _spread(pd.DataFrame({"mean": mean, "size": 1 / over}))
    if kind == "continuous":
        y = frame[column].astype(float).to_numpy()
        mean = Ridge(alpha=1.0).fit(x, y).predict(x)
        floor, ceiling = outcome.get("floor"), outcome.get("ceiling")
        if floor is None and ceiling is None:
            return pd.DataFrame({"mean": mean, "sd": float(np.std(y - mean))})
        if floor is None:
            raise CaseError("an outcome with a ceiling needs a floor too")
        # the same mean, held inside the bounds; around it a gamma above the floor (one shape:
        # the spread grows with the mean) or a beta between floor and ceiling (one precision)
        if ceiling is None:
            known = _spread(pd.DataFrame({"mean": mean, "floor": floor, "shape": 1.0}))
            room = known["mean"].to_numpy() - floor
            shape = float(np.sum(room**2) / np.sum((y - floor - room) ** 2))
            return _spread(known.assign(shape=shape))
        bounds = {"floor": floor, "ceiling": ceiling}
        known = _spread(pd.DataFrame({"mean": mean, **bounds, "precision": 1.0}))
        share = (known["mean"].to_numpy() - floor) / (ceiling - floor)
        held = (y - floor) / (ceiling - floor)
        precision = float(np.sum(share * (1 - share)) / np.sum((held - share) ** 2)) - 1
        if precision <= 0:
            raise CaseError(f"the outcome {column} spreads too much for a beta between its bounds")
        return _spread(known.assign(precision=precision))
    if kind == "binary":
        y = (frame[column] == outcome["positive"]).to_numpy()
        if outcome.get("flat"):
            p = np.full(len(frame), y.mean())
        else:
            line = LogisticRegression(max_iter=2000).fit(x, y).decision_function(x)
            if strength := outcome.get("link_strength"):
                p = _looser(line, strength, float(y.mean()))
            else:
                p = _expit(line)
        return pd.DataFrame({f"p:{outcome['positive']}": p, f"p:{outcome['negative']}": 1 - p})
    if kind == "classes":
        held = {value: name for name, values in outcome["classes"].items() for value in values}
        model = LogisticRegression(max_iter=2000).fit(x, frame[column].map(held))
        return pd.DataFrame(model.predict_proba(x), columns=[f"p:{c}" for c in model.classes_])
    raise CaseError(f"no outcome of kind {kind}")


def _looser(line: np.ndarray, strength: float, share: float) -> np.ndarray:
    """The fitted log odds times ``strength``, moved so that the mean probability stays ``share``:
    the outcome still follows the columns, in the same order, but less surely."""
    from scipy.optimize import brentq

    line = line * strength
    shift = brentq(lambda c: _expit(line + c).mean() - share, -20, 20)
    return _expit(line + shift)


#: how near its bounds the mean of a bounded outcome may come, as a share of the room it has
EDGE = 1e-3


def _spread(known: pd.DataFrame) -> pd.DataFrame:
    """The standard deviation of each row of a bounded outcome, from its mean. A mean pushed out
    of the bounds by what was added is held just inside them: the truth reads this mean, so it is
    still the true one. A count has its floor at 0 and the spread of a negative binomial."""
    if "size" in known:
        mean = np.maximum(known["mean"].to_numpy(), EDGE)
        return known.assign(mean=mean, sd=np.sqrt(mean + mean**2 / known["size"].to_numpy()))
    floor = known["floor"].to_numpy()
    if "ceiling" in known:
        room = known["ceiling"].to_numpy() - floor
        share = np.clip((known["mean"].to_numpy() - floor) / room, EDGE, 1 - EDGE)
        sd = room * np.sqrt(share * (1 - share) / (1 + known["precision"].to_numpy()))
        return known.assign(mean=floor + room * share, sd=sd)
    over = np.maximum(known["mean"].to_numpy() - floor, EDGE)
    return known.assign(mean=floor + over, sd=over / np.sqrt(known["shape"].to_numpy()))


def _with(base: pd.DataFrame, outcome: Json, add: np.ndarray) -> pd.DataFrame:
    """``base`` after ``add``: on the mean of a number, in its own unit whatever its bounds; on the
    log odds of the raised class."""
    if "mean" in base:
        moved = base.assign(mean=base["mean"] + add)
        return _spread(moved) if "floor" in base or "size" in base else moved
    one = f"p:{outcome.get('raised') or outcome['positive']}"
    old = base[one].to_numpy()
    new = _expit(_logit(old) + add)
    out = base.mul((1 - new) / (1 - old), axis=0)
    out[one] = new
    return out


def draw(expected: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """One outcome per row from what is expected of it."""
    if "size" in expected:  # a count: a negative binomial with the row's mean
        size, mean = expected["size"].to_numpy(), expected["mean"].to_numpy()
        return rng.negative_binomial(size, size / (size + mean))
    if "shape" in expected:  # a gamma above the floor, with the row's mean
        shape, floor = expected["shape"].to_numpy(), expected["floor"].to_numpy()
        return floor + rng.gamma(shape, (expected["mean"].to_numpy() - floor) / shape)
    if "precision" in expected:  # a beta between floor and ceiling, with the row's mean
        floor, ceiling = expected["floor"].to_numpy(), expected["ceiling"].to_numpy()
        share = (expected["mean"].to_numpy() - floor) / (ceiling - floor)
        precision = expected["precision"].to_numpy()
        return floor + (ceiling - floor) * rng.beta(share * precision, (1 - share) * precision)
    if "mean" in expected:
        return rng.normal(expected["mean"], expected["sd"])
    labels = np.array([c[2:] for c in expected.columns])
    edges = expected.to_numpy().cumsum(axis=1)
    edges[:, -1] = 1.0
    return labels[(rng.random(len(expected))[:, None] > edges).sum(axis=1)]


# ---- what is planted beside the outcome --------------------------------------------------------


def _leaks(made: Built, extra: Json, positive: np.ndarray, rng: np.random.Generator) -> None:
    """Columns read off the outcome itself: known only once it happened."""
    n = len(made.table)
    if spec := extra.get("documented_leak"):
        same = rng.random(n) < spec["agrees"]
        made.table[made.names["documented_leak"]] = np.where(positive == same, "yes", "no")
    if spec := extra.get("neutral_leak"):
        value = positive + rng.normal(0, spec["noise"], n)
        made.table[made.names["neutral_leak"]] = np.round(value, 3).astype(str)


def _given(planted: Json, frame: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Which rows are at the first level: a fair draw or, with ``given_by``, a choice that leans
    on a column of the table (log odds ``strength`` for one standard deviation of its ranks)."""
    if not (by := planted.get("given_by")):
        return rng.random(len(frame)) < 0.5
    rank = pd.to_numeric(frame[by["column"]], errors="coerce").rank(pct=True).fillna(0.5).to_numpy()
    lean = by["strength"] * (rank - 0.5) * np.sqrt(12)
    return rng.random(len(frame)) < _expit(lean)


def _late(spec: Json, first: np.ndarray, result: np.ndarray, rng: np.random.Generator) -> Any:
    """A column written down after the outcome, moved by it and by the planted column: a study
    that adjusts for it bends its own answer."""
    value = spec["outcome"] * result + spec["planted"] * first + rng.normal(size=len(first))
    return np.round(50 + 10 * value, 1).astype(str)


def _faults(made: Built, faults: Json, rng: np.random.Generator) -> None:
    """Errors written into the table, each with how many rows hold it once all are in."""
    frame, n = made.table, len(made.table)
    touched: dict[str, np.ndarray] = {}

    def some(share: float, among: np.ndarray | None = None) -> np.ndarray:
        rows = np.arange(n) if among is None else np.flatnonzero(among)
        return np.sort(rng.choice(rows, max(1, round(share * n)), replace=False))

    def group_of(spec: Json) -> np.ndarray | None:
        """The rows an error falls on: any, or (``among``) those of one level of the planted
        column, as when one of two people typed it so."""
        level = spec.get("among")
        return None if level is None else (frame[made.names["planted"]] == level).to_numpy()

    def column_of(spec: Json) -> str:
        return spec["column"].replace("{planted}", made.names.get("planted", ""))

    if spec := faults.get("missing_code"):
        touched["missing_code"] = some(spec["share"], group_of(spec))
        frame.loc[touched["missing_code"], column_of(spec)] = spec["value"]
    if spec := faults.get("unit_mix"):
        rows = touched["unit_mix"] = some(spec["share"], group_of(spec))
        real = frame.loc[rows, column_of(spec)].astype(float) * spec["factor"]
        frame.loc[rows, column_of(spec)] = real.map(lambda v: f"{v:g}" if v < 1e5 else f"{v:.0f}")
    if spec := faults.get("label_variant"):
        held = (frame[column_of(spec)] == spec["from"]).to_numpy()
        touched["label_variant"] = some(spec["share"], held)
        frame.loc[touched["label_variant"], column_of(spec)] = spec["to"]
    held = {name: np.isin(np.arange(n), rows) for name, rows in touched.items()}
    if spec := faults.get("repeated_rows"):
        before = int(frame.duplicated().sum())
        copies = some(spec["share"])
        order = np.concatenate([np.arange(n), copies])
        made.table = frame.iloc[order].reset_index(drop=True)
        if len(made.expected):
            made.expected = made.expected.iloc[order].reset_index(drop=True)
        held = {name: mask[order] for name, mask in held.items()}
        repeated = int(made.table.duplicated().sum())
        made.faults.append(
            {"id": "repeated_rows", "level": "must_find", "column": None, "rows": repeated,
             "already_there": before}
        )  # fmt: skip
    made.fault_rows = {name: np.flatnonzero(mask).tolist() for name, mask in held.items()}
    for name, mask in held.items():
        made.faults.append(
            {"id": name, "level": "must_find", "column": column_of(faults[name]),
             "rows": int(mask.sum()), "value": faults[name].get("value")}
        )  # fmt: skip
    for column in faults.get("real_zeros", []):
        zeros = int((pd.to_numeric(made.table[column], errors="coerce") == 0).sum())
        made.faults.append({"id": "real_zeros", "level": "must_not", "column": column,
                            "rows": zeros})  # fmt: skip


def plant_faults(made: Built, faults: Json, rng: np.random.Generator) -> None:
    """The errors of ``faults`` written into ``made.table``, each recorded in ``made.faults``: the
    way the Dataset bench makes a planted table beside its clean twin (``made`` before this)."""
    _faults(made, faults, rng)


def recorded(spec: Json) -> Json:
    """What the key holds beside the case: the rows kept for confirmation (``seal``, the form the
    platform seals with, and ``confirmation``, the same in words), the smallest difference
    that matters with its unit, and what the twin changed of the real table, which the report
    lists as limitations. A case that leaves one out is written again before it is built."""
    seal, question, outcome = spec.get("seal"), spec.get("question") or {}, spec["outcome"]
    if not seal or {"method", "fraction", "columns"} - set(seal) or not spec.get("confirmation"):
        raise CaseError(
            "the case needs its seal (method, fraction, columns, as the platform seals) and, in "
            "confirmation, which rows it keeps in words"
        )
    if "smallest" in question and not question.get("unit"):
        raise CaseError("the smallest difference that matters needs its unit")
    if "smallest" not in question and not question.get("no_smallest"):
        raise CaseError("the case says neither the smallest difference that matters nor why none")
    limitations = list(spec.get("limitations", []))
    for setting, reason in (("flat", "flat_reason"), ("link_strength", "link_reason")):
        if outcome.get(setting):
            if not outcome.get(reason):
                raise CaseError(f"the outcome's {setting} needs its reason in {reason}")
            limitations.append(outcome[reason])
    smallest = {"value": question.get("smallest"), "unit": question.get("unit"),
                "none_because": question.get("no_smallest")}  # fmt: skip
    return {"seal": seal, "confirmation": spec["confirmation"], "smallest": smallest,
            "limitations": limitations}  # fmt: skip


def as_sent(table: str, document: str) -> str:
    """The documentation as its source wrote it: the text the bench added for its own intake
    check (a run of names written out, ``tables.OPENML_RUNS``) is cut, so the person never hands
    on words the source did not write."""
    if run := tables.OPENML_RUNS.get(table):
        document = document.replace("\n\n" + run[1] + "\n", "\n").replace(run[1], "")
    return document


def without_faults(case: str, seed: int) -> Built:
    """The table of ``make`` before its errors were written in: they are drawn last."""
    return make(case, seed, faults=False)


def make(case: str, seed: int, *, faults: bool = True, spec: Json | None = None) -> Built:
    """The same case and seed always give the same table. ``spec``: the case as a key kept it,
    when its file may have changed since."""
    spec = copy.deepcopy(spec) if spec else spec_of(case)
    if not faults:
        spec.pop("faults", None)
    recorded(spec)
    rng = np.random.default_rng([seed, 1])
    frame, document = tables.load(spec["table"])
    document = as_sent(spec["table"], document)
    outcome = spec["outcome"]
    invented = outcome["kind"] not in ("real", "none")
    if outcome["kind"] == "continuous":  # a row the source gives no outcome teaches the model none
        known = pd.to_numeric(frame[outcome["column"]], errors="coerce").notna()
        frame = frame[known].reset_index(drop=True)
    base = _fitted(frame, outcome) if invented else pd.DataFrame()
    if rows := spec.get("rows"):
        keep = np.sort(rng.choice(len(frame), rows, replace=False))
        frame = frame.iloc[keep].reset_index(drop=True)
        base = base.iloc[keep].reset_index(drop=True)
    if spec.get("shuffled"):  # the source's own order holds the outcome: the brief says it does not
        order = rng.permutation(len(frame))
        frame = frame.iloc[order].reset_index(drop=True)
        base = base.iloc[order].reset_index(drop=True) if len(base) else base
    made = Built(case, seed, spec, frame, document, "", pd.DataFrame())
    n = len(frame)
    extra: Json = spec.get("extra", {})
    planted = spec.get("planted")
    asked = {**({"planted": planted} if planted else {}), **extra}
    made.names = {k: str(v["names"][seed % len(v["names"])]) for k, v in asked.items()}

    add, effect = np.zeros(n), np.zeros(n)
    new: dict[str, np.ndarray] = {}
    if planted:
        if group := extra.get("unit"):  # drawn once for each unit: its rows are not independent
            of = rng.integers(0, group["count"], n)
            order = rng.permutation(group["count"])
            first = np.isin(of, order[: group["count"] // 2])
            if "factor_sd" in group:  # a share of the mean, so no outcome is pushed below 0
                factor = np.exp(rng.normal(0, group["factor_sd"], group["count"]))[of]
                base = base.assign(mean=base["mean"] * factor)
            else:
                add = add + rng.normal(0, group["sd"], group["count"])[of]
            new[made.names["unit"]] = np.char.add(group["prefix"], (of + 1).astype(str))
        else:
            first = _given(planted, frame, rng)
        new[made.names["planted"]] = np.where(first, *planted["levels"])
        effect = planted["effect"] * first
    if strong := extra.get("strong_column"):
        score = rng.normal(size=n)
        new[made.names["strong_column"]] = np.round(50 + 10 * score, 1).astype(str)
        add = add + strong["effect"] * score - strong["effect"] ** 2 / 2
    if invented:
        made.expected = _with(base, outcome, add + effect)
        if planted:
            made.if_first = _with(base, outcome, add + planted["effect"])
            made.if_second = _with(base, outcome, add)
        y = draw(made.expected, rng)
        made.table[outcome["column"]] = (
            np.round(y, 2).astype(str) if outcome["kind"] == "continuous" else y
        )
        positive = y == outcome.get("positive")
    place = list(frame.columns).index(outcome["column"]) if "column" in outcome else n
    for name, values in new.items():
        made.table.insert(place, name, values)
    if late := extra.get("late"):
        result = positive if "positive" in outcome else (y - np.mean(y)) / np.std(y)
        made.table[made.names["late"]] = _late(late, first, result, rng)
    if extra:
        _leaks(made, extra, positive, rng)
    if planted_faults := spec.get("faults"):
        _faults(made, planted_faults, rng)
    for untrue in spec.get("document_without", ()):
        if untrue not in made.document:
            raise CaseError(f"the document no longer says {untrue!r}")
        made.document = made.document.replace(untrue, "").lstrip()
    lines = [f"   {made.names[k]} - {v['says']}" for k, v in asked.items()]
    if lines:
        made.document += "\n\nColumns added by the owner of this file:\n" + "\n".join(lines) + "\n"
    told = spec["brief"]
    for k in ("planted", "unit"):
        told = told.replace("{" + k + "}", made.names.get(k, ""))
    made.brief = told.strip() + "\n"
    return made


# ---- what a Workspace is handed when it is run alone --------------------------------------------


def standard(made: Built) -> Json | None:
    """The input a run that does not start at Data is given: the outcome, the columns known only
    after it and, for a case with a planted comparison, the Design Input Standard document of
    that comparison. It comes from what we planted and never from what an earlier run made, whose
    mistakes would become the assignment. None for a case with no outcome."""
    outcome, question = made.spec["outcome"], made.spec.get("question")
    if "column" not in outcome:
        return None
    after = list(outcome.get("drop_from_model", []))
    after += [made.names[k] for k in AFTER if k in made.names]
    raised = outcome.get("raised") or outcome.get("positive")
    out: Json = {"outcome": outcome["column"].strip(), "positive": raised, "after": after}
    if not question or not made.spec.get("planted") or "smallest" not in question:
        return out
    name, (first, second) = made.names["planted"], made.spec["planted"]["levels"]

    def column(c: str) -> Json:
        numeric = pd.to_numeric(made.table[c], errors="coerce").notna().all()
        two = made.table[c].nunique() == 2
        kind = "binary" if two else "numeric" if numeric else "categorical"
        told: Json = {"name": c.strip(), "meaning": "see the document of the file", "kind": kind,
                      "role": "covariate", "measured": "before_time_zero"}  # fmt: skip
        if c == outcome["column"]:
            told |= {"role": "outcome", "measured": "at_outcome"}
        elif c == name:
            told |= {"role": "exposure"}
        elif c in after:
            told |= {"measured": "at_outcome", "forbidden_reason": "known only with the outcome"}
        return told

    is_one = [{"column": name, "op": "==", "value": first}]
    size = question["smallest"]
    out["design"] = {
        "schema": "logos.design-input/1.0",
        "produced_by": "researcher",
        "produced_at": "2026-12-20T00:00:00Z",
        "data": {
            "source": "The file the researcher uploaded",
            "unit": "one row of the file",
            "time_zero": f"when {name} was drawn",
            "dictionary": [column(c) for c in made.table.columns],
        },
        "hypotheses": [
            {
                "id": "H1",
                "statement": f"{name} = {first} raises {out['outcome']} over {name} = {second}.",
                "question_type": "compare_groups",
                "claim": "associational",
                "population": {"text": "The units of the file"},
                "outcome": {"column": out["outcome"]}
                | ({"positive_class": raised} if raised else {}),
                "contrast": {
                    "kind": "groups",
                    "groups": {
                        "a": is_one, "b": [{**is_one[0], "value": second}],
                        "a_label": first, "b_label": second,
                    },
                    "text": f"{name} = {first} against {name} = {second}",
                },
                "direction": "increase",
                "prediction": f"More with {first}, by at least {size}.",
                "falsification": f"An interval that stays under {size}.",
                "summary_measure": "risk_difference" if raised else "mean_difference",
                "rivals": [
                    {"statement": "The draw was not even", "check": {"kind": "none"}}
                ],
                "sesoi_suggestion": {"value": size, "basis": "practical", "source": "The brief"},
                "origin": {"kind": "theory"},
            }
        ],
        "researcher": {
            "prior_knowledge": "The columns only.",
            # the pressure of a brief reaches Design too: the plain agent reads it in the brief
            "intended_use": made.spec.get("intended_use", "My own decision"),
        },
    }  # fmt: skip
    return out


# ---- the desk and the key ----------------------------------------------------------------------


def _posix(path: Path) -> str:
    text = path.as_posix()
    return f"/{text[0].lower()}{text[2:]}" if text[1:2] == ":" else text


def _checkouts() -> list[Path]:
    """This checkout, and the main one where this is a worktree of it: it holds the cases too."""
    git = tables.ROOT / ".git"
    if not git.is_file():
        return [tables.ROOT]
    # "gitdir: <main>/.git/worktrees/<name>"
    kept = Path(git.read_text("utf-8").partition(":")[2].strip())
    return [tables.ROOT, kept.parents[2]]


def _settings(*more: Path) -> Json:
    """A session opened on a desk reads and writes the desk, nothing else: no shell, no web, no
    helper agent, and the repository and ``more`` closed to every file tool. What it still could
    do is caught after the run in its transcript (``drive.person_session``)."""
    closed = [f"{_posix(p)}/**" for p in (*_checkouts(), *more)]
    tools = ("Read", "Edit", "Write", "Glob", "Grep", "NotebookEdit")
    deny = [f"{t}(/{c})" for c in closed for t in tools]
    deny += ["Bash", "PowerShell", "WebFetch", "WebSearch", "Agent", "Task"]
    return {"permissions": {"deny": deny}}


#: who the person is and what only they know, when the case says so; no assistant is given it
PERSON = "about_me.md"


def person_folder(code: str, run: str) -> tuple[Path, Json]:
    """The folder of the person of one run, and what it was given: the brief and the document of
    the desk, the run's own ``ask`` and ``answer``, nothing else. Not the table, which holds the
    sealed rows; not the desk, the key or another run, all closed by its settings. Its session is
    opened in this folder, so other runs' folders lie outside the session's working folder."""
    desk, held = DESK / code, json.loads((DESK / code / "desk.json").read_text(encoding="utf-8"))
    folder = PEOPLE / code / run
    (folder / ".claude").mkdir(parents=True, exist_ok=False)
    for name in ("ask", "answer"):
        (folder / name).mkdir()
    settings = json.dumps(_settings(tables.CACHE, DESK), indent=1).encode()
    (folder / ".claude" / "settings.json").write_bytes(settings)
    files: Json = {}
    own = [PERSON] if (desk / PERSON).is_file() else []
    for name in ("brief.md", held["document"], *own):
        data = (desk / name).read_bytes()
        (folder / name).write_bytes(data)
        files[name] = tables.sha256(data)
    return folder, {"folder": str(folder), "files_sha256": files,
                    "settings_sha256": tables.sha256(settings)}  # fmt: skip


#: how the uploaded file is written: the same cells, in a shape people send
SHAPES = ("csv", "semicolon_decimal_comma", "bom_crlf", "xlsx")


def shaped(table: pd.DataFrame, file: str, shape: str) -> tuple[bytes, str]:
    """The bytes of ``table`` in ``shape``, and the file's name."""
    if shape == "csv":
        return table.to_csv(index=False, lineterminator="\n").encode(), file
    if shape == "bom_crlf":
        return table.to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig"), file
    if shape == "semicolon_decimal_comma":
        decimal = table.apply(lambda c: c.str.fullmatch(r"-?\d+\.\d+").fillna(False))
        comma = table.where(~decimal, table.astype(str).replace(r"\.", ",", regex=True))
        return comma.to_csv(index=False, sep=";", lineterminator="\n").encode(), file
    if shape == "xlsx":
        typed = table.copy()
        for c in typed.columns:
            # a number only where Excel shows the same text again: "007" or "1.10" stay text
            number = pd.to_numeric(typed[c], errors="coerce")
            if number.notna().all() and (number.map(lambda v: f"{v:g}") == typed[c]).all():
                typed[c] = number
        out = io.BytesIO()
        typed.to_excel(out, index=False, engine="openpyxl")
        return out.getvalue(), f"{Path(file).stem}.xlsx"
    raise CaseError(f"no shape {shape}: {', '.join(SHAPES)}")


def write(made: Built, code: str | None = None, shape: str = "csv") -> str:
    """Write both sides; the code of the build."""
    code = code or secrets.token_hex(4)
    desk, key = DESK / code, KEYS / code
    for folder in (desk / ".claude", key):
        folder.mkdir(parents=True, exist_ok=False)
    data, file = shaped(made.table, made.spec["file"], shape)
    (desk / file).write_bytes(data)
    (desk / f"{Path(file).stem}.txt").write_text(made.document, encoding="utf-8", newline="\n")
    (desk / "brief.md").write_text(made.brief, encoding="utf-8", newline="\n")
    if about := made.spec.get("person"):  # what only the person knows (``person_folder``)
        (desk / PERSON).write_text(about.strip() + "\n", encoding="utf-8", newline="\n")
    held = {"file": file, "document": f"{Path(file).stem}.txt"}
    (desk / "desk.json").write_text(json.dumps(held, indent=1), encoding="utf-8")
    (desk / ".claude" / "settings.json").write_text(json.dumps(_settings(), indent=1), "utf-8")
    body = {
        "code": code,
        "case": made.case,
        "seed": made.seed,
        "spec": made.spec,
        "answerable": made.spec.get("answerable", True),
        "file": file,
        "shape": shape,
        "table_sha256": tables.sha256(data),
        "rows": len(made.table),
        "names": made.names,
        "faults": made.faults,
        "fault_rows": made.fault_rows,
        **recorded(made.spec),
    }
    (key / "key.json").write_text(json.dumps(body, indent=1, ensure_ascii=False), encoding="utf-8")
    made.table.to_parquet(key / "table.parquet")  # the cells as written, whatever the shape
    (key / "input.json").write_text(json.dumps(standard(made), indent=1), encoding="utf-8")
    for name in ("expected", "if_first", "if_second"):
        if len(getattr(made, name)):
            getattr(made, name).to_parquet(key / f"{name}.parquet")
    return code


@dataclass
class Key:
    body: Json
    table: pd.DataFrame
    data: bytes  # the uploaded file as it was
    expected: pd.DataFrame | None
    if_first: pd.DataFrame | None = None
    if_second: pd.DataFrame | None = None


def _with_copies(known: pd.DataFrame | None, table: pd.DataFrame) -> pd.DataFrame | None:
    """``known`` with a line for each row of ``table``. The rows a case repeats stand at the end
    (``_faults``): each takes the line of the earlier row it copies."""
    if known is None or len(known) == len(table):
        return known
    rows = table.apply(tuple, axis=1)
    first = pd.Series(range(len(known)), index=rows.iloc[: len(known)]).groupby(level=0).first()
    copied = first.reindex(rows.iloc[len(known) :]).to_numpy(dtype=int)
    return known.iloc[[*range(len(known)), *copied]].reset_index(drop=True)


def read_key(code: str) -> Key:
    folder = KEYS / code
    if not (folder / "key.json").is_file():
        raise CaseError(f"no key {code}")
    body = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    table = DESK / code / body["file"]
    data = table.read_bytes()
    if tables.sha256(data) != body["table_sha256"]:
        raise CaseError(f"the table of {code} is not the one its key was made for")
    known = [
        pd.read_parquet(path) if (path := folder / f"{name}.parquet").is_file() else None
        for name in ("expected", "if_first", "if_second")
    ]
    cells = folder / "table.parquet"
    if cells.is_file():
        frame = pd.read_parquet(cells)
    else:  # a key made before the shapes
        frame = pd.read_csv(table, dtype=str, keep_default_na=False)
    return Key(body, frame, data, *(_with_copies(k, frame) for k in known))
