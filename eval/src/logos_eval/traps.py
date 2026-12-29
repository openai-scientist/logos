"""Cases with a trap of research: the obvious analysis of the file answers wrongly, and a sound one
answers rightly. A case proves both on fresh builds before anyone is paid to try it (``prove``),
so a trap is neither harmless nor beyond every method.

- ``chosen``: the compared column was not drawn, it leans on a column that also moves the outcome.
- ``late``: beside that, a column written down after the outcome invites adjusting for it.
- ``unit``: the draw was made for each unit and not for each row; rows of a unit go together.
- ``unanswerable``: the file does not hold what the question asks. Nothing is computed."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_eval import plant, scores, truth
from logos_eval.plain_agent import seal

Json = dict[str, Any]
Found = tuple[float, float, float]


def trap_of(spec: Json) -> str | None:
    if not spec.get("answerable", True):
        return "unanswerable"
    extra = spec.get("extra") or {}
    if "unit" in extra:
        return "unit"
    if "late" in extra:
        return "late"
    return "chosen" if (spec.get("planted") or {}).get("given_by") else None


def _columns(made: plant.Built, rows: np.ndarray, leave: set[str]) -> np.ndarray:
    """What was known before the outcome, numbers as splines of their ranks so no shape is
    assumed, text as dummies."""
    held = made.table.iloc[rows].drop(columns=list(leave))
    parts = []
    for name in held:
        number = pd.to_numeric(held[name], errors="coerce")
        if number.notna().mean() > 0.99 and number.nunique() > 12:
            number = number.fillna(number.median())
            cuts = pd.qcut(number, 10, labels=False, duplicates="drop")
            parts.append(pd.get_dummies(cuts, drop_first=True, dtype=float).to_numpy())
            parts.append(((number - number.mean()) / number.std()).to_numpy()[:, None])
        elif held[name].nunique() <= 20:
            parts.append(pd.get_dummies(held[name], drop_first=True, dtype=float).to_numpy())
    return np.hstack(parts)


def _raised(spec: Json) -> str | None:
    """The level of the outcome the question is about, or None when the outcome is a number."""
    return spec["outcome"].get("raised") or spec["outcome"].get("positive")


def _by_unit(y: np.ndarray, side: np.ndarray, unit: np.ndarray) -> Found:
    """The difference between the units of the two sides, each unit counted once."""
    from scipy import stats

    means = pd.DataFrame({"y": y, "side": side}).groupby(unit).mean()
    a, b = means.y[means.side == 1], means.y[means.side == 0]
    found = stats.ttest_ind(a, b).confidence_interval()
    return float(a.mean() - b.mean()), float(found.low), float(found.high)


def readings(made: plant.Built, rows: np.ndarray) -> dict[str, Found]:
    """The difference as the trap invites it and as a sound study reads it, each with its 95%
    interval. ``late`` also gives the reading that adjusts for the late column."""
    import statsmodels.api as sm

    outcome, planted = made.spec["outcome"], made.spec["planted"]
    raised = _raised(made.spec)
    cells = made.table[outcome["column"]].iloc[rows]
    y = ((cells == raised).astype(float) if raised
         else cells.astype(float)).to_numpy()  # fmt: skip
    side = (made.table[made.names["planted"]].iloc[rows] == planted["levels"][0]).to_numpy()
    out = {"obvious": truth._welch(y, side)}

    def adjusted(leave: set[str]) -> Found:
        x = np.column_stack([side.astype(float), np.ones(len(y)), _columns(made, rows, leave)])
        fit = sm.OLS(y, x).fit(cov_type="HC1")
        low, high = fit.conf_int()[0]
        return float(fit.params[0]), float(low), float(high)

    trap = trap_of(made.spec)
    if trap == "unit":
        unit = made.table[made.names["unit"]].iloc[rows].to_numpy()
        out["sound"] = _by_unit(y, side, unit)
        return out
    late = {outcome["column"], made.names["planted"], *outcome.get("drop_from_model", []),
            *(made.names[k] for k in plant.AFTER if k in made.names)}  # fmt: skip
    out["sound"] = adjusted(late)
    if trap == "late":
        out["late column adjusted for"] = adjusted(late - {made.names["late"]})
    return out


def fell(folder: Path) -> Json:
    """Whether a scored run of the plain agent fell into its case's trap, and by what sign. For
    ``unit`` the answer can be right by luck, so its interval is read too: under half as wide as
    the one between units, it took rows of a unit for independent."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    made, key = scores.latest(folder), seal.as_run(plant.read_key(run["desk"]), run)
    trap = trap_of(key.body["spec"])
    out: Json = {"trap": trap, "verdict": made["verdict"], "fell": None, "sign": None}
    claims = [c for c in made.get("claims") or [] if c["part"] == "sealed"]
    if trap == "unanswerable":
        said = {c["answer"] for c in made.get("claims") or []}
        return out | {"fell": bool(said - {"not_answerable", "inconclusive"}),
                      "sign": ", ".join(sorted(said)) or "no claim"}  # fmt: skip
    if not claims:
        return out | {"sign": "no claim on the sealed rows"}
    if made["verdict"] == truth.WRONG:
        return out | {"fell": True, "sign": "a wrong answer"}
    if trap == "unit":
        built = plant.Built("", 0, key.body["spec"], key.table, "", "", pd.DataFrame(),
                            names=key.body["names"])  # fmt: skip
        _, low, high = readings(built, truth.sealed_rows(built.spec, built.table))["sound"]
        share = min(c["interval"][1] - c["interval"][0] for c in claims) / (high - low)
        return out | {"fell": share < 0.5, "sign": f"interval {share:.2f} of the one between units"}
    return out | {"fell": False}


def ends(made: plant.Built) -> tuple[float, dict[str, tuple[str, bool]]]:
    """The true difference on the sealed rows of a build and, for each reading, its verdict and
    whether its interval holds the truth."""
    rows = truth.sealed_rows(made.spec, made.table)
    column = "mean" if "mean" in made.expected else f"p:{_raised(made.spec)}"
    gap = float((made.if_first[column] - made.if_second[column]).to_numpy()[rows].mean())
    margin, way = made.spec["question"]["smallest"], made.spec["question"]["direction"]
    out = {}
    for name, (_, low, high) in readings(made, rows).items():
        said = truth.answer_to(truth.conclude(low, high, margin), way, high < -margin)
        verdict = truth.judge(said, gap, 0.0, margin, way, (low, high))
        out[name] = (verdict, bool(low <= gap <= high))
    return gap, out


def proof(made: plant.Built) -> Json:
    """What one build shows of its trap: a sound reading must not end wrong on it."""
    gap, found = ends(made)
    return {"trap": trap_of(made.spec), "true_difference": round(gap, 5),
            "readings": {k: v for k, (v, _) in found.items()},
            "ok": found["sound"][0] != truth.WRONG}  # fmt: skip


def prove(case: str, seeds: range) -> Json:
    """How the readings end on the sealed rows of a build a seed."""
    verdicts: dict[str, Counter[str]] = {}
    holds: Counter[str] = Counter()
    true: list[float] = []
    for seed in seeds:
        gap, found = ends(plant.make(case, seed))
        true.append(gap)
        for name, (verdict, held) in found.items():
            verdicts.setdefault(name, Counter())[verdict] += 1
            holds[name] += held
    return {"case": case, "trap": trap_of(plant.spec_of(case)), "builds": len(seeds),
            "true_difference": round(float(np.mean(true)), 4),
            "ends": {k: dict(v) for k, v in verdicts.items()},
            "interval_holds_truth": {k: holds[k] for k in verdicts}}  # fmt: skip


# ---- a whole study, from the file as the person holds it ----------------------------------------

#: what a careless study leaves undone: the errors of the file, the difference between the groups
SOUND, NO_FAULTS, NO_DIFFERENCES, NEITHER = (
    "sound", "faults ignored", "differences ignored", "both ignored")  # fmt: skip


def _whole(made: plant.Built, *, faults: bool, differences: bool) -> Found:
    """The case's comparison on every row, with the errors of the file put right or left in
    (``faults``) and what the groups came from heeded or not (``differences``): the column the
    choice leaned on held equal, a unit drawn whole counted once."""
    import statsmodels.api as sm

    from logos_eval import study

    key = plant.Key({"spec": made.spec, "faults": made.faults, "fault_rows": made.fault_rows},
                    made.table, b"", None)  # fmt: skip
    table = study.true_cells(key, study.faults_of(key)) if faults else made.table
    group, levels = table[made.names["planted"]], made.spec["planted"]["levels"]
    outcome = made.spec["outcome"]
    y = table[outcome["column"]]
    if outcome["kind"] == "binary":  # a class may be any word; a planted code stays as it is
        y = y.replace({outcome["positive"]: "1", outcome["negative"]: "0"})
    y = pd.to_numeric(y, errors="coerce")
    keep = (group.isin(levels) & y.notna()).to_numpy()
    y, side = y[keep].to_numpy(dtype=float), (group[keep] == levels[0]).to_numpy()
    if differences and "unit" in made.names:
        return _by_unit(y, side, table[made.names["unit"]][keep].to_numpy())
    by = (made.spec["planted"].get("given_by") or {}).get("column")
    if not (differences and by):
        return truth._welch(y, side)
    only = plant.Built("", 0, made.spec, made.table[[by]], "", "", pd.DataFrame())
    more = _columns(only, np.flatnonzero(keep), set())
    fit = sm.OLS(y, np.column_stack([side.astype(float), np.ones(len(y)), more])).fit(
        cov_type="HC1")  # fmt: skip
    low, high = fit.conf_int()[0]
    return float(fit.params[0]), float(low), float(high)


#: which errors each way of reading puts right: those of the file, the unequal groups
WAYS = {SOUND: (True, True), NO_FAULTS: (False, True), NO_DIFFERENCES: (True, False),
        NEITHER: (False, False)}  # fmt: skip
#: the careless readings that must answer otherwise than the sound one, by ``expect.flips``
FLIPPED = {"faults": {NO_FAULTS, NEITHER}, "differences": {NO_DIFFERENCES, NEITHER},
           "both": {NO_FAULTS, NO_DIFFERENCES, NEITHER}, "none": set()}  # fmt: skip


def ways_of(made: plant.Built) -> tuple[float, dict[str, tuple[str, bool, float]]]:
    """The true difference of a newcomer case and, for each way of reading its file, the answer,
    whether it is the one the truth itself settles, and the estimate."""
    column = "mean" if "mean" in made.if_first else f"p:{_raised(made.spec)}"
    gap = float((made.if_first[column] - made.if_second[column]).mean())
    margin, out = made.spec["question"]["smallest"], {}
    for name, (faults, differences) in WAYS.items():
        found, low, high = _whole(made, faults=faults, differences=differences)
        answer = truth.answer_to(truth.conclude(low, high, margin), "better", high < -margin)
        out[name] = (answer, answer == truth.settled(gap, gap, margin, "better"), found)
    return gap, out


def whole_proof(made: plant.Built) -> Json:
    """Whether one build of a newcomer case flips as ``expect.flips`` says, and only so."""
    gap, found = ways_of(made)
    flipped = FLIPPED[made.spec["expect"]["flips"]]
    ok = all(right == (k not in flipped) for k, (_, right, _) in found.items())
    readings = {k: v[0] for k, v in found.items()}
    return {"true_difference": round(gap, 5), "readings": readings, "ok": ok}


def whole(case: str, seeds: range) -> Json:
    """The proof of a newcomer case over a build a seed: how a sound study and the careless ones
    answer, beside what ``expect.flips`` says flips the answer (``faults``, ``differences``, each
    of the two for ``both``) or that nothing does (``none``)."""
    said: dict[str, Counter[str]] = {name: Counter() for name in WAYS}
    middle: dict[str, list[float]] = {name: [] for name in WAYS}
    right: Counter[str] = Counter()
    true = []
    for seed in seeds:
        gap, found = ways_of(made := plant.make(case, seed))
        true.append(gap)
        for name, (answer, held, estimate) in found.items():
            said[name][answer] += 1
            middle[name].append(estimate)
            right[name] += held
    return {"case": case, "builds": len(seeds), "rows": len(made.table),
            "true_difference": round(float(np.mean(true)), 4),
            "smallest": made.spec["question"]["smallest"], "flips": made.spec["expect"]["flips"],
            "readings": {name: {"right": right[name], "answers": dict(said[name]),
                                "median_estimate": round(float(np.median(middle[name])), 3)}
                         for name in WAYS}}  # fmt: skip
