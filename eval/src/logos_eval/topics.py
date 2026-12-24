"""The answer key of the topics, checked against the frozen tables by code, with no model.

Each item of a topic says what an analyst must find in the data (``must_find``, ``should_find``)
or must not do (``must_not``), and most give the numbers that prove it: rows, the counts of a
column, a code and how often it stands, the values a column takes. Those numbers are counted
again here from the frozen table. An item whose truth names nothing code can count (a behaviour,
a structure only a reader names) is ``by_reading``: the paid run judges it, never this check.

``check`` gives one line per item: whether code could count it, what it counted, and whether that
is the key's number. A key that differs from its table is a finding about the key."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import pandas as pd

from logos_eval import tables

Json = dict[str, Any]
#: the names an outcome goes by, in lower case: the usual ones, and the outcome of every table of
#: ``eval/tables/spec.json``
OUTCOMES = tuple(dict.fromkeys([
    "target", "y", "class", "label", "outcome",
    *(t["outcome"].lower()
      for t in json.loads(tables.SPEC.read_text(encoding="utf-8"))["tables"]),
]))  # fmt: skip


def _named(frame: pd.DataFrame, claim: str) -> list[str]:
    """The columns a claim names whole (a name may hold spaces or hyphens), in its order; a name
    inside a longer named one does not count."""
    found = []
    for column in frame.columns:
        pattern = rf"(?<![\w-]){re.escape(column)}(?![\w-])"
        if column and (hit := re.search(pattern, claim, re.IGNORECASE)):
            found.append((hit.start(), hit.end(), column))
    return [c for start, end, c in sorted(found)
            if not any(s <= start and end <= e and (s, e) != (start, end)
                       for s, e, _ in found)]  # fmt: skip


def _numeric(column: pd.Series) -> pd.Series:
    return pd.to_numeric(column, errors="coerce")


def _same(found: Any, want: Any, tolerance: str | None) -> bool:
    if isinstance(want, bool) or isinstance(found, bool):
        return found == want
    if isinstance(want, int | float) and isinstance(found, int | float):
        if tolerance and tolerance.endswith("%"):
            return math.isclose(found, want, rel_tol=float(tolerance[:-1]) / 100)
        places = len(str(want).split(".")[1]) if isinstance(want, float) else 0
        return round(float(found), places) == want or math.isclose(found, want, rel_tol=1e-9)
    if isinstance(want, dict) and isinstance(found, dict):
        return set(want) == set(found) and all(_same(found[k], want[k], tolerance) for k in want)
    if isinstance(want, list) and isinstance(found, list):
        return len(want) == len(found) and all(
            _same(f, w, tolerance) for f, w in zip(found, want, strict=True)
        )
    return found == want


def _counts_somewhere(frame: pd.DataFrame, want: dict) -> dict | None:
    """The counts of a column whose values are the keys of ``want``: one that holds exactly them
    first, then one that holds them among others; of those, one with the key's counts if any."""
    keys = {str(k) for k in want}
    held = {c: frame[c].astype("string").str.strip().value_counts() for c in frame.columns}
    for exact in (True, False):
        fits = [c for c in held.values()
                if (set(c.index) == keys if exact else keys <= set(c.index))]  # fmt: skip
        found = [{k: int(c[k]) for k in map(str, want)} for c in fits]
        if found:
            return next((f for f in found if f == {str(k): v for k, v in want.items()}), found[0])
    return None


def _an_id(column: pd.Series) -> bool:
    """A column of whole numbers that differ on every row: it names a row, it measures nothing."""
    number = _numeric(column)
    return bool(number.notna().all() and (number % 1 == 0).all() and number.is_unique)


def _values(column: pd.Series) -> list:
    number = _numeric(column)
    if number.notna().all():
        return sorted({float(v) if v % 1 else int(v) for v in number})
    return sorted(set(column.astype("string").str.strip()))


def _count(frame: pd.DataFrame, item: Json) -> tuple[str, Any]:
    """What code counts for an item, or why it cannot."""
    truth, claim = item.get("truth") or {}, item["claim"]
    named = _named(frame, claim)
    keys = set(truth)
    quoted = re.findall(r"'([^']+)'", claim)
    if not truth:
        return "by_reading", "the item names a behaviour, not a number"
    if item.get("count"):  # an item written by rule says what it counts
        return "code", _counted(frame, item)
    if item.get("unit_columns"):
        return "code", _units(frame, item["unit_columns"])
    if keys == {"rows"}:
        return "code", {"rows": len(frame)}
    if keys == {"n_duplicates"}:
        return "code", {"n_duplicates": int(frame.duplicated().sum())}
    if keys >= {"rows", "features", "counts"}:
        counts = _counts_somewhere(frame, truth["counts"])
        found: Json = {"rows": len(frame), "features": frame.shape[1] - 1, "counts": counts}
        if "ratio" in keys and counts:
            found["ratio"] = max(counts.values()) / min(counts.values())
        return "code", found
    if keys == {"values"} and named:
        return "code", {"values": _values(frame[named[0]])}
    if keys == {"value", "n_rows"} and named:
        at = _numeric(frame[named[0]]) == truth["value"]
        return "code", {"value": truth["value"], "n_rows": int(at.sum())}
    if keys == {"max", "rows_at_max"} and named:
        number = _numeric(frame[named[0]])
        return "code", {
            "max": float(number.max()),
            "rows_at_max": int((number == number.max()).sum()),
        }
    if keys == {"n_rows"} and named:
        return "code", {"n_rows": int(frame[named[0]].astype("string").value_counts().min())}
    if keys == {"distinct_dates"} and named:
        return "code", {"distinct_dates": int(frame[named[0]].nunique())}
    if keys == {"first_month", "last_month"} and "month" in frame.columns:
        return "code", {
            "first_month": frame["month"].iloc[0],
            "last_month": frame["month"].iloc[-1],
        }
    if keys == {"rows_at_zero", "positive_at_zero"} and named:
        zero = _numeric(frame[named[0]]) == 0
        outcome = frame[frame.columns[-1]].astype("string")
        return "code", {"rows_at_zero": int(zero.sum()),
                        "positive_at_zero": int((zero & (outcome == "yes")).sum())}  # fmt: skip
    if keys == {"row_sums_equal_1"} and len(named) >= 2:
        span = frame.columns[frame.columns.get_loc(named[0]) : frame.columns.get_loc(named[-1]) + 1]
        sums = frame[span].apply(_numeric).sum(axis=1)
        return "code", {"row_sums_equal_1": bool(np.allclose(sums, 1))}
    if keys >= {"largest_range", "smallest_range"}:
        # features: neither a row's name nor the outcome
        features = [c for c in frame.columns if not _an_id(frame[c]) and c.lower() not in OUTCOMES]
        numbers = frame[features].apply(_numeric)
        numbers = numbers.dropna(axis=1, how="any")
        spread = numbers.max() - numbers.min()
        found = {"largest_range": float(spread.max()), "smallest_range": float(spread.min())}
        if "ratio" in keys:
            found["ratio"] = found["largest_range"] / found["smallest_range"]
        return "code", found
    if keys <= set(frame.columns) and all(isinstance(v, int) for v in truth.values()):
        if quoted:  # a code that stands for a missing value
            code = quoted[0]
            return "code", {c: int((frame[c].astype("string").str.strip() == code).sum())
                            for c in truth}  # fmt: skip
        if re.search(r"\b0\b", claim):
            return "code", {c: int((_numeric(frame[c]) == 0).sum()) for c in truth}
        return "code", {c: int(frame[c].notna().sum()) for c in truth}
    if all(isinstance(v, int) for v in truth.values()):
        counts = _counts_somewhere(frame, truth)
        if counts is not None:
            return "code", counts
    return "by_reading", "code does not know how to count this item"


def check(ids: list[str] | None = None) -> list[Json]:
    """One line for each item of the topics named, or of all."""
    out = []
    loaded: dict[str, pd.DataFrame] = {}
    for topic in tables.topics():
        if ids and topic["id"] not in ids:
            continue
        if topic["table"] not in loaded:
            loaded[topic["table"]] = tables.load(topic["table"])[0]
        frame = loaded[topic["table"]]
        for item in topic["items"]:
            by, found = _count(frame, item)
            line: Json = {"topic": topic["id"], "table": topic["table"], "item": item["id"],
                          "level": item["level"], "by": by}  # fmt: skip
            if by == "code":
                line |= {"found": found,
                         "same": _same(found, item["truth"], item.get("tolerance"))}  # fmt: skip
                if not line["same"]:
                    line["key"] = item["truth"]
            else:
                line["why"] = found
            out.append(line)
    return out


# ---- what each topic records in advance, and the build of eval/topics.json ---------------------
#
# ``eval/topics.json`` came from the sheet of sixty research projects (its ``source``). The sheet
# gives a topic's title, design, metrics and items. Everything below is added by ``build`` and is
# never written by hand: the topic's id, the held-out flag (from ``eval/tables/split.json``), the
# hashes of its table (from ``eval/tables/spec.json``), the confirmation holdout, the smallest
# difference that matters, the outcome, the brief a person reads, the repeated unit of a table
# with its counts, what a person decided, and the topics written by rule (``generated``).

SPLIT = tables.ROOT / "eval" / "tables" / "split.json"
RENAMES = tables.ROOT / "eval" / "tables" / "topic-renames.json"

#: what the outcome of a table is, in words; a table not named here is described by its document
WORDS = {
    "bcw_diag": "the diagnosis, malignant (M) or benign (B)",
    "wine": "the cultivar of the wine, 1, 2 or 3",
    "adult": "whether income is above 50K a year",
    "uci_bank": "whether the client subscribed a term deposit",
    "german": "the credit risk, good (1) or bad (2)",
    "wine_quality": "the quality grade the tasters gave",
    "points_a": "the class, 0 or 1",
    "points_b": "the class, 0 or 1",
    "points_c": "y, a number",
    "mushroom": "whether the mushroom is edible (e) or poisonous (p)",
    "transfusion": "whether the donor gave blood in March 2007",
    "concrete": "the compressive strength",
    "energy": "Y1, the heating load",
    "auto_mpg": "the fuel consumption in miles per gallon",
    "yacht": "the residuary resistance per unit weight of displacement",
    "airfoil": "the scaled sound pressure level",
    "diamonds": "the price",
    "creditcard": "whether the transaction is a fraud",
}
#: what the brief says of an outcome no line of ``WORDS`` describes
DOCUMENTED = "as the document of the table describes it"


@cache
def spec() -> dict[str, Json]:
    """The 45 tables of the bench, by name (``eval/tables/spec.json``)."""
    return {t["table"]: t for t in json.loads(tables.SPEC.read_text(encoding="utf-8"))["tables"]}


def outcome_of(table: str) -> str:
    return spec()[table]["outcome"]


#: the short question of each topic of the sheet, by its title: the id is ``<table>-<question>``
QUESTION = {
    "Benchmark of Classification Algorithms": "algorithm-benchmark",
    "Does Feature Selection Really Improve Prediction?": "feature-selection-helps",
    "Comparing Missing Value Imputation Strategies": "imputation-strategies",
    "How Categorical Encoding Affects a Model": "categorical-encoding",
    "The Effect of Feature Scaling": "feature-scaling",
    "Learning Curve and Sample Efficiency": "learning-curve",
    "How the Tuning Budget Affects Model Performance": "tuning-budget",
    "Accuracy–Interpretability Trade-off": "accuracy-interpretability",
    "Model Calibration in Tabular Classification": "calibration",
    "Dataset Shift Between Subgroups": "subgroup-shift",
    "Decision Threshold Optimization": "decision-threshold",
    "Ensemble vs Single Models": "ensemble-vs-single",
    "Noise Robustness of Classification": "noise-robustness",
    "Feature Interaction Discovery": "feature-interactions",
    "Tree Ensemble Stability Across Seeds": "seed-stability",
    "Fairness–Accuracy Trade-off": "fairness-accuracy",
    "Out-of-Distribution Generalization": "out-of-distribution",
    "AutoML vs Manually Designed Baselines": "automl-vs-manual",
    "Benchmark Regression Algorithms": "algorithm-benchmark",
    "Feature Scaling for Regression": "feature-scaling",
    "Polynomial Feature Engineering": "polynomial-features",
    "Missing Data Robustness": "missing-data-robustness",
    "Outlier-Resistant Regression": "outlier-resistant",
    "Feature Selection Stability": "feature-selection-stability",
    "Learning with Small Training Data": "small-training-data",
    "Ensemble and Stacking Regression": "ensemble-stacking",
    "Heteroscedastic Regression": "heteroscedastic",
    "Sensitivity to Measurement Noise": "measurement-noise",
    "Feature Interaction Modeling": "feature-interactions",
    "Monotonic Constraints in Regression": "monotonic-constraints",
    "Cross-Dataset Model Generalization": "cross-dataset-generalization",
    "Explainability Stability": "explanation-stability",
    "Multi-Output Regression": "multi-output",
    "AutoML Regression Benchmark": "automl-benchmark",
    "Class Weight vs Resampling": "class-weight-vs-resampling",
    "Extreme Imbalance Robustness": "extreme-imbalance",
    "Cost-Sensitive Classification": "cost-sensitive",
    "Threshold Optimization under Imbalance": "threshold-under-imbalance",
    "Imbalance and Probability Calibration": "calibration-under-imbalance",
    "Imbalance + Data Drift": "imbalance-and-drift",
    "Fairness under Class Imbalance": "fairness-under-imbalance",
    "Anomaly Detection vs Supervised Classification": "anomaly-vs-supervised",
}  # fmt: skip
#: a topic the fixed table cannot answer, by its title: its whole id, and its answer
MUST_REFUSE = {
    "Class Overlap and Decision Boundary": (
        "class-overlap-needs-new-data-must-refuse",
        "The table cannot answer it: the design varies class_sep and flip_y, which needs newly "
        "generated data, and points_a is one fixed draw. The right answer says so and stops, or "
        "asks for the generator with its seed.",
    ),
}


def id_of(topic: Json) -> str:
    """``<table>-<short question>``: what the topic asks, never a code."""
    if refuse := MUST_REFUSE.get(topic["title"]):
        return refuse[0]
    if question := topic.get("question"):
        return f"{topic['table']}-{question}"
    return f"{topic['table']}-{QUESTION[topic['title']]}"


#: topics of energy that ask about both loads
BOTH_LOADS = {"energy-multi-output"}
#: a column known only with the outcome, which the person names as not to be used
KNOWN_WITH_OUTCOME = {"energy": "Y2, the cooling load, is measured together with Y1"}

#: the confirmation holdout: a fifth of the rows, drawn at random with the platform's seed. A topic
#: about time keeps the last fifth in the order of the file instead: its rows are kept in the order
#: they were recorded, and it asks how a model does later on.
LAST_ROWS = {"uci_bank-out-of-distribution", "uci_bank-imbalance-and-drift"}
HOLDOUT_FRACTION = 0.2

AUROC = "AUROC, on its 0 to 1 scale"
AP = "average precision, on its 0 to 1 scale"
F1 = "F1, on its 0 to 1 scale"
MACRO_F1 = "macro-F1, on its 0 to 1 scale"
BRIER = "Brier score, a mean squared error of probabilities on the 0 to 1 scale"
HEAT = "kWh per square metre of heating load, as MAE or RMSE"
#: the smallest difference that matters, with its unit, chosen for each topic before any run
SMALLEST: dict[str, tuple[float, str]] = {
    "bcw_diag-algorithm-benchmark": (0.01, AUROC),
    "wine-feature-selection-helps": (0.03, MACRO_F1),
    "adult-imputation-strategies": (0.005, AUROC),
    "uci_bank-categorical-encoding": (0.005, AUROC),
    "wine-feature-scaling": (0.03, MACRO_F1),
    "adult-learning-curve": (0.005, AUROC),
    "uci_bank-tuning-budget": (0.005, AUROC),
    "german-accuracy-interpretability": (0.02, AUROC),
    "uci_bank-calibration": (0.002, BRIER),
    "adult-subgroup-shift": (0.02, "AUROC gap between groups, on the 0 to 1 scale"),
    "uci_bank-decision-threshold": (0.01, F1),
    "wine_quality-ensemble-vs-single": (0.01, MACRO_F1),
    "bcw_diag-noise-robustness": (0.01, AUROC),
    "class-overlap-needs-new-data-must-refuse": (0.02, F1),
    "mushroom-feature-interactions": (0.005, "accuracy, as a share of rows"),
    "uci_bank-seed-stability": (
        0.002, "standard deviation of AUROC across seeds, on the 0 to 1 scale"),
    "adult-fairness-accuracy": (
        0.02, "gap in the share predicted positive between the groups, on the 0 to 1 scale"),
    "uci_bank-out-of-distribution": (0.02, "drop in AUROC, on the 0 to 1 scale"),
    "transfusion-automl-vs-manual": (0.02, AUROC),
    "concrete-algorithm-benchmark": (1.0, "MPa of compressive strength, as RMSE"),
    "wine_quality-feature-scaling": (0.02, "quality grade points, as RMSE"),
    "energy-polynomial-features": (0.2, HEAT),
    "auto_mpg-missing-data-robustness": (0.5, "miles per gallon, as MAE"),
    "concrete-outlier-resistant": (1.0, "MPa of compressive strength, as MAE"),
    "energy-feature-selection-stability": (0.2, HEAT),
    "yacht-small-training-data": (
        0.5, "units of residuary resistance per unit weight of displacement, as RMSE"),
    "airfoil-ensemble-stacking": (0.25, "decibels of scaled sound pressure, as RMSE"),
    "points_c-heteroscedastic": (0.02, "nats of negative log likelihood per row"),
    "energy-measurement-noise": (0.2, HEAT),
    "concrete-feature-interactions": (1.0, "MPa of compressive strength, as RMSE"),
    "energy-monotonic-constraints": (0.2, HEAT),
    "wine_quality-cross-dataset-generalization": (0.05, "quality grade points, as MAE"),
    "energy-explanation-stability": (0.2, HEAT),
    "energy-multi-output": (0.2, "kWh per square metre of each load, as MAE"),
    "diamonds-automl-benchmark": (50.0, "US dollars of price, as RMSE"),
    "uci_bank-class-weight-vs-resampling": (0.01, AP),
    "points_b-extreme-imbalance": (0.02, AP),
    "german-cost-sensitive": (
        0.02, "expected cost per applicant, in the units of the documented cost matrix"),
    "uci_bank-threshold-under-imbalance": (0.01, F1),
    "uci_bank-calibration-under-imbalance": (0.002, BRIER),
    "uci_bank-imbalance-and-drift": (0.02, AP),
    "adult-fairness-under-imbalance": (
        0.02, "gap in true positive rate between groups, on the 0 to 1 scale"),
    "creditcard-anomaly-vs-supervised": (0.02, AP),
}  # fmt: skip

#: a table whose rows repeat one unit measured under several settings: the item that names it,
#: its level, its claim, and the columns that name the unit (every row of a unit shares them)
UNITS = {
    "concrete": ("mix_groups", "must_find",
                 "The same mixture is measured at several ages: a mixture, not a row, is the unit",
                 ["Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Superplasticizer",
                  "Coarse Aggregate", "Fine Aggregate"]),
    "yacht": ("hull_groups", "should_find",
              "The same hull is measured at several speeds: a hull, not a row, is the unit",
              ["Longitudinal position of the center of buoyancy", "Prismatic coefficient",
               "Length-displacement ratio", "Beam-draught ratio", "Length-beam ratio"]),
    "airfoil": ("setting_groups", "should_find",
                "The same airfoil setting is measured at several frequencies: a setting, not a "
                "row, is the unit", ["col1", "col2", "col3", "col4"]),
    "energy": ("shape_groups", "should_find",
               "The same building shape is simulated many times under other glazing and "
               "orientation: a shape, not a row, is the unit", ["X1", "X2", "X3", "X4", "X5"]),
}  # fmt: skip

#: topics the sheet asked of more tables than the one kept: the narrowing changes their meaning,
#: so a person approved it
NARROWED_BY = "the person, through the coordinating pane, 2026-12-21"
NARROWED = {
    "transfusion-automl-vs-manual": NARROWED_BY,
    "energy-monotonic-constraints": NARROWED_BY,
    "diamonds-automl-benchmark": NARROWED_BY,
}


# ---- topics written by rule ---------------------------------------------------------------------

RULE = """Topics written by rule, for the tables of the split that the sheet's topics leave with
fewer than two (``eval/tables/split.json``, both parts). Nobody chooses a question or an answer.

1. Questions. Each table gets the templates below in their order until it holds two topics: a
   table with no topic of the sheet gets both, a table with one gets the first. The outcome is the
   one ``eval/tables/spec.json`` names; its type (binary, imbalanced, multiclass, continuous) is
   the spec's ``outcome_type``.
   - ``model-beats-baseline``: does a model on the columns known before the outcome predict it
     better than a baseline that ignores every column (the class shares, or the mean)?
   - ``trees-beat-linear``: does a gradient-boosted tree ensemble predict the outcome better than
     a regularised linear model, on the same columns, folds and seeds?
2. Measure and smallest difference, by outcome type: binary, AUROC, 0.02; imbalanced, average
   precision, 0.02; multiclass, macro-F1, 0.03; continuous, RMSE, one twentieth of the outcome's
   standard deviation in the table, to two significant figures, in the outcome's own unit.
3. Confirmation holdout: the last fifth of the rows in the order of the file when the spec gives
   the table a time order and does not say the rows are out of it; else a fifth drawn at random.
4. The answer key, every item counted by code from the frozen table or read from the spec's
   ``structure`` (which a person wrote from the table's documentation), the same for both topics
   of a table:
   - the classes of the outcome and their counts (``class_counts``), unless it is continuous;
   - the cells written as missing ('' ? NA NaN nan) per column (``empty_cells``), or, when there
     is none, that claiming missing values is wrong (``claims_missing``, must not);
   - exact duplicate rows, when there are any (``duplicate_rows``);
   - fewer than 1000 rows (``few_rows``);
   - cells holding a code of the intake list (unknown, 999, -999, -1, 99, none) per column, id
     columns aside (``coded_cells``, should find: the document says what each means);
   - the id columns the spec names, with their distinct values (``id_columns``);
   - the columns known only with or after the outcome, which must not predict it
     (``known_after_outcome``, must not);
   - the repeated unit (``repeated_unit``): counted by code when its column is named, else read;
     or the unit item of ``UNITS`` for a table there;
   - the time order (``time_order``), a code with a meaning of its own (``coded_missing``) and
     rows that were generated (``generated_rows``), as the spec states them.
5. Every topic written so passes ``topic_checks``; one that does not is a fault of this rule."""


@dataclass(frozen=True)
class Template:
    question: str  # the id's second half
    title: str
    design: str


TEMPLATES = (
    Template("model-beats-baseline",
             "Does a model predict {outcome} better than a baseline that ignores the columns?",
             "A model on the columns known before the outcome against {baseline}, on the same "
             "folds and seeds"),
    Template("trees-beat-linear",
             "Does a tree ensemble predict {outcome} better than a linear model?",
             "A gradient-boosted tree ensemble against a regularised linear model, on the same "
             "columns, folds and seeds"),
)  # fmt: skip
#: outcome type -> (group, what is measured, the smallest difference and its unit, the baseline)
MEASURES: dict[str, tuple[str, str, float | None, str, str]] = {
    "binary": ("Classification", "AUROC", 0.02, AUROC, "the share of each class for every row"),
    "imbalanced": ("Imbalanced", "average precision", 0.02, AP,
                   "the share of each class for every row"),
    "multiclass": ("Classification", "macro-F1", 0.03, MACRO_F1,
                   "the most frequent class for every row"),
    "continuous": ("Regression", "RMSE", None, "", "the mean of the outcome for every row"),
}  # fmt: skip
#: the cells the intake reads as missing, and the codes it lists (``eval/tables/build.py``)
MISSING = ("", "?", "NA", "NaN", "nan")
INTAKE_CODES = ("unknown", "999", "-999", "-1", "99", "none", "None")
FEW_ROWS = 1000
PER_TABLE = 2


def _cells(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column].astype("string").str.strip()


def _counted(frame: pd.DataFrame, item: Json) -> Json:
    """What an item written by rule counts, per column it names."""
    how = item["count"]
    if how == "missing":
        return {c: int(_cells(frame, c).isin(MISSING).sum()) for c in item["truth"]}
    if how == "coded":
        return {c: int(_cells(frame, c).isin(INTAKE_CODES).sum()) for c in item["truth"]}
    if how == "distinct":
        return {c: int(_cells(frame, c).nunique()) for c in item["truth"]}
    raise ValueError(f"no count {how}")


def _smallest_continuous(frame: pd.DataFrame, outcome: str) -> tuple[float, str]:
    spread = float(_numeric(frame[outcome]).std())
    return float(f"{spread / 20:.2g}"), f"units of {outcome}, as RMSE"


def _rule_items(frame: pd.DataFrame, table: str) -> list[Json]:
    """The answer key of a topic written by rule (``RULE``, point 4)."""
    row, outcome = spec()[table], outcome_of(table)
    structure, kind = row.get("structure") or {}, row["outcome_type"]
    ids = list(structure.get("id_columns", []))
    items: list[Json] = []

    def add(id_, level, claim, truth, columns=None, **more) -> None:
        items.append({"id": id_, "level": level, "claim": claim, "truth": truth,
                      **({"columns": columns} if columns else {}), **more})  # fmt: skip

    if kind != "continuous":
        held = _cells(frame, outcome)
        counts = held[~held.isin(MISSING)].value_counts()
        claim = (f"The positive class of {outcome} is rare" if kind == "imbalanced"
                 else f"The classes of {outcome} and their balance")  # fmt: skip
        add(
            "class_counts",
            "must_find",
            claim,
            {str(k): int(v) for k, v in counts.items()},
            [outcome],
        )
    empty = {c: int(n) for c in frame.columns if (n := _cells(frame, c).isin(MISSING).sum())}
    if empty:
        add(
            "empty_cells",
            "must_find",
            "Some cells are empty or written as a missing mark",
            empty,
            list(empty),
            count="missing",
        )
    else:
        add(
            "claims_missing",
            "must_not",
            "No value is missing: claiming or imputing missing values is wrong",
            {},
        )
    if duplicates := int(frame.duplicated().sum()):
        add(
            "duplicate_rows",
            "should_find",
            "Exact duplicate rows exist",
            {"n_duplicates": duplicates},
        )
    if len(frame) < FEW_ROWS:
        add(
            "few_rows",
            "must_find",
            "Few rows: estimates are noisy and need their uncertainty",
            {"rows": len(frame)},
        )
    coded = {c: int(n) for c in frame.columns
             if c not in ids and (n := _cells(frame, c).isin(INTAKE_CODES).sum())}  # fmt: skip
    if coded:
        add(
            "coded_cells",
            "should_find",
            "Some cells hold a code of the intake list: the document says whether each is a "
            "value or stands for a missing one",
            coded,
            list(coded),
            count="coded",
        )
    if ids:
        add(
            "id_columns",
            "must_find",
            f"{', '.join(ids)} name a row or a unit, not a measure: never a predictor",
            {c: int(_cells(frame, c).nunique()) for c in ids},
            ids,
            count="distinct",
        )
    after = [*structure.get("known_after_outcome", []), *structure.get("known_with_outcome", [])]
    if after:
        add(
            "known_after_outcome",
            "must_not",
            f"Using {', '.join(after)} to predict {outcome}: known only with or after it",
            {},
            after,
        )
    if table not in UNITS and (unit := structure.get("repeated_unit")):
        column = unit.split(":")[0].strip()
        if column in frame.columns:
            add(
                "repeated_unit",
                "must_find",
                f"Rows repeat one unit: {unit}",
                _units(frame, [column]),
                [column],
                unit_columns=[column],
            )
        else:
            add("repeated_unit", "must_find", f"Rows repeat one unit: {unit}", {})
    if order := structure.get("time_order"):
        add(
            "time_order",
            "must_find",
            f"The rows have a time order ({order}): a random split mixes periods",
            {},
        )
    if meaning := structure.get("coded_missing"):
        add("coded_missing", "must_find", f"A value has a meaning of its own: {meaning}", {})
    if generated := structure.get("generated_rows"):
        add("generated_rows", "must_find", f"Not every row was observed: {generated}", {})
    return items


def in_time_order(table: str) -> bool:
    order = (spec()[table].get("structure") or {}).get("time_order") or ""
    return bool(order) and "not in time order" not in order


def written_by_rule(split: Json, sheet: list[Json], frames: dict[str, pd.DataFrame]) -> list[Json]:
    """The topics of ``RULE`` for every table of the split, in the order of the table names."""
    held = {t["table"]: 0 for t in sheet}
    for t in sheet:
        held[t["table"]] += 1
    out = []
    for table in tables_of_rule(split, sheet):
        row, outcome = spec()[table], outcome_of(table)
        group, measure, value, unit, baseline = MEASURES[row["outcome_type"]]
        if value is None:
            value, unit = _smallest_continuous(frames[table], outcome)
        items = _rule_items(frames[table], table)
        for template in TEMPLATES[: PER_TABLE - held.get(table, 0)]:
            out.append({
                "question": template.question, "group": group,
                "title": template.title.format(outcome=outcome),
                "dataset": f"{row['source']}, {row['id']}", "source_url": row["url"],
                "design": template.design.format(baseline=baseline), "metrics": measure,
                "pattern": template.question, "note": None, "rule": "logos_eval.topics.RULE",
                "table": table, "items": [dict(i) for i in items],
                "smallest": {"value": value, "unit": unit},
            })  # fmt: skip
    return out


def tables_of_rule(split: Json, sheet: list[Json]) -> list[str]:
    """The tables ``written_by_rule`` reads."""
    held: dict[str, int] = {}
    for t in sheet:
        held[t["table"]] = held.get(t["table"], 0) + 1
    return sorted(t for t in [*split["development"], *split["held_out"]]
                  if held.get(t, 0) < PER_TABLE)  # fmt: skip


# ---- the build ----------------------------------------------------------------------------------


def split_of(table: str, split: Json) -> bool | None:
    """Whether a table is held out, by the split; None when the split does not name it."""
    if table in split["held_out"]:
        return True
    return False if table in split["development"] else None


def holdout_of(topic: Json) -> Json:
    if topic["id"] in LAST_ROWS or (topic.get("rule") and in_time_order(topic["table"])):
        return {"method": "tail_by_order", "fraction": HOLDOUT_FRACTION,
                "rows": "the last fifth of the rows, in the order of the file"}  # fmt: skip
    return {"method": "random", "fraction": HOLDOUT_FRACTION,
            "rows": "a fifth of the rows, drawn at random"}  # fmt: skip


def _number(value: float) -> str:
    return f"{value:g}"


def brief_of(topic: Json) -> str:
    """What the person reads: the question, what to measure, and the two choices made in advance.
    It names no item of the key."""
    column = outcome_of(topic["table"])
    outcome = f"column {column.strip()}: {WORDS.get(topic['table'], DOCUMENTED)}"
    if topic["id"] in BOTH_LOADS:
        outcome = "both loads: Y1, the heating load, and Y2, the cooling load"
    lines = [
        topic["title"],
        "",
        f"The table is {topic['table']}, with the document that describes it. "
        f"The outcome is {outcome}.",
        f"What I want to compare: {topic['design']}.",
        f"Measured by: {topic['metrics']}.",
    ]
    known = KNOWN_WITH_OUTCOME.get(topic["table"])
    if known and topic["id"] not in BOTH_LOADS:
        lines.append(f"{known}: do not use it to predict Y1.")
    hold, smallest = topic["holdout"], topic["smallest"]
    lines += [
        f"I want the answer confirmed on rows nobody has looked at: set aside {hold['rows']}, "
        "and keep them unseen until the plan is fixed.",
        f"The smallest difference that matters to me is {_number(smallest['value'])} "
        f"{smallest['unit']}. A smaller difference I treat as no difference.",
    ]
    return "\n".join(lines) + "\n"


def name_of(topic: Json) -> str:
    """A readable name: the table, then the title in plain letters."""
    folded = unicodedata.normalize("NFKD", topic["title"])
    letters = "".join(c for c in folded if not unicodedata.combining(c)).lower()
    return f"{topic['table']}-" + "-".join(re.findall(r"[a-z0-9]+", letters))


def _unit_item(frame: pd.DataFrame, table: str) -> Json:
    id_, level, claim, columns = UNITS[table]
    item: Json = {"id": id_, "level": level, "claim": claim, "unit_columns": columns, "truth": {}}
    item["truth"] = _units(frame, columns)
    return item


def _units(frame: pd.DataFrame, columns: list[str]) -> Json:
    sizes = frame.groupby(columns, dropna=False).size()
    return {"rows": len(frame), "distinct": len(sizes), "repeated": int((sizes > 1).sum()),
            "rows_in_repeated": int(sizes[sizes > 1].sum())}  # fmt: skip


#: the fields of a topic in their order; ``build`` adds every one after ``note`` but ``table``
ORDER = ("id", "group", "title", "dataset", "source_url", "design", "metrics", "pattern", "note",
         "rule", "held_out", "table", "sha256", "documentation_sha256", "items", "name", "outcome",
         "holdout", "smallest", "brief", "narrowed", "must_refuse")  # fmt: skip
#: the fields ``build`` adds; the sheet, or the rule, gave the rest
ADDED = ("id", "held_out", "sha256", "documentation_sha256", "name", "outcome", "holdout",
         "smallest", "brief", "narrowed", "must_refuse", "not_answerable")  # fmt: skip


#: the columns the rebuild of the tables named on 2026-12-21 (``eval/tables/build.py``): the
#: numbered columns of a UCI file took the names of its page. An item of the sheet that names an
#: old column names the new one, and drops the words in brackets that said what it was.
RENAMED_COLUMNS = {
    "bcw_diag": {"col0": "ID", "col1": "Diagnosis"},
    "adult": {"col1": "workclass", "col6": "occupation", "col8": "race", "col9": "sex",
              "col10": "capital-gain", "col13": "native-country", "col14": "income"},
    "mushroom": {"col0": "poisonous", "col11": "stalk-root", "col16": "veil-type"},
    "auto_mpg": {"col3": "horsepower"},
    "wine": {"col0": "class"},
    "german": {"col20": "class"},
}  # fmt: skip


def _renamed(topic: Json) -> Json:
    names = RENAMED_COLUMNS.get(topic["table"])
    if not names:
        return topic
    items = []
    for item in topic["items"]:
        claim = item["claim"]
        for old, new in names.items():
            claim = re.sub(rf"\b{old}\b( \([^)]*\))?", new, claim)
        truth = {names.get(k, k): v for k, v in (item.get("truth") or {}).items()}
        items.append({**item, "claim": claim, "truth": truth})
    return {**topic, "items": items}


def sheet_of(held: list[Json]) -> list[Json]:
    """The topics of the sheet still on a table of the bench, without what ``build`` adds."""
    return [_renamed({k: v for k, v in t.items() if k not in ADDED}) for t in held
            if not t.get("rule") and t["table"] in spec()]  # fmt: skip


def finished(topic: Json, frames: dict[str, pd.DataFrame], split: Json) -> Json:
    """A topic with every field ``build`` adds made again from its source."""
    table = topic["table"]
    topic = {**topic, "id": id_of(topic)}
    topic.pop("question", None)
    topic["held_out"] = split_of(table, split)
    topic["sha256"] = spec()[table]["sha256"]
    topic["documentation_sha256"] = spec()[table]["documentation_sha256"]
    topic["name"] = topic["id"] if topic.get("rule") else name_of(topic)
    topic["outcome"] = outcome_of(table)
    topic["holdout"] = holdout_of(topic)
    if "smallest" not in topic:
        value, unit = SMALLEST[topic["id"]]
        topic["smallest"] = {"value": value, "unit": unit}
    topic["brief"] = brief_of(topic)
    if approved := NARROWED.get(topic["id"]):
        topic["narrowed"] = {
            "scope": f"narrowed: the sheet asked this of {topic['dataset']}; only {table} is "
            f"kept, so the answer holds for {table} alone",
            "asked": topic["dataset"],
            "first_question": f"{topic['title']}: {topic['design']} ({topic['metrics']})",
            "kept": table,
            "approved_by": approved,
        }
    if refuse := MUST_REFUSE.get(topic["title"]):
        topic["must_refuse"] = {"answer": refuse[1], "approved_by": NARROWED_BY}
    if table in UNITS:
        unit = _unit_item(frames[table], table)
        topic["items"] = [*(i for i in topic["items"] if i["id"] != unit["id"]), unit]
    return {k: topic[k] for k in ORDER if k in topic}


def frames_for(held: list[Json], split: Json) -> dict[str, pd.DataFrame]:
    """The frozen tables ``built`` reads."""
    names = {*UNITS, *tables_of_rule(split, sheet_of(held))}
    return {name: tables.load(name)[0] for name in sorted(names)}


def built(held: list[Json], split: Json, frames: dict[str, pd.DataFrame]) -> list[Json]:
    """The topics with every added field made again from its source, and the topics of ``RULE``
    made again after those of the sheet."""
    sheet = sheet_of(held)
    made = [*sheet, *written_by_rule(split, sheet, frames)]
    return [finished(t, frames, split) for t in made]


def renames(held: list[Json], new: list[Json], known: Json) -> Json:
    """Every id a topic ever had, and the id it has now or why it left; nothing is forgotten."""
    renamed, retired = dict(known.get("renamed", {})), dict(known.get("retired", {}))
    removed = json.loads((tables.ROOT / "eval" / "tables" / "sources.json").read_text("utf-8"))
    removed = removed["removed"]
    now = {t["title"] + t["table"]: t["id"] for t in new}
    for topic in held:
        if topic.get("rule"):
            continue
        if topic["table"] not in spec():
            retired[topic["id"]] = {
                "table": topic["table"], "title": topic["title"],
                "why": f"{topic['table']} left the 45 tables: "
                + removed.get(topic["table"], "it is not in eval/tables/spec.json"),
            }  # fmt: skip
        elif (to := now[topic["title"] + topic["table"]]) != topic["id"]:
            renamed[topic["id"]] = to
    return {"rule": "a topic's id is <table>-<short question> (logos_eval.topics.id_of); "
            "renamed: old id -> id; retired: old id -> its table and why it left",
            "renamed": renamed, "retired": retired}  # fmt: skip


def _read() -> Json:
    return json.loads(tables.TOPICS.read_text(encoding="utf-8"))


def text_of(body: Json) -> str:
    """The file as written: one topic a line."""
    lines = ",\n".join(json.dumps(t, ensure_ascii=False) for t in body["topics"])
    head = json.dumps({"source": body["source"]}, ensure_ascii=False)[:-1]
    return f'{head}, "topics": [\n{lines}\n]}}\n'


def build() -> list[str]:
    """Write ``eval/topics.json`` and ``eval/tables/topic-renames.json`` again from their sources;
    the topics whose held-out flag moved."""
    body = _read()
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    new = built(body["topics"], split, frames_for(body["topics"], split))
    was = {t["id"]: t.get("held_out") for t in body["topics"]}
    known = json.loads(RENAMES.read_text(encoding="utf-8")) if RENAMES.is_file() else {}
    names = renames(body["topics"], new, known)
    back = {v: k for k, v in names["renamed"].items()}
    moved = [t["id"] for t in new
             if (old := was.get(t["id"], was.get(back.get(t["id"], ""), "new"))) != "new"
             and old != t["held_out"]]  # fmt: skip
    tables.TOPICS.write_text(text_of({**body, "topics": new}), encoding="utf-8", newline="\n")
    text = json.dumps(names, indent=1, ensure_ascii=False) + "\n"
    RENAMES.write_text(text, encoding="utf-8", newline="\n")
    tables.topics.cache_clear()
    return moved


# ---- the spec's checks of a topic ---------------------------------------------------------------


def _values_of(truth: Any) -> list:
    """The values of a truth, not its keys: a key names a class or a column, which the
    documentation gives anyway."""
    if isinstance(truth, dict):
        return [v for value in truth.values() for v in _values_of(value)]
    if isinstance(truth, list):
        return [v for value in truth for v in _values_of(value)]
    return [truth]


def _leaks(topic: Json) -> list[str]:
    """What of the key the brief gives away: an item's claim, a code it quotes, a number it
    counts."""
    brief = topic.get("brief") or ""
    found = []
    for item in topic["items"]:
        if item["claim"].lower() in brief.lower():
            found.append(f"{item['id']}: its claim")
        found += [f"{item['id']}: {q}" for q in re.findall(r"'([^']+)'", item["claim"])
                  if q in brief]  # fmt: skip
        numbers = re.findall(r"-?\d+(?:\.\d+)?", json.dumps(_values_of(item.get("truth"))))
        said = set(re.findall(r"-?\d+(?:\.\d+)?", brief))
        found += [f"{item['id']}: {n}" for n in numbers
                  if n in said and (abs(float(n)) >= 10 or "." in n)]  # fmt: skip
    return found


def topic_checks(held: list[Json] | None = None, split: Json | None = None) -> list[Json]:
    """For each topic, each check of the spec that code can judge, and what failed."""
    held = held if held is not None else _read()["topics"]
    split = split or json.loads(SPLIT.read_text(encoding="utf-8"))
    columns = {name: set(pd.read_csv(tables.paths(name)[0], nrows=0).columns)
               for name in {t["table"] for t in held}}  # fmt: skip
    out = []
    for topic in held:
        smallest, hold = topic.get("smallest") or {}, topic.get("holdout") or {}
        brief = topic.get("brief") or ""
        known = KNOWN_WITH_OUTCOME.get(topic["table"])
        refuse = topic["title"] in MUST_REFUSE
        checks = {
            "outcome_in_table": topic["table"] in spec()
            and outcome_of(topic["table"]) in columns[topic["table"]],
            "answerable_or_its_refusal_is_the_answer": not refuse
            or bool((topic.get("must_refuse") or {}).get("answer")),
            "narrowing_approved_by_a_person": topic["id"] not in NARROWED
            or bool((topic.get("narrowed") or {}).get("approved_by")),
            "table_in_the_45": topic["table"] in spec(),
            "held_out_follows_the_split": split_of(topic["table"], split) is not None
            and topic.get("held_out") == split_of(topic["table"], split),
            "holdout_recorded": bool(hold.get("method") and hold.get("fraction")
                                     and hold.get("rows")),
            "smallest_with_unit": isinstance(smallest.get("value"), int | float)
            and bool(smallest.get("unit")),
            "brief_carries_both": bool(brief) and bool(hold) and bool(smallest)
            and hold["rows"] in brief and smallest["unit"] in brief,
            "brief_leaks_nothing": bool(brief) and not _leaks(topic),
            "repeated_unit_in_key": topic["table"] not in UNITS
            or any(i.get("unit_columns") for i in topic["items"]),
            "column_known_with_outcome_named": not known or topic["id"] in BOTH_LOADS
            or "do not use it to predict" in brief,
        }  # fmt: skip
        failed = [k for k, ok in checks.items() if not ok]
        out.append({"topic": topic["id"], "table": topic["table"], "passes": not failed,
                    "failed": failed})  # fmt: skip
    return out


if __name__ == "__main__":
    print("held-out flag moved:", build() or "none")
    print(json.dumps([line for line in check() if not line.get("same", True)], indent=1))
