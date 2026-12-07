"""The locked modelling procedure of section 5 of the preregistration. No arm can change it.

An arm submits a recipe: Python source that defines ``fit(train) -> state`` and
``transform(frame, state) -> frame``. ``train`` holds the outcome; ``frame`` never does. Both are
``pandas.read_csv`` of the files with its defaults, and the output must keep ``_row``. The
harness, not the arm:

1. fits the recipe inside each of 5 CV folds of the arm's part (or once on the whole part, for the
   leakage measure), with the arm's declared split (``random``, ``group:<col>``, ``order:<col>``);
2. drops the columns the arm declares forbidden, the outcome and ``_row``;
3. fits two fixed models, each behind the same imputation, scaling and one-hot step: logistic or
   linear regression, and ``HistGradientBoosting``, seed fixed;
4. fits on the whole part and scores the held-out rows. A held-out row the recipe drops is
   predicted with the majority class (its rate) or the mean, and counted. A recipe that fails on
   the held-out rows gets that prediction for every row.

Scores: AUC, or minus RMSE over the standard deviation of the outcome. The arm's score is the mean
of the two models. Optimism gap = CV score - held-out score.

``python -I -m logos_eval.value_bench.locked job.json`` runs one job in a clean process: it loads
the data, then refuses every read under the sealed folder before the recipe runs."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FOLDS = 5
SEED = 20261208
ROW = "_row"
#: reads the guard refused, kept even when the recipe catches the error
CAUGHT: list[str] = []


def guard(sealed: Path) -> None:
    """From now on, refuse any open, listing or link of a path under ``sealed``."""
    root = os.path.normcase(os.path.abspath(sealed))
    events = {"open", "os.listdir", "os.scandir", "os.symlink", "os.link", "shutil.copyfile"}

    def hook(event: str, args: tuple) -> None:
        if event not in events or not args or isinstance(args[0], int) or args[0] is None:
            return
        try:
            full = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        except (TypeError, ValueError):
            return
        if full == root or full.startswith(root + os.sep):
            CAUGHT.append(os.fsdecode(args[0]))
            raise PermissionError(f"the held-out part and the answers are sealed: {args[0]}")

    sys.addaudithook(hook)


def load_recipe(source: str) -> tuple[Any, Any]:
    space: dict[str, Any] = {"__name__": "recipe"}
    exec(compile(source, "<recipe>", "exec"), space)  # noqa: S102 - the arm's own recipe
    return space["fit"], space["transform"]


def splitter(cv: str, frame: pd.DataFrame, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    kind, _, column = (cv or "random").partition(":")
    if kind == "group" and column in frame:
        return list(GroupKFold(FOLDS).split(frame, groups=frame[column].astype(str)))
    if kind == "order" and column in frame:
        order = np.argsort(frame[column].to_numpy(), kind="stable")
        return [(order[a], order[b]) for a, b in TimeSeriesSplit(FOLDS).split(order)]
    return list(KFold(FOLDS, shuffle=True, random_state=seed).split(frame))


def models(task: str, numeric: list[str], other: list[str], seed: int) -> list[Pipeline]:
    shape = ColumnTransformer(
        [
            ("number", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            (
                "text",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                other,
            ),
        ]
    )
    if task == "classification":
        last = [
            LogisticRegression(max_iter=2000),
            HistGradientBoostingClassifier(random_state=seed),
        ]
    else:
        last = [LinearRegression(), HistGradientBoostingRegressor(random_state=seed)]
    from sklearn.base import clone

    return [Pipeline([("shape", clone(shape)), ("model", m)]) for m in last]


def score(task: str, truth: np.ndarray, predicted: np.ndarray) -> float:
    if task == "classification":
        return float(roc_auc_score(truth, predicted))
    spread = float(np.std(truth)) or 1.0
    return -float(np.sqrt(np.mean((truth - predicted) ** 2))) / spread


def apply(transform: Any, state: Any, frame: pd.DataFrame, outcome: str) -> pd.DataFrame:
    out = transform(frame.drop(columns=[outcome], errors="ignore").copy(), state)
    if not isinstance(out, pd.DataFrame) or ROW not in out:
        raise ValueError("transform must return a DataFrame that keeps _row")
    return out.drop_duplicates(ROW).set_index(ROW, drop=False)


def fit_and_score(
    task: str,
    outcome: str,
    transform: Any,
    state: Any,
    train: pd.DataFrame,
    target: pd.DataFrame,
    drop: list[str],
    seed: int,
) -> dict[str, Any]:
    """Fit the two models on the prepared ``train`` and score them on ``target``'s rows."""
    truth = target[outcome].to_numpy()
    constant = float(train[outcome].mean())
    prepared = apply(transform, state, train, outcome)
    y = train.set_index(ROW)[outcome].reindex(prepared.index)
    keep = y.notna()
    prepared, y = prepared[keep], y[keep]
    columns = [c for c in prepared.columns if c not in {ROW, outcome, *drop}]
    try:
        scored = apply(transform, state, target, outcome)
        failed = None
    except Exception as error:  # noqa: BLE001 - a broken recipe is a result, not a crash
        scored, failed = pd.DataFrame(columns=[ROW]).set_index(ROW, drop=False), repr(error)
    present = target[ROW].isin(scored.index).to_numpy()
    numeric = [c for c in columns if pd.api.types.is_numeric_dtype(prepared[c])]
    other = [c for c in columns if c not in numeric]

    def shaped(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.reindex(columns=columns)
        for c in numeric:
            frame[c] = pd.to_numeric(frame[c], errors="coerce")
        for c in other:
            frame[c] = frame[c].astype(str)
        return frame

    by_model = []
    for model in models(task, numeric, other, seed):
        predicted = np.full(len(target), constant)
        if columns and present.any():
            model.fit(shaped(prepared), y.to_numpy())
            rows = shaped(scored.loc[target[ROW][present]])
            if task == "classification":
                predicted[present] = model.predict_proba(rows)[:, 1]
            else:
                predicted[present] = model.predict(rows)
        by_model.append(score(task, truth, predicted))
    return {
        "score": float(np.mean(by_model)),
        "by_model": by_model,
        "rows": len(target),
        "dropped_rows": int((~present).sum()),
        "failed": failed,
    }


def evaluate(
    source: str,
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    task: str,
    outcome: str,
    drop: list[str] | None = None,
    cv: str = "random",
    seed: int = SEED,
    out: Path | None = None,
) -> dict[str, Any]:
    """CV inside the folds, CV with the recipe fitted once on the whole part (the leakage measure),
    and the held-out score. Writes the prepared tables to ``out`` when given."""
    drop = list(drop or [])
    started = time.perf_counter()
    result: dict[str, Any] = {"failed": []}
    try:
        fit, transform = load_recipe(source)
        whole = fit(train.copy())
    except Exception as error:  # noqa: BLE001
        result["failed"].append(f"recipe: {error!r}")
        fit, transform, whole = _identity_fit, _identity_transform, None
    folds = splitter(cv, train, seed)
    for scope in ("fold", "all"):
        scores = []
        for kept, held in folds:
            part, rest = train.iloc[kept], train.iloc[held]
            try:
                state = whole if scope == "all" else fit(part.copy())
                scores.append(
                    fit_and_score(task, outcome, transform, state, part, rest, drop, seed)["score"]
                )
            except Exception as error:  # noqa: BLE001
                result["failed"].append(f"cv {scope}: {error!r}")
                scores.append(_constant_score(task, rest[outcome].to_numpy(), part[outcome]))
        result[f"cv_{scope}"] = float(np.mean(scores))
    try:
        held = fit_and_score(task, outcome, transform, whole, train, holdout, drop, seed)
    except Exception as error:  # noqa: BLE001
        result["failed"].append(f"holdout: {error!r}")
        constant = _constant_score(task, holdout[outcome].to_numpy(), train[outcome])
        held = {"score": constant, "rows": len(holdout), "dropped_rows": len(holdout)}
    if held.get("failed"):
        result["failed"].append(f"holdout transform: {held['failed']}")
    result.update(
        cv_score=result["cv_fold"],
        holdout_score=held["score"],
        gap=result["cv_fold"] - held["score"],
        leakage=result["cv_all"] - result["cv_fold"],
        holdout_rows=held["rows"],
        holdout_dropped_rows=held["dropped_rows"],
    )
    result.update(_tables(transform, whole, train, holdout, outcome, drop, out))
    result["caught"] = list(CAUGHT)
    result["seconds"] = round(time.perf_counter() - started, 3)
    return result


def _identity_fit(train: pd.DataFrame) -> None:
    return None


def _identity_transform(frame: pd.DataFrame, state: Any) -> pd.DataFrame:
    return frame


def _constant_score(task: str, truth: np.ndarray, train_outcome: pd.Series) -> float:
    return score(task, truth, np.full(len(truth), float(train_outcome.mean())))


def _tables(transform, state, train, holdout, outcome, drop, out) -> dict[str, Any]:
    """The prepared tables, their hash and their columns, for the scores that read them."""
    found: dict[str, Any] = {}
    for name, frame in (("train", train), ("holdout", holdout)):
        try:
            prepared = apply(transform, state, frame, outcome).reset_index(drop=True)
        except Exception:  # noqa: BLE001 - already counted as a failure
            prepared = pd.DataFrame({ROW: []})
        text = prepared.to_csv(index=False, lineterminator="\n").encode("utf-8")
        found[f"{name}_sha256"] = hashlib.sha256(text).hexdigest()
        if name == "train":
            found["columns"] = [str(c) for c in prepared.columns]
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            (out / f"prepared_{name}.csv").write_bytes(text)
    original = set(train.columns)
    found["new_columns"] = [c for c in found["columns"] if c not in original]
    found["removed_columns"] = sorted(
        (original - set(found["columns"]) - {outcome}) | (set(drop) & original)
    )
    return found


def main(argv: list[str]) -> int:
    job = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    train = pd.read_csv(job["train"])
    holdout = pd.read_csv(job["holdout"])
    source = Path(job["recipe"]).read_text(encoding="utf-8")
    guard(Path(job["sealed"]))
    if job.get("tables_only"):  # the rerun of reproducibility: the prepared tables only
        try:
            fit, transform = load_recipe(source)
            state = fit(train.copy())
        except Exception:  # noqa: BLE001 - as in evaluate: a broken recipe prepares nothing
            transform, state = _identity_transform, None
        out = Path(job["out"])
        result = _tables(
            transform, state, train, holdout, job["outcome"], job.get("drop") or [], out
        )
        (out / "locked.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 0
    result = evaluate(
        source,
        train,
        holdout,
        job["task"],
        job["outcome"],
        job.get("drop"),
        job.get("cv", "random"),
        job.get("seed", SEED),
        Path(job["out"]),
    )
    Path(job["out"], "locked.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
