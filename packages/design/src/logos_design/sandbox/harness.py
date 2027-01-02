"""The platform's harness of a run (the dry run, and Execution's runs).

Platform code the run function cannot change: the platform sends this file, checks its hash and
reads only what it writes. It reads the plan and the rows, makes the splits the Protocol names,
builds each configuration with the run function, checks that it comes unfitted, records what it
built, fits it on the training fold alone and writes its predictions (or cluster labels); the
platform's scorer (score.py, another process) turns them into metrics, so the run function never
runs where the scoring runs. A method of the platform (a comparison of groups, a
description) is computed here by platform code, with no run function.

Nothing it prints or writes to facts.json is a row or a cell: counts, names, times, booleans.
Run from the folder that holds plan.json, table.parquet and runfn.py:  python3 harness.py
"""

import contextlib
import json
import operator
import os
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd

with open("plan.json") as _handle:
    PLAN = json.load(_handle)
TABLE = pd.read_parquet("table.parquet").reset_index(drop=True)
os.remove("table.parquet")  # the run function never finds the table on disk
WATCH = (
    "random_state",
    "class_weight",
    "n_iter",
    "k_neighbors",
    "n_clusters",
    "n_components",
    "strategy",
    "handle_unknown",
    "scoring",
    "n_splits",
    "shuffle",
)


def _plain(value):
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return type(value).__name__


def describe(est, path="root"):
    """What an estimator is made of: each part's class and the parameters the check reads."""
    out = []
    try:
        params = est.get_params(deep=False)
    except Exception:  # noqa: BLE001 - not an estimator: its class is enough
        params = {}
    seen = {k: _plain(v) for k, v in params.items() if k in WATCH}
    cv = params.get("cv")
    if cv is not None and not isinstance(cv, int):
        seen["cv"] = type(cv).__name__
        for key in ("n_splits", "shuffle", "random_state"):
            if hasattr(cv, key):
                seen[f"cv.{key}"] = _plain(getattr(cv, key))
    if "param_distributions" in params:
        seen["searched"] = sorted(params["param_distributions"])
    out.append({"path": path, "class": type(est).__name__, "params": seen})
    for name, step in getattr(est, "steps", []) or []:
        out += describe(step, f"{path}/{name}")
    for item in getattr(est, "transformers", []) or []:
        name, part = item[0], item[1]
        if not isinstance(part, str):
            out += describe(part, f"{path}/{name}")
    inner = params.get("estimator")
    if inner is not None and not isinstance(inner, str):
        out += describe(inner, f"{path}/estimator")
    return out


def fitted(est):
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    try:
        check_is_fitted(est)
        return True
    except NotFittedError:
        return False
    except Exception:  # noqa: BLE001 - a class sklearn cannot judge: see its fitted attributes
        return any(k.endswith("_") and not k.startswith("_") for k in vars(est))


def where(error):
    """The line of the run function the error came from, never its message (it may quote a
    cell)."""
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        if frame.filename.endswith("runfn.py"):
            return {"line": frame.lineno, "code": (frame.line or "")[:160]}
    return None


# ---- the rows --------------------------------------------------------------------------------


def is_class(column, named):
    """The cells that hold the class ``named``, as the number or the day it writes, or as text
    without its edge spaces; a blank cell holds none."""
    if column.dtype == object:  # yes and no beside a blank are stored as neither
        column = column.convert_dtypes()
    if pd.api.types.is_numeric_dtype(column):
        try:
            return (column == pd.to_numeric(named)).fillna(False).to_numpy(dtype=bool)
        except (TypeError, ValueError):
            pass
    elif pd.api.types.is_datetime64_any_dtype(column):  # a day, however it is written
        return (column == str(named)).to_numpy(dtype=bool)
    same = column.astype(str).str.strip() == str(named).strip()
    return (same & column.notna()).to_numpy(dtype=bool)


def outcome_values():
    outcome = PLAN.get("outcome")
    if not outcome:
        return None
    raw = TABLE[outcome]
    if PLAN["kind"] == "binary":
        positive = pd.Series(is_class(raw, PLAN["positive_class"]).astype(float), raw.index)
        return positive.where(raw.notna(), np.nan).to_numpy(dtype=float)
    return pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float)


def order_key():
    by = PLAN.get("time_by") or []
    if not by:
        # the data stage may say the rows are in order with no column that names it: then the
        # row order is the order, and a rolling split follows it; on the sealed part the
        # development rows come first, so their positions are that order too
        ordered = PLAN["scheme"].startswith("rolling") or PLAN["scheme"] == "sealed_part"
        return pd.Series(np.arange(len(TABLE)), index=TABLE.index) if ordered else None
    key = TABLE[by[0]]
    if pd.api.types.is_numeric_dtype(key) or pd.api.types.is_datetime64_any_dtype(key):
        return key
    return pd.to_datetime(key, errors="coerce")


OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def keeps(table, filters):
    """The rows every filter of a plan keeps. A blank cell satisfies none but ``is_missing``, not
    ``!=`` or ``not_in`` either; a value is a class (``is_class``) and a size may be text."""
    keep = np.ones(len(table), dtype=bool)
    for f in filters:
        column, value = table[f.column], f.value
        keep &= (column.isna() if f.op == "is_missing" else column.notna()).to_numpy()
        if f.op in ("==", "!=", "in", "not_in"):
            asked = value if f.op in ("in", "not_in") else [value]
            held = np.zeros(len(table), dtype=bool)
            for named in asked:
                held |= named is not None and is_class(column, named)
            keep &= held == (f.op in ("==", "in"))
        elif f.op in OPS:
            size = pd.to_numeric(column, errors="coerce")
            keep &= OPS[f.op](size, float(value)).fillna(False).to_numpy(dtype=bool)
    return keep


def together(table, by):
    """Which rows depend on each other, as a code for each row: those that share a value of any
    column of ``by``, or are joined through others that do. Where one unit holds another (patients
    in wards) that is the one that holds; a blank id is shared with no row."""
    group = np.arange(len(table))
    codes = [pd.factorize(table[c])[0] for c in by]
    while True:
        before = group
        for code in codes:
            known = code >= 0
            if known.any():
                least = np.full(code.max() + 1, len(table))
                np.minimum.at(least, code[known], group[known])
                group = np.where(known, np.minimum(group, least[code]), group)
        group = group[group]  # a row follows the row it was joined to
        if (group == before).all():
            return pd.factorize(group)[0]


def ids(table, by):
    """The columns ``by`` as names of units: a text is read without its edge spaces, so ``12`` and
    ``12 `` are one unit, and an empty text is a blank, which names none."""
    out = {}
    for c in by:
        cells = table[c]
        if pd.api.types.is_string_dtype(cells) or cells.dtype == object:
            text = cells.astype("string").str.strip()
            cells = text.where(text != "")
        out[c] = cells
    return pd.DataFrame(out, index=table.index)


def unit_columns(table, by, as_one):
    """The columns that name the units: ``by`` of ``table`` or, where those name one unit
    together (``as_one``), one column that holds it, blank where any of them is."""
    table = ids(table, by)
    if not as_one or len(by) < 2:
        return table
    codes = table.groupby(by, sort=False).ngroup().astype("float64")
    known = table[by].notna().all(axis=1)
    return pd.DataFrame({" with ".join(by): codes.where(known)}, index=table.index)


def unit_codes(table, by):
    """The independent units of the rows, as ``{name: a code for each row}``. One entry when the
    units lie inside each other: the one that holds the others. Else one for each column, for the
    rows depend on each other through every one of them. A row with a blank id is its own unit."""
    joined = together(table, by)
    for c in by:
        named = pd.DataFrame({"unit": joined, "id": pd.factorize(table[c])[0]})
        if named[named["id"] >= 0].groupby("unit")["id"].nunique().max() == 1:
            return {c: joined}
    alone = np.arange(len(table)) + len(table)
    codes = {c: pd.factorize(table[c])[0] for c in by}
    return {c: np.where(code < 0, alone, code) for c, code in codes.items()}


def main_unit(codes):
    """The one unit a split keeps whole and a count names: of several, the one with the fewest."""
    return min(codes, key=lambda c: len(np.unique(codes[c])))


def unit_key():
    """The one unit a split keeps whole, as a code for each row."""
    if not PLAN.get("group_by"):
        return None
    table = unit_columns(TABLE, PLAN["group_by"], PLAN.get("group_together"))
    codes, joined = unit_codes(table, list(table)), together(table, list(table))
    # units that cross (pupils who changed school) are kept whole together while that leaves parts
    if len(codes) > 1 and np.bincount(joined).max() <= len(TABLE) / int(PLAN.get("folds") or 2):
        return pd.Series(joined, index=TABLE.index)
    return pd.Series(codes[main_unit(codes)], index=TABLE.index)


def survey():
    """How the rows were drawn: the weight of each (one for all when there is none), and its
    stratum. None: the data say nothing of it."""
    drawn = PLAN.get("survey")
    if not drawn:
        return None
    weight = np.ones(len(TABLE))
    if drawn.get("weight"):
        weight = pd.to_numeric(TABLE[drawn["weight"]], errors="coerce")
        weight = weight.to_numpy(dtype=float, na_value=np.nan)
    strata = drawn.get("strata") or []
    stratum = np.zeros(len(TABLE), dtype=int)
    if strata:
        stratum = TABLE.groupby(strata, dropna=False, sort=False).ngroup().to_numpy()
    return {"weight": weight, "stratum": stratum}


def repeated_units(keep, facts):
    """The units more than one row stands for, by name: the units the data named, and the clusters
    the rows were drawn in (numbered within their stratum). ``facts`` is told what a reader needs:
    units that cross, and rows with no id."""
    by, drawn = list(PLAN.get("group_by") or []), PLAN.get("survey") or {}
    table = unit_columns(TABLE, by, PLAN.get("group_together")).copy()
    if clusters := drawn.get("clusters"):
        inside = [*(drawn.get("strata") or []), *clusters]
        number = TABLE.groupby(inside, dropna=False, sort=False).ngroup().astype("float64")
        table["cluster " + ", ".join(clusters)] = number.where(TABLE[clusters].notna().all(axis=1))
    if table.shape[1] == 0:
        return None
    codes = unit_codes(table, list(table.columns))
    codes = {c: code for c, code in codes.items() if len(np.unique(code)) < len(code)}
    if not codes:
        return None
    told = []
    if len(codes) > 1:
        kept = f"is over {main_unit(codes)} alone" if drawn else "keeps what depends on each"
        told.append(
            f"The rows repeat {' and '.join(codes)}, and neither lies inside the other: the "
            f"interval {kept}."
        )
    if blank := int((table.isna().any(axis=1).to_numpy() & keep).sum()):
        told.append(
            f"{blank:,} rows have a blank in {', '.join(table)}: a blank id joins no rows, so "
            "rows of one unit among them would count as independent."
        )
    if told:
        facts["units_note"] = " ".join(told)
    return codes


def own_series():
    """The series each row of a forecast belongs to, as a code: one for all when no unit is named;
    a row with a blank id is alone."""
    by = PLAN.get("group_by") or []
    if not by:
        return np.zeros(len(TABLE), dtype=int)
    named = TABLE[by].notna().all(axis=1)
    return np.where(named, TABLE.groupby(by, sort=False).ngroup(), -1 - np.arange(len(TABLE)))


def features():
    frame = TABLE[PLAN["features"]].copy()
    if PLAN["question_type"] == "forecast":
        outcome = pd.to_numeric(TABLE[PLAN["outcome"]], errors="coerce")
        key = order_key()
        ordered = np.argsort(key.to_numpy(), kind="stable") if key is not None else None
        series = outcome if ordered is None else outcome.iloc[ordered]
        units = own_series()
        for lag in range(1, int(PLAN["forecast_lags"]) + 1):
            back = lag + int(PLAN.get("horizon") or 1) - 1  # known when the forecast is made
            grouped = units if ordered is None else units[ordered]
            shifted = series.groupby(grouped).shift(back)
            frame[f"lag_{lag}"] = shifted.reindex(frame.index)
    for column in frame.columns:
        if frame[column].dtype == object or str(frame[column].dtype).startswith("string"):
            frame[column] = frame[column].astype(object).where(frame[column].notna(), np.nan)
    return frame


# ---- the splits the Protocol names --------------------------------------------------------------


def known(train, test):
    """The training rows, in time order where there is one (the folds a model is tuned on follow
    the order they are given in), whose outcome is known when the first forecast is made,
    ``horizon`` steps ahead: not the last ``horizon - 1`` of a series that goes on in the test
    rows."""
    if (key := order_key()) is not None:
        train = train[np.argsort(key.to_numpy()[train], kind="stable")]
    late = int(PLAN.get("horizon") or 1) - 1
    if not late:
        return train
    of = own_series()
    left = pd.Series(train).groupby(of[train]).cumcount(ascending=False).to_numpy()
    return train[~((left < late) & np.isin(of[train], of[test]))]


def splits(y):
    """(repeat, fold, seed, train positions, test positions) of the scheme, in order."""
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

    scheme = PLAN["scheme"]
    n = len(TABLE)
    base = int(PLAN["seed_base"])
    out = []
    if scheme == "repeated_kfold":
        for r in range(int(PLAN.get("repeats") or 1)):
            seed = base + r
            if PLAN["kind"] == "binary":
                kf = StratifiedKFold(int(PLAN["folds"]), shuffle=True, random_state=seed)
                parts = kf.split(np.zeros(n), np.nan_to_num(y, nan=-1))
            else:
                kf = KFold(int(PLAN["folds"]), shuffle=True, random_state=seed)
                parts = kf.split(np.zeros(n))
            for f, (train, test) in enumerate(parts):
                out.append((r, f, seed, train, test))
    elif scheme == "group_kfold":
        units = unit_key()
        for f, (train, test) in enumerate(
            GroupKFold(int(PLAN["folds"])).split(np.zeros(n), groups=units)
        ):
            out.append((0, f, base, train, test))
    elif scheme in ("rolling_origin", "rolling_origin_grouped"):
        key = order_key()
        origins = int(PLAN.get("origins") or 5)
        if scheme == "rolling_origin":
            order = np.argsort(key.to_numpy(), kind="stable")
            # rows of one time stay on one side: each cut moves to the nearest change of time
            changes = np.r_[np.unique(key.to_numpy()[order], return_index=True)[1], n]
            even = np.cumsum([len(b) for b in np.array_split(order, origins + 1)])[:-1]
            cuts = np.unique([changes[np.abs(changes - at).argmin()] for at in even])
            cuts = [int(at) for at in cuts if 0 < at < n]
            for f, (at, end) in enumerate(zip(cuts, [*cuts[1:], n], strict=True)):
                out.append((0, f, base, order[:at], order[at:end]))
        else:
            units = unit_key()
            first = pd.Series(key.to_numpy()).groupby(units.to_numpy()).min().sort_values()
            blocks = np.array_split(first.index.to_numpy(), origins + 1)
            order = key.to_numpy()
            for f in range(1, origins + 1):
                before = set(np.concatenate(blocks[:f]))
                now = set(blocks[f])
                test = np.flatnonzero(units.isin(now).to_numpy())
                # forward chaining: a unit seen earlier trains only on its rows before the first
                # scoring row, so no row after the origin is learned from (L3.1) and no unit is on
                # both sides (L3.2)
                cut = np.nanmin(order[test]) if len(test) else np.inf
                train = np.flatnonzero(units.isin(before).to_numpy() & (order < cut))
                out.append((0, f - 1, base, train, test))
    elif scheme == "sealed_part":
        # Execution's confirmation: the models learn on every development row (the first
        # ``train_rows`` of the table) and are scored once on the sealed rows after them
        cut = int(PLAN["train_rows"])
        out.append((0, 0, base, np.arange(cut), np.arange(cut, n)))
    elif scheme == "bootstrap_stability":
        rng = np.random.default_rng(base)
        for r in range(int(PLAN.get("resamples") or 1)):
            a = rng.integers(0, n, size=n)
            b = rng.integers(0, n, size=n)
            out.append((r, 0, base + r, a, b))
    else:
        raise ValueError(f"no splits for scheme {scheme}")
    limit = PLAN.get("limit_splits")
    return [(*at, known(train, test), test) for *at, train, test in out[: limit or None]]


def leakage_facts(train, test, hashes):
    """What the leakage checklist reads of one split: counts and booleans."""
    facts = {
        "train": int(len(train)),
        "test": int(len(test)),
        "overlap": int(len(np.intersect1d(train, test))),
    }
    facts["test_rows_copying_train"] = int(np.isin(hashes[test], hashes[train]).sum())
    key = order_key()
    if key is not None:
        values = key.to_numpy()
        try:
            facts["train_before_test"] = bool(np.nanmax(values[train]) <= np.nanmin(values[test]))
        except TypeError:
            facts["train_before_test"] = None
    units = unit_key()
    if units is not None:
        u = units.to_numpy()
        facts["units_on_both_sides"] = int(len(np.intersect1d(u[train], u[test])))
        held = unit_columns(TABLE, PLAN["group_by"], PLAN.get("group_together"))
        codes = unit_codes(held, list(held))
        if len(codes) > 1:  # units that cross: which of them the split could not keep whole
            facts["units_apart"] = [c for c, code in codes.items()
                                    if len(np.intersect1d(code[train], code[test]))]  # fmt: skip
    return facts


# ---- a configuration built by the run function -----------------------------------------------


def predicted(est, X):
    if PLAN["kind"] == "binary":
        proba = est.predict_proba(X)
        classes = list(getattr(est, "classes_", [0, 1]))
        return proba[:, classes.index(1)]
    return np.asarray(est.predict(X), dtype=float)


def own_pipeline(runfn, config, estimator, seed):
    """Verify declared factories and their actual place in the unfitted pipeline."""
    from joblib import hash as parameter_hash
    from sklearn.pipeline import Pipeline

    ids = [x[4:] for x in (config["model"], *config["steps"]) if x.startswith("own:")]
    checks = {}
    root = estimator.estimator if hasattr(estimator, "cv") else estimator
    for ident in ids:
        issues = checks[ident] = []
        factory = getattr(runfn, "OWN", {}).get(ident)
        if not callable(factory):
            issues.append("no factory in OWN")
            continue
        generated = factory(seed)
        if fitted(generated):
            issues.append("the factory came fitted at build")
        params = generated.get_params(deep=True)
        if parameter_hash(params) != parameter_hash(factory(seed).get_params(deep=True)):
            issues.append("unstable parameters when built twice with the same seed")
        alternate = factory(seed + 1).get_params(deep=True)
        seeded = [key for key in params if key.split("__")[-1] == "random_state"]
        if any(params[key] != seed or alternate.get(key) != seed + 1 for key in seeded):
            issues.append("the factory did not propagate the supplied random seed")
        if not isinstance(root, Pipeline):
            issues.append("the method is not in the fold Pipeline")
            continue
        is_model = config["model"] == "own:" + ident
        part = root.steps[-1][1] if is_model else root.named_steps.get("own_" + ident)
        if type(part).__name__ == "InFoldSMOTE":
            part = part.estimator
        if type(part) is not type(generated) or (
            parameter_hash(part.get_params(deep=True)) != parameter_hash(params)
        ):
            issues.append("the fold Pipeline does not contain the declared factory's estimator")
        elif fitted(part):
            issues.append("the actual fold step was already fitted")
    return checks


def constant_floor(y, every):
    """What any model of the run must beat: on each split, the mean of the outcome of the
    training rows (the share of positives of a binary outcome) predicted for every scoring row.
    Platform code writes it for every design, whatever configurations the plan names, and the
    scorer scores it beside them; it reads no column and is no configuration of the plan."""
    if PLAN["question_type"] == "cluster":
        return
    rows = []
    for repeat, fold, _seed, train, test in every:
        known = y[train][~np.isnan(y[train])]
        test = test[~np.isnan(y[test])]
        if not len(known) or not len(test):
            continue
        rows.append(
            pd.DataFrame(
                {"row": test, "repeat": repeat, "fold": fold, "value": float(known.mean())}
            )
        )
    if rows:
        pd.concat(rows, ignore_index=True).to_parquet("floor.parquet")


def chosen(est):
    """The hyperparameters a fitted search chose (``best_params_``), on the estimator or a step
    of its pipeline, by their own names; None when nothing was searched. Settings, never data."""
    for part in [est, *[step for _, step in getattr(est, "steps", [])]]:
        found = getattr(part, "best_params_", None)
        if isinstance(found, dict):
            return {str(k).split("__")[-1]: _plain(v) for k, v in found.items()}
    return None


def _fit(estimator, X, y, units):
    if units is not None and hasattr(estimator, "cv"):
        estimator.fit(X, y, groups=units)
    else:
        estimator.fit(X, y)


def run_models(y, frame, out):
    import importlib.util

    spec = importlib.util.spec_from_file_location("runfn", "runfn.py")
    runfn = importlib.util.module_from_spec(spec)
    started = time.perf_counter()
    try:
        spec.loader.exec_module(runfn)
    except Exception as error:  # noqa: BLE001 - the function cannot even load
        out["load_error"] = {"error": type(error).__name__, "where": where(error)}
        return
    out["load_seconds"] = round(time.perf_counter() - started, 4)
    units = unit_key()
    every = splits(y)
    hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    out["splits"] = [leakage_facts(train, test, hashes) for _, _, _, train, test in every]
    out["features"] = list(frame.columns)
    constant_floor(y, every)
    for config in PLAN["configs"]:
        record = {"id": config["id"], "folds": 0, "seconds": 0.0}
        # a configuration of a comparison of sets of columns reads its own set only
        X = frame[config["columns"]] if config.get("columns") else frame
        record["columns"] = list(X.columns)
        rows = []
        for repeat, fold, seed, train, test in every:
            try:
                tick = time.perf_counter()
                est = runfn.build(config["id"], seed)
                if "structure" not in record:
                    record["unfitted"] = not fitted(est)
                    record["structure"] = describe(est)
                    record["seed"] = seed
                if PLAN.get("own_methods"):
                    checks = record.setdefault("own", {})
                    for ident, issues in own_pipeline(runfn, config, est, seed).items():
                        checks.setdefault(ident, []).extend(issues)
                if PLAN["question_type"] == "cluster":
                    a = est.fit(X.iloc[train]).predict(X)
                    est2 = runfn.build(config["id"], seed)
                    b = est2.fit(X.iloc[test]).predict(X)
                    rows.append(
                        pd.DataFrame(
                            {
                                "row": np.arange(len(X)),
                                "repeat": repeat,
                                "fold": fold,
                                "value": a,
                                "other": b,
                            }  # fmt: skip
                        )
                    )
                else:
                    keep = ~np.isnan(y[train])
                    fit_x, fit_y = X.iloc[train[keep]], y[train[keep]]
                    if PLAN["kind"] == "binary":
                        fit_y = fit_y.astype(int)
                    fit_units = units.iloc[train[keep]].to_numpy() if units is not None else None
                    _fit(est, fit_x, fit_y, fit_units)
                    picked = chosen(est)
                    if picked is not None:
                        record.setdefault("chosen", []).append(picked)
                    test = test[~np.isnan(y[test])]
                    value = predicted(est, X.iloc[test])
                    rows.append(
                        pd.DataFrame({"row": test, "repeat": repeat, "fold": fold, "value": value})
                    )
                record["seconds"] += time.perf_counter() - tick
                if (
                    PLAN.get("mode") == "dry"
                    and PLAN["question_type"] != "cluster"
                    and record.get("own")
                    and not record["folds"]
                ):
                    again = runfn.build(config["id"], seed)
                    targets = y[train[keep]].astype(fit_y.dtype)
                    _fit(again, X.iloc[train[keep]], targets, fit_units)
                    replayed = predicted(again, X.iloc[test])
                    if not np.allclose(value, replayed, rtol=1e-10, atol=1e-12):
                        for issues in record["own"].values():
                            issues.append("the same seed did not reproduce the twin predictions")
                record["folds"] += 1
            except Exception as error:  # noqa: BLE001 - one configuration fails, the rest run
                record["error"] = {"error": type(error).__name__, "where": where(error)}
                break
        record["seconds"] = round(record["seconds"], 4)
        if rows:
            table = pd.concat(rows, ignore_index=True)
            record["predictions"] = int(len(table))
            record["finite"] = bool(np.isfinite(table["value"].to_numpy(dtype=float)).all())
            if PLAN["kind"] == "binary":
                v = table["value"].to_numpy(dtype=float)
                record["in_unit_interval"] = bool(((v >= 0) & (v <= 1)).all())
            table.to_parquet(f"pred_{config['id']}.parquet")
        out["configs"].append(record)


# ---- a method of the platform (no run function) -------------------------------------------------


def mask(filters):
    return keeps(TABLE, [SimpleNamespace(**{"value": None, **f}) for f in filters])


def independent(design):
    """Which columns say something the columns before them do not. A characteristic can follow from
    another (a class of the disease from its group): the model is the same without it, and with it
    the logistic fit has no single answer and runs off to shares of zero and one."""
    # the same lengths and angles as the rows, in as many rows as columns
    small = np.linalg.qr(design, mode="r")
    keep, basis = [], np.empty((len(small), 0))
    for j in range(design.shape[1]):
        length = np.linalg.norm(small[:, j])
        rest = small[:, j]
        for _ in range(2):  # twice: once leaves rounding behind
            rest = rest - basis @ (basis.T @ rest)
        if np.linalg.norm(rest) > 1e-6 * length:
            keep.append(j)
            basis = np.column_stack([basis, rest / np.linalg.norm(rest)])
    return keep


class NoAnswer(Exception):
    """The rows do not settle the model: a number read from it would be an accident."""


def logistic_fit(y, design, weight=None):
    """The logistic regression, or ``NoAnswer`` when it did not settle or tells every row's
    outcome for certain: its shares are then zeros and ones, and so is its standard error."""
    import statsmodels.api as sm

    fit = sm.GLM(y, design, family=sm.families.Binomial(), freq_weights=weight).fit()
    share = np.asarray(fit.fittedvalues)
    if not fit.converged or not np.isfinite(fit.params).all():
        raise NoAnswer("the logistic regression did not settle on an answer")
    if (share * (1 - share)).max() < 1e-6:
        raise NoAnswer("the adjusted columns tell the outcome of every row for certain")
    return fit


#: rows of the rarer outcome a logistic model needs for each column it fits; with fewer a linear one
#: answers. Simulated at 300 rows and 35 columns held equal (96 fitted, as curves), the logistic
#: interval missed 16% to 20% where 5% is meant, the linear one (HC3) 2% to 4%
EVENTS = 5
#: rows a model needs for each column before its curves become straight lines: later than the rule
#: above, for lines held a curved relation unequal (13% missed at 300 rows and 10 columns)
ROWS = 2


def decides(y, design):
    """Whether one column by itself splits the outcomes: it decides them, and there a linear
    model was wrong in up to 95% of the simulated studies with a difference."""
    one, none = design[y == 1, 1:], design[y == 0, 1:]
    if not len(one) or not len(none):
        return True
    return bool(((one.min(axis=0) > none.max(axis=0)) | (one.max(axis=0) < none.min(axis=0))).any())


def left_out(design, y, units, fit, effect, weight=None):
    """The estimate and the jackknife that leaves one unit out at a time (the cluster-robust
    CV3 variance: MacKinnon, Nielsen & Webb 2023). ``effect(theta, design)`` is the estimate each
    row contributes to, averaged over the rows by their ``weight``. A linear model is refitted
    exactly without each unit from its cross-products; a logistic one, ``fit``, by one Newton step
    from the whole. ``units`` None: each row is one, all left out at once by the same formula."""
    weight = np.ones(len(y)) if weight is None else weight
    if fit is not None:
        theta = np.asarray(fit.params)
        mu = 1 / (1 + np.exp(-design @ theta))
        curve, score = weight * mu * (1 - mu), design * (weight * (y - mu))[:, None]
    else:
        root = np.sqrt(weight)
        theta = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
        curve, score = weight, design * (weight * (y - design @ theta))[:, None]
    whole = (design * curve[:, None]).T @ design
    each, total = effect(theta, design), weight.sum()
    estimate = float(each @ weight / total)
    if units is None:
        inverse = np.linalg.pinv(whole)
        own = 1 - np.einsum("ij,jk,ik->i", design, inverse, design) * curve
        moved = score @ inverse / own[:, None]
        step = 1e-5 / (np.abs(theta).max() + 1)
        slope = np.array([
            (effect(theta + step * one, design) - effect(theta - step * one, design)) @ weight
            for one in np.eye(len(theta))
        ]) / (2 * step * total)  # fmt: skip
        gone = weight * (each - estimate) / (total - weight)
        return estimate, estimate - moved @ slope - gone, np.arange(len(y))[:, None]
    _, codes = np.unique(units, return_inverse=True)
    order = np.argsort(codes, kind="stable")
    parts = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    without = []
    for rows in parts:
        x = design[rows]
        less = whole - (x * curve[rows][:, None]).T @ x
        moved = theta - np.linalg.lstsq(less, score[rows].sum(axis=0), rcond=None)[0]
        kept = effect(moved, design) * weight
        without.append((kept.sum() - kept[rows].sum()) / (total - weight[rows].sum()))
    return estimate, np.array(without), parts


#: rows of either outcome a side needs before its own spread is believed: with fewer, a success
#: and a failure more are counted in it
THIN = 5


def thin_sides(y, side, weight=None):
    """What a success and a failure more on a side (Agresti & Caffo 2000) do to a side whose
    outcomes are nearly all alike: {side: (the move of its share, its variance)}. Such a side
    shows no spread, and an interval that believes it takes the side as known for certain. With
    weights, the side has as many rows as the same precision would need of equal ones (Kish)."""
    found = {}
    for s in (1, 0):
        rows = np.ones(len(y), dtype=bool) if side is None else side == s
        if side is None and s == 0 or min(y[rows].sum(), (1 - y[rows]).sum()) >= THIN:
            continue
        w = np.ones(rows.sum()) if weight is None else weight[rows]
        n, share = w.sum() ** 2 / (w**2).sum(), y[rows] @ w / w.sum()
        p = (share * n + 1) / (n + 2)
        found[s] = (p - share, p * (1 - p) / (n + 2))
    return found


def by_unit(design, y, units, fit, effect, side):
    """(estimate, standard error, degrees of freedom, facts) over independent units. When each
    unit is on one side only, each side keeps its own spread and the degrees of freedom are
    Welch's (Satterthwaite 1946), so a side with few units is not hidden by the other."""
    estimate, without, parts = left_out(design, y, units, fit, effect)
    g = len(parts)
    moves = (without - estimate) ** 2
    facts = {"units": g}
    if side is None:
        return estimate, float(np.sqrt((g - 1) / g * moves.sum())), g - 1, facts
    on = np.array([side[rows].mean() for rows in parts])
    if ((on > 0) & (on < 1)).any():  # a unit on both sides is its own comparison
        facts["units_on_both_groups"] = int(((on > 0) & (on < 1)).sum())
        return estimate, float(np.sqrt((g - 1) / g * moves.sum())), g - 1, facts
    ga, gb = int((on == 1).sum()), int((on == 0).sum())
    facts.update(units_a=ga, units_b=gb)
    if min(ga, gb) < 2:
        return estimate, float("nan"), 1, facts
    va = (ga - 1) / ga * moves[on == 1].sum()
    vb = (gb - 1) / gb * moves[on == 0].sum()
    if PLAN["kind"] == "binary" and (thin := thin_sides(y, side)):
        va, vb = (max(v, thin.get(s, (0, 0))[1]) for s, v in ((1, va), (0, vb)))
        facts["middle"] = estimate + sum((1 if s else -1) * at for s, (at, _) in thin.items())
    spread = va**2 / (ga - 1) + vb**2 / (gb - 1)
    df = (va + vb) ** 2 / spread if spread > 0 else float(g - 2)
    return estimate, float(np.sqrt(va + vb)), float(df), facts


def over_units(design, y, units, fit, effect, side):
    """``by_unit`` where the rows repeat one unit; where they repeat several that cross, the
    spread over each, less what is counted twice (Cameron, Gelbach & Miller 2011) and never less
    than over the one that gives the most, with the fewest degrees of freedom of them."""
    from itertools import combinations

    if len(units) == 1:
        return by_unit(design, y, next(iter(units.values())), fit, effect, side)
    alone = {c: by_unit(design, y, code, fit, effect, side) for c, code in units.items()}
    total = sum(se**2 for _, se, _, _ in alone.values())
    for k in range(2, len(units) + 1):
        for some in combinations(units.values(), k):
            _, both = np.unique(np.column_stack(some), axis=0, return_inverse=True)
            each = None if both.max() + 1 == len(y) else both.ravel()
            at, without, parts = left_out(design, y, each, fit, effect)
            shared = (len(parts) - 1) / len(parts) * ((without - at) ** 2).sum()
            total += (-1) ** (k + 1) * shared
    estimate, _, _, facts = alone[main_unit(units)]
    most = max(total, *(se**2 for _, se, _, _ in alone.values()))
    return estimate, float(np.sqrt(most)), min(df for _, _, df, _ in alone.values()), facts


def by_design(design, y, units, fit, effect, side, drawn, amount=False):
    """The same from the way the rows were drawn: each counts by its weight, the units are the
    clusters (or the rows), and their spread is read inside each stratum (Lumley 2010; Binder
    1983), a stratum of one unit against the whole. The degrees of freedom are Satterthwaite's
    over the strata and the sides, no more than the units less the strata, and fewer where a few
    units hold most of the weight."""
    weight = drawn["weight"]
    estimate, without, parts = left_out(design, y, units, fit, effect, weight)
    g, moves = len(parts), without - estimate
    held = np.array([weight[rows].sum() for rows in parts])
    stratum = drawn["stratum"]
    first = np.array([rows[0] for rows in parts])
    if units is not None and any(len(np.unique(stratum[rows])) > 1 for rows in parts):
        stratum = np.zeros(len(y), dtype=int)  # a unit in two strata: they do not hold it apart
    stratum = stratum[first]
    on = np.zeros(g) if side is None else np.array([side[rows].mean() for rows in parts])
    facts = {} if units is None else {"units": g}
    if side is not None and not ((on > 0) & (on < 1)).any():
        ga, gb = int((on == 1).sum()), int((on == 0).sum())
        if units is not None:
            facts.update(units_a=ga, units_b=gb)
        if min(ga, gb) < 2:
            return estimate, float("nan"), 1, facts
    cells = np.where((on > 0) & (on < 1), 2, on) if side is not None else on
    apart, spread = np.zeros(g), 0.0
    for h in np.unique(stratum):
        at = stratum == h
        m = int(at.sum())
        apart[at] = moves[at] ** 2 if m == 1 else (
            m / (m - 1) * (moves[at] - moves[at].mean()) ** 2
        )  # fmt: skip
        for s in np.unique(cells[at]):
            one = at & (cells == s)
            as_many = (held[one] ** 2).sum() ** 2 / (held[one] ** 4).sum()
            spread += apart[one].sum() ** 2 / max(1.0, as_many - 1)
    total = float(apart.sum())
    df = total**2 / spread if spread > 0 else 1.0
    df = max(1.0, min(df, g - len(np.unique(stratum))))
    variance = ((g - 1) / g) ** 2 * total
    if PLAN["kind"] == "binary" and not amount and (thin := thin_sides(y, side, weight)):
        variance = max(variance, sum(v for _, v in thin.values()))
        facts["middle"] = estimate + sum((1 if s else -1) * at for s, (at, _) in thin.items())
    return estimate, float(np.sqrt(variance)), float(df), facts


DATE = r"(\d{1,4})[-/.](\d{1,2})[-/.](\d{1,4})(?:[ T]+(.+))?"
CLOCK = r"\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?( ?[AaPp][Mm])?"


def clock(said):
    """Each time of day as a part of a day; its offset from UTC, when written, is taken off."""
    kinds = said.fillna("00:00").unique()
    at = [pd.to_datetime("2000-01-01 " + str(k), utc=True, errors="coerce") for k in kinds]
    start = pd.Timestamp("2000-01-01", tz="UTC")
    part = dict(zip(kinds, at, strict=True))
    return said.fillna("00:00").map(part).sub(start) / pd.Timedelta(days=1)


def days(column):
    """A date or a time as days, or None when it is neither, or its dates can be read day first
    and month first alike: a guess would hold a wrong time equal."""
    if pd.api.types.is_datetime64_any_dtype(column):
        return (column - column.min()) / pd.Timedelta(days=1)
    if pd.api.types.is_numeric_dtype(column) or column.nunique() < 10:
        return None
    said = column.dropna().astype(str).str.strip()
    if said.str.fullmatch(CLOCK).all():
        found = clock(said)
        return found.reindex(column.index) if found.notna().all() else None
    parts = said.str.extract(f"^{DATE}$")
    if parts[0].isna().any():
        return None
    a, b, c = (parts[i].astype(int) for i in (0, 1, 2))
    if (parts[0].str.len() == 4).all():
        orders = [(a, b, c)]
    elif (parts[2].str.len() != 3).all() and (parts[0].str.len() <= 2).all():
        year = c.where(parts[2].str.len() == 4, 2000 + c)
        orders = [(year, a, b), (year, b, a)]
    else:
        return None
    read = []
    for y, m, d in orders:
        at = pd.to_datetime(pd.DataFrame({"year": y, "month": m, "day": d}), errors="coerce")
        if at.notna().all() and not any(at.equals(other) for other in read):
            read.append(at)
    if len(read) != 1:
        return None
    found = (read[0] - read[0].min()) / pd.Timedelta(days=1) + clock(parts[3])
    return found.reindex(column.index) if found.notna().all() else None


def timed(table):
    """Each date or time as days, so it is held equal as a number. Written as text it would be a
    category with a level for almost every row."""
    read = {name: days(column) for name, column in table.items()}
    return table.assign(**{name: at for name, at in read.items() if at is not None})


def filled(table):
    """Each missing value as the plan says: the median of a number, a level of its own for a
    category. Neither the outcome nor the group is read."""
    out = {}
    for name, column in table.items():
        if column.isna().any():
            if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
                column = column.astype(float).fillna(column.astype(float).median())
            else:
                column = column.astype(object).where(column.notna(), "(missing)")
        out[name] = column
    return pd.DataFrame(out, index=table.index)


def held_equal(table):
    """The columns that hold ``table``'s characteristics equal: a level each for a category, and
    for a number with enough distinct values a restricted cubic spline on four knots (Harrell
    2015, 2.4.6), so a curved relation is held equal too and not only a straight one."""
    out = pd.get_dummies(table, drop_first=True).astype(float)
    for name in table.select_dtypes("number").columns:
        x = table[name].astype(float)
        k = np.unique(np.quantile(x, [0.05, 0.35, 0.65, 0.95])) if len(x) else []
        if x.nunique() < 10 or len(k) < 4:
            continue
        above = [np.clip(x - at, 0, None) ** 3 for at in k]
        for i in (0, 1):
            out[f"{name}~{i + 1}"] = (
                above[i]
                - above[2] * (k[3] - k[i]) / (k[3] - k[2])
                + above[3] * (k[2] - k[i]) / (k[3] - k[2])
            ) / (k[3] - k[0]) ** 2
    return out


def own_estimator(written, keep, full=None):
    """The estimator the design locked, as a function of (the outcome, the group). ``full``: the
    columns held equal on these rows, their blank cells drawn."""
    space = {"__name__": "estimator"}
    exec(compile(written["code"], "estimator.py", "exec"), space)  # noqa: S102 - in the sandbox
    adjust = list(PLAN.get("adjust_for") or [])
    rows = TABLE.loc[keep, list(dict.fromkeys([*adjust, *written["columns"]]))].copy()
    if adjust and PLAN.get("fill_covariates"):
        rows[adjust] = filled(rows[adjust])
    if full is not None:
        rows[adjust] = full

    def ask(values, side):
        group = None if side is None else side.copy()
        got = space["estimate"](rows.copy(), values.copy(), group, list(adjust))
        estimate, se, df = (*got, None)[:3]
        # no degrees of freedom named, or without end: a normal interval
        return float(estimate), float(se), 1e9 if df is None or np.isinf(df) else float(df)

    return ask


def failed(error):
    """What stopped a method written for the study: its message may carry a cell, so only its
    type and line leave."""
    lines = [f.lineno for f in traceback.extract_tb(error.__traceback__)
             if f.filename == "estimator.py"]  # fmt: skip
    return f"{type(error).__name__}{f' at line {lines[-1]}' if lines else ''}"


def one_more(design, y, side):
    """What the outcome and the weight of each row become when a success and a failure more are
    counted on each side, dealt evenly over its rows: Agresti and Caffo's interval of two shares
    (2000), carried to a model. With nothing held equal it is theirs. A side of a few rows with
    no event otherwise shows no spread at all, and the interval missed in up to 40% of simulated
    studies of a rare outcome; so read it misses in 0.3% to 6%, and is as wide as before where
    both outcomes are common."""
    more = np.where(side == 1, 1 / side.sum(), 1 / (1 - side).sum())
    return (y + more) / (1 + 2 * more), 1 + 2 * more, more


def platform(covariates, units, logistic, amount=False, straight_line=None, drawn=None):
    """The platform's own method on some rows, as a function of (the outcome, the group): the
    estimate, its standard error, the degrees of freedom and what was done. The main analysis and
    its rehearsal both call it, so what is rehearsed is what answers. ``amount``: in place of the
    group stands an amount counted in steps, and the estimate is the change with one step more.
    ``straight_line``: one more column held equal, as it is and never as a curve. ``units``: the
    units the rows repeat, by name. ``drawn``: the weight and the stratum of each row."""
    from scipy import stats

    more, lines = None, None
    if covariates is not None:
        more = held_equal(covariates) if covariates.shape[1] else covariates
        more = more.loc[:, more.nunique() > 1]
        lines = np.array([True, *("~" not in str(c) for c in more.columns)])
        # centred and scaled: the same model, better conditioned
        more = np.column_stack([np.ones(len(more)), ((more - more.mean()) / more.std())])
        if straight_line is not None:
            more, lines = np.column_stack([more, straight_line]), np.append(lines, True)

    def both(rows):
        """The rows as if all were in the group and as if none were; for an amount, with half a
        step more and half a step less than each has, so few leave the range of the data."""
        as_a, as_b = rows.copy(), rows.copy()
        as_a[:, 0], as_b[:, 0] = (rows[:, 0] + 0.5, rows[:, 0] - 0.5) if amount else (1.0, 0.0)
        return as_a, as_b

    def effect(theta, rows):
        as_a, as_b = both(rows)
        return 1 / (1 + np.exp(-as_a @ theta)) - 1 / (1 + np.exp(-as_b @ theta))

    def straight(theta, rows):
        return np.full(len(rows), theta[0])

    name = "amount" if amount else "group"

    def ask(values, side):
        done, fit = {"linear": not logistic}, None
        if amount and not side.std() > 0:
            raise NoAnswer("the amount has one value in these rows")
        if more is not None:
            # what the rows can carry is read from counts alone, both groups together
            for used in (more, more[:, lines]):
                # the group last: what the adjusted columns already tell of it is not its effect
                told = independent(np.column_stack([used, side]))
                design = np.column_stack([side, used[:, [j for j in told if j < used.shape[1]]]])
                if not PLAN.get("few_rows") or len(values) >= ROWS * design.shape[1]:
                    break
            if told[-1] != used.shape[1]:
                raise NoAnswer(f"the adjusted columns tell the {name} of every row")
            done.update(repeats=used.shape[1] + 1 - len(told), lines=used.shape[1] < len(lines))
            if len(values) <= design.shape[1]:
                raise NoAnswer("the adjusted columns need more rows than there are")
            rarer = min(values.sum(), len(values) - values.sum())
            if logistic and PLAN.get("few_rows") and rarer < EVENTS * design.shape[1]:
                if decides(values, design):
                    raise NoAnswer("an adjusted column tells the outcome of every row for certain")
                done["linear"] = True
            elif logistic:
                fit = logistic_fit(values, design, drawn and drawn["weight"])
        elif side is not None:
            design = np.column_stack([side, np.ones(len(values))])
        else:
            design = np.ones((len(values), 1))
        moved = straight if fit is None else effect
        if drawn is not None:
            one = None if units is None else units[main_unit(units)]
            at = design, values, one, fit, moved, None if amount else side, drawn, amount
            estimate, se, df, found = by_design(*at)
            how = f"over the {'rows' if one is None else 'units'} as they were drawn"
            how += ", each stratum by itself (design-based), t interval"
            return estimate, se, df, {**done, "middle": found.pop("middle", estimate),
                                      "facts": found, "how": how}  # fmt: skip
        if units is not None:
            estimate, se, df, found = over_units(
                design, values, units, fit, moved, None if amount else side
            )
            how = "each group's" if "units_a" in found else "the"
            how = f"over {how} units, leaving one unit out at a time (CV3), t interval"
            if len(units) > 1:
                how = "over the units of each kind (CV3, several ways), t interval"
            return estimate, se, df, {**done, "middle": found.pop("middle", estimate),
                                      "facts": found, "how": how}  # fmt: skip
        if fit is not None:
            estimate, theta = float(effect(fit.params, design).mean()), np.asarray(fit.params)
            weight, share = np.ones(len(values)), values
            how = "by the delta method on the model's covariance"
            if not amount:
                share, weight, extra = one_more(design, values, side)
                theta = np.asarray(logistic_fit(share, design, weight).params)
                how += ", a success and a failure more on each side"
            mu = 1 / (1 + np.exp(-design @ theta))
            spread = np.linalg.pinv((design * (weight * mu * (1 - mu))[:, None]).T @ design)
            if PLAN.get("robust"):
                how += ", robust to a wrong spread (HC1)"
                off = (values - mu) ** 2
                off = off if amount else off + extra * ((1 - mu) ** 2 + mu**2)
                n = weight.sum()
                off *= n / (n - design.shape[1])
                spread = spread @ ((design * off[:, None]).T @ design) @ spread
            each = effect(theta, design)
            as_a, as_b = both(design)
            pa, pb = (1 / (1 + np.exp(-x @ theta)) for x in (as_a, as_b))
            slope = ((pa * (1 - pa)) @ as_a - (pb * (1 - pb)) @ as_b) / len(each)
            se = float(np.sqrt(slope @ spread @ slope + each.var(ddof=1) / len(each)))
            return estimate, se, len(values) - design.shape[1], {
                **done, "middle": float(each.mean()), "how": how
            }  # fmt: skip
        if more is not None:
            # a level only one row has fits that row whole: it says nothing of the difference, and
            # its share of the HC3 error is nought over nought
            alone = (np.linalg.qr(design)[0] ** 2).sum(axis=1) > 1 - 1e-8
            design, y = design[~alone], values[~alone]
            design = design[:, independent(design)]
            df = len(design) - design.shape[1]
            inverse = np.linalg.pinv(design.T @ design)
            theta = inverse @ design.T @ y
            estimate = middle = float(theta[0])
            how = "from heteroscedasticity-robust (HC3) standard errors"
            if PLAN["kind"] == "binary" and not amount:
                share, weight, extra = one_more(design, y, design[:, 0])
                inverse = np.linalg.pinv((design * weight[:, None]).T @ design)
                theta = inverse @ (design * weight[:, None]).T @ share
                middle = float(theta[0])
                how += ", a success and a failure more on each side"
            mu = design @ theta
            off = (y - mu) ** 2
            if PLAN["kind"] == "binary" and not amount:
                off = off + extra * ((1 - mu) ** 2 + mu**2)
            own = 1 - np.einsum("ij,jk,ik->i", design, inverse, design)
            se = float(np.sqrt(((design @ inverse[0] / own) ** 2 * off).sum()))
            if PLAN["kind"] != "binary" and not amount:
                # the rule of two means below: a small group's skewed spread is read too low
                # exactly when its mean is, so the wider of its own spread and one for all rows
                se = max(se, float(np.sqrt(off.sum() / df * inverse[0, 0])))
                how += " or from one spread for all rows, the wider"
            return estimate, se, df, {**done, "middle": middle, "how": how}
        if side is None:
            if PLAN["kind"] == "binary":
                n = len(values) + 4
                middle = float((values.sum() + 2) / n)
                how = "by Agresti and Coull's method (two successes and two failures more)"
                return float(values.mean()), float(np.sqrt(middle * (1 - middle) / n)), 1e9, {
                    **done, "middle": middle, "how": how
                }  # fmt: skip
            how = "from the spread over the rows, t interval"
            se = float(values.std(ddof=1) / np.sqrt(len(values)))
            return float(values.mean()), se, len(values) - 1, {**done, "how": how}
        ya, yb = values[side == 1], values[side == 0]
        na, nb = len(ya), len(yb)
        va, vb = ya.var(ddof=1) / na, yb.var(ddof=1) / nb
        estimate, se = float(ya.mean() - yb.mean()), float(np.sqrt(va + vb))
        spread = va**2 / (na - 1) + vb**2 / (nb - 1)
        df = float((va + vb) ** 2 / spread) if spread > 0 else na + nb - 2
        if PLAN["kind"] == "binary":
            middle, se, df = two_shares(values, side)
            how = "by Agresti and Caffo's method (a success and a failure more on each side)"
            return estimate, se, df, {**done, "how": how, "middle": middle}
        how = "by Welch's method (unequal spreads)"
        # on a skewed outcome a small group's spread is read too low exactly when its mean is
        # (they move together), and Welch's interval then misses on that side; Student's
        # pooled spread is read on every row. The plan fixes this rule before any outcome is
        # read: the wider of the two intervals, so each one's coverage holds (a bootstrap of
        # the rows misses the same way: it never sees the values the small group lacks)
        pooled = ((na - 1) * ya.var(ddof=1) + (nb - 1) * yb.var(ddof=1)) / (na + nb - 2)
        student = float(np.sqrt(pooled * (1 / na + 1 / nb)))
        level = 1 - float(PLAN.get("alpha") or 0.05) / 2
        if stats.t.ppf(level, na + nb - 2) * student > stats.t.ppf(level, df) * se:
            se, df = student, na + nb - 2
            how = (
                "by Student's method (pooled spread), the wider of Student's and Welch's "
                "intervals"
            )
        else:
            how += ", the wider of Welch's and Student's intervals"
        return estimate, se, df, {**done, "how": how}

    return ask


def two_shares(values, side):
    """The middle and the standard error of the interval of a difference of two shares, with one
    success and one failure more on each side (Agresti & Caffo 2000), normal. Read from the rows
    alone, few or no events leave no spread, and an interval of no width around zero."""
    n = np.array([(side == s).sum() for s in (1, 0)]) + 2
    p = (np.array([values[side == s].sum() for s in (1, 0)]) + 1) / n
    return float(p[0] - p[1]), float(np.sqrt((p * (1 - p) / n).sum())), 1e9


def main_of(units):
    """The codes of the main unit, or None."""
    return None if units is None else units[main_unit(units)]


def of_rows(units, rows):
    """The units of some of the rows."""
    return None if units is None else {c: code[rows] for c, code in units.items()}


def drawn_of(drawn, rows):
    """How some of the rows were drawn."""
    return None if drawn is None else {k: v[rows] for k, v in drawn.items()}


def as_many_as_answer(keep, units):
    """Which of the rows in ``keep`` a rehearsal uses: as many as the rows kept aside hold, for
    the answer is read there. A method can be fair on every development row and too sure on fewer
    (cells left with one row). Whole units stay together; ordered rows stay neighbours."""
    size = int(keep.sum())
    share = (PLAN.get("sealed_rows") or len(TABLE)) / len(TABLE)
    if share >= 1:
        return np.ones(size, dtype=bool)
    if PLAN.get("ordered"):
        return np.arange(size) >= size - max(2, round(share * size))
    names = np.arange(size) if units is None else np.unique(units, return_inverse=True)[1]
    count = int(names.max()) + 1
    drawn = np.random.default_rng(20260101).permutation(count)[: max(2, round(share * count))]
    return np.isin(names, drawn)


def in_steps(table, side):
    """``table`` with a level for each narrow step of the numbers the side follows beyond their
    curve: a curve bends three times at most, so a side that goes up and down with a column more
    often is not held equal by it. Each half of the rows is told by the averages of the other
    half, step by step, so that chance shows no pattern. No outcome is read. Twenty steps, up to
    fifty where each still holds eighty rows."""
    cells = min(50, max(20, len(table) // 80))
    curve = np.column_stack([np.ones(len(side)), held_equal(table)])
    left = side - curve @ np.linalg.lstsq(curve, side, rcond=None)[0]
    half = np.random.default_rng(20260101).permutation(len(side)) % 2
    out = table.copy()
    for name in table.select_dtypes("number").columns:
        step = pd.qcut(table[name], cells, labels=False, duplicates="drop").to_numpy()
        told = np.zeros(len(side))
        for one in (0, 1):
            other = pd.Series(left[half != one]).groupby(step[half != one]).mean()
            told[half == one] = pd.Series(step[half == one]).map(other).fillna(0.0)
        spread = np.sqrt((told**2) @ (left**2))
        if spread > 0 and told @ left > 4 * spread:  # by chance once in some 30,000 columns
            out[f"{name}~step"] = pd.Series(step, index=table.index).astype(str)
    return out


def rehearse(ask, values, side, units, draws=200, seconds=15.0, held=None, amount=False):
    """How often the interval of a method leaves out the truth where the truth is known. The
    labels are drawn again (whole units together when a unit is on one side only), so there is no
    difference; where the rows have an order, an outcome with the same values whose neighbours are
    alike meets the study's own labels moved along the rows; and a difference is planted, to see
    it come back at its size. Drawing the labels again also cuts what ties the groups to the columns
    ``held`` equal, so a method that forgets those columns passes it: with them, the study's own
    labels meet an outcome made of the columns the groups differ on, and of nothing the group
    does. Without two groups (``side`` None: a relation with an amount) the outcome is drawn again
    instead. Where units repeat, the outcome's own values are dealt again so that rows of one unit
    are as alike as the plan says (``icc``): shuffled rows are not. A description has no
    difference: its outcome is drawn again from its own values, and an interval misses when it
    leaves out the middle of all its estimates. ``held`` is one table, or many where blank cells
    are drawn, one taken each time. For an amount, an outcome whose rows keep how far each lies
    from the line, on a side drawn by a coin, shows a spread that goes with the amount. None of it
    gives a result of the study."""
    from scipy import signal, stats

    rng = np.random.default_rng(20260101)
    meant = float(PLAN.get("alpha") or 0.05)
    level = 1 - meant / 2
    whole, icc = None, 0.0
    if units is not None:
        _, codes = np.unique(units, return_inverse=True)
        icc = float(PLAN.get("icc") or 0)
        if side is not None:
            share = np.bincount(codes, weights=side) / np.bincount(codes)
            whole = share if np.allclose(side, share[codes]) else None
    ranked = np.sort(values)

    def dealt(pool):
        if not icc:
            return rng.permutation(pool)
        # two rows of a unit both take its value with chance icc: that is their correlation
        shared = rng.choice(pool, codes.max() + 1)[codes]
        return np.where(rng.random(len(pool)) < icc**0.5, shared, rng.choice(pool, len(pool)))

    described = PLAN["question_type"] == "describe"

    def drawn_again():
        return dealt(values) if icc else rng.choice(values, len(values)), None

    def redrawn():
        if side is None:
            return dealt(values), None
        labels = rng.permutation(side) if whole is None else rng.permutation(whole)[codes]
        return dealt(values) if icc else values, labels

    def alike():
        kept = float(PLAN.get("neighbours") or 0.95)  # as alike as they were found, if they were
        path = signal.lfilter([1.0], [1.0, -kept], rng.normal(size=len(values) + 200))[200:]
        same = ranked[np.argsort(np.argsort(path))]
        return same, None if side is None else np.roll(side, int(rng.integers(len(side))))

    def differ():
        noise, apart = dealt(values), leaning[int(rng.integers(len(leaning)))]
        if PLAN["kind"] != "binary":
            return noise + float(values.std()) * apart, side
        share = float(np.clip(values.mean(), 0.02, 0.98))
        odds = np.log(share / (1 - share)) + 0.8 * apart
        chance = dealt((np.arange(len(values)) + 0.5) / len(values))
        return (chance < 1 / (1 + np.exp(-odds))).astype(float), side

    def own_spread():
        return far * rng.choice((-1.0, 1.0), len(far)), side

    found = {}
    cases = {"no_difference": redrawn, **({"rows_alike": alike}
                                        if PLAN.get("ordered") or PLAN.get("neighbours") else {})}
    if described:
        cases = {"drawn_again": drawn_again}
    leaning = []
    for table in held or ():
        # what the groups differ on: the side as the held columns predict it, in a straight line
        with_one = np.column_stack([np.ones(len(side)), table])
        apart = with_one @ np.linalg.lstsq(with_one, side, rcond=None)[0]
        if apart.std() > 0:
            leaning.append((apart - apart.mean()) / apart.std())
    if leaning:
        cases["groups_differ"] = differ
    if amount and units is None and PLAN["kind"] != "binary":
        line = np.column_stack([np.ones(len(side)), side, *(held or ())[:1]])
        q = np.linalg.qr(line[:, independent(line)])[0]
        # a row far out pulls the line to itself: its distance is read too short by that much
        far = (values - q @ (q.T @ values)) / np.sqrt(np.clip(1 - (q**2).sum(axis=1), 1e-3, 1))
        cases["own_spread"] = own_spread
    for name, make in cases.items():
        start, unsettled, halves, estimates = time.perf_counter(), 0, [], []
        no_error = 0  # it gave no standard error: that says nothing of what its interval misses
        while len(halves) + unsettled + no_error < draws and time.perf_counter() - start < seconds:
            try:
                estimate, se, df = ask(*make())
            except NoAnswer:
                unsettled += 1
                continue
            half = stats.t.ppf(level, df) * se
            if not np.isfinite(half):
                no_error += 1
                continue
            halves.append(half)
            estimates.append(estimate)
        done, truth = len(halves), np.mean(estimates) if described and estimates else 0.0
        missed = int((~(np.abs(np.array(estimates) - truth) <= np.array(halves))).sum())
        # a share of a few draws says nothing: at least forty, or no share
        # ``half_width``: of two methods that miss as they should, the narrower says more
        found[name] = {"draws": done, "missed": round(missed / done, 3) if done >= 40 else None,
                       "half_width": float(f"{np.median(halves):.3g}") if done else None,
                       **({"unsettled": unsettled} if unsettled else {}),
                       **({"no_error": no_error} if no_error else {}),
                       **({"meant": meant} if meant != 0.05 else {})}
    spread = float(values.std())
    if side is not None and PLAN["kind"] != "binary" and spread > 0:
        moved = ask(values + spread * side, side)[0] - ask(values, side)[0]
        found["planted_recovered"] = round(moved / spread, 3)
    return found


#: how many ways are rehearsed at a time: the processors the sandbox has
AT_ONCE = 2


def side_by_side(tasks):
    """What each of ``tasks`` (by name) gives, or its error: ``AT_ONCE`` at a time, each in a
    process of its own, so none waits for the seconds of the others; one after the other where a
    process cannot be copied."""
    import multiprocessing.connection

    def kept(name, task):
        try:
            return task()
        except Exception as error:  # noqa: BLE001 - told, and the others go on
            return {"error": failed(error)}

    if len(tasks) < 2 or "fork" not in multiprocessing.get_all_start_methods():
        return {name: kept(name, task) for name, task in tasks.items()}
    copy = multiprocessing.get_context("fork")

    def work(name, task, end):
        end.send(kept(name, task))
        end.close()

    waiting, running, found = list(tasks.items()), [], {}
    while waiting or running:
        while waiting and len(running) < AT_ONCE:
            name, task = waiting.pop(0)
            here, there = copy.Pipe(duplex=False)
            process = copy.Process(target=work, args=(name, task, there))
            process.start()
            there.close()
            running.append((name, process, here))
        ready = multiprocessing.connection.wait([end for _, _, end in running])
        for one in [r for r in running if r[2] in ready]:
            name, process, end = one
            try:
                found[name] = end.recv()
            except EOFError:  # the process was ended before it could tell
                found[name] = {"error": "stopped"}
            process.join()
            running.remove(one)
    return {name: found[name] for name in tasks}


#: rows a model of the blank cells is fitted on, at most: more say nothing new and cost time
IMPUTED_FROM = 10_000
#: tables drawn for each answer of a rehearsal: enough for a fair interval, few enough to repeat
REHEARSED_DRAWS = 5
#: how many tables, at most, with their blank cells drawn the rehearsal makes an outcome of
REHEARSED_TABLES = 60


def ridge(x, y):
    """The regression of ``y`` on ``x``, held steady where columns repeat each other."""
    return np.linalg.solve(x.T @ x + 1e-5 * len(x) * np.eye(x.shape[1]), x.T @ y)


def near(score, wanted, rng, k=5):
    """For each of ``wanted``, the place of one of the ``k`` nearest in ``score``, at random."""
    order = np.argsort(score, kind="stable")
    ranked, k = score[order], min(k, len(score))
    at = np.clip(np.searchsorted(ranked, wanted) - k // 2, 0, len(score) - k)
    for _ in range(k):  # slide the window of k until neither side has a nearer one
        left = np.abs(ranked[np.maximum(at - 1, 0)] - wanted)
        at = at - ((at > 0) & (left < np.abs(ranked[at + k - 1] - wanted)))
        right = np.abs(ranked[np.minimum(at + k, len(score) - 1)] - wanted)
        at = at + ((at + k < len(score)) & (right < np.abs(ranked[at] - wanted)))
    return order[at + rng.integers(0, k, len(wanted))]


def drawn_from(table, y, known, rng, cycles=5):
    """One draw of the blank cells of ``table``: for each column with blanks, the row each of its
    cells is read from. A column is predicted from every other one, the outcome and what is
    ``known`` of each row (the group or the amount), on rows drawn again (chained equations: van
    Buuren 2018; White, Royston & Wood 2011: leaving the outcome out pulls the difference toward the
    unadjusted one). A number or a date takes the value of a row predicted alike (predictive mean
    matching), a category a level drawn from its odds."""
    from sklearn.linear_model import LogisticRegression

    n = len(table)
    blank = {c: table[c].isna().to_numpy() for c in table}
    blank = {c: b for c, b in blank.items() if b.any()}
    amounts, levels, rows, coded = {}, {}, {}, {}
    for c, column in timed(table).items():
        if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
            amounts[c] = column.to_numpy(dtype=float, na_value=np.nan)
        else:
            levels[c] = pd.factorize(column.astype(str).where(column.notna()))[0]

    def code(c):
        at = rows.get(c, np.arange(n))
        if c in amounts:
            x = amounts[c][at]
            return ((x - x.mean()) / (x.std() or 1))[:, None]
        return np.eye(levels[c].max() + 1)[levels[c][at]]

    for c, b in blank.items():
        rows[c] = np.arange(n)
        rows[c][b] = rng.choice(np.flatnonzero(~b), b.sum())
    coded = {c: code(c) for c in table}
    base = np.column_stack([y, *(k for k in known if k is not None)])
    spread = base.std(axis=0)
    base = np.column_stack([np.ones(n), (base - base.mean(axis=0)) / np.where(spread, spread, 1)])
    for _ in range(cycles):
        for c in sorted(blank, key=lambda c: blank[c].sum()):
            b, seen = blank[c], np.flatnonzero(~blank[c])
            again = rng.choice(seen, min(len(seen), IMPUTED_FROM))
            x = np.column_stack([base, *(part for name, part in coded.items() if name != c)])
            if c in amounts:
                v = amounts[c] - amounts[c][seen].mean()
                # one fit for both sides of the match, its rows the donors: with two fits, a column
                # little predicted has its blank cells beyond every donor, and all read the same few
                score = x @ ridge(x[again], v[again])
                rows[c][b] = again[near(score[again], score[b], rng)]
            elif len(np.unique(levels[c][again])) < 2:
                rows[c][b] = rng.choice(again, b.sum())
            else:
                fit = LogisticRegression(C=10, max_iter=200).fit(x[again][:, 1:], levels[c][again])
                odds = fit.predict_proba(x[b][:, 1:]).cumsum(axis=1)
                got = fit.classes_[(rng.random((len(odds), 1)) > odds[:, :-1]).sum(axis=1)]
                first = {k: np.flatnonzero(levels[c] == k)[0] for k in np.unique(got)}
                rows[c][b] = [first[k] for k in got]
            coded[c] = code(c)
    return {c: rows[c] for c in blank}


def in_lines(table):
    """The held columns as they are, not their curves: a straight adjustment is fair."""
    straight = held_equal(table)
    straight = straight.loc[:, straight.nunique() > 1]
    straight = straight[[c for c in straight.columns if "~" not in str(c)]]
    return ((straight - straight.mean()) / straight.std()).to_numpy()


def over_draws(table, draws, made, also=None):
    """A method on ``table``, whose blank cells are drawn ``draws`` times (``drawn_from``), as a
    function of (the outcome, the group): ``made(table)`` is the method on a full one. The answers
    are read as one by Rubin's rules (1987; degrees of freedom: Barnard & Rubin 1999), so the
    interval also holds what is not known of the blank cells. ``also``: an amount the method reads
    that is not the one asked about, which the draws must know too."""

    rng = np.random.default_rng(int(PLAN.get("seed_base") or 0))

    def ask(values, side):
        found = []
        for _ in range(draws):
            at = drawn_from(table, values, (side, also), rng)
            whole = {c: table[c].take(rows).set_axis(table.index) for c, rows in at.items()}
            estimate, se, df, *done = made(table.assign(**whole))(values, side)
            middle = done[0].get("middle", estimate) if done else estimate
            found.append((estimate, se, df, middle))
        q, se, df, middle = np.array(found).T
        if done:
            done = [{**done[0], "middle": float(middle.mean())}]
        inside, between = (se**2).mean(), (1 + 1 / draws) * q.var(ddof=1)
        total, one = inside + between, float(df.min())
        share = between / total  # of the spread, what the blank cells add
        seen = (one + 1) / (one + 3) * one * (1 - share)
        df = 1 / (share**2 / (draws - 1) + 1 / seen)
        return float(q.mean()), float(np.sqrt(total)), float(df), *done

    return ask


def curved(values, steps, covariates, units, drawn):
    """The p-value of a relation that is no straight line, of any shape a restricted cubic spline
    on five knots can follow (Harrell 2015, 2.4.5): its three bent columns tested together beside
    the straight one, on a spread that leaves each row or unit out (HC3, CV3). On the log-odds for
    a share, as its model is, by the spread that model gives (HC3 raised up to 9% false alarms).
    Only the middle 95% of the amounts is read: where the outcome spreads more with the amount, a
    few far rows raised false alarms from 5% to 10%, and to 6% to 8% so."""
    from scipy import stats

    low, high = np.quantile(steps, [0.025, 0.975])
    near = (steps >= low) & (steps <= high)
    x, y = steps[near], values[near]
    k = np.quantile(x, [0.05, 0.275, 0.5, 0.725, 0.95])
    if len(np.unique(k)) < 5 or len(np.unique(x)) < 10:
        return None
    above = [np.clip(x - at, 0, None) ** 3 for at in k]
    bent = np.column_stack([
        above[i] - above[3] * (k[4] - k[i]) / (k[4] - k[3])
        + above[4] * (k[3] - k[i]) / (k[4] - k[3]) for i in range(3)
    ])  # fmt: skip
    straight = [np.ones(len(x)), (x - x.mean()) / x.std()]
    if covariates.shape[1]:
        more = held_equal(covariates[near])
        more = more.loc[:, more.nunique() > 1]
        straight += list(((more - more.mean()) / more.std()).to_numpy().T)
    straight = np.column_stack(straight)
    straight = straight[:, independent(straight)]
    weight = np.ones(len(x)) if drawn is None else drawn["weight"][near]
    if PLAN["kind"] == "binary":  # one step from the straight model
        share = np.asarray(logistic_fit(y, straight, weight).fittedvalues)
        weight = weight * share * (1 - share)
        y = (y - share) / (share * (1 - share))
    root = np.sqrt(weight)[:, None]
    base = np.linalg.qr(straight * root)[0]
    bent = bent * root
    bent = bent - base @ (base.T @ bent)
    bent = np.linalg.qr(bent)[0]
    design = np.column_stack([base, bent])
    if len(x) <= 2 * design.shape[1]:
        return None
    y = y * root[:, 0]
    theta = design.T @ y
    off = y - design @ theta
    if units is None and drawn is None and PLAN["kind"] == "binary":
        # Rao's score test: the straight model says itself how much 0 and 1 spread
        return float(stats.chi2.sf((theta[-3:] ** 2).sum(), 3))
    if units is None:
        own = 1 - (design**2).sum(axis=1)
        moves = (design * (off / own)[:, None])[:, -3:]
    else:
        names, moves = main_of(units)[near], []
        for unit in np.unique(names):
            part = design[names == unit]
            less = np.eye(design.shape[1]) - part.T @ part
            moves.append(np.linalg.lstsq(less, part.T @ off[names == unit], rcond=None)[0][-3:])
        moves = np.array(moves)
    g = len(moves)
    rest = g - 3 if units is not None else len(x) - design.shape[1]
    if rest < 3:
        return None
    size = theta[-3:] @ np.linalg.pinv(moves.T @ moves) @ theta[-3:] / 3
    if units is not None:
        size *= (g - 3) / (g - 1)  # three numbers read from the spread of g units (Hotelling)
    return float(stats.f.sf(size, 3, rest))


def bend(values, steps, covariates, units, draws=0, drawn=None):
    """Whether the change with one step more is the same below and above the middle of the amount:
    the change in each part with its interval, all from one linear model that bends there. It is
    ``clear`` when the interval of their difference leaves out zero and the relation is no straight
    line at all (``curved``, its p-value kept as ``curve_p``; None where blank cells are drawn, for
    then it is not tested). A wave shows in that test and not in two parts."""
    from scipy import stats

    middle = float(np.median(steps))
    if not steps.min() < middle < steps.max():  # half of the rows have none of it
        middle = float(steps.mean())
    size = float(PLAN["exposure"]["step"])
    if steps.min() < (told := float(f"{middle * size:.3g}") / size) < steps.max():
        middle = told  # a number a person can read
    below, above = np.minimum(steps, middle), np.maximum(steps, middle)

    def change(part, rest):
        rest = rest - rest.mean()
        ask = platform(covariates, units, False, True, rest, drawn)
        if draws:
            ask = over_draws(
                covariates, draws,
                lambda full: platform(full, units, False, True, rest, drawn), rest,
            )  # fmt: skip
        at, se, df = ask(values, part - part.mean())[:3]
        half = float(stats.t.ppf(1 - float(PLAN.get("alpha") or 0.05) / 2, df)) * se
        return [at, at - half, at + half]

    lower, upper, apart = change(below, above), change(above, below), change(above, steps)
    clear = apart[1] > 0 or apart[2] < 0
    shape = None
    with contextlib.suppress(NoAnswer):
        shape = None if draws else curved(values, steps, covariates, units, drawn)
    clear = clear and (shape is None or shape < float(PLAN.get("alpha") or 0.05))
    return {"at": middle * size, "below": lower, "above": upper, "clear": bool(clear),
            "curve_p": shape}  # fmt: skip


#: most levels a declared subgroup is read in: with more it is an amount or a name
LEVELS = 30
#: blocks of units left out one at a time where units lie in several levels, at most; and the
#: fewest for each difference between levels: with two or three, 6% to 10% of simulated studies
#: with the same effect in every level found a difference. No level holds fewer than ``IN_ONE``:
#: with two or three units in one of them, 12% to 20% did
BLOCKS, FEWEST, IN_ONE = 50, 4, 6


def one_block_out(keep, side, values, unit, levels, answer, seconds=600.0):
    """The test that the levels share one answer where a unit has rows in several: the units are
    left out, one or one block at a time, of every level at once, so what the levels share is in
    the spread of their differences (the delete-a-group jackknife: Kott 2001; Hotelling's F).
    ``levels``: each level's rows and its estimate. None: too few units, or one that would
    hold the main number up (longer than ``seconds``)."""
    from scipy import stats

    unit = pd.factorize(unit)[0]
    count, more = min(int(unit.max()) + 1, BLOCKS), len(levels) - 1
    if count < FEWEST * more or min(len(np.unique(unit[a])) for a, _ in levels) < IN_ONE:
        return None
    block = np.random.default_rng(0).permutation(unit.max() + 1)[unit] % count
    left, start = [], time.perf_counter()
    for out in range(count):
        row = []
        for among, _ in levels:
            some = among & (block != out)
            rows = keep.copy()
            rows[keep] = some
            row.append(answer(rows, some)(values[some], None if side is None else side[some])[0])
        left.append(row)
        if (time.perf_counter() - start) / len(left) * count > seconds:
            return None
    off = np.array(left) - np.mean(left, axis=0)
    step = np.eye(more + 1)[1:] - np.eye(more + 1)[:1]
    spread = (count - 1) / count * step @ off.T @ off @ step.T
    gap = step @ np.array([at for _, at in levels])
    size = gap @ np.linalg.solve(spread, gap) * (count - more) / ((count - 1) * more)
    return float(stats.f.sf(size, more, count - more)) if np.isfinite(size) else None


def by_level(column, keep, side, values, units, answer, two, drawn=False):
    """The main comparison in each level of a subgroup declared before any result, by the method
    of the main number (``answer(rows, among)``), and the test that it is the same in them all:
    Welch's heterogeneous F on the levels' estimates and standard errors (for two levels, the t
    test of their difference). A difference between levels is read from that test and never from
    one level being clear and another not (Wang et al. 2007). Where a unit lies in two levels the
    test is ``one_block_out``; not with blank cells ``drawn``, for each block left out would draw
    them again, and that chance is counted once for every block."""
    from scipy import stats

    cells = TABLE[column][keep]
    names = [*pd.unique(cells.dropna())]
    found = {"column": column, "levels": [], "p": None, "why": None}
    if blank := int(cells.isna().sum()):
        found["blank"] = blank
    if len(names) > LEVELS:
        return found | {"why": f"{column} takes {len(names)} values: it has no few levels to read"}
    with contextlib.suppress(TypeError):  # values of two kinds have no order
        names = sorted(names)
    alpha, read, rows_of = float(PLAN.get("alpha") or 0.05), [], []
    for name in names:
        among = (cells == name).to_numpy()
        rows = keep.copy()
        rows[keep] = among
        said = f"{name:.15g}" if isinstance(name, float) else str(name)
        level = {"level": said, "n": int(among.sum())}
        found["levels"].append(level)
        by = None if side is None else side[among]
        held = (by == 1, by == 0) if two else (among[among],)
        if min(int(g.sum()) for g in held) < 2 or np.ptp(values[among]) == 0:
            level["why"] = "too few rows, or one value of the outcome, in a group"
            continue
        try:
            at, se, df, *done = answer(rows, among)(values[among], by)
        except Exception:  # noqa: BLE001 - one level without an answer leaves the others
            at, se, df, done = float("nan"), 0.0, 1.0, []
        middle = done[0].get("middle", at) if done else at
        if not (np.isfinite([at, se, df]).all() and se > 0 and df > 0):
            level["why"] = "the rows of this level do not settle the method"
            continue
        half = float(stats.t.ppf(1 - alpha / 2, df)) * se
        level |= {"estimate": float(at), "low": float(middle - half), "high": float(middle + half)}
        read.append((middle, se, df))
        rows_of.append((among, at))
    if len(read) < 2:
        return found | {"why": "fewer than two levels have an estimate"}
    places = pd.factorize(cells)[0]
    for code in (units or {}).values():
        if (pd.Series(places[places >= 0]).groupby(code[places >= 0]).nunique() > 1).any():
            p = None
            if len(units) == 1 and not drawn:
                with contextlib.suppress(Exception):  # no answer without one of the units
                    p = one_block_out(keep, side, values, code, rows_of, answer)
            return found | ({"p": p} if p is not None else {
                "why": "a unit has rows in more than one level, and a difference between levels "
                       "that share units is not tested "
                       + ("where blank cells are drawn" if drawn else
                          f"with fewer than {IN_ONE} units in a level, with units that cross, or "
                          "with a method too slow to run again without each")
            })  # fmt: skip
    at, se, df = np.array(read).T
    weight, k = 1 / se**2, len(read)
    apart = (weight * (at - (weight * at).sum() / weight.sum()) ** 2).sum() / (k - 1)
    loose = ((1 - weight / weight.sum()) ** 2 / df).sum()
    size = apart / (1 + 2 * (k - 2) / (k**2 - 1) * loose)
    return found | {"p": float(stats.f.sf(size, k - 1, (k**2 - 1) / (3 * loose)))}


def platform_method(y, out):
    """The estimate of a registered method, its standard error over the independent units, and
    the degrees of freedom of its interval. What was computed is said in ``method``, so a reader
    can hold it against the plan."""
    from scipy import stats

    tick = time.perf_counter()
    drawn = survey()
    facts, side, held, covariates, times = {}, None, [], None, []
    written, calibration = PLAN.get("own_estimator"), {}
    adjusted, exposure = bool(PLAN.get("adjust_for")), None
    draws, blanks, void = int(PLAN.get("impute") or 0), [], []
    # a row with no weight above zero stands for nobody; a method written for the study reads none
    by_weight = drawn is not None and not written
    weighed = drawn["weight"] > 0 if by_weight else np.ones(len(TABLE), dtype=bool)
    if PLAN["question_type"] == "compare_groups":
        groups = PLAN.get("groups")  # none: a relation with an amount
        a = mask(groups["a"] if groups else PLAN.get("only") or [])
        keep = (a | mask(groups["b"]) if groups else a) & ~np.isnan(y)
        if not groups and PLAN.get("exposure"):
            exposure = PLAN["exposure"]["column"]
            steps = pd.to_numeric(timed(TABLE[[exposure]])[exposure], errors="coerce")
            steps = steps.to_numpy(dtype=float) / float(PLAN["exposure"]["step"])
            keep &= np.isfinite(steps)
        if adjusted and not (PLAN.get("fill_covariates") or draws):  # complete cases
            keep &= TABLE[PLAN["adjust_for"]].notna().all(axis=1).to_numpy()
        keep &= weighed
        values = y[keep]
        if groups:
            side = a[keep].astype(float)
            facts = {"n_a": int(side.sum()), "n_b": int((1 - side).sum())}
        else:
            facts = {"n": int(len(values))}
        if exposure:
            side = steps[keep] - (steps[keep].mean() if keep.any() else 0.0)
            covariates = pd.DataFrame(index=TABLE.index[keep])
        if adjusted:
            # read over every row of the file, so one order of day and month holds for them all
            whole = timed(TABLE[PLAN["adjust_for"]])
            times = [c for c in whole if whole[c].dtype != TABLE[c].dtype]
            covariates = whole.loc[keep]
            blanks = [c for c in covariates if draws and covariates[c].isna().any()]
            void = [c for c in blanks if covariates[c].isna().all()]
            if not blanks:
                covariates = filled(covariates)
                held = [in_lines(covariates)]
                if PLAN.get("in_steps"):
                    covariates = in_steps(covariates, side)
    elif PLAN["question_type"] == "describe":
        keep = ~np.isnan(y) & weighed
        values = y[keep]
        facts = {"n": int(len(values))}
    else:
        return
    logistic = (adjusted or bool(exposure)) and PLAN["kind"] == "binary"
    if by_weight and not weighed.all():
        facts["no_weight"] = int((~weighed).sum())
    if PLAN["question_type"] == "compare_groups" and groups:
        shared = int((mask(groups["a"]) & mask(groups["b"]) & keep).sum())
        facts.update({"in_both_groups": shared} if shared else {})
    units = repeated_units(keep, facts)
    # code of the study reads an amount from its own columns: it is given no group
    given = None if exposure else side
    held_before, tasks = PLAN.get("rehearsed") or {}, {}

    def answers(method, rows, among_rows, among, draws=draws):
        """The method as it answers: over the drawn tables where a column held equal has blanks."""
        if not blanks:
            held_on = None if covariates is None else covariates[among_rows]
            if method:
                return own_estimator(method, rows)
            return platform(held_on, among, logistic, bool(exposure), drawn=drawn_of(drawn, rows))
        if not method:
            return over_draws(
                covariates[among_rows], draws,
                lambda full: platform(
                    full, among, logistic, bool(exposure), drawn=drawn_of(drawn, rows)
                ),
            )  # fmt: skip
        table = TABLE.loc[rows, PLAN["adjust_for"]]
        # it is given no amount, and the draws still have to know it
        amount = side[among_rows] if exposure else None
        return over_draws(table, draws, lambda full: own_estimator(method, rows, full), amount)

    def rehearsed(method, seconds=45.0 if blanks else 15.0):
        """``method``: one written for the study, or None for the platform's own."""
        few = as_many_as_answer(keep, main_of(of_rows(units, keep)))
        rows = keep.copy()
        rows[keep] = few
        among = of_rows(units, rows)
        own = answers(method, rows, few, among, draws=REHEARSED_DRAWS)

        def ask(values, side):
            estimate, se, df, *done = own(values, side)
            return done[0].get("middle", estimate) if done else estimate, se, df

        by = given if method else side
        tables = [table[few] for table in held]
        if blanks and by is not None:
            # what an outcome is made of here is one table of many, its blank cells drawn anew. The
            # study's own outcome is dealt again first: drawn from it, all the tables would share
            # the chance of these rows, and the share of misses would be that chance
            rng, table, start = np.random.default_rng(0), covariates[few], time.perf_counter()
            while len(tables) < REHEARSED_TABLES and time.perf_counter() - start < seconds / 3:
                at = drawn_from(table, rng.permutation(values[few]), (side[few],), rng)
                tables.append(in_lines(table.assign(
                    **{c: table[c].take(rows_).set_axis(table.index) for c, rows_ in at.items()}
                )))  # fmt: skip
        return rehearse(
            ask, values[few], None if by is None else by[few], main_of(among), seconds=seconds,
            held=None if by is None else tables, amount=bool(exposure) and by is not None,
        ) | {"rows": int(few.sum())}  # fmt: skip

    counted = min(facts[k] for k in ("n", "n_a", "n_b") if k in facts)
    enough, done = counted >= 2, {}
    known = PLAN["mode"] == "dry" and enough
    estimate, se, df = float("nan"), float("nan"), 1
    if not enough:
        method = "Not computed: a side has fewer than two rows with the outcome"
        if adjusted and not (PLAN.get("fill_covariates") or draws):
            method += " and every column held equal"
    elif void:
        known, method = False, f"Not computed: {void[0]} is blank in every row read"
    elif np.ptp(values) == 0:  # no spread is no evidence of no difference
        known, method = False, f"Not computed: the outcome holds one value in all {len(values)} "
        method += "rows read"
    elif written:
        method = f"The estimator written for this study ({written['id']}), t interval"
        try:
            every = np.ones(len(values), dtype=bool)
            estimate, se, df = answers(written, keep, every, None)(values, given)
            if known:
                tasks["own"] = lambda: rehearsed(written)
        except Exception as error:  # noqa: BLE001 - the code of the study: its error is told
            out["estimate_error"] = failed(error)
    elif PLAN["question_type"] == "compare_groups" and side is None:
        method = "Not computed: no two groups, no amount, and no estimator written for the study"
    else:
        try:
            every = np.ones(len(values), dtype=bool)
            ask = answers(None, keep, every, of_rows(units, keep))
            estimate, se, df, done = ask(values, side)
            method = done["how"]
            facts.update(done.get("facts") or {})
        except NoAnswer as why:
            method = f"Not computed: {why}"
    if known and (side is not None or PLAN["question_type"] == "describe"):
        tasks["platform"] = lambda: rehearsed(None)
    others = (PLAN.get("beside") or []) if enough else []
    for other in others:  # dry only: the ways run beside, rehearsed on the same rows
        tasks["own:" + other["id"]] = lambda other=other: rehearsed(
            other, seconds=min(15.0, 60.0 / len(others))
        )
    if exposure and enough and PLAN["mode"] != "dry":
        with contextlib.suppress(NoAnswer):  # too few values of the amount to tell
            facts["bend"] = bend(
                values, steps[keep], covariates, of_rows(units, keep), draws if blanks else 0,
                drawn_of(drawn, keep),
            )  # fmt: skip
    if PLAN.get("subgroups") and side is not None and np.isfinite(se) and PLAN["mode"] != "dry":
        facts["subgroups"] = [
            by_level(
                c, keep, given if written else side, values, units,
                lambda rows, among: answers(written, rows, among, of_rows(units, rows)),
                not exposure, bool(blanks),
            )
            for c in PLAN["subgroups"]
        ]  # fmt: skip
    # what Execution runs too; it rehearses nothing
    out["method_seconds"] = round(time.perf_counter() - tick, 4)
    # a way rehearsed before on the same rows and the same plan gives the same again
    calibration |= {name: held_before[name] for name in tasks if name in held_before}
    calibration |= side_by_side({n: t for n, t in tasks.items() if n not in held_before})
    if "error" in calibration.get("own", {}):
        out["estimate_error"] = calibration.pop("own")["error"]
    # enough to rebuild the number elsewhere: a live check rebuilt it with straight lines
    curves = (
        f"each number as a straight line (curves leave fewer than {ROWS} rows for each column)"
        if done.get("lines")
        else "each number with ten values or more as a restricted cubic spline, knots at its 5th, "
        "35th, 65th and 95th percentiles"
    ) + "; a level each for a category"
    curves += f"; {', '.join(times)} as days" if times else ""
    read = () if covariates is None else covariates
    if narrow := [c.removesuffix("~step") for c in read if c.endswith("~step")]:
        curves += f"; {', '.join(narrow)} also in narrow steps of as many rows each"
    if repeats := done.get("repeats"):
        curves += f"; {repeats} of these left out, as the others already tell them"
    fell_back = (
        f" in place of the logistic one (fewer than {EVENTS} rows of the rarer outcome for each "
        "column: the rule the plan fixed)"
    ) if logistic and done.get("linear") else ""  # fmt: skip
    on = "the amount" if exposure else "the group"
    on, curves = (f"{on} and the adjusted columns", f"; {curves}") if adjusted else (on, "")
    model = (
        f"Logistic regression on {on}, standardized over the rows (g-computation){curves}"
        if logistic and not fell_back
        else f"Linear regression on {on}{fell_back}{curves}"
        if adjusted or exposure
        else "Difference of the two means or shares" if side is not None
        else "Mean or share over the rows"
    )  # fmt: skip
    if by_weight and PLAN["survey"].get("weight"):
        model += f"; each row weighted by {PLAN['survey']['weight']}"
    if blanks and np.isfinite(se):
        method += (
            f"; the blank cells of {', '.join(blanks)} drawn {draws} times from the other columns, "
            f"the {'amount' if exposure else 'group'} and the outcome, the answers pooled by "
            "Rubin's rules"
        )
    middle = done.get("middle", estimate)
    level = 1 - float(PLAN.get("alpha") or 0.05) / 2
    half = float(stats.t.ppf(level, df)) * se if np.isfinite(se) else float("nan")
    out["estimate"] = {
        **facts,
        "df": float(df),
        "method": f"{model}; interval {method}" if np.isfinite(se) and not written else method,
        "finite": bool(np.isfinite(estimate) and np.isfinite(se)),
        **({"draws": draws} if blanks else {}),
        **({"calibration": calibration} if calibration else {}),
        **({"error": error} if (error := out.pop("estimate_error", None)) else {}),
    }
    np.save("estimate.npy", np.array([estimate, middle - half, middle + half]))


def levels_to_read():
    """The levels the scorer reads a comparison of two models in, beside the main number: each
    subgroup the plan declares, and the rows a model learned to fill cells for against the full
    ones, where both are there."""
    found = {c: TABLE[c].astype(object).where(TABLE[c].notna(), None).map(
        lambda v: None if v is None else f"{v:.15g}" if isinstance(v, float) else str(v)
    ) for c in PLAN.get("subgroups") or []}  # fmt: skip
    blank = TABLE[PLAN["features"]].isna().any(axis=1) if PLAN.get("features") else None
    if blank is not None and "blank cells" not in found and blank.any() and not blank.all():
        found["blank cells"] = blank.map({True: "a value blank", False: "every value present"})
    return pd.DataFrame(found)


def main():
    out = {"rows": int(len(TABLE)), "configs": []}
    y = outcome_values()
    if y is not None:  # written before the run function is loaded; the scorer reads it
        pd.DataFrame({"row": np.arange(len(y)), "y": y}).to_parquet("truth.parquet")
    by = PLAN.get("group_by") or []
    if by and PLAN.get("paired"):  # the scorer's bootstrap draws whole units, of each kind
        held = unit_columns(TABLE, by, PLAN.get("group_together"))
        codes = unit_codes(held, list(held))
        main = codes.pop(main_unit(codes))
        pd.DataFrame({"row": np.arange(len(TABLE)), "unit": main, **codes}).to_parquet(
            "units.parquet"
        )
    if PLAN["returns"] == "platform_method":
        platform_method(y, out)
    else:
        if PLAN.get("paired") and len(levels := levels_to_read()):
            levels.to_parquet("levels.parquet")  # by position, as the truth is
        frame = features()
        if PLAN["question_type"] == "forecast":
            missing = frame["lag_1"].isna().to_numpy()
            out["rows_without_past"] = int(missing.sum())
            y = np.where(missing, np.nan, y)
            pd.DataFrame({"row": np.arange(len(y)), "y": y}).to_parquet("truth.parquet")
        run_models(y, frame, out)
    with open("facts.json", "w") as handle:
        json.dump(out, handle)
    print(json.dumps({"configs": len(out["configs"]), "ok": True}))


main()
