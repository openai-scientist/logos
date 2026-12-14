"""The platform's harness of a run (the dry run of step B5, and Execution's runs).

Platform code the run function cannot change: the platform sends this file, checks its hash and
reads only what it writes. It reads the plan and the rows, makes the splits the Protocol names,
builds each configuration with the run function, checks that it comes unfitted, records what it
built, fits it on the training fold alone and writes its predictions (or cluster labels); the
platform's scorer (score.py, another process) turns them into metrics, so the run function never
runs where the scoring runs (BR-ED-16). A method of the platform (a comparison of groups, a
description) is computed here by platform code, with no run function.

Nothing it prints or writes to facts.json is a row or a cell: counts, names, times, booleans.
Run from the folder that holds plan.json, table.parquet and runfn.py:  python3 harness.py
"""

import json
import os
import time
import traceback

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


def outcome_values():
    outcome = PLAN.get("outcome")
    if not outcome:
        return None
    raw = TABLE[outcome]
    if PLAN["kind"] == "binary":
        positive = (raw.astype(str) == str(PLAN["positive_class"])).astype(float)
        return positive.where(raw.notna(), np.nan).to_numpy(dtype=float)
    return pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float)


def order_key():
    by = PLAN.get("time_by") or []
    if not by:
        # the data stage may say the rows are in order with no column that names it: then the
        # row order is the order, and a rolling split follows it
        rolling = PLAN["scheme"].startswith("rolling")
        return pd.Series(np.arange(len(TABLE)), index=TABLE.index) if rolling else None
    key = TABLE[by[0]]
    if pd.api.types.is_numeric_dtype(key) or pd.api.types.is_datetime64_any_dtype(key):
        return key
    return pd.to_datetime(key, errors="coerce")


def unit_key():
    by = PLAN.get("group_by") or []
    if not by:
        return None
    return TABLE[by].astype(str).agg("|".join, axis=1)


def features():
    frame = TABLE[PLAN["features"]].copy()
    if PLAN["question_type"] == "forecast":
        outcome = pd.to_numeric(TABLE[PLAN["outcome"]], errors="coerce")
        key = order_key()
        ordered = np.argsort(key.to_numpy(), kind="stable") if key is not None else None
        series = outcome if ordered is None else outcome.iloc[ordered]
        units = unit_key()
        for lag in range(1, int(PLAN["forecast_lags"]) + 1):
            if units is None:
                shifted = series.shift(lag)
            else:
                grouped = units if ordered is None else units.iloc[ordered]
                shifted = series.groupby(grouped.to_numpy()).shift(lag)
            frame[f"lag_{lag}"] = shifted.reindex(frame.index)
    for column in frame.columns:
        if frame[column].dtype == object or str(frame[column].dtype).startswith("string"):
            frame[column] = frame[column].astype(object).where(frame[column].notna(), np.nan)
    return frame


# ---- the splits the Protocol names --------------------------------------------------------------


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
            blocks = np.array_split(order, origins + 1)
            for f in range(1, origins + 1):
                out.append((0, f - 1, base, np.concatenate(blocks[:f]), blocks[f]))
        else:
            units = unit_key()
            first = pd.Series(key.to_numpy()).groupby(units.to_numpy()).min().sort_values()
            blocks = np.array_split(first.index.to_numpy(), origins + 1)
            for f in range(1, origins + 1):
                before = set(np.concatenate(blocks[:f]))
                now = set(blocks[f])
                train = np.flatnonzero(units.isin(before).to_numpy())
                test = np.flatnonzero(units.isin(now).to_numpy())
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
    return out[:limit] if limit else out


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
    return facts


# ---- a configuration built by the run function -----------------------------------------------


def predicted(est, X):
    if PLAN["kind"] == "binary":
        proba = est.predict_proba(X)
        classes = list(getattr(est, "classes_", [0, 1]))
        return proba[:, classes.index(1)]
    return np.asarray(est.predict(X), dtype=float)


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
    for config in PLAN["configs"]:
        record = {"id": config["id"], "folds": 0, "seconds": 0.0}
        rows = []
        for repeat, fold, seed, train, test in every:
            try:
                est = runfn.build(config["id"], seed)
                if "structure" not in record:
                    record["unfitted"] = not fitted(est)
                    record["structure"] = describe(est)
                    record["seed"] = seed
                tick = time.perf_counter()
                if PLAN["question_type"] == "cluster":
                    a = est.fit(frame.iloc[train]).predict(frame)
                    est2 = runfn.build(config["id"], seed)
                    b = est2.fit(frame.iloc[test]).predict(frame)
                    rows.append(
                        pd.DataFrame(
                            {
                                "row": np.arange(len(frame)),
                                "repeat": repeat,
                                "fold": fold,
                                "value": a,
                                "other": b,
                            }  # fmt: skip
                        )
                    )
                else:
                    keep = ~np.isnan(y[train])
                    fit_x, fit_y = frame.iloc[train[keep]], y[train[keep]]
                    if PLAN["kind"] == "binary":
                        fit_y = fit_y.astype(int)
                    if units is not None and hasattr(est, "cv"):
                        est.fit(fit_x, fit_y, groups=units.iloc[train[keep]].to_numpy())
                    else:
                        est.fit(fit_x, fit_y)
                    test = test[~np.isnan(y[test])]
                    value = predicted(est, frame.iloc[test])
                    rows.append(
                        pd.DataFrame({"row": test, "repeat": repeat, "fold": fold, "value": value})
                    )
                record["seconds"] += time.perf_counter() - tick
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
    keep = np.ones(len(TABLE), dtype=bool)
    for f in filters:
        column = TABLE[f["column"]]
        value = f["value"]
        op = f["op"]
        if op == "in":
            keep &= column.isin(value).to_numpy()
        elif op == "not_in":
            keep &= ~column.isin(value).to_numpy()
        else:
            ops = {
                "==": column == value,
                "!=": column != value,
                "<": column < value,
                "<=": column <= value,
                ">": column > value,
                ">=": column >= value,
            }
            keep &= ops[op].fillna(False).to_numpy()
    return keep


def platform_method(y, out):
    tick = time.perf_counter()
    z = 1.959963984540054
    if PLAN["question_type"] == "compare_groups":
        a, b = mask(PLAN["groups"]["a"]), mask(PLAN["groups"]["b"])
        ya, yb = y[a & ~np.isnan(y)], y[b & ~np.isnan(y)]
        if PLAN.get("adjust_for"):
            import statsmodels.api as sm

            keep = (a | b) & ~np.isnan(y)
            design = pd.get_dummies(TABLE.loc[keep, PLAN["adjust_for"]], drop_first=True)
            design = design.astype(float).fillna(design.astype(float).median())
            design.insert(0, "exposure", a[keep].astype(float))
            fit = sm.OLS(y[keep], sm.add_constant(design, has_constant="add")).fit(cov_type="HC3")
            estimate, se = float(fit.params["exposure"]), float(fit.bse["exposure"])
        else:
            estimate = float(ya.mean() - yb.mean())
            se = float(np.sqrt(ya.var(ddof=1) / len(ya) + yb.var(ddof=1) / len(yb)))
        out["estimate"] = {
            "n_a": int(len(ya)),
            "n_b": int(len(yb)),
            "finite": bool(np.isfinite(estimate) and np.isfinite(se)),
        }
        np.save("estimate.npy", np.array([estimate, estimate - z * se, estimate + z * se]))
    elif PLAN["question_type"] == "describe":
        values = y[~np.isnan(y)]
        estimate = float(values.mean())
        se = float(values.std(ddof=1) / np.sqrt(len(values)))
        out["estimate"] = {
            "n": int(len(values)),
            "finite": bool(np.isfinite(estimate) and np.isfinite(se)),
        }
        np.save("estimate.npy", np.array([estimate, estimate - z * se, estimate + z * se]))
    out["method_seconds"] = round(time.perf_counter() - tick, 4)


def main():
    out = {"rows": int(len(TABLE)), "configs": []}
    y = outcome_values()
    if y is not None:  # written before the run function is loaded; the scorer reads it
        pd.DataFrame({"row": np.arange(len(y)), "y": y}).to_parquet("truth.parquet")
    units = unit_key()
    if units is not None and PLAN.get("paired"):  # the scorer's bootstrap draws whole units
        hashed = pd.util.hash_pandas_object(units, index=False).to_numpy()
        pd.DataFrame({"row": np.arange(len(units)), "unit": hashed}).to_parquet("units.parquet")
    if PLAN["returns"] == "platform_method":
        platform_method(y, out)
    else:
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
