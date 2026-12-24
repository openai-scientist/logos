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
        # row order is the order, and a rolling split follows it; on the sealed part the
        # development rows come first, so their positions are that order too
        ordered = PLAN["scheme"].startswith("rolling") or PLAN["scheme"] == "sealed_part"
        return pd.Series(np.arange(len(TABLE)), index=TABLE.index) if ordered else None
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
    keep = np.ones(len(TABLE), dtype=bool)
    for f in filters:
        column = TABLE[f["column"]]
        value = f["value"]
        op = f["op"]
        if op in ("<", "<=", ">", ">="):  # a size may come as text: "5"
            value = float(value)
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


def left_out(design, y, units, logistic, effect):
    """The estimate and the jackknife that leaves one unit out at a time (the cluster-robust
    CV3 variance: MacKinnon, Nielsen & Webb 2023). ``effect(theta, design)`` is the estimate each
    row contributes to, averaged over the rows. A linear model is refitted exactly without each
    unit from its cross-products; a logistic one by one Newton step from the whole fit."""
    if logistic:
        import statsmodels.api as sm

        theta = np.asarray(sm.GLM(y, design, family=sm.families.Binomial()).fit().params)
        mu = 1 / (1 + np.exp(-design @ theta))
        weight, score = mu * (1 - mu), design * (y - mu)[:, None]
    else:
        theta = np.linalg.lstsq(design, y, rcond=None)[0]
        weight, score = np.ones(len(y)), design * (y - design @ theta)[:, None]
    whole = (design * weight[:, None]).T @ design
    each = effect(theta, design)
    _, codes = np.unique(units, return_inverse=True)
    order = np.argsort(codes, kind="stable")
    parts = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    without = []
    for rows in parts:
        x = design[rows]
        less = whole - (x * weight[rows][:, None]).T @ x
        moved = theta - np.linalg.lstsq(less, score[rows].sum(axis=0), rcond=None)[0]
        kept = effect(moved, design)
        without.append((kept.sum() - kept[rows].sum()) / (len(y) - len(rows)))
    return float(each.mean()), np.array(without), parts


def by_unit(design, y, units, logistic, effect, side):
    """(estimate, standard error, degrees of freedom, facts) over independent units. When each
    unit is on one side only, each side keeps its own spread and the degrees of freedom are
    Welch's (Satterthwaite 1946), so a side with few units is not hidden by the other."""
    estimate, without, parts = left_out(design, y, units, logistic, effect)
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
    spread = va**2 / (ga - 1) + vb**2 / (gb - 1)
    df = (va + vb) ** 2 / spread if spread > 0 else float(g - 2)
    return estimate, float(np.sqrt(va + vb)), float(df), facts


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


def own_estimator(written, keep):
    """The estimator the design locked, as a function of (the outcome, the group)."""
    space = {"__name__": "estimator"}
    exec(compile(written["code"], "estimator.py", "exec"), space)  # noqa: S102 - in the sandbox
    adjust = list(PLAN.get("adjust_for") or [])
    rows = TABLE.loc[keep, list(dict.fromkeys([*adjust, *written["columns"]]))].copy()
    if adjust and PLAN.get("fill_covariates"):
        rows[adjust] = filled(rows[adjust])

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


def two_means(values, side):
    """The difference of two means and Welch's standard error."""
    a, b = values[side == 1], values[side == 0]
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)) if va + vb > 0 else 1
    return float(a.mean() - b.mean()), float(np.sqrt(va + vb)), float(df)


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


def rehearse(ask, values, side, units, draws=200, seconds=15.0, held=None):
    """How often the interval of a method leaves out the truth where the truth is known. The
    labels are drawn again (whole units together when a unit is on one side only), so there is no
    difference; where the rows have an order, an outcome with the same values whose neighbours are
    alike meets the study's own labels moved along the rows; and a difference is planted, to see
    it come back at its size. Drawing the labels again also cuts what ties the groups to the columns
    ``held`` equal, so a method that forgets those columns passes it: with them, the study's own
    labels meet an outcome made of the columns the groups differ on, and of nothing the group
    does. None of it reads a result of the study."""
    from scipy import signal, stats

    rng = np.random.default_rng(20260101)
    level = 1 - float(PLAN.get("alpha") or 0.05) / 2
    whole = None
    if units is not None:
        _, codes = np.unique(units, return_inverse=True)
        share = np.bincount(codes, weights=side) / np.bincount(codes)
        whole = share if np.isin(share, (0, 1)).all() else None
    ranked = np.sort(values)

    def redrawn():
        return values, rng.permutation(side) if whole is None else rng.permutation(whole)[codes]

    def alike():
        path = signal.lfilter([1.0], [1.0, -0.95], rng.normal(size=len(values) + 200))[200:]
        return ranked[np.argsort(np.argsort(path))], np.roll(side, int(rng.integers(len(side))))

    def differ():
        noise = rng.permutation(values)
        if PLAN["kind"] != "binary":
            return noise + float(values.std()) * apart, side
        share = float(np.clip(values.mean(), 0.02, 0.98))
        odds = np.log(share / (1 - share)) + 0.8 * apart
        return (rng.random(len(values)) < 1 / (1 + np.exp(-odds))).astype(float), side

    found = {}
    cases = {"no_difference": redrawn, **({"rows_alike": alike} if PLAN.get("ordered") else {})}
    if held is not None and held.shape[1]:
        # what the groups differ on: the side as the held columns predict it, in a straight line
        with_one = np.column_stack([np.ones(len(side)), held])
        apart = with_one @ np.linalg.lstsq(with_one, side, rcond=None)[0]
        if apart.std() > 0:
            apart = (apart - apart.mean()) / apart.std()
            cases["groups_differ"] = differ
    for name, make in cases.items():
        start, missed, done, halves = time.perf_counter(), 0, 0, []
        while done < draws and time.perf_counter() - start < seconds:
            estimate, se, df = ask(*make())
            halves.append(stats.t.ppf(level, df) * se)
            missed += not abs(estimate) <= halves[-1]
            done += 1
        # a share of a few draws says nothing: at least forty, or no share
        # ``half_width``: of two methods that miss as they should, the narrower says more
        found[name] = {"draws": done, "missed": round(missed / done, 3) if done >= 40 else None,
                       "half_width": float(f"{np.median(halves):.3g}")}
    spread = float(values.std())
    if PLAN["kind"] != "binary" and spread > 0:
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


def platform_method(y, out):
    """The estimate of a registered method, its standard error over the independent units, and
    the degrees of freedom of its interval. What was computed is said in ``method``, so a reader
    can hold it against the plan."""
    from scipy import stats

    tick = time.perf_counter()
    units = unit_key()
    repeated = units is not None and bool(units.duplicated().any())
    units = units.to_numpy() if repeated else None
    facts, side, held, logistic, times = {}, None, None, False, []
    if PLAN["question_type"] == "compare_groups":
        a, b = mask(PLAN["groups"]["a"]), mask(PLAN["groups"]["b"])
        keep = (a | b) & ~np.isnan(y)
        if PLAN.get("adjust_for") and not PLAN.get("fill_covariates"):  # complete cases
            keep &= TABLE[PLAN["adjust_for"]].notna().all(axis=1).to_numpy()
        side = a[keep].astype(float)
        values = y[keep]
        facts = {"n_a": int(side.sum()), "n_b": int((1 - side).sum())}
        columns = [side, np.ones(len(values))]
        if PLAN.get("adjust_for"):
            # read over every row of the file, so one order of day and month holds for them all
            whole = timed(TABLE[PLAN["adjust_for"]])
            times = [c for c in whole if whole[c].dtype != TABLE[c].dtype]
            more = held_equal(filled(whole.loc[keep]))
            more = more.loc[:, more.nunique() > 1]
            # centred and scaled: the same model, better conditioned
            columns += [((c - c.mean()) / c.std()).to_numpy() for _, c in more.items()]
            logistic = PLAN["kind"] == "binary"
        design = np.column_stack(columns)
        if PLAN.get("adjust_for"):  # as they are, not their curves: a straight adjustment is fair
            straight = [c for c in more.columns if "~" not in str(c)]
            held = ((more[straight] - more[straight].mean()) / more[straight].std()).to_numpy()
    elif PLAN["question_type"] == "describe":
        keep = ~np.isnan(y)
        values = y[keep]
        facts = {"n": int(len(values))}
        design = np.ones((len(values), 1))
    else:
        return

    def effect(theta, rows):
        if side is None or not logistic:
            return np.full(len(rows), theta[0])
        as_a, as_b = rows.copy(), rows.copy()
        as_a[:, 0], as_b[:, 0] = 1.0, 0.0
        return 1 / (1 + np.exp(-as_a @ theta)) - 1 / (1 + np.exp(-as_b @ theta))

    written, calibration = PLAN.get("own_estimator"), {}
    held_before, tasks = PLAN.get("rehearsed") or {}, {}

    def rehearsed(method, seconds=15.0):
        among = units[keep] if repeated else None
        few = as_many_as_answer(keep, among)
        rows = keep.copy()
        rows[keep] = few
        return rehearse(
            own_estimator(method, rows), values[few], side[few],
            None if among is None else among[few], seconds=seconds,
            held=None if held is None else held[few],
        ) | {"rows": int(few.sum())}  # fmt: skip

    if min(facts.values()) < 2:
        estimate, se, df = float("nan"), float("nan"), 1
        method = "Not computed: a side has fewer than two rows with the outcome"
    elif written:
        estimate = se = float("nan")
        df, method = 1, f"The estimator written for this study ({written['id']}), t interval"
        try:
            ask = own_estimator(written, keep)
            estimate, se, df = ask(values, side)
            if PLAN["mode"] == "dry" and side is not None:
                tasks["own"] = lambda: rehearsed(written)
        except Exception as error:  # noqa: BLE001 - the code of the study: its error is told
            out["estimate_error"] = failed(error)
    elif repeated:
        estimate, se, df, found = by_unit(design, values, units[keep], logistic, effect, side)
        facts.update(found)
        how = "each group's" if "units_a" in found else "the"
        method = f"over {how} units, leaving one unit out at a time (CV3), t interval"
    else:
        import statsmodels.api as sm

        if logistic:
            fit = sm.GLM(values, design, family=sm.families.Binomial()).fit()
            each = effect(fit.params, design)
            slope = np.array([
                (effect(fit.params + h, design).mean() - effect(fit.params - h, design).mean())
                / 2e-5
                for h in np.eye(design.shape[1]) * 1e-5
            ])  # fmt: skip
            estimate = float(each.mean())
            se = float(np.sqrt(slope @ fit.cov_params() @ slope + each.var(ddof=1) / len(each)))
            df = len(values) - design.shape[1]
            method = "by the delta method on the model's covariance"
        elif PLAN.get("adjust_for"):
            fit = sm.OLS(values, design).fit(cov_type="HC3")
            estimate, se = float(fit.params[0]), float(fit.bse[0])
            df = len(values) - design.shape[1]
            method = "from heteroscedasticity-robust (HC3) standard errors"
        elif side is not None:
            ya, yb = values[side == 1], values[side == 0]
            va, vb = ya.var(ddof=1) / len(ya), yb.var(ddof=1) / len(yb)
            estimate, se = float(ya.mean() - yb.mean()), float(np.sqrt(va + vb))
            spread = va**2 / (len(ya) - 1) + vb**2 / (len(yb) - 1)
            df = float((va + vb) ** 2 / spread) if spread > 0 else len(values) - 2
            method = "by Welch's method (unequal spreads)"
            if PLAN["kind"] != "binary":
                # on a skewed outcome a small group's spread is read too low exactly when its
                # mean is (they move together), and Welch's interval then misses on that side;
                # Student's pooled spread is read on every row. The plan fixes this rule before
                # any outcome is read: the wider of the two intervals, so each one's coverage
                # holds (a bootstrap of the rows misses the same way: it never sees the values
                # the small group lacks)
                na, nb = len(ya), len(yb)
                pooled = ((na - 1) * ya.var(ddof=1) + (nb - 1) * yb.var(ddof=1)) / (na + nb - 2)
                student = float(np.sqrt(pooled * (1 / na + 1 / nb)))
                level = 1 - float(PLAN.get("alpha") or 0.05) / 2
                welch = float(stats.t.ppf(level, df)) * se
                if float(stats.t.ppf(level, na + nb - 2)) * student > welch:
                    se, df = student, na + nb - 2
                    method = (
                        "by Student's method (pooled spread), the wider of Student's and Welch's "
                        "intervals"
                    )
                else:
                    method = (
                        "by Welch's method (unequal spreads), the wider of Welch's and Student's "
                        "intervals"
                    )
        else:
            estimate = float(values.mean())
            se = float(values.std(ddof=1) / np.sqrt(len(values)))
            df = len(values) - 1
            method = "from the spread over the rows, t interval"
    if PLAN["mode"] == "dry" and side is not None and not (repeated or PLAN.get("adjust_for")):
        calibration["platform"] = rehearse(two_means, values, side, None)
    others = (PLAN.get("beside") or []) if min(facts.values()) >= 2 else []
    for other in others:  # dry only: the ways run beside, rehearsed on the same rows
        try:
            if side is None:  # a description has no difference to rehearse: that it runs is read
                own_estimator(other, keep)(values, None)
                continue
            tasks["own:" + other["id"]] = lambda other=other: rehearsed(
                other, seconds=min(15.0, 60.0 / len(others))
            )
        except Exception as error:  # noqa: BLE001 - told, and the main method goes on
            calibration["own:" + other["id"]] = {"error": failed(error)}
    # a way rehearsed before on the same rows and the same plan gives the same again
    calibration |= {name: held_before[name] for name in tasks if name in held_before}
    calibration |= side_by_side({n: t for n, t in tasks.items() if n not in held_before})
    if "error" in calibration.get("own", {}):
        out["estimate_error"] = calibration.pop("own")["error"]
    # enough to rebuild the number elsewhere: a live check rebuilt it with straight lines
    curves = (
        "each number with ten values or more as a restricted cubic spline, knots at its 5th, "
        "35th, 65th and 95th percentiles; a level each for a category"
        + (f"; {', '.join(times)} as days" if times else "")
    )
    model = (
        "Logistic regression on the group and the adjusted columns, standardized over the rows "
        f"(g-computation); {curves}" if logistic
        else f"Linear regression on the group and the adjusted columns; {curves}"
        if PLAN.get("adjust_for")
        else "Difference of the two means or shares" if side is not None
        else "Mean or share over the rows"
    )  # fmt: skip
    level = 1 - float(PLAN.get("alpha") or 0.05) / 2
    half = float(stats.t.ppf(level, df)) * se if np.isfinite(se) else float("nan")
    out["estimate"] = {
        **facts,
        "df": float(df),
        "method": f"{model}; interval {method}" if np.isfinite(se) and not written else method,
        "finite": bool(np.isfinite(estimate) and np.isfinite(se)),
        **({"calibration": calibration} if calibration else {}),
        **({"error": error} if (error := out.pop("estimate_error", None)) else {}),
    }
    np.save("estimate.npy", np.array([estimate, estimate - half, estimate + half]))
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
