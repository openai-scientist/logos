"""The platform's scorer (BR-ED-16): the only code that turns predictions into metrics.

It runs in its own process after the harness, reads the true values the harness wrote before
it loaded the run function (truth.parquet) and the predictions, and writes scores.json: each
configuration's metrics, fold by fold, and the fingerprint of the environment (BR-ED-18) with the
hashes of the files the run used. The run function never runs in this process, so it cannot
change how it is scored.
Run from the run's folder:  python3 score.py
"""

import hashlib
import json
import os
import platform
import sys
from importlib import metadata

import numpy as np
import pandas as pd

with open("plan.json") as _handle:
    PLAN = json.load(_handle)
FILES = ("harness.py", "score.py", "runfn.py", "plan.json")
LIBRARIES = ("numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "joblib", "threadpoolctl")


def fingerprint():
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    hashes = {}
    for name in FILES:
        if os.path.exists(name):
            with open(name, "rb") as handle:
                hashes[name] = hashlib.sha256(handle.read()).hexdigest()
    env = {
        "python": sys.version.split()[0],
        "system": platform.system(),
        "machine": platform.machine(),
        "libraries": versions,
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "PYTHONHASHSEED")},
    }
    text = json.dumps(env, sort_keys=True)
    env["id"] = hashlib.sha256(text.encode()).hexdigest()[:16]
    return env, hashes


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Separated(ValueError):
    """The logistic recalibration of the outcome on the logit of the prediction has no finite
    answer: every positive is scored above every negative (or the fit does not converge), so the
    slope runs off towards infinity (Albert & Anderson 1984). No number is the honest reading."""


def _recalibration(name, y, p):
    import warnings

    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

    z = _logit(p)
    if z[y == 1].min() > z[y == 0].max():
        raise Separated(name)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerfectSeparationWarning)
        try:
            fit = sm.GLM(y, sm.add_constant(z), family=sm.families.Binomial()).fit()
        except PerfectSeparationWarning as error:
            raise Separated(name) from error
    if not fit.converged or not np.all(np.isfinite(fit.bse)):
        raise Separated(name)
    return float(fit.params[1] if name == "calibration_slope" else fit.params[0])


def metric(name, y, p, other=None):
    from sklearn import metrics as m

    if name == "average_precision":
        return m.average_precision_score(y, p)
    if name == "roc_auc":
        return m.roc_auc_score(y, p)
    if name == "brier":
        return m.brier_score_loss(y, p)
    if name == "log_loss":
        return m.log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1])
    if name in RECALIBRATION:
        return _recalibration(name, np.asarray(y, dtype=float), np.asarray(p, dtype=float))
    if name == "mae":
        return m.mean_absolute_error(y, p)
    if name == "rmse":
        return float(np.sqrt(m.mean_squared_error(y, p)))
    if name == "r2":
        return m.r2_score(y, p)
    if name == "stability":
        return m.adjusted_rand_score(p, other)
    if name == "silhouette":
        return None  # needs the features: read from the harness's run, not here
    raise KeyError(name)


#: read from a fitted recalibration: a constant prediction has no slope to fit
RECALIBRATION = ("calibration_slope", "calibration_intercept")


def score_config(config, truth, path=None, skip=()):
    path = path or f"pred_{config['id']}.parquet"
    if not os.path.exists(path):
        return None
    pred = pd.read_parquet(path)
    folds = []
    for (repeat, fold), part in pred.groupby(["repeat", "fold"], sort=True):
        values = {}
        if PLAN["question_type"] == "cluster":
            names = ["stability"]
            y = None
        else:
            names = PLAN["metrics"]
            if PLAN.get("own_methods") and PLAN["kind"] == "binary":
                names = list(dict.fromkeys([*names, "average_precision", "roc_auc"]))
            y = truth.loc[part["row"].to_numpy(), "y"].to_numpy(dtype=float)
        for name in (n for n in names if n not in skip):
            try:
                if PLAN["question_type"] == "cluster":
                    got = metric(name, None, part["value"].to_numpy(), part["other"].to_numpy())
                else:
                    got = metric(name, y, part["value"].to_numpy(dtype=float))
                values[name] = None if got is None else float(got)
            except Exception as error:  # noqa: BLE001 - one metric fails: its name says why
                values[name] = None
                values[f"{name}.error"] = type(error).__name__
        if PLAN["kind"] == "binary" and y is not None and len(y):
            # the share of positives in the fold: what a guess scores in average precision
            values["prevalence"] = float(np.nanmean(y))
        folds.append({"repeat": int(repeat), "fold": int(fold), "n": int(len(part)), **values})
    return folds


def paired(pair, truth):
    """Execution's confirmation (``PLAN["paired"]``): the difference compared − reference of the
    primary metric on the sealed rows, scored once, and its paired bootstrap: the rows (or, with
    a unit key, the units) drawn again with replacement, both models scored on the same draw
    (Efron & Tibshirani 1993; the cluster bootstrap for repeated units). Only numbers leave."""
    spec = PLAN["paired"]
    name = spec["metric"]
    compared, reference = pair
    paths = [f"pred_{c}.parquet" for c in (compared, reference)]
    if not all(os.path.exists(p) for p in paths):
        return None
    a, b = (pd.read_parquet(p).set_index("row")["value"] for p in paths)
    rows = a.index.intersection(b.index)
    y = truth.loc[rows, "y"].to_numpy(dtype=float)
    pa, pb = a.loc[rows].to_numpy(dtype=float), b.loc[rows].to_numpy(dtype=float)
    keep = ~np.isnan(y)
    y, pa, pb, rows = y[keep], pa[keep], pb[keep], rows[keep]
    groups = None
    if os.path.exists("units.parquet"):  # the harness's unit of each row, as a hash
        groups = pd.read_parquet("units.parquet").set_index("row").loc[rows, "unit"].to_numpy()

    def diff(take):
        return float(metric(name, y[take], pa[take]) - metric(name, y[take], pb[take]))

    whole = np.arange(len(y))
    estimate = diff(whole)
    rng = np.random.default_rng(int(spec["seed"]))
    draws = []
    if groups is None:
        for _ in range(int(spec["draws"])):
            try:
                draws.append(diff(rng.integers(0, len(y), size=len(y))))
            except ValueError:  # a draw with one class only: no metric, not counted
                continue
    else:
        labels, inverse = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inverse == i) for i in range(len(labels))]
        for _ in range(int(spec["draws"])):
            chosen = rng.integers(0, len(labels), size=len(labels))
            try:
                draws.append(diff(np.concatenate([members[i] for i in chosen])))
            except ValueError:
                continue
    return {
        "compared": compared,
        "reference": reference,
        "metric": name,
        "estimate": estimate,
        "rows": int(len(y)),
        "units": None if groups is None else int(len(np.unique(groups))),
        "draws": draws,
        "seed": int(spec["seed"]),
    }


def main():
    env, hashes = fingerprint()
    out = {"environment": env, "hashes": hashes, "configs": {}}
    if PLAN["returns"] == "platform_method":
        if os.path.exists("estimate.npy"):
            estimate = np.load("estimate.npy")
            out["estimate"] = {"finite": bool(np.isfinite(estimate).all())}
            if PLAN.get("mode") == "full":
                # Execution reads the estimate and its 95% interval; the dry run never does
                out["estimate"]["values"] = [float(v) for v in estimate[:3]]
    else:
        truth = pd.read_parquet("truth.parquet").set_index("row")
        for config in PLAN["configs"]:
            out["configs"][config["id"]] = score_config(config, truth)
        # the constant prediction the harness wrote for every split: what any model must beat
        floor = score_config({"id": "floor"}, truth, "floor.parquet", skip=RECALIBRATION)
        if floor:
            out["floor"] = floor
        if PLAN.get("mode") == "full" and PLAN.get("paired"):
            out["paired"] = [paired(p, truth) for p in PLAN["paired"]["pairs"]]
    with open("scores.json", "w") as handle:
        json.dump(out, handle)
    print(json.dumps({"scored": len(out["configs"]), "ok": True}))


main()
