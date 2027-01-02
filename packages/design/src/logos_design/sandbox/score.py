"""The platform's scorer: the only code that turns predictions into metrics.

It runs in its own process after the harness, reads the true values the harness wrote before
it loaded the run function (truth.parquet) and the predictions, and writes scores.json: each
configuration's metrics, fold by fold, and the fingerprint of the environment with the
hashes of the files the run used. The run function never runs in this process, so it cannot
change how it is scored.
Run from the run's folder:  python3 score.py
"""

import contextlib
import hashlib
import json
import os
import platform
import sys
from importlib import metadata
from statistics import NormalDist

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


def roc_auc(y, p):
    """The share of pairs of a positive and a negative row that the scores put in the right order,
    a tie counting half (Mann & Whitney 1947): what scikit-learn gives, without its checks of the
    input. The bootstrap asks for it thousands of times, and those checks were 95% of its time."""
    from scipy.stats import rankdata

    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if np.isnan(y).any() or np.isnan(p).any():
        raise ValueError("ROC AUC of a missing value")  # as scikit-learn does
    yes = y == 1
    a, b = int(yes.sum()), int((~yes).sum())
    if not a or not b:
        return float("nan")  # one class alone has no pair
    return float((rankdata(p)[yes].sum() - a * (a + 1) / 2) / (a * b))


def average_precision(y, p):
    """Average precision as scikit-learn reads it, but with tied scores read in every order they
    could come in, on average (McSherry & Najork 2008). Read as one threshold, a constant model
    scores the share of positives, while a model that ranks at random scores more on few rows
    (precision is noisy at the top): two models that know nothing would differ. Read on average
    over the orders, both expect the same, and untied scores read as before. Rows with no positive
    have none to rank: no number, where scikit-learn says 0 for every model."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if np.isnan(y).any() or np.isnan(p).any():
        raise ValueError("average precision of a missing value")  # as scikit-learn does
    total = y.sum()
    if not len(y) or total == 0:
        return float("nan")
    order = np.argsort(-p, kind="stable")
    ranked, hits = p[order], y[order]
    starts = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(ranked)])
    positives = np.add.reduceat(hits, starts)
    group = np.repeat(np.arange(len(starts)), sizes)
    at = np.arange(len(ranked)) - starts[group] + 1  # the place within its tied group
    n, k = sizes[group], positives[group]
    # given a positive at place j of a group of n with k positives, the positives before it in
    # the group are hypergeometric, (j - 1)(k - 1)/(n - 1) on average
    share = np.where(n > 1, (k - 1) / np.maximum(n - 1, 1), 0.0)
    above = (np.cumsum(positives) - positives)[group]
    precision = (above + 1 + (at - 1) * share) / (starts[group] + at)
    return float((k / n * precision).sum() / total)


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


def written():
    """The metric written for this study: its function ``score(y, prediction)``."""
    space = {"__name__": "own_metric"}
    exec(PLAN["own_metric"]["code"], space)  # noqa: S102 - locked with the plan, seen by the person
    return space["score"]


def written_wrong(truth):
    """Why the metric written for the study cannot be read, None when it can: it scores the truth
    itself above the truth mixed up, on its own side, and says the same twice."""
    y = truth["y"].dropna().to_numpy(dtype=float)
    mixed = np.random.default_rng(0).permutation(y)
    try:
        score = written()
        exact, again, luck = (float(score(y.copy(), p.copy())) for p in (y, y, mixed))
    except Exception as error:  # noqa: BLE001 - the study's own code: say what went wrong
        return f"score() stopped with {type(error).__name__}: {str(error)[:200]}"
    if not np.isfinite([exact, again, luck]).all():
        return "score() gave no finite number"
    if exact != again:
        return "score() gave two numbers for the same rows"
    if (exact >= luck) if PLAN["own_metric"]["lower"] else (exact <= luck):
        side = "lower" if PLAN["own_metric"]["lower"] else "higher"
        return (f"{side} is said to be better, yet the right answers score {exact:.4g} and the "
                f"same answers mixed up score {luck:.4g}")  # fmt: skip
    return None


def metric(name, y, p, other=None):
    from sklearn import metrics as m

    if name == (PLAN.get("own_metric") or {}).get("name"):
        return written()(y, p)
    if name == "average_precision":
        return average_precision(y, p)
    if name == "roc_auc":
        return roc_auc(y, p)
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
                # one class in a fold gives no ROC AUC: no number, never one to average
                values[name] = float(got) if got is not None and np.isfinite(got) else None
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
    rows = a.index.intersection(b.index).intersection(truth.index)
    y = truth.loc[rows, "y"].to_numpy(dtype=float)
    pa, pb = a.loc[rows].to_numpy(dtype=float), b.loc[rows].to_numpy(dtype=float)
    keep = ~np.isnan(y)
    y, pa, pb, rows = y[keep], pa[keep], pb[keep], rows[keep]
    kinds = []
    if os.path.exists("units.parquet"):  # the harness's units of each row, the main one first
        units = pd.read_parquet("units.parquet").set_index("row").loc[rows]
        kinds = [units[c].to_numpy() for c in units]

    def diff(take):
        return float(metric(name, y[take], pa[take]) - metric(name, y[take], pb[take]))

    estimate = diff(np.arange(len(y)))

    def drawn_again(groups):
        """The difference on the rows, or on the whole units of ``groups``, drawn again. A draw
        with one class only has no metric: it is left out and counted (scikit-learn raised on it
        before 1.6 and gives NaN since)."""
        rng = np.random.default_rng(int(spec["seed"]))
        if groups is not None:
            labels, inverse = np.unique(groups, return_inverse=True)
            members = [np.flatnonzero(inverse == i) for i in range(len(labels))]
        draws = []
        for _ in range(int(spec["draws"])):
            if groups is None:
                take = rng.integers(0, len(y), size=len(y))
            else:
                chosen = rng.integers(0, len(labels), size=len(labels))
                take = np.concatenate([members[i] for i in chosen])
            with contextlib.suppress(ValueError):
                draws.append(diff(take))
        return [d for d in draws if np.isfinite(d)], rng

    def width(found):
        return np.ptp(np.quantile(found[0], [0.025, 0.975])) if found[0] else np.inf

    # of units that cross, the kind whose draws spread the most; forecasts made several steps
    # ahead share what happens between, so rows that near are drawn together, and are one unit
    ahead = int(PLAN.get("horizon") or 1)
    if not kinds and ahead > 1:
        kinds = [np.arange(len(y)) // ahead]
    groups = kinds[0] if kinds else None
    draws, rng = max((drawn_again(g) for g in kinds or [None]), key=width)
    counted = len(y) if groups is None else len(np.unique(groups))
    alpha = float(PLAN.get("alpha") or 0.05)
    draws = for_few(estimate, draws, counted, alpha)
    if draws and 2 < counted <= int(spec["draws"]) and kinds:
        half = one_out(diff, groups, alpha)
        draws, _ = reach(estimate, draws, half, alpha)
    found = {
        "compared": compared,
        "reference": reference,
        "metric": name,
        "estimate": estimate,
        "rows": int(len(y)),
        "units": None if groups is None else int(counted),
        "draws": draws,
        **({"no_metric": left} if (left := int(spec["draws"]) - len(draws)) else {}),
        "seed": int(spec["seed"]),
    }
    if name == "average_precision" and len(draws) and y.sum() > 0:
        found.update(guess_floor(estimate, draws, y, rng, ranks=len(np.unique(pb)) > 1,
                                 alpha=alpha))  # fmt: skip
    return found


#: most levels a subgroup is read in, as in the harness
LEVELS = 30


def in_levels(pair, truth):
    """The same difference of the two models in each level of what ``levels.parquet`` holds, by the
    method of the main number, and one test that it is the same in them all: Cochran's Q on the
    levels' estimates, each with the spread its interval shows. A difference between levels is read
    from that test alone (Wang et al. 2007). Where a unit has rows in two levels there is none."""
    from scipy import stats

    made = [f"pred_{c}.parquet" for c in pair]
    if not all(os.path.exists(p) for p in ["levels.parquet", *made]):
        return []
    for p in made:  # the rows both models were scored on: the sealed ones
        truth = truth[truth.index.isin(pd.read_parquet(p)["row"])]
    table, out = pd.read_parquet("levels.parquet").reindex(truth.index), []
    units = None
    if os.path.exists("units.parquet"):
        units = pd.read_parquet("units.parquet").set_index("row").reindex(truth.index)
    elif (ahead := int(PLAN.get("horizon") or 1)) > 1:  # the near rows ``paired`` draws together
        units = pd.DataFrame({"unit": np.arange(len(truth)) // ahead}, index=truth.index)
    alpha = float(PLAN.get("alpha") or 0.05)
    for column in table:
        cells = table[column][truth["y"].notna()]
        blank, cells = int(cells.isna().sum()), cells.dropna()
        names = sorted(cells.unique())
        found = {"column": column, "levels": [], "p": None, "why": None,
                 **({"blank": blank} if blank else {})}  # fmt: skip
        out.append(found)
        if len(names) > LEVELS:
            found["why"] = f"{column} takes {len(names)} values: it has no few levels to read"
            continue
        read = []
        for name in names:
            rows = cells.index[cells == name]
            level = {"level": str(name), "n": int(len(rows))}
            found["levels"].append(level)
            try:
                got = paired(pair, truth.loc[rows])
            except Exception:  # noqa: BLE001 - one level without an answer leaves the others
                got = None
            draws = np.sort(got["draws"]) if got else []
            enough = len(draws) >= 0.9 * int(PLAN["paired"]["draws"])
            if not enough or not np.isfinite(got["estimate"]) or np.ptp(draws) == 0:
                level["why"] = "too few rows, or too few of one class, to score the models on"
                continue
            low = draws[int(np.floor(alpha / 2 * len(draws)))]
            high = draws[min(len(draws) - 1, int(np.ceil((1 - alpha / 2) * len(draws))) - 1)]
            level |= {"estimate": got["estimate"], "low": float(low), "high": float(high)}
            read.append((got["estimate"], (high - low) / (2 * stats.norm.ppf(1 - alpha / 2))))
        if len(read) < 2:
            found["why"] = "fewer than two levels have an estimate"
        elif units is not None and any(
            cells.groupby(units.loc[cells.index, u]).nunique().gt(1).any() for u in units
        ):
            found["why"] = (
                "a unit has rows in more than one level, so the levels are not independent and "
                "their difference is not tested"
            )
        else:
            at, se = np.array(read).T
            weight = 1 / se**2
            apart = (weight * (at - (weight * at).sum() / weight.sum()) ** 2).sum()
            found["p"] = float(stats.chi2.sf(apart, len(read) - 1))
    return out


def for_few(estimate, draws, n, alpha=0.05):
    """The draws of ``n`` units (or rows) moved away from the estimate by what a percentile
    interval leaves out: it is the normal interval with a spread over n, not n - 1, where a t
    interval is right (the expanded percentile interval: Hesterberg 2015). With 6 units it missed
    the truth in 14% of simulated studies where 5% is meant; with hundreds nothing changes."""
    from scipy import stats

    if n < 2:
        return draws
    wider = stats.t.ppf(1 - alpha / 2, n - 1) / stats.norm.ppf(1 - alpha / 2)
    wider *= np.sqrt(n / (n - 1))
    return [float(estimate + wider * (d - estimate)) for d in draws]


def one_out(diff, groups, alpha=0.05):
    """Half the interval of the jackknife that leaves one unit out at a time. How many spreads wide
    is read from the units themselves (the symmetric bootstrap-t, Hall 1988, of what each one
    moves): t on n - 1 counts every unit as equal, and where a few err far more than the rest it is
    too narrow. Never under that t, nor over the t of 3 degrees: a draw that holds one unit many
    times over has no spread, and would leave any study open. RMSE, 1200 to 2400 simulated studies
    a cell, missed where 5% is meant, by t alone and by this: units alike 4% and 3% to 4%, as wide
    within 2% from 30 units on (6 units: 12% wider); uneven (lognormal errors, spread 0.7) 7% to
    11% and 4% to 7.5%, 15% to 25% wider; more uneven still (spread 1, 12 units or more) 6% to 13%
    and 3% to 9%. In ROC AUC what is known rests on the units of the rarer class: 8 units with 2 of
    it miss in 10% either way."""
    from scipy import stats

    labels, inverse = np.unique(groups, return_inverse=True)
    left = np.array([diff(np.flatnonzero(inverse != i)) for i in range(len(labels))])
    left = left[np.isfinite(left)]
    n = len(left)
    if n < 3:
        return 0.0
    moved = left - left.mean()
    se = np.sqrt((n - 1) / n * (moved**2).sum())
    again = moved[np.random.default_rng(0).integers(0, n, size=(1999, n))]
    spread = np.maximum(again.std(axis=1, ddof=1) / np.sqrt(n), 1e-12 * (se or 1.0))
    wide = np.quantile(np.abs(again.mean(axis=1)) / spread, 1 - alpha, method="higher")
    least, most = (stats.t.ppf(1 - alpha / 2, df) for df in (n - 1, min(3, n - 1)))
    return float(np.clip(wide, least, most) * se)


def reach(estimate, draws, floor, alpha=0.05):
    """The draws with each side of their interval at least ``floor`` from the estimate: the tail
    beyond that side's end is moved out to it. It only widens; also whether it did."""
    out = np.asarray(draws, dtype=float)
    ordered = np.sort(out)
    # the ends of the percentile interval, as Execution reads them
    low = ordered[int(np.floor(alpha / 2 * len(ordered)))]
    high = ordered[min(len(ordered) - 1, int(np.ceil((1 - alpha / 2) * len(ordered))) - 1)]
    below, above = out <= low, out >= high
    if all_equal := low == high:  # no spread at all: each half goes to its side
        below, above = np.arange(len(out)) < len(out) / 2, np.arange(len(out)) >= len(out) / 2
    widened = False
    if low > estimate - floor or all_equal:  # the draws at and below the low end move to it
        out[below] += (estimate - floor) - low
        widened = True
    if high < estimate + floor or all_equal:
        out[above] += (estimate + floor) - high
        widened = True
    return ([float(d) for d in out] if widened else draws), widened


def guess_floor(estimate, draws, y, rng, ranks=False, guesses=200, alpha=0.05):
    """Average precision on few positives: a draw of the rows never puts a positive at the top
    when none was there, so the bootstrap is narrow exactly when a model was unlucky, and the
    interval missed 0 in 36 of 400 studies of two models that know nothing (the bench's
    calibration, 200 sealed rows). Each side of the interval is made at least as wide as the
    spread two models that know nothing show on these outcomes (``guesses`` random orders: one
    against a constant reference, the difference of two when the reference ranks too, ``ranks``;
    ``reach``); the rule is the plan's, fixed before any row is read, and only widens. Returns
    what was done, for the result to say."""

    def guess():
        return average_precision(y, rng.random(len(y)))

    spread = float(np.std([guess() - (guess() if ranks else 0.0) for _ in range(guesses)]))
    out, widened = reach(estimate, draws, NormalDist().inv_cdf(1 - alpha / 2) * spread, alpha)
    return {"guess_spread": spread, "widened": widened, **({"draws": out} if widened else {})}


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
        if PLAN.get("own_metric") and (wrong := written_wrong(truth)):
            out["own_metric"] = wrong
        # the constant prediction the harness wrote for every split: what any model must beat
        floor = score_config({"id": "floor"}, truth, "floor.parquet", skip=RECALIBRATION)
        if floor:
            out["floor"] = floor
        if PLAN.get("mode") == "full" and PLAN.get("paired"):
            out["paired"] = [
                found and {**found, **({"subgroups": by} if (by := in_levels(p, truth)) else {})}
                for p in PLAN["paired"]["pairs"]
                for found in [paired(p, truth)]
            ]
    with open("scores.json", "w") as handle:
        json.dump(out, handle)
    print(json.dumps({"scored": len(out["configs"]), "ok": True}))


main()
