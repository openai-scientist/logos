"""The aggregates behind the figures a plan promised, computed beside the predictions.

Runs in the sandbox after the platform's harness and scorer, in its own process, on what they
wrote: the predictions on the test folds (or the sealed rows) and the true values. Nothing it
writes is a row: each number is over at least ``min_rows`` rows, on grids fixed here and not
chosen from the result. It changes no score; a figure it cannot make says why.
Run from the run's folder:  python3 curves.py
"""

import json
import os

import numpy as np
import pandas as pd

with open("plan.json") as _handle:
    PLAN = json.load(_handle)
with open("curves_plan.json") as _handle:
    MIN_ROWS = int(json.load(_handle)["min_rows"])
#: the shares of cases (or of non-cases) at which a ranking curve is read
SHARES = [round(0.05 * i, 2) for i in range(1, 21)]
#: the predicted risks at which acting is weighed
THRESHOLDS = [0.01, 0.02, 0.05] + [round(0.05 * i, 2) for i in range(2, 20)]
TENTHS = 10


def number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def over_folds(found):
    """The mean of a curve over the folds, with its lowest and highest fold."""
    out = []
    for x in SHARES:
        got = [f[x] for f in found if f.get(x) is not None]
        if got:
            out.append({"x": x, "y": number(np.mean(got)), "low": number(min(got)),
                        "high": number(max(got)), "folds": len(got)})  # fmt: skip
    return out


def ranking(y, p):
    """(precision at each recall, true positive rate at each false positive rate) of one fold;
    None with too few cases or non-cases to read without pointing at one."""
    from sklearn.metrics import precision_recall_curve, roc_curve

    cases = int(y.sum())
    if min(cases, len(y) - cases) < MIN_ROWS:
        return None
    precision, recall, _ = precision_recall_curve(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    pr, roc = {}, {}
    for x in SHARES:
        reached = np.flatnonzero(recall >= x - 1e-12)
        pr[x] = float(precision[reached[-1]])  # recall falls along the array
        roc[x] = float(np.interp(x, fpr, tpr))
    return pr, roc


def tenths(p, *columns):
    """The rows cut into tenths of the prediction, tenths with equal predictions kept whole and
    small ones joined to the one before."""
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    cuts = [0]
    for part in np.array_split(np.arange(len(p)), TENTHS)[1:]:
        if not len(part):
            continue
        at = int(np.searchsorted(ranked, ranked[part[0]], side="left"))
        if at - cuts[-1] >= MIN_ROWS and len(p) - at >= MIN_ROWS:
            cuts.append(at)
    for a, b in zip(cuts, [*cuts[1:], len(p)], strict=True):
        rows = order[a:b]
        yield [p[rows], *(c[rows] for c in columns)]


def binary(pred, truth):
    folds = []
    for _, part in pred.groupby(["repeat", "fold"], sort=True):
        y = truth.loc[part["row"].to_numpy(), "y"].to_numpy(dtype=float)
        folds.append((y, part["value"].to_numpy(dtype=float)))
    read = [r for r in (ranking(y, p) for y, p in folds) if r is not None]
    # each repeat scores every row once, so a repeat pools its folds; the first one is shown
    first = pred[pred["repeat"] == pred["repeat"].min()]
    y = truth.loc[first["row"].to_numpy(), "y"].to_numpy(dtype=float)
    p = first["value"].to_numpy(dtype=float)
    out = {"rows": int(len(y)), "cases": int(y.sum())}
    if read:
        out["pr"] = over_folds([r[0] for r in read])
        out["roc"] = over_folds([r[1] for r in read])
    if len(y) >= 2 * MIN_ROWS:
        out["calibration"] = [
            {"predicted": number(q.mean()), "observed": number(o.mean()), "n": int(len(o))}
            for q, o in tenths(p, y)
        ]
    points = []
    for t in THRESHOLDS:
        acted = p >= t
        n, tp = int(acted.sum()), float(y[acted].sum())
        shown = n >= MIN_ROWS and y.sum() >= MIN_ROWS
        weight = t / (1 - t)
        points.append({
            "threshold": t,
            "flagged": number(n / len(y)) if n == 0 or n >= MIN_ROWS else None,
            "precision": number(tp / n) if shown else None,
            "recall": number(tp / y.sum()) if shown else None,
            "net_benefit": number((tp - (n - tp) * weight) / len(y)) if n == 0 or shown else None,
            "act_on_all": number((y.sum() - (len(y) - y.sum()) * weight) / len(y)),
        })  # fmt: skip
    out["thresholds"] = points
    return out


def continuous(pred, truth):
    first = pred[pred["repeat"] == pred["repeat"].min()]
    y = truth.loc[first["row"].to_numpy(), "y"].to_numpy(dtype=float)
    p = first["value"].to_numpy(dtype=float)
    out = {"rows": int(len(y)), "residuals": [], "origins": []}
    for q, o in tenths(p, y):
        wide = len(o) >= 4 * MIN_ROWS
        out["residuals"].append({
            "predicted": number(q.mean()), "observed": number(o.mean()), "n": int(len(o)),
            "low": number(np.quantile(o, 0.1)) if wide else None,
            "high": number(np.quantile(o, 0.9)) if wide else None,
        })  # fmt: skip
    for fold, part in first.groupby("fold", sort=True):
        o = truth.loc[part["row"].to_numpy(), "y"].to_numpy(dtype=float)
        q = part["value"].to_numpy(dtype=float)
        if len(o) >= MIN_ROWS:
            out["origins"].append({
                "origin": int(fold) + 1, "n": int(len(o)), "observed": number(o.mean()),
                "predicted": number(q.mean()), "error": number(np.abs(o - q).mean()),
            })  # fmt: skip
    return out


def clusters(pred):
    """How many rows each cluster of the first resample's model holds."""
    first = pred[(pred["repeat"] == pred["repeat"].min()) & (pred["fold"] == pred["fold"].min())]
    sizes = first["value"].value_counts().sort_index()
    return {
        "sizes": [
            {"cluster": int(k) + 1, "n": int(v) if v >= MIN_ROWS else None}
            for k, v in sizes.items()
        ]
    }


def main():
    out = {"min_rows": MIN_ROWS, "configs": {}, "failed": {}}
    if PLAN["returns"] != "platform_method":
        truth = pd.read_parquet("truth.parquet").set_index("row")
        for config in PLAN["configs"]:
            path = f"pred_{config['id']}.parquet"
            if not os.path.exists(path):
                out["failed"][config["id"]] = "no predictions"
                continue
            pred = pd.read_parquet(path)
            try:
                if PLAN["question_type"] == "cluster":
                    made = clusters(pred)
                elif PLAN["kind"] == "binary":
                    made = binary(pred, truth)
                else:
                    made = continuous(pred, truth)
                out["configs"][config["id"]] = made
            except Exception as error:  # noqa: BLE001 - one figure fails, the scores stand
                out["failed"][config["id"]] = type(error).__name__
    with open("curves.json", "w") as handle:
        json.dump(out, handle)
    print(json.dumps({"configs": len(out["configs"]), "ok": True}))


if __name__ == "__main__":
    main()
