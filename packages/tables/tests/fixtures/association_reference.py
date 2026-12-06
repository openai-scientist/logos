"""Independent reference generator for the exposure scan. Run from packages/tables:
uv run --with statsmodels tests/fixtures/association_reference.py

It never imports logos_tables. It writes a seeded table and, for each outcome and exposure, the
coefficient, standard error and two-sided p of statsmodels OLS with the same adjustment: HC3
covariance for independent rows, and covariance clustered by unit for the clustered table (both
with ``use_t=True``). For the exposure of labels ``team`` it writes the Wald F of its level
indicators (the first sorted level is the reference) from ``f_test``, its p and its degrees of
freedom. ``team`` is drawn from its own generator, so the other columns keep their values.
"""

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm

SEED = 20260211
ROWS = 240


def table() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    unit = np.repeat(np.arange(ROWS // 4), 4)
    shared = rng.normal(0, 0.7, ROWS // 4)[unit]
    age = rng.normal(40, 10, ROWS).round(2)
    site = rng.choice(["n", "s", "e"], ROWS)
    flag = rng.binomial(1, 0.4, ROWS).astype(float)
    score = (rng.normal(50, 12, ROWS) + shared * 5).round(2)
    pay = (0.3 * flag + 0.02 * age + 0.1 * (site == "s") + shared + rng.normal(0, 1, ROWS)).round(3)
    frame = pd.DataFrame(
        {"unit": unit, "age": age, "site": site, "flag": flag, "score": score, "pay": pay}
    )
    frame.loc[rng.choice(ROWS, 12, replace=False), "age"] = np.nan
    frame.loc[rng.choice(ROWS, 9, replace=False), "pay"] = np.nan
    frame.loc[rng.choice(ROWS, 7, replace=False), "site"] = None
    labels = np.random.default_rng(SEED + 1)
    frame["team"] = labels.choice(["red", "green", "blue"], ROWS)
    frame.loc[labels.choice(ROWS, 8, replace=False), "team"] = None
    return frame


def design(frame: pd.DataFrame, exposure: str, covariates: list[str]) -> pd.DataFrame:
    parts = [frame[exposure]]
    for name in covariates:
        if not pd.api.types.is_numeric_dtype(frame[name]):
            dummies = pd.get_dummies(frame[name], drop_first=True, dtype=float)
            dummies[frame[name].isna()] = np.nan
            parts.append(dummies)
        else:
            parts.append(frame[name])
    return sm.add_constant(pd.concat(parts, axis=1), prepend=True)


def fit(frame: pd.DataFrame, outcome: str, exposure: str, covariates: list[str], cluster: bool):
    x = design(frame, exposure, covariates)
    keep = ~(x.isna().any(axis=1) | frame[outcome].isna())
    model = sm.OLS(frame.loc[keep, outcome], x.loc[keep])
    if cluster:
        found = model.fit(
            cov_type="cluster", cov_kwds={"groups": frame.loc[keep, "unit"]}, use_t=True
        )
    else:
        found = model.fit(cov_type="HC3", use_t=True)
    return {
        "exposure": exposure,
        "outcome": outcome,
        "estimate": float(found.params[exposure]),
        "se": float(found.bse[exposure]),
        "p_value": float(found.pvalues[exposure]),
        "n": int(keep.sum()),
    }


def levels(frame: pd.DataFrame, outcome: str, covariates: list[str], cluster: bool):
    """The Wald test of the indicators of ``team`` with the covariates of ``outcome``."""
    team = pd.get_dummies(frame["team"], prefix="team", drop_first=True, dtype=float)
    team[frame["team"].isna()] = np.nan
    parts = [team]
    for name in covariates:
        if pd.api.types.is_numeric_dtype(frame[name]):
            parts.append(frame[name])
        else:
            dummies = pd.get_dummies(frame[name], prefix=name, drop_first=True, dtype=float)
            dummies[frame[name].isna()] = np.nan
            parts.append(dummies)
    x = sm.add_constant(pd.concat(parts, axis=1), prepend=True)
    keep = ~(x.isna().any(axis=1) | frame[outcome].isna())
    model = sm.OLS(frame.loc[keep, outcome], x.loc[keep])
    if cluster:
        found = model.fit(
            cov_type="cluster", cov_kwds={"groups": frame.loc[keep, "unit"]}, use_t=True
        )
    else:
        found = model.fit(cov_type="HC3", use_t=True)
    names = list(team.columns)
    restriction = np.zeros((len(names), x.shape[1]))
    for row, name in enumerate(names):
        restriction[row, list(x.columns).index(name)] = 1.0
    test = found.f_test(restriction)
    return {
        "exposure": "team",
        "outcome": outcome,
        "statistic": float(np.squeeze(test.fvalue)),
        "p_value": float(test.pvalue),
        "df_num": int(test.df_num),
        "df_denom": int(test.df_denom),
        "n": int(keep.sum()),
        "levels": int(frame.loc[keep, "team"].nunique()),
    }


def main() -> None:
    frame = table()
    adjust = {"pay": ["age", "site"], "score": ["site"]}
    exposures = ["age", "flag", "score", "pay"]
    cases = {}
    for name, cluster in (("independent", False), ("clustered", True)):
        tests = []
        for outcome, covariates in adjust.items():
            for exposure in exposures:
                if exposure == outcome:
                    continue
                kept = [c for c in covariates if c != exposure]
                tests.append(fit(frame, outcome, exposure, kept, cluster))
        cases[name] = tests
    labelled = {
        name: [
            levels(frame, outcome, covariates, cluster) for outcome, covariates in adjust.items()
        ]
        for name, cluster in (("independent", False), ("clustered", True))
    }
    out = {
        "generator": {
            "seed": SEED,
            "statsmodels": statsmodels.__version__,
            "python": platform.python_version(),
        },
        "adjust": adjust,
        "exposures": exposures,
        "table": json.loads(frame.to_json(orient="columns")),
        "cases": cases,
        "levels": labelled,
    }
    path = Path(__file__).with_name("association_reference.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
