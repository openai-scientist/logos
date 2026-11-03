"""Independent reference generator for the covariate screen. Run from packages/tables:
uv run --with statsmodels tests/fixtures/covariate_screen_reference.py

It never imports logos_tables. It writes a seeded table with missing cells and, for each pair of
an exposure and a candidate column, the two-sided p of statsmodels over the rows that hold both:
the slope t test of OLS for two numbers, ``ttest_ind`` with unequal variances for a number across
two groups, the F test of ``anova_lm`` for a number across three groups, and Pearson's chi-square
of ``Table.test_nominal_association`` for two categorical columns.
"""

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.weightstats import ttest_ind

SEED = 20261104
ROWS = 400


def table() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    age = rng.normal(40, 10, ROWS).round(2)
    income = (0.8 * age + rng.normal(0, 12, ROWS)).round(2)
    noise = rng.normal(0, 1, ROWS).round(3)
    region = rng.choice(["n", "s", "e"], ROWS, p=[0.3, 0.4, 0.3])
    smoker = np.where(rng.random(ROWS) < 1 / (1 + np.exp(-(age - 40) / 8)), "yes", "no")
    tier = np.where(income + rng.normal(0, 8, ROWS) > 32, "high", "low")
    frame = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "noise": noise,
            "region": region,
            "smoker": smoker,
            "tier": tier,
        }
    )
    frame.loc[rng.choice(ROWS, 25, replace=False), "income"] = np.nan
    frame.loc[rng.choice(ROWS, 20, replace=False), "region"] = None
    frame.loc[rng.choice(ROWS, 15, replace=False), "smoker"] = None
    frame.loc[rng.choice(ROWS, 10, replace=False), "noise"] = np.nan
    return frame


# (exposure, candidate)
PAIRS = [
    ("age", "income"),
    ("age", "noise"),
    ("age", "smoker"),
    ("age", "region"),
    ("smoker", "income"),
    ("smoker", "tier"),
    ("region", "tier"),
    ("region", "income"),
]


def p_value(frame: pd.DataFrame, exposure: str, candidate: str) -> tuple[float, int]:
    pair = frame[[exposure, candidate]].dropna()
    x, c = pair[exposure], pair[candidate]
    numeric = [pd.api.types.is_numeric_dtype(s) for s in (x, c)]
    if all(numeric):
        fit = smf.ols(f"{candidate} ~ {exposure}", pair).fit()
        return float(fit.pvalues[exposure]), len(pair)
    if any(numeric):
        number, group = (exposure, candidate) if numeric[0] else (candidate, exposure)
        levels = sorted(pair[group].unique())
        if len(levels) == 2:
            first, second = (pair.loc[pair[group] == k, number] for k in levels)
            return float(ttest_ind(first, second, usevar="unequal")[1]), len(pair)
        anova = sm.stats.anova_lm(smf.ols(f"{number} ~ C({group})", pair).fit())
        return float(anova["PR(>F)"].iloc[0]), len(pair)
    result = sm.stats.Table(pd.crosstab(x, c)).test_nominal_association()
    return float(result.pvalue), len(pair)


def main() -> None:
    frame = table()
    cases = []
    for exposure, candidate in PAIRS:
        p, n = p_value(frame, exposure, candidate)
        cases.append({"exposure": exposure, "candidate": candidate, "p_value": p, "n": n})
    out = {
        "generator": {
            "python": platform.python_version(),
            "statsmodels": statsmodels.__version__,
        },
        "table": json.loads(frame.to_json(orient="columns")),
        "cases": cases,
    }
    path = Path(__file__).with_name("covariate_screen_reference.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
