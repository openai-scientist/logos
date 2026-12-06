"""Independent reference generator for the partial_association operation. Run from
packages/tables: uv run --with statsmodels tests/fixtures/partial_association_reference.py

It never imports logos_tables. It writes a seeded table and, for each case, the F test of
statsmodels' ``compare_f_test`` between two least-squares fits of the fitted column: on the given
columns (every power and product of the given columns of numbers up to the third, a column of
labels by its levels) and on those with the tested column added; the partial R squared is the
drop of the residual sum of squares over the first one's. Each case also holds the power of
that test at level 0.05 against a stated partial R squared (``AGAINST``), from statsmodels'
``FTestPowerF2`` with Cohen's f² = R²/(1 − R²).
"""

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.formula.api as smf
from statsmodels.stats.power import FTestPowerF2

SEED = 20261119
ROWS = 400
AGAINST = 0.02
CUBIC = "x + y + I(x**2) + I(y**2) + I(x*y) + I(x**3) + I(y**3) + I(x**2*y) + I(x*y**2)"


def table() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    cause = rng.choice(["mild", "moderate", "severe"], ROWS)
    level = pd.Series(cause).map({"mild": 0, "moderate": 1, "severe": 2}).to_numpy()
    early = rng.normal(0, 1, ROWS)
    x = 1 + 0.8 * level + rng.normal(0, 1, ROWS)
    y = 2 + 0.7 * x + 0.9 * level + 0.8 * early + rng.normal(0, 1, ROWS)
    mark = x - y + rng.normal(0, 1, ROWS)
    return pd.DataFrame(
        {
            "x": x.round(4),
            "y": y.round(4),
            "early": early.round(4),
            "cause": cause,
            "flag": np.where(mark > np.quantile(mark, 0.8), "yes", "no"),
            "site": rng.choice(["n", "s", "e"], ROWS),
        }
    )


#: (column, anchor, given, fitted, formula of the given columns, the tested term)
CASES = [
    ("early", "cause", ["x", "y"], "early", CUBIC, "C(cause)"),
    ("flag", "early", ["x", "y"], "early", CUBIC, "C(flag)"),
    ("flag", "cause", ["x", "y"], "flag01", CUBIC, "C(cause)"),
    ("y", "early", ["x"], "early", "x + I(x**2) + I(x**3)", "y"),
    ("early", "cause", ["x", "y", "site"], "early", f"{CUBIC} + C(site)", "C(cause)"),
]


def main() -> None:
    frame = table()
    data = frame.assign(flag01=(frame["flag"] == "yes").astype(float))
    cases = []
    for column, anchor, given, fitted, base, term in CASES:
        small = smf.ols(f"{fitted} ~ {base}", data).fit()
        large = smf.ols(f"{fitted} ~ {base} + {term}", data).fit()
        f, p, df = large.compare_f_test(small)
        cases.append(
            {
                "column": column,
                "anchor": anchor,
                "given": given,
                "statistic": float(f),
                "p_value": float(p),
                "df": int(df),
                "df_resid": int(large.df_resid),
                "partial_r2": float((small.ssr - large.ssr) / small.ssr),
                "n": int(large.nobs),
                "against": AGAINST,
                "power": float(
                    FTestPowerF2().power(
                        AGAINST / (1 - AGAINST), int(df), int(large.df_resid), 0.05
                    )
                ),
            }
        )
    out = {
        "generator": {
            "statsmodels": statsmodels.__version__,
            "python": platform.python_version(),
            "seed": SEED,
        },
        "table": frame.to_dict(orient="list"),
        "cases": cases,
    }
    path = Path(__file__).with_name("partial_association_reference.json")
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
