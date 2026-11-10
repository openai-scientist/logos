"""Independent reference generator for the collinearity operation. Run from packages/tables:
uv run --with statsmodels tests/fixtures/collinearity_reference.py

It never imports logos_tables. It writes a seeded table with two near copies, an independent
column and a three-level column, and the variance inflation factors of statsmodels'
``variance_inflation_factor`` over the design with an intercept, the dummies of every level but
the first standing for the categorical column.
"""

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
from statsmodels.stats.outliers_influence import variance_inflation_factor

SEED = 20261105
ROWS = 300


def table() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    base = rng.normal(0, 1, ROWS)
    other = rng.normal(0, 1, ROWS)
    return pd.DataFrame(
        {
            "base": base.round(4),
            "copy": (base + rng.normal(0, 0.1, ROWS)).round(4),
            "mix": (0.5 * base + 0.5 * other + rng.normal(0, 0.5, ROWS)).round(4),
            "free": rng.normal(0, 1, ROWS).round(4),
            "group": rng.choice(["a", "b", "c"], ROWS),
        }
    )


def factors(frame: pd.DataFrame, numeric: list[str], categorical: list[str]) -> dict[str, float]:
    parts = [frame[numeric]] + [
        pd.get_dummies(frame[c], drop_first=True, dtype=float) for c in categorical
    ]
    design = pd.concat(parts, axis=1)
    owner = list(numeric) + [c for c in categorical for _ in range(design.shape[1] - len(numeric))]
    exog = np.column_stack([np.ones(len(design)), design.to_numpy(float)])
    values = [variance_inflation_factor(exog, i + 1) for i in range(design.shape[1])]
    worst: dict[str, float] = {}
    for name, v in zip(owner, values, strict=True):
        worst[name] = max(worst.get(name, 0.0), float(v))
    return worst


def main() -> None:
    frame = table()
    cases = [
        {"numeric": ["base", "copy", "mix", "free"], "categorical": []},
        {"numeric": ["base", "free"], "categorical": []},
        {"numeric": ["base", "copy", "free"], "categorical": ["group"]},
    ]
    for case in cases:
        case["vif"] = factors(frame, case["numeric"], case["categorical"])
    out = {
        "generator": {"statsmodels": statsmodels.__version__, "python": platform.python_version()},
        "table": {c: frame[c].tolist() for c in frame.columns},
        "cases": cases,
    }
    path = Path(__file__).with_name("collinearity_reference.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
