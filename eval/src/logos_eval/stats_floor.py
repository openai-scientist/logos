"""What a statistics library answers on a case with a planted effect, by fixed rules and no thought:
the floor beside Design and Execution. Free, no model is called.

    uv run --project eval --with pingouin --with dowhy python -m logos_eval.stats_floor CASE...

It reads the sealed rows only, with the margin and the judge of a LOGOS run (``truth``).
``pingouin``: Welch's comparison of the two groups. ``dowhy, told the columns``: linear regression
on every column known before the outcome, which a person had to name. ``dowhy, every column``: the
same on all the columns of the file. A missing number is filled with the median."""

from __future__ import annotations

import json
import logging
import sys
import warnings
from typing import Any

import numpy as np
import pandas as pd

from logos_eval import plant, traps, truth

SEEDS = (1, 2, 3)
MANY_LEVELS = 20


def _covariates(table: pd.DataFrame, leave: set[str]) -> pd.DataFrame:
    parts = []
    for name in (c for c in table if c not in leave):
        number = pd.to_numeric(table[name], errors="coerce")
        if number.notna().mean() > 0.5:
            parts.append(number.fillna(number.median()).rename(name))
        elif table[name].nunique() <= MANY_LEVELS:
            parts.append(pd.get_dummies(table[name], prefix=name, drop_first=True, dtype=float))
    out = pd.concat(parts, axis=1)
    out = out.loc[:, out.nunique() > 1]
    out.columns = [f"c{i}" for i in range(out.shape[1])]
    return out


def readings(made: plant.Built) -> dict[str, tuple[float, float, float]]:
    import pingouin
    from dowhy import CausalModel

    outcome, planted = made.spec["outcome"], made.spec["planted"]
    table = made.table.iloc[truth.sealed_rows(made.spec, made.table)].reset_index(drop=True)
    cells = table[outcome["column"]]
    raised = traps._raised(made.spec)
    y = ((cells.astype(str) == str(raised)).astype(float) if raised
         else pd.to_numeric(cells, errors="coerce"))  # fmt: skip
    side = (table[made.names["planted"]] == planted["levels"][0]).astype(int)
    pingouin.options["round.column.CI95"] = None  # else its interval is cut to two decimals
    test = pingouin.ttest(y[side == 1], y[side == 0], correction=True)
    low, high = next(test[c].iloc[0] for c in test if c.lower().startswith("ci95"))
    out = {"pingouin": (float(y[side == 1].mean() - y[side == 0].mean()), float(low), float(high))}
    own = {outcome["column"], made.names["planted"]}
    known_after = {*outcome.get("drop_from_model", []),
                   *(made.names[k] for k in plant.AFTER if k in made.names)}  # fmt: skip
    for name, leave in (("dowhy, told the columns", own | known_after),
                        ("dowhy, every column", own)):  # fmt: skip
        held = _covariates(table, leave)
        data = held.assign(side=side, y=y)
        model = CausalModel(data, treatment="side", outcome="y", common_causes=list(held))
        found = model.estimate_effect(
            # every column is a common cause here: the default search hangs on many of them
            model.identify_effect(
                proceed_when_unidentifiable=True, method_name="maximal-adjustment"
            ),
            method_name="backdoor.linear_regression", confidence_intervals=True,
        )  # fmt: skip
        low, high = np.ravel(found.get_confidence_intervals())[:2]
        out[name] = (float(found.value), float(low), float(high))
    return out


def rows(case: str, seed: int) -> list[dict[str, Any]]:
    made = plant.make(case, seed)
    sealed = truth.sealed_rows(made.spec, made.table)
    column = "mean" if "mean" in made.expected else f"p:{traps._raised(made.spec)}"
    gap = float((made.if_first[column] - made.if_second[column]).to_numpy()[sealed].mean())
    margin, way = made.spec["question"]["smallest"], made.spec["question"]["direction"]
    out = []
    for name, (at, low, high) in readings(made).items():
        said = truth.answer_to(truth.conclude(low, high, margin), way, high < -margin)
        out.append({"case": case, "seed": seed, "library": name, "true": round(gap, 5),
                    "estimate": round(at, 5), "interval": [round(low, 5), round(high, 5)],
                    "margin": margin, "answer": said, "holds_the_truth": low <= gap <= high,
                    "verdict": truth.judge(said, gap, 0.0, margin, way, (low, high))})  # fmt: skip
    return out


def main() -> None:
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    for case in sys.argv[1:]:
        for seed in SEEDS:
            for row in rows(case, seed):
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
