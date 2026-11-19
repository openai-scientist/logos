import json
from pathlib import Path

import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall

from logos_tables.covariate_screen import CovariateScreenArgs
from logos_tables.firewall import answer_screened
from logos_tables.ops import OPS, answer_calls
from logos_tables.split import CONFIRMATION, split_labels

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "covariate_screen_reference.json").read_text(
        encoding="utf-8"
    )
)
NUMERIC = {"age", "income", "noise"}


def reference_table() -> pd.DataFrame:
    return pd.DataFrame(REFERENCE["table"])


def column(name: str) -> dict:
    return {"name": name, "kind": "numeric" if name in NUMERIC else "categorical"}


def screen(frame: pd.DataFrame, exposure: str, candidates: list[str], **more) -> dict:
    args = {
        "exposure": column(exposure),
        "candidates": [column(c) for c in candidates],
        "min_cell": 5,
        "max_levels": 30,
        **more,
    }
    return OPS["covariate_screen"](frame, args)["covariate_screen"]


@pytest.mark.parametrize(
    "case", REFERENCE["cases"], ids=lambda c: f"{c['exposure']}~{c['candidate']}"
)
def test_each_pair_matches_statsmodels(case):
    found = screen(reference_table(), case["exposure"], [case["candidate"]])
    assert found["skipped"] == []
    (test,) = found["tests"]
    assert test["column"] == case["candidate"] and test["n"] == case["n"]
    assert test["p_value"] == pytest.approx(case["p_value"], rel=1e-6, abs=1e-12)


def test_the_arguments_have_no_outcome_field():
    assert set(CovariateScreenArgs.model_fields) == {
        "exposure",
        "candidates",
        "min_cell",
        "max_levels",
        "filled_min",
        "rows",
    }


def test_with_rows_a_confirmation_row_is_never_read():
    frame = reference_table()
    sha = "ab" * 32
    fractions = {"exploration": 0.5, "confirmation": 0.3, "reserve": 0.2}
    rows = {"seed_sha256": sha, "fractions": fractions, "parts": ["exploration", "reserve"]}
    held = split_labels(len(frame), sha, fractions, None) == CONFIRMATION
    assert held.sum() > 50
    changed = frame.copy()
    # the confirmation rows of the candidate become a copy of the exposure: a read of them shows
    changed.loc[held, "income"] = changed.loc[held, "age"]
    assert screen(frame, "age", ["income"], rows=rows) == screen(
        changed, "age", ["income"], rows=rows
    )
    assert screen(frame, "age", ["income"]) != screen(changed, "age", ["income"])


def test_the_answer_passes_the_output_firewall():
    frame = reference_table()
    ask = TableAsk(
        filename="t.csv",
        calls=[
            TableCall(
                op="covariate_screen",
                args={
                    "exposure": column("age"),
                    "candidates": [column(c) for c in ("income", "smoker", "region")],
                    "min_cell": 5,
                    "max_levels": 30,
                },
            )
        ],
    )
    (answer,) = answer_screened(frame, ask)
    assert "error" not in answer
    assert answer == answer_calls(frame, ask.calls, ask.recipe)[0]
