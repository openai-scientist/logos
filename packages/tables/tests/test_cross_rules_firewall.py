"""The answer of ``cross_rules`` leaves through the firewall and reads the outcome by its empty
cells only."""

import numpy as np
import pandas as pd
from logos_contract.jobs import TableAsk, TableCall

from logos_tables.firewall import WITHHELD, answer_screened
from logos_tables.tiers import InfoTier, refused_before_unseal, tier_of

ARGS = {
    "anchors": ["pay"],
    "categorical": ["job"],
    "min_cell": 5,
    "min_rows": 30,
}


def _frame() -> pd.DataFrame:
    job = np.array(["Student"] * 60 + ["Employed"] * 140 + ["Rare"] * 2, dtype=object)
    pay = np.where(job == "Student", np.nan, 5.0)
    pay[:1] = 9.0
    return pd.DataFrame({"job": job, "pay": pay})


def test_the_candidates_and_their_level_labels_pass_the_firewall():
    ask = TableAsk(
        filename="t.csv",
        calls=[TableCall(op="cross_rules", args={**ARGS, "mask_only": ["pay"]})],
    )
    (answer,) = answer_screened(_frame(), ask)
    assert answer.get("error") != WITHHELD
    (rule,) = answer["candidates"]
    assert (rule["family"], rule["columns"], rule["params"]) == (
        "not_asked",
        ["job", "pay"],
        {"levels": ["Student"]},
    )


def test_the_years_a_band_of_age_allows_pass_the_firewall():
    bands = ["18-24 years old", "25-34 years old", "35-44 years old"]
    exp = np.full(300, 3.0)
    exp[:2] = 20.0  # more years of work than a person of 18 to 24 who started at 15 can have
    frame = pd.DataFrame({"age": np.repeat(bands, 100), "exp": exp})
    args = {
        **ARGS,
        "anchors": ["exp"],
        "categorical": ["age"],
        "years": ["exp"],
        "start_age": 15,
        "violation_max": 0.2,
    }
    ask = TableAsk(filename="t.csv", calls=[TableCall(op="cross_rules", args=args)])
    (answer,) = answer_screened(frame, ask)
    assert answer.get("error") != WITHHELD
    (rule,) = [r for r in answer["candidates"] if r["family"] == "conditional_max"]
    assert rule["params"]["limits"][0] == ["18-24 years old", 9.0]


def test_a_level_of_fewer_than_min_cell_rows_is_never_in_the_answer():
    frame = _frame()
    ask = TableAsk(filename="t.csv", calls=[TableCall(op="cross_rules", args=ARGS)])
    (answer,) = answer_screened(frame, ask)
    assert "Rare" not in str(answer)
    # positive control: the label of a level with enough rows does appear
    assert "Student" in str(answer)


def test_an_outcome_read_by_its_empty_cells_stays_at_the_lowest_tier():
    call = TableCall(op="cross_rules", args={**ARGS, "mask_only": ["pay"]})
    assert tier_of(call, outcome="pay", exposure="job") == InfoTier.I1
    ask = TableAsk(filename="t.csv", calls=[call], outcome="pay", exposure="job")
    assert refused_before_unseal(ask) == [False]


def test_an_outcome_whose_values_are_read_is_refused_before_unseal():
    call = TableCall(
        op="cross_rules",
        args={**ARGS, "numeric": ["pay", "other"], "categorical": ["job"]},
    )
    assert tier_of(call, outcome="pay", exposure="job") > InfoTier.I2
    ask = TableAsk(filename="t.csv", calls=[call], outcome="pay", exposure="job")
    assert refused_before_unseal(ask) == [True]
