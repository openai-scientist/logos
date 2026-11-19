"""The answer of ``cross_rules`` leaves through the firewall and reads the outcome by its empty
cells only."""

import numpy as np
import pandas as pd
from logos_contract.jobs import TableAsk, TableCall

from logos_tables.firewall import answer_screened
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
