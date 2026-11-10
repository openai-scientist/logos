import numpy as np
import pandas as pd
from logos_contract.jobs import TableAsk, TableCall

from logos_tables.firewall import answer_gated, answer_screened
from logos_tables.scramble import SCRAMBLE_IMPOSSIBLE, scrambled
from logos_tables.tiers import REFUSED_BEFORE_UNSEAL, InfoTier, tier_of


def related(*names: str) -> TableCall:
    """A joint read of the named columns."""
    columns = [{"name": n, "kind": "numeric"} for n in names]
    args = {"columns": columns, "related": list(names), "min_cell": 5, "max_levels": 5}
    return TableCall(op="relations", args=args)


def related_frame(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x": x,
            "y": 2 * x + rng.normal(size=n),
            "z": rng.normal(size=n),
            "g": np.where(np.arange(n) < n // 2, "a", "b"),
        }
    )


def gated_ask(**changes) -> TableAsk:
    return TableAsk(
        filename="t.csv", calls=[related("y", "z")], outcome="y", exposure="x", **changes
    )


def test_an_outcome_covariate_read_is_refused_when_the_exposure_is_not_scrambled():
    frame = related_frame()
    found = answer_gated(frame, gated_ask())
    assert found == [{"error": REFUSED_BEFORE_UNSEAL}]  # positive control for the allowed case
    assert answer_screened(frame, gated_ask()) == found


def test_the_same_read_passes_the_firewall_when_the_exposure_is_scrambled():
    frame = related_frame()
    found = answer_screened(frame, gated_ask(scramble_exposure=True, scramble_seed=5))
    assert "error" not in found[0] and "correlation" in found[0]


def test_a_scrambled_ask_still_refuses_a_read_of_the_outcome_with_the_exposure():
    call = related("y", "x")
    both = TableAsk(
        filename="t.csv",
        calls=[call],
        outcome="y",
        exposure="x",
        scramble_exposure=True,
    )
    assert tier_of(call, outcome="y", exposure="x") == InfoTier.I4
    assert answer_gated(related_frame(), both) == [{"error": REFUSED_BEFORE_UNSEAL}]


def test_a_scramble_that_the_table_cannot_give_answers_every_call_with_an_error():
    wrong = gated_ask(scramble_exposure=True, scramble_within=["missing"])
    assert answer_gated(related_frame(), wrong) == [{"error": SCRAMBLE_IMPOSSIBLE}]
    assert answer_screened(related_frame(), wrong) == [{"error": SCRAMBLE_IMPOSSIBLE}]
    unnamed = TableAsk(
        filename="t.csv", calls=[related("y", "z")], outcome="y", scramble_exposure=True
    )
    assert answer_gated(related_frame(), unnamed) == [{"error": SCRAMBLE_IMPOSSIBLE}]


def test_the_scramble_breaks_the_relation_and_keeps_the_values_and_the_groups():
    frame = related_frame()
    out = scrambled(frame, "x", [], seed=1)
    assert abs(np.corrcoef(frame["x"], frame["y"])[0, 1]) > 0.8  # positive control: it is related
    assert abs(np.corrcoef(out["x"], out["y"])[0, 1]) < 0.2
    assert sorted(out["x"]) == sorted(frame["x"])
    assert (out.drop(columns="x") == frame.drop(columns="x")).all().all()
    inside = scrambled(frame, "x", ["g"], seed=1)
    for _, rows in frame.groupby("g").indices.items():
        assert sorted(inside["x"].iloc[rows]) == sorted(frame["x"].iloc[rows])
    assert not inside["x"].equals(frame["x"])
    assert scrambled(frame, "x", [], seed=1)["x"].equals(out["x"])  # the seed fixes it
