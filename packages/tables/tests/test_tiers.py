import numpy as np
import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall

from logos_tables.firewall import answer_gated, answer_screened
from logos_tables.split import PART_NAMES, split_labels
from logos_tables.tiers import (
    REFUSED_BEFORE_UNSEAL,
    InfoTier,
    refused_before_unseal,
    tier_of,
)


def screen(*candidates: str) -> TableCall:
    column = lambda n: {"name": n, "kind": "numeric"}  # noqa: E731
    return TableCall(
        op="covariate_screen",
        args={
            "exposure": column("x"),
            "candidates": [column(c) for c in candidates],
            "min_cell": 5,
            "max_levels": 5,
        },
    )


def test_the_reads_of_an_operation_give_its_tier():
    assert tier_of(screen("z")) == InfoTier.I1
    assert tier_of(TableCall(op="hash")) == InfoTier.I1
    assert tier_of(screen("y"), outcome="y") == InfoTier.I4  # the exposure is in the group
    assert tier_of(screen("z"), outcome="y") == InfoTier.I1
    icc = TableCall(op="unit_icc", args={"column": "y", "unit": "id", "max_levels": 5})
    assert tier_of(TableCall(op="overlap", args={"column": "y"}), outcome="y") == InfoTier.I2
    assert tier_of(icc, outcome="y", exposure="x") == InfoTier.I2  # the unit is a key
    assert tier_of(icc, outcome="y") == InfoTier.I2
    by_exposure = TableCall(op="unit_icc", args={**icc.args, "unit": "x"})
    assert tier_of(by_exposure, outcome="y", exposure="x") == InfoTier.I4  # keyed by the exposure


def test_rows_with_the_confirmation_part_read_at_the_highest_tier():
    rows = {"seed_sha256": "0" * 64, "fractions": {}, "parts": ["confirmation"]}
    call = TableCall(
        op="relations",
        args={"columns": [], "related": ["y", "x"], "min_cell": 5, "max_levels": 5, "rows": rows},
    )
    assert tier_of(call, outcome="y", exposure="x") == InfoTier.I5


def _scan(parts: list[str] | None, op: str = "exposure_scan") -> TableCall:
    args = {"outcomes": ["y"], "exposures": ["x"], "min_rows": 30, "min_cell": 5}
    if op == "partial_association":
        args = {"column": "w", "anchors": ["a"], "given": ["x", "y"]}
    if op in ("residuals", "influence", "spread", "form"):
        args = {"program": {"outcome": ["y"], "exposure": ["x"], "covariates": ["w"]}}
    if parts is not None:
        args["rows"] = {"seed_sha256": "0" * 64, "fractions": {}, "parts": parts}
    return TableCall(op=op, args=args)


def test_the_exploration_scan_alone_reads_an_outcome_relation_before_unseal():
    allowed = _scan(["exploration"])
    assert tier_of(allowed) == InfoTier.I4
    for op in ("residuals", "influence", "spread", "form"):
        diagnosis = _scan(["exploration"], op)
        assert tier_of(diagnosis) == InfoTier.I4
        assert refused_before_unseal(TableAsk(filename="t.csv", calls=[diagnosis])) == [False]
    relation = TableCall(
        op="relations",
        args={"columns": [], "related": ["y", "x"], "min_cell": 5, "max_levels": 5},
    )
    # the same tier stays refused for any other operation, whatever its rows
    ask = TableAsk(filename="t.csv", calls=[allowed, relation], outcome="y", exposure="x")
    assert tier_of(relation, outcome="y", exposure="x") == InfoTier.I4
    assert refused_before_unseal(ask) == [False, True]


@pytest.mark.parametrize(
    ("parts", "op"),
    [
        (None, "exposure_scan"),
        (["confirmation"], "exposure_scan"),
        (["reserve"], "exposure_scan"),
        (["exploration", "reserve"], "exposure_scan"),
        (["confirmation"], "partial_association"),
        *[
            (parts, op)
            for op in ("residuals", "influence", "spread", "form")
            for parts in (None, ["confirmation"], ["exploration", "reserve"])
        ],
    ],
)
def test_a_scan_of_any_other_rows_is_the_highest_tier_and_refused_before_unseal(parts, op):
    call = _scan(parts, op)
    assert tier_of(call) == InfoTier.I5  # even when the run names no outcome
    ask = TableAsk(filename="t.csv", calls=[call])
    assert refused_before_unseal(ask) == [True]


@pytest.mark.parametrize("unsealed", [False, True])
def test_only_before_unseal_is_an_outcome_read_refused(unsealed):
    leak = TableCall(op="leakage", args={"outcome": "y", "threshold": 0.5})
    calls = [leak, screen("z"), screen("y"), TableCall(op="hash")]
    ask = TableAsk(filename="t.csv", calls=calls, unsealed=unsealed, outcome="y", exposure="x")
    assert refused_before_unseal(ask) == ([False] * 4 if unsealed else [False, False, True, False])
    assert REFUSED_BEFORE_UNSEAL.startswith("outcome_before_unseal")


def test_the_engine_held_path_refuses_as_the_runner_does():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0] * 20, "y": [3.0, 1.0, 2.0] * 20})
    screen_xy = screen("y")
    ask = TableAsk(
        filename="t.csv", calls=[screen_xy, TableCall(op="hash")], outcome="y", exposure="x"
    )
    found = answer_screened(frame, ask)
    assert found[0] == {"error": REFUSED_BEFORE_UNSEAL}
    assert answer_gated(frame, ask) == found
    after = answer_screened(frame, ask.model_copy(update={"unsealed": True}))
    assert after[0] != {"error": REFUSED_BEFORE_UNSEAL} and "covariate_screen" in after[0]


def _outcome_within(population: list[str], parts: list[str] | None = None) -> TableCall:
    args = {
        "columns": [{"name": "y", "kind": "numeric"}],
        "population": [{"variable": v, "min": 60} for v in population],
        "min_cell": 5,
        "max_levels": 5,
    }
    if parts is not None:
        args["rows"] = {"seed_sha256": "0" * 64, "fractions": {}, "parts": parts}
    return TableCall(op="relations", args=args)


@pytest.mark.parametrize(
    ("population", "parts", "tier"),
    [
        ([], None, InfoTier.I2),  # the outcome alone
        (["age"], None, InfoTier.I3),  # within a population another column picks, every row
        (["age"], ["confirmation"], InfoTier.I3),
        (["age"], ["exploration", "reserve"], InfoTier.I2),  # rows set aside to be read
        (["x"], ["exploration"], InfoTier.I4),  # picked by the exposure, whatever the rows
    ],
)
def test_the_outcome_within_a_population_is_its_relation_with_the_filter(population, parts, tier):
    assert tier_of(_outcome_within(population, parts), outcome="y", exposure="x") == tier


def test_before_the_lock_the_outcome_alone_is_read_on_the_exploration_rows():
    seed, fractions = "cd" * 32, {"exploration": 0.3, "confirmation": 0.55, "reserve": 0.15}
    labels = split_labels(600, seed, fractions, None, None, [])
    exploring = labels == next(c for c, name in PART_NAMES.items() if name == "exploration")
    # the outcome is 100 on the exploration rows and 0 on every other row
    frame = pd.DataFrame({"y": np.where(exploring, 100.0, 0.0), "x": np.arange(600.0)})
    call = TableCall(
        op="relations",
        args={"columns": [{"name": "y", "kind": "numeric"}], "min_cell": 5, "max_levels": 5},
    )
    split = {"seed_sha256": seed, "fractions": fractions, "outcomes": []}
    ask = TableAsk(filename="t.csv", calls=[call], outcome="y", exposure="x", split=split)
    (before,) = answer_screened(frame, ask)
    assert before["n"] == exploring.sum() and before["rows"] == "exploration"
    assert before["columns"]["y"]["mean"] == 100.0
    # positive control: after unseal, and with no split, every row is read as before
    for change in ({"unsealed": True}, {"split": None}):
        (every,) = answer_screened(frame, ask.model_copy(update=change))
        assert every["n"] == 600 and "rows" not in every
        assert every["columns"]["y"]["mean"] == float(f"{100.0 * exploring.mean():.3g}")


def test_every_sealed_outcome_counts_not_only_the_one_the_ask_names():
    second = TableCall(
        op="relations",
        args={"columns": [], "related": ["y2", "x"], "min_cell": 5, "max_levels": 5},
    )
    named = TableAsk(filename="t.csv", calls=[second], outcome="y", exposure="x")
    assert refused_before_unseal(named) == [False]  # positive control: y2 is not known
    sealed = named.model_copy(update={"blind_outcomes": ["y", "y2"]})
    assert refused_before_unseal(sealed) == [True]
