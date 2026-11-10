import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall

from logos_tables.firewall import answer_gated, answer_screened
from logos_tables.ops import OPS
from logos_tables.tiers import (
    ALL_COLUMNS,
    OP_READS,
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


def test_every_operation_declares_what_it_reads():
    assert set(OP_READS) == set(OPS)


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


def test_a_call_that_names_its_outcome_uses_it_and_reads_every_column_by_default():
    leak = TableCall(op="leakage", args={"outcome": "y", "threshold": 0.5})
    assert tier_of(leak) == InfoTier.I2  # only a flag per column leaves
    assert ALL_COLUMNS in OP_READS["leakage"](leak.args)[0]
    narrow = TableCall(op="leakage", args={"outcome": "y", "threshold": 0.5, "columns": ["z"]})
    assert tier_of(narrow, exposure="x") == InfoTier.I2


def test_rows_with_the_confirmation_part_read_at_the_highest_tier():
    rows = {"seed_sha256": "0" * 64, "fractions": {}, "parts": ["confirmation"]}
    call = TableCall(
        op="relations",
        args={"columns": [], "related": ["y", "x"], "min_cell": 5, "max_levels": 5, "rows": rows},
    )
    assert tier_of(call, outcome="y", exposure="x") == InfoTier.I5


def _scan(parts: list[str] | None) -> TableCall:
    args = {"outcomes": ["y"], "exposures": ["x"], "min_rows": 30, "min_cell": 5}
    if parts is not None:
        args["rows"] = {"seed_sha256": "0" * 64, "fractions": {}, "parts": parts}
    return TableCall(op="exposure_scan", args=args)


def test_the_exploration_scan_alone_reads_an_outcome_relation_before_unseal():
    allowed = _scan(["exploration"])
    assert tier_of(allowed) == InfoTier.I4
    relation = TableCall(
        op="relations",
        args={"columns": [], "related": ["y", "x"], "min_cell": 5, "max_levels": 5},
    )
    # the same tier stays refused for any other operation, whatever its rows
    ask = TableAsk(filename="t.csv", calls=[allowed, relation], outcome="y", exposure="x")
    assert tier_of(relation, outcome="y", exposure="x") == InfoTier.I4
    assert refused_before_unseal(ask) == [False, True]


@pytest.mark.parametrize("parts", [None, ["confirmation"], ["reserve"], ["exploration", "reserve"]])
def test_a_scan_of_any_other_rows_is_the_highest_tier_and_refused_before_unseal(parts):
    call = _scan(parts)
    assert tier_of(call) == InfoTier.I5  # even when the run names no outcome
    ask = TableAsk(filename="t.csv", calls=[call])
    assert refused_before_unseal(ask) == [True]


def test_only_an_exposure_filter_makes_a_distribution_a_joint_read():
    args = {
        "columns": [{"name": "y", "kind": "numeric"}],
        "population": [{"variable": "z", "levels": ["a"]}],
        "complete_within": [{"variable": "w"}],
        "min_cell": 5,
        "max_levels": 5,
    }
    call = TableCall(op="relations", args=args)
    assert tier_of(call, outcome="y", exposure="x") == InfoTier.I2  # filters of a covariate
    by_exposure = {**args, "population": [{"variable": "x", "levels": ["a"]}]}
    call = TableCall(op="relations", args=by_exposure)
    assert tier_of(call, outcome="y", exposure="x") == InfoTier.I4  # positive control
    assert tier_of(TableCall(op="relations", args={**args, "population": []}), outcome="y") == (
        InfoTier.I2
    )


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
