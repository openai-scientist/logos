"""The checks of a blind review and the seal on them: an outcome-blind operation never answers with
a statistic of an outcome together with another column, a sealed ask runs nothing else on the
sealed rows, and the guard withholds an answer that reads an outcome jointly."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall

from logos_tables import firewall
from logos_tables.blind_review import OUTCOME_JOINT, cronbach_alpha
from logos_tables.firewall import (
    JOINT_READ,
    NOT_BLIND,
    WITHHELD,
    FirewallError,
    answer_gated,
    answer_screened,
    blind_call,
    check_sealed,
    outcome_shuffled,
    same_answer,
)
from logos_tables.ops import OPS, OUTCOME_BLIND
from logos_tables.tiers import REFUSED_BEFORE_UNSEAL

OUT = ["y"]
SHA = "cd" * 32


def table(rows: int = 400, seed: int = 3) -> pd.DataFrame:
    """A table whose outcome ``y`` follows the exposure ``x``, the covariates and the unit strongly,
    with empty cells in the outcome that depend on the arm."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, rows)
    age = rng.normal(40 + 5 * x, 10)
    site = rng.choice(["north", "south", "east"], rows)
    unit = rng.integers(0, 20, rows)
    y = 3.0 * x + 0.1 * age + rng.normal(0, 1, 20)[unit] + rng.normal(0, 0.5, rows)
    frame = pd.DataFrame(
        {
            "x": x,
            "age": age,
            "site": site,
            "unit": unit,
            "y": y,
            "q1": age + rng.normal(0, 3, rows),
            "q2": age + rng.normal(0, 3, rows),
            "q3": age + rng.normal(0, 3, rows),
        }
    )
    frame.loc[(x == 1) & (rng.random(rows) < 0.3), "y"] = np.nan
    frame.loc[rng.random(rows) < 0.1, "age"] = np.nan
    return frame


#: Arguments for each outcome-blind operation that read the outcome wherever the check allows it.
EXAMPLES: dict[str, dict[str, Any]] = {
    "marginals": {"columns": ["y", "x", "site", "age"]},
    "balance": {"exposure": "x", "covariates": ["age", "site"]},
    "positivity": {"exposure": "x", "covariates": ["age", "site"]},
    "sparsity": {"columns": ["y", "x", "site"], "below": 30},
    "missing_by": {"exposure": "x", "columns": ["y", "age"], "by": ["site", "age"]},
    "reliability": {"items": ["q1", "q2", "q3"]},
    "collinearity": {
        "exposure": {"name": "x", "kind": "numeric"},
        "covariates": [{"name": "age", "kind": "numeric"}, {"name": "site", "kind": "categorical"}],
        "max_levels": 10,
    },
}


def args_of(op: str) -> dict[str, Any]:
    return {**EXAMPLES[op], "outcomes": OUT, "min_cell": 5}


def numbers(node: Any) -> list[float]:
    if isinstance(node, dict):
        return [n for v in node.values() for n in numbers(v)]
    if isinstance(node, list):
        return [n for v in node for n in numbers(v)]
    if isinstance(node, int | float) and not isinstance(node, bool):
        return [float(node)]
    return []


def joint_statistics(frame: pd.DataFrame) -> set[float]:
    """Statistics of the outcome with the exposure and with a covariate, at four decimals: the
    mean of each arm, their difference and the rank correlations."""
    both = frame.dropna(subset=["y", "age"])
    means = frame.groupby("x")["y"].mean()
    found = {
        *means.to_list(),
        means[1] - means[0],
        frame["y"].rank().corr(frame["x"].rank()),
        both["y"].rank().corr(both["age"].rank()),
        frame["y"].corr(frame["x"]),
    }
    return {round(abs(float(v)), 4) for v in found}


def holds_joint_statistic(answer: Any, frame: pd.DataFrame) -> bool:
    shown = {round(abs(n), 4) for n in numbers(answer)}
    return bool(shown & joint_statistics(frame))


def test_every_operation_carries_the_flag_and_every_flagged_one_has_an_example():
    assert set(OUTCOME_BLIND) == set(OPS)
    assert {op for op, blind in OUTCOME_BLIND.items() if blind} == set(EXAMPLES)


@pytest.mark.parametrize("op", sorted(EXAMPLES))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_flagged_operation_returns_no_joint_statistic_of_the_outcome(op, seed):
    frame = table(seed=seed)
    answer = OPS[op](frame, args_of(op))
    assert "error" not in answer, answer
    # the answer stays the same when the outcome's values are shuffled among its rows
    for shuffle in (11, 12, 13):
        shuffled = outcome_shuffled(frame, OUT, None, shuffle)
        assert same_answer(answer, OPS[op](shuffled, args_of(op))), (op, shuffle)
    # and no number of it is a statistic of the outcome with the exposure or a covariate
    assert not holds_joint_statistic(answer, frame), op


def test_the_matchers_find_a_joint_statistic_where_one_is_read():
    """Positive control: a relation of the outcome with the exposure changes under the shuffle and
    holds the rank correlation the matcher looks for."""
    frame = table()
    args = {
        "columns": [{"name": "y", "kind": "numeric"}, {"name": "x", "kind": "numeric"}],
        "related": ["y", "x"],
        "min_cell": 5,
        "max_levels": 10,
    }
    answer = OPS["relations"](frame, args)
    assert "error" not in answer, answer
    assert not same_answer(answer, OPS["relations"](outcome_shuffled(frame, OUT, None), args))
    assert holds_joint_statistic(answer, frame)


@pytest.mark.parametrize(
    ("op", "change"),
    [
        ("balance", {"exposure": "y"}),
        ("balance", {"covariates": ["age", "y"]}),
        ("positivity", {"covariates": ["y"]}),
        ("missing_by", {"by": ["y"]}),
        ("missing_by", {"exposure": "y"}),
        ("reliability", {"items": ["q1", "y"]}),
        ("collinearity", {"covariates": [{"name": "y", "kind": "numeric"}]}),
    ],
)
def test_an_outcome_where_it_would_be_read_jointly_is_refused(op, change):
    assert OPS[op](table(), {**args_of(op), **change}) == {"error": OUTCOME_JOINT}


def test_the_outcome_is_read_alone_pooled_over_every_arm():
    frame = table()
    found = OPS["marginals"](frame, args_of("marginals"))["marginals"]
    y = frame["y"].dropna()
    assert found["y"]["n"] == len(y) and found["y"]["missing"] == frame["y"].isna().sum()
    assert found["y"]["statistics"]["median"]["abs"] == pytest.approx(abs(y.median()), rel=1e-5)
    assert [lv["label"] for lv in found["site"]["levels"]] == ["east", "north", "south"]
    # the empty cells of the outcome by arm are a fact of its empty cells, not of its values
    shares = OPS["missing_by"](frame, args_of("missing_by"))["missing_by"]["columns"]["y"]
    assert shares["arms"]["1"] == pytest.approx(frame.loc[frame.x == 1, "y"].isna().mean(), 1e-3)
    assert shares["arms"]["0"] == 0.0 and shares["spread"] == shares["arms"]["1"]


def test_cronbach_alpha_matches_the_formula_written_out():
    # three items over four rows: item variances 5 / 3, 35 / 12 and 35 / 12 sum to 7.5; the sums
    # 1, 4, 7, 12 have variance 66 / 3 = 22, so alpha = 3 / 2 * (1 - 7.5 / 22) = 21.75 / 22
    items = pd.DataFrame({"a": [1, 2, 3, 4], "b": [0, 1, 2, 4], "c": [0, 1, 2, 4]})
    assert cronbach_alpha(items) == pytest.approx(21.75 / 22, abs=1e-12)


def test_balance_and_positivity_match_values_written_out():
    # arm a: 1, 2, 3 (mean 2, var 1); arm b: 3, 4, 5 (mean 4, var 1): the difference is 2 pooled
    # spreads; arm b reaches 4 and 5, beyond the 3 that arm a covers, so two thirds lie outside
    frame = pd.DataFrame({"x": list("aaabbb"), "z": [1, 2, 3, 3, 4, 5], "y": range(6)})
    args = {"exposure": "x", "covariates": ["z"], "outcomes": OUT, "min_cell": 1}
    balance = OPS["balance"](frame, args)["balance"]
    assert balance["covariates"]["z"]["smd"] == pytest.approx(2.0)
    assert balance["imbalanced"] == ["z"]
    overlap = OPS["positivity"](frame, args)["positivity"]["covariates"]["z"]
    assert overlap["outside_share"] == pytest.approx(2 / 3)


def test_the_blind_answers_pass_the_output_firewall():
    frame = table()
    ask = TableAsk(
        filename="t.csv",
        calls=[TableCall(op=op, args=args_of(op)) for op in sorted(EXAMPLES)],
        blind_outcomes=OUT,
    )
    for answer in answer_screened(frame, ask):
        assert answer != {"error": WITHHELD} and "error" not in answer, answer


def sealed_ask(*calls: TableCall, **more: Any) -> TableAsk:
    return TableAsk(filename="t.csv", calls=list(calls), blind_outcomes=OUT, **more)


ICC = {"column": {"name": "y", "kind": "numeric"}, "unit": "unit", "max_levels": 10}


def test_a_sealed_ask_runs_only_outcome_blind_checks_that_declare_the_outcome():
    frame = table()
    icc = TableCall(op="unit_icc", args=ICC)
    undeclared = TableCall(op="marginals", args={"columns": ["y"], "outcomes": [], "min_cell": 5})
    blind = TableCall(op="marginals", args=args_of("marginals"))
    answers = answer_gated(frame, sealed_ask(icc, undeclared, blind))
    assert answers[:2] == [{"error": NOT_BLIND}] * 2
    assert "marginals" in answers[2]
    # the same calls answer once the results are unsealed, and in a stage with no seal
    for ask in (sealed_ask(icc, unsealed=True), TableAsk(filename="t.csv", calls=[icc])):
        assert "unit_icc" in answer_gated(frame, ask)[0]


def test_a_call_on_the_exploration_part_only_is_not_sealed():
    rows = {"seed_sha256": SHA, "fractions": {"exploration": 0.5, "confirmation": 0.5}}
    explore = TableCall(op="unit_icc", args={**ICC, "rows": {**rows, "parts": ["exploration"]}})
    confirm = TableCall(op="unit_icc", args={**ICC, "rows": {**rows, "parts": ["confirmation"]}})
    first, second = answer_gated(table(), sealed_ask(explore, confirm))
    assert "unit_icc" in first and second == {"error": NOT_BLIND}


def leaky(monkeypatch: pytest.MonkeyPatch) -> TableCall:
    """``unit_icc`` marked outcome-blind although it reads the outcome by unit: an operation the
    flag gets wrong, which only the guard can stop."""
    monkeypatch.setitem(firewall.OUTCOME_BLIND, "unit_icc", True)
    return TableCall(op="unit_icc", args={**ICC, "outcomes": OUT})


def test_the_guard_withholds_an_answer_that_reads_the_outcome_jointly(monkeypatch):
    frame = table()
    call = leaky(monkeypatch)
    assert answer_gated(frame, sealed_ask(call)) == [{"error": JOINT_READ}]
    assert blind_call(frame, call.op, call.args, OUT) == {"error": JOINT_READ}


def test_with_the_guard_off_the_joint_statistic_leaves(monkeypatch):
    """Positive control of the guard: without it the same call answers the outcome's share of
    variance between units, the joint statistic the guard stopped."""
    frame = table()
    call = leaky(monkeypatch)
    monkeypatch.setattr(firewall, "reads_outcome_jointly", lambda *_: False)
    (answer,) = answer_gated(frame, sealed_ask(call))
    assert answer["unit_icc"]["icc"] > 0.3
    assert blind_call(frame, call.op, call.args, OUT)["unit_icc"]["icc"] > 0.3


def test_the_runner_check_refuses_an_answer_the_seal_should_have_refused():
    icc = TableCall(op="unit_icc", args=ICC)
    leaked = [OPS["unit_icc"](table(), ICC)]
    with pytest.raises(FirewallError):
        check_sealed(leaked, sealed_ask(icc))
    # the refusal itself passes, and so does the same answer when nothing is sealed
    check_sealed([{"error": NOT_BLIND}], sealed_ask(icc))
    check_sealed(leaked, TableAsk(filename="t.csv", calls=[icc]))


def test_a_call_the_tier_refuses_while_sealed_passes_the_runner_check():
    """A sealed call that is not outcome-blind and that its information tier refuses as well
    answers the tier's refusal; the runner's check takes any refusal of the gate, not only the
    seal's."""
    args = {"columns": [], "related": ["y", "x"], "min_cell": 5, "max_levels": 5}
    joint = TableCall(op="relations", args=args)
    ask = sealed_ask(joint, outcome="y", exposure="x")
    answers = answer_gated(table(), ask)
    assert answers == [{"error": REFUSED_BEFORE_UNSEAL}]
    check_sealed(answers, ask)
    # positive control: an answer that is no refusal still fails the check
    with pytest.raises(FirewallError):
        check_sealed([OPS["relations"](table(), args)], ask)
