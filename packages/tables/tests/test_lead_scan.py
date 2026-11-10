"""The lead scan tests each candidate against a target on the exploration rows only, and sets a
noise bar from seeded shuffles of the target: a planted relation beats it, pure noise does not."""

import numpy as np
import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall
from pydantic import ValidationError

from logos_tables import leads
from logos_tables.covariate_screen import related_p
from logos_tables.firewall import answer_screened
from logos_tables.ops import OPS
from logos_tables.split import CONFIRMATION, EXPLORATION, split_labels

SHA = "cd" * 32
FRACTIONS = {"exploration": 0.4, "confirmation": 0.4, "reserve": 0.2}
ROWS = {"seed_sha256": SHA, "fractions": FRACTIONS, "parts": ["exploration"]}
N = 1000


def table(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    target = rng.normal(size=N)
    frame = pd.DataFrame({"target": target})
    for i in range(8):
        frame[f"noise{i}"] = rng.normal(size=N)
    frame["group"] = rng.choice(["a", "b", "c"], size=N)
    return frame


def scan(frame: pd.DataFrame, candidates: list[str], **more) -> dict:
    kinds = {c: "categorical" if c == "group" else "numeric" for c in candidates}
    args = {
        "target": {"name": "target", "kind": "numeric"},
        "candidates": [{"name": c, "kind": kinds[c]} for c in candidates],
        "rows": ROWS,
        "min_cell": 10,
        "max_levels": 30,
        "permutations": 100,
        "seed": 7,
        **more,
    }
    return OPS["lead_scan"](frame, args)["lead_scan"]


def labels(frame: pd.DataFrame) -> np.ndarray:
    return split_labels(len(frame), SHA, FRACTIONS, None)


def below_bar(found: dict) -> list[str]:
    bar = found["noise_bar"]["p_value"]
    return [t["column"] for t in found["tests"] if t["p_value"] < bar]


def test_a_planted_relation_beats_the_noise_bar_and_noise_does_not():
    frame = table()
    frame["planted"] = frame["target"] * 0.4 + np.random.default_rng(1).normal(size=N)
    candidates = [*(f"noise{i}" for i in range(8)), "group", "planted"]
    found = scan(frame, candidates)
    assert below_bar(found) == ["planted"]
    bar = found["noise_bar"]
    assert 0 < bar["p_value"] < 0.05 and bar["permutations"] == 100


def test_the_p_value_is_the_test_of_the_exploration_rows():
    frame = table()
    found = scan(frame, ["noise0"])
    part = frame[labels(frame) == EXPLORATION]
    (test,) = found["tests"]
    assert test["n"] == len(part)
    assert test["p_value"] == pytest.approx(related_p(part["target"], True, part["noise0"], True))


def test_a_relation_only_in_the_confirmation_rows_is_never_seen():
    frame = table()
    held = labels(frame) == CONFIRMATION
    assert held.sum() > 300
    changed = frame.copy()
    changed.loc[held, "noise0"] = changed.loc[held, "target"]
    assert scan(frame, ["noise0", "noise1"]) == scan(changed, ["noise0", "noise1"])
    # the control: the same copy in the exploration rows is a lead
    explored = frame.copy()
    shown = labels(frame) == EXPLORATION
    explored.loc[shown, "noise0"] = explored.loc[shown, "target"]
    assert below_bar(scan(explored, ["noise0", "noise1"])) == ["noise0"]


def test_any_part_but_exploration_is_refused():
    for parts in (["confirmation"], ["exploration", "reserve"]):
        with pytest.raises(ValidationError):
            scan(table(), ["noise0"], rows={**ROWS, "parts": parts})


def test_the_same_seed_gives_the_same_bar_and_another_seed_may_not():
    frame = table()
    assert scan(frame, ["noise0", "noise1"]) == scan(frame, ["noise0", "noise1"])
    one = scan(frame, ["noise0", "noise1"])["noise_bar"]["p_value"]
    other = scan(frame, ["noise0", "noise1"], seed=8)["noise_bar"]["p_value"]
    assert one != other


def test_the_target_itself_is_never_a_candidate_and_a_flat_target_tests_nothing():
    frame = table()
    assert [t["column"] for t in scan(frame, ["target", "noise0"])["tests"]] == ["noise0"]
    frame["target"] = 1.0
    found = scan(frame, ["noise0"])
    assert found["tests"] == [] and found["noise_bar"]["p_value"] is None
    assert found["skipped"] == [{"column": "noise0", "reason": "no_target_variation"}]


def test_the_answer_passes_the_output_firewall():
    frame = table()
    args = {
        "target": {"name": "target", "kind": "numeric"},
        "candidates": [
            {"name": "noise0", "kind": "numeric"},
            {"name": "group", "kind": "categorical"},
        ],
        "rows": ROWS,
        "min_cell": 10,
        "max_levels": 30,
        "permutations": 50,
        "seed": 1,
    }
    ask = TableAsk(filename="t.csv", calls=[TableCall(op="lead_scan", args=args)])
    (answer,) = answer_screened(frame, ask)
    assert answer["lead_scan"]["target"] == "target"


@pytest.mark.parametrize(
    ("numeric", "is_number", "levels"),
    [(True, True, 0), (True, False, 2), (True, False, 4), (False, True, 3), (False, False, 3)],
    ids=["pearson", "welch", "f_test", "groups_of_target", "chi_square"],
)
def test_each_shuffle_gets_the_p_value_related_p_gives(numeric, is_number, levels):
    rng = np.random.default_rng(4)
    n = 120
    if numeric:
        target = pd.Series(rng.normal(size=n))
    else:
        target = pd.Series(rng.choice(["x", "y", "z"], size=n))
    if is_number:
        candidate = pd.Series(rng.normal(size=n))
    else:
        candidate = pd.Series(rng.choice([f"l{i}" for i in range(levels)], size=n))
    base, k = (target.to_numpy(float), 0) if numeric else leads._coded(target)
    x, kc = (candidate.to_numpy(float), 0) if is_number else leads._coded(candidate)
    orders = np.stack([rng.permutation(n) for _ in range(6)])
    found = leads._shuffled_p(base[orders], numeric, k, x, is_number, kc)
    for order, p in zip(orders, found, strict=True):
        shuffled = pd.Series(target.to_numpy()[order])
        assert p == pytest.approx(related_p(shuffled, numeric, candidate, is_number), rel=1e-6)
