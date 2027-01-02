"""Each mining method finds what was planted and reports nothing on a table that has nothing: the
null comparison, the stability and the corrected tests are what tell them apart."""

import numpy as np
import pandas as pd
import pytest

from logos_dataset import mining
from logos_dataset.mining import (
    MiningParams,
    clusters,
    components,
    harness_code,
    judged,
    rules,
    subgroups,
)

P = MiningParams(nulls=19, resamples=10, sample=1500, k_max=4)  # p can reach 1/20


def _blobs(n=450, seed=0, separated=True):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0, 0], [6, 0, 3], [0, 6, -3]]) if separated else np.zeros((3, 3))
    which = rng.integers(0, 3, n)
    x = centres[which] + rng.normal(0, 1, (n, 3))
    frame = pd.DataFrame(x, columns=["a", "b", "c"])
    frame["kind"] = rng.choice(["p", "q"], n)  # a categorical column joins as its levels
    return frame


def test_planted_groups_are_found_stable_and_beat_the_shuffled_tables():
    found = clusters(_blobs(), ["a", "b", "c"], seed=1, min_cell=5, p=P)
    assert found["k"] == 3 and found["structure"] is True and found["null_p"] <= 0.1
    assert all(c["stable"] for c in found["clusters"])
    assert sum(c["rows"] for c in found["clusters"]) == found["rows_used"]


def test_on_a_table_with_no_groups_k_means_still_splits_but_the_null_says_no_structure():
    found = clusters(_blobs(separated=False), ["a", "b", "c"], seed=1, min_cell=5, p=P)
    assert found["k"] >= 2  # k-means always returns groups: that alone means nothing
    assert found["structure"] is False


def test_parallel_analysis_keeps_the_planted_dimensions_and_none_on_noise():
    rng = np.random.default_rng(2)
    n = 800
    f1, f2 = rng.normal(size=n), rng.normal(size=n)
    shared = {f"x{i}": f1 + rng.normal(0, 0.6, n) for i in range(4)}
    shared |= {f"y{i}": f2 + rng.normal(0, 0.6, n) for i in range(4)}
    planted = components(pd.DataFrame(shared), list(shared), seed=3, min_cell=5, p=P)
    assert planted["retained"] == 2
    # each component gives its p value, so the record can count it
    assert len(planted["p_value"]) == 8
    assert planted["components"][0]["null_p"] < 0.05 and max(planted["p_value"]) > 0.05
    noise = pd.DataFrame(rng.normal(size=(n, 8)), columns=[f"z{i}" for i in range(8)])
    assert components(noise, list(noise), seed=3, min_cell=5, p=P)["retained"] == 0


def _levels(n=2000, seed=4, planted=True):
    rng = np.random.default_rng(seed)
    a = rng.choice(["x", "y", "z"], n)
    b = rng.choice(["u", "v"], n, p=[0.8, 0.2])
    if planted:
        b = np.where((a == "x") & (rng.random(n) < 0.7), "v", b)
    return pd.DataFrame({"a": a, "b": b, "c": rng.choice(["k", "l", "m", "o"], n)})


def test_a_planted_rule_is_found_and_independent_levels_give_none():
    found = rules(_levels(), ["a", "b", "c"], seed=0, min_cell=5, q=0.05, p=P)
    top = found["rules"][0]
    assert {**top["if"], **top["then"]} == {"a": "x", "b": "v"} and top["lift"] > 1.5
    assert top["stability"] == 1.0 and top["log_lift_interval"][0] > 0  # holds on every draw
    assert found["tests"] > found["found"] and found["p_value"]
    none = rules(_levels(planted=False), ["a", "b", "c"], seed=0, min_cell=5, q=0.05, p=P)
    assert none["found"] == 0


def test_a_planted_subgroup_of_two_conditions_comes_first():
    rng = np.random.default_rng(5)
    n = 3000
    frame = pd.DataFrame(
        {
            "region": rng.choice(["north", "south", "east"], n),
            "level": rng.choice(["junior", "senior"], n),
            "age": rng.integers(20, 65, n),
        }
    )
    hot = (frame["region"] == "north") & (frame["level"] == "senior")
    y = pd.Series(np.where(rng.random(n) < np.where(hot, 0.6, 0.15), "yes", "no"))
    found = subgroups(frame, ["region", "level", "age"], y, positive="yes", min_cell=5, q=0.05, p=P)
    assert found["subgroups"][0]["where"] == {"region": "north", "level": "senior"}
    assert found["subgroups"][0]["stability"] == 1.0
    assert found["subgroups"][0]["difference_interval"][0] > 0.3
    shuffled = pd.Series(rng.permutation(y.to_numpy()))
    null = subgroups(
        frame, ["region", "level", "age"], shuffled, positive="yes", min_cell=5, q=0.05, p=P
    )
    assert null["found"] == 0


def _harnessed(code: str, frame: pd.DataFrame, null: str) -> dict:
    """The harness as the sandbox runs it (here, in this process)."""

    space: dict = {}
    exec(harness_code(code, seed=3, null=null, rows=2000, p=P), space)  # noqa: S102
    keyed = frame.copy()
    keyed.index = pd.RangeIndex(len(frame), name="row_key")
    return judged(space["step"](keyed))


SILHOUETTE = """
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def mine(df):
    x = df[["a", "b", "c"]].to_numpy()
    labels = KMeans(3, n_init=3, random_state=0).fit_predict(x)
    return {"silhouette": silhouette_score(x, labels)}
"""


def test_any_method_the_agent_writes_is_checked_against_no_structure_and_resampling():
    real = _harnessed(SILHOUETTE, _blobs(), "gaussian")["silhouette"]
    assert real["null_p"] <= 0.05 and real["stable"] == 1.0
    assert real["ci_low"] > real["null_bar"]
    flat = _harnessed(SILHOUETTE, _blobs(separated=False), "gaussian")["silhouette"]
    assert flat["null_p"] > 0.05


def test_the_groups_are_tested_at_once_as_scipy_tests_them_one_by_one():
    from scipy import stats

    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"a": rng.choice(list("pqrs"), 600), "b": rng.integers(0, 50, 600),
                          "c": rng.choice(list("xy"), 600)})  # fmt: skip
    groups = mining.Groups(frame, ["a", "b", "c"], 5, mining.MiningParams())
    items = mining._items(frame, ["a", "b", "c"], 5, mining.MiningParams())
    loop = [(((c, lvl),), m) for c, lvl, m in items]
    for i, (ca, la, a) in enumerate(items):
        loop += [(((ca, la), (cb, lb)), a & b) for cb, lb, b in items[i + 1 :] if ca != cb]
    loop = [(k, m) for k, m in loop if 5 <= m.sum() <= 595]
    assert groups.keys == [k for k, _ in loop]
    y = (rng.random(600) < 0.2 + 0.3 * (frame["a"] == "p")).astype(float)
    sizes, sums, squares = groups.sums(y)
    fisher = mining._fisher_two_sided(np.rint(sums).astype(int), sizes, int(y.sum()), 600)
    score = rng.normal(size=600) + frame["b"] / 50
    _, s2, q2 = groups.sums(score.to_numpy())
    welch = mining._welch(sizes, s2, q2, score.to_numpy())
    for g, (_, m) in enumerate(loop):
        k, r = int(y[m].sum()), int(y[~m].sum())
        want = stats.fisher_exact([[k, m.sum() - k], [r, 600 - m.sum() - r]]).pvalue
        assert fisher[g] == pytest.approx(want, rel=1e-8, abs=1e-15)
        want = stats.ttest_ind(score[m], score[~m], equal_var=False).pvalue
        assert welch[g] == pytest.approx(want, rel=1e-8, abs=1e-15)


def _shapes(shape: str, rng: np.random.Generator) -> pd.DataFrame:
    """Columns that say nothing of one another."""
    if shape == "two levels":
        return pd.DataFrame({c: rng.choice(["m", "f"], 300) for c in "ab"})
    if shape == "mixed":
        frame = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
        return frame.assign(d=rng.choice(["m", "f"], 300))
    drawn = rng.lognormal(size=(300, 3)) if shape == "skewed" else rng.random((300, 3))
    return pd.DataFrame(drawn, columns=list("abc"))


@pytest.mark.parametrize("shape", ["skewed", "bounded", "two levels", "mixed"])
def test_columns_that_say_nothing_of_one_another_make_no_groups_whatever_their_shape(shape):
    frame = _shapes(shape, np.random.default_rng(1))
    found = clusters(frame, list(frame), seed=1, min_cell=5, p=P)
    assert found["structure"] is False


def test_groups_shared_by_skewed_and_named_columns_are_still_found():
    rng = np.random.default_rng(1)
    which = rng.integers(0, 2, 300)
    frame = pd.DataFrame({c: rng.lognormal(which * 2.5, 0.4) for c in "ab"})
    frame["kind"] = np.where(rng.random(300) < 0.95, np.array(["p", "q"])[which], "p")
    found = clusters(frame, list(frame), seed=1, min_cell=5, p=P)
    assert found["structure"] is True and found["k"] == 2


def test_a_pair_that_meets_on_few_rows_is_still_a_test_the_rules_pay_for():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({f"c{i}": rng.integers(0, 20, 1000).astype(str) for i in range(6)})
    found = rules(frame, list(frame), seed=0, min_cell=5, q=0.05, p=P)
    assert found["tests"] == len(found["p_value"]) == 15 * 400
    # a p value under a millionth is written as it is, not as 0
    linked = rules(_levels(), ["a", "b", "c"], seed=0, min_cell=5, q=0.05, p=P)
    assert 0 < min(linked["p_value"]) < 1e-6 and linked["rules"][0]["p_value"] > 0


def test_each_class_of_an_outcome_pays_for_the_groups_searched_for_the_others():
    frame = _levels(planted=False)
    y = pd.Series(np.where(np.random.default_rng(1).random(len(frame)) < 0.3, "yes", "no"))
    asked = {"positive": "yes", "min_cell": 5, "q": 1.0, "p": P}
    alone = subgroups(frame, ["a", "b"], y, **asked)["subgroups"]
    among = subgroups(frame, ["a", "b"], y, searches=4, **asked)["subgroups"]
    first = {str(g["where"]): g["p_adjusted"] for g in alone}
    assert all(g["p_adjusted"] >= min(1, 4 * first[str(g["where"])]) - 1e-4 for g in among)
