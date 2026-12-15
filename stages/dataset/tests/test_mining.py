"""Each mining method finds what was planted and reports nothing on a table that has nothing: the
null comparison, the stability and the corrected tests are what tell them apart."""

import numpy as np
import pandas as pd
import pytest

from logos_dataset.mining import (
    MiningParams,
    MiningRefused,
    clusters,
    components,
    harness_code,
    judged,
    rules,
    subgroups,
)

P = MiningParams(nulls=19, resamples=10, sample=1500)  # p can reach 1/20


def _blobs(n=900, seed=0, separated=True):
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


def test_too_few_rows_is_refused_not_guessed():
    with pytest.raises(MiningRefused):
        clusters(_blobs(n=12), ["a", "b", "c"], seed=1, min_cell=5, p=P)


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


def test_a_correlation_holds_against_shuffled_columns_and_noise_does_not():
    rng = np.random.default_rng(9)
    x = rng.normal(size=600)
    code = "def mine(df):\n    return {'r': abs(df['x'].corr(df['y']))}\n"
    related = pd.DataFrame({"x": x, "y": x + rng.normal(0, 1, 600)})
    assert _harnessed(code, related, "shuffle_columns")["r"]["null_p"] <= 0.05
    noise = pd.DataFrame({"x": x, "y": rng.normal(size=600)})
    assert _harnessed(code, noise, "shuffle_columns")["r"]["null_p"] > 0.05


def test_a_strong_pattern_draws_far_enough_to_survive_a_family_and_noise_stops_early():
    rng = np.random.default_rng(4)
    x = rng.normal(size=400)
    code = "def mine(df):\n    return {'r': abs(df['x'].corr(df['y']))}\n"
    deep = MiningParams(resamples=5)  # the default: up to 199 tables, stop at 10 as extreme
    space: dict = {}

    def run(frame):
        exec(harness_code(code, seed=3, null="shuffle_columns", rows=2000, p=deep), space)  # noqa: S102
        keyed = frame.copy()
        keyed.index = pd.RangeIndex(len(frame), name="row_key")
        return judged(space["step"](keyed), True, deep.exceed)["r"]

    strong = run(pd.DataFrame({"x": x, "y": x + rng.normal(0, 1, 400)}))
    # 1/200: it passes Benjamini-Hochberg over ten tests at q = 0.05, which 1/20 never could
    assert strong["null_p"] == pytest.approx(1 / 200) and strong["nulls_drawn"] == 199
    noise = run(pd.DataFrame({"x": x, "y": rng.normal(size=400)}))
    assert noise["null_p"] > 0.05 and noise["nulls_drawn"] < 199


def test_each_component_gives_its_p_value_so_the_record_can_count_it():
    rng = np.random.default_rng(2)
    f = rng.normal(size=(600, 1))
    frame = pd.DataFrame(
        np.hstack([f + rng.normal(0, 0.3, (600, 3)), rng.normal(size=(600, 2))]),
        columns=list("abcde"),
    )
    found = components(frame, list("abcde"), seed=1, min_cell=5, p=P)
    assert len(found["p_value"]) == 5 and found["retained"] >= 1
    assert found["components"][0]["null_p"] < 0.05 and max(found["p_value"]) > 0.05
