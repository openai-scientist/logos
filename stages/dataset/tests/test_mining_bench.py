"""The mining methods of the data core against naive baselines (k-means as it comes, the Kaiser
rule, uncorrected Fisher tests) on planted and null tables, 20 of each per method: detections,
false alarms and false items. ``-s`` prints the table."""

import json
import time

import numpy as np
import pandas as pd
import pytest

from logos_dataset.mining import MiningParams, clusters, components, rules, subgroups

P = MiningParams(nulls=19, resamples=10, sample=1000)
SEEDS = range(20)


def blobs(seed, planted):
    rng = np.random.default_rng(seed)
    n = 600
    c = np.array([[0, 0, 0], [4, 0, 2], [0, 4, -2]]) if planted else np.zeros((3, 3))
    x = c[rng.integers(0, 3, n)] + rng.normal(0, 1, (n, 3))
    return pd.DataFrame(x, columns=list("abc"))


def factors(seed, planted):
    rng = np.random.default_rng(seed)
    n = 400
    if not planted:
        return pd.DataFrame(rng.normal(size=(n, 8)), columns=[f"z{i}" for i in range(8)])
    f1, f2 = rng.normal(size=n), rng.normal(size=n)
    d = {f"x{i}": f1 + rng.normal(0, 1, n) for i in range(4)} | {
        f"y{i}": f2 + rng.normal(0, 1, n) for i in range(4)
    }
    return pd.DataFrame(d)


def levels(seed, planted):
    rng = np.random.default_rng(seed)
    n = 1500
    a = rng.choice(list("xyz"), n)
    b = rng.choice(["u", "v"], n, p=[0.8, 0.2])
    if planted:
        b = np.where((a == "x") & (rng.random(n) < 0.35), "v", b)
    return pd.DataFrame(
        {"a": a, "b": b, "c": rng.choice(list("klmo"), n), "d": rng.choice(list("pq"), n)}
    )


def groups(seed, planted):
    rng = np.random.default_rng(seed)
    n = 1500
    f = pd.DataFrame(
        {
            "r": rng.choice(["n", "s", "e"], n),
            "l": rng.choice(["j", "s"], n),
            "t": rng.choice(list("abcd"), n),
        }
    )
    hot = (f.r == "n") & (f.l == "s")
    y = pd.Series(np.where(rng.random(n) < np.where(hot & planted, 0.35, 0.15), "yes", "no"))
    return f, y


out = {}


def tally(name, run):
    hits = fa = 0
    t = time.time()
    for s in SEEDS:
        ours_p, base_p, _, _ = run(s, True)
        ours_n, base_n, fo, fb = run(s, False)
        hits += ours_p
        fa += ours_n
        out.setdefault(name, {}).setdefault("baseline_hits", 0)
        out[name]["baseline_hits"] += base_p
        out[name].setdefault("baseline_false_alarms", 0)
        out[name]["baseline_false_alarms"] += base_n
        out[name].setdefault("false_items_ours", 0)
        out[name]["false_items_ours"] += fo
        out[name].setdefault("false_items_baseline", 0)
        out[name]["false_items_baseline"] += fb
    out[name].update(
        detected=hits, false_alarms=fa, seconds=round(time.time() - t, 1), tables=2 * len(SEEDS)
    )


def clus(s, planted):
    r = clusters(blobs(s, planted), list("abc"), seed=s, min_cell=5, p=P)
    return (
        int(r["structure"]),
        1,
        int(r["structure"]),
        1,
    )  # baseline: k-means always reports k groups


def comp(s, planted):
    f = factors(s, planted)
    r = components(f, list(f), seed=s, min_cell=5, p=P)
    kaiser = int((np.linalg.eigvalsh(np.corrcoef(f.to_numpy(), rowvar=False)) > 1).sum())
    if planted:
        return int(r["retained"] == 2), int(kaiser == 2), 0, 0
    return int(r["retained"] > 0), int(kaiser > 0), r["retained"], kaiser


def rul(s, planted):
    r = rules(
        levels(s, planted), list("abcd"), seed=s, min_cell=5, q=0.05, p=MiningParams(shown=1000)
    )
    found = {(tuple(x["if"].items()), tuple(x["then"].items())) for x in r["rules"]}
    raw = [x for x in r["p_value"] if x <= 0.05]
    want = ((("a", "x"),), (("b", "v"),))
    if planted:
        return int(want in found), int(len(raw) > 0), 0, 0
    return int(len(found) > 0), int(len(raw) > 0), len(found), len(raw)


def sub(s, planted):
    f, y = groups(s, planted)
    r = subgroups(f, list(f), y, positive="yes", min_cell=5, q=0.05, p=MiningParams(shown=1000))
    raw = [x for x in r["p_value"] if x <= 0.05]
    if planted:
        top = r["subgroups"][0]["where"] if r["subgroups"] else {}
        return int(top == {"r": "n", "l": "s"}), int(len(raw) > 0), 0, 0
    return int(r["found"] > 0), int(len(raw) > 0), r["found"], len(raw)


@pytest.mark.slow
def test_mining_finds_what_was_planted_and_alarms_less_than_naive_baselines():
    for name, f in [("clusters", clus), ("components", comp), ("rules", rul), ("subgroups", sub)]:
        tally(name, f)
    print(json.dumps(out, indent=1))
    for name, got in out.items():
        assert got["detected"] >= 19, (name, got)
        assert got["false_alarms"] < got["baseline_false_alarms"], (name, got)
        assert got["false_items_ours"] < got["false_items_baseline"], (name, got)
