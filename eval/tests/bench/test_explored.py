"""The key's class counts follow the rows the agent could read, only when the seal is found
again from what the run recorded; a wrong count still misses."""

import hashlib

import numpy as np

from logos_eval.bench import explored
from logos_eval.s1 import score as s1_score

ITEM = {"id": "imbalance", "level": "must_find", "truth": {"yes": 4, "share": 0.4},
        "tolerance": "1%"}  # fmt: skip
DATA = ("y\n" + "\n".join(["yes"] * 4 + ["no"] * 6) + "\n").encode()  # last two rows: "no"


def run(method="tail_by_order", digest=None, part="exploration"):
    if digest is None:
        digest = hashlib.sha256(np.arange(8, dtype=np.int64).tobytes()).hexdigest()
    seal = {"method": method, "fraction": 0.2, "columns": [], "seed": 1,
            "exploration_digest": digest}  # fmt: skip
    return {
        "records": [{"payload": {"data": seal}}],
        "findings": [{"kind": "outcome_profile", "part": part}],
    }


def test_the_counts_are_those_of_the_exploration_rows():
    (item,) = explored.items([ITEM], "bank", run(), DATA)
    assert item["truth"] == {"yes": 4, "share": 0.5}
    right = {"kind": "imbalance", "numbers": {"yes": 4, "share": 0.5}}
    wrong = {"kind": "imbalance", "numbers": {"yes": 4, "share": 0.4}}
    for found, caught in ((right, 1), (wrong, 0)):
        scored = s1_score.score({"items": [item]}, {"findings": [found]})
        assert scored["must_find"]["found"] == caught


def test_the_key_stays_when_the_seal_is_not_found_again_or_all_rows_were_read():
    assert explored.items([ITEM], "bank", run(digest="0" * 64), DATA) == [ITEM]
    assert explored.items([ITEM], "bank", run(method="by_group"), DATA) == [ITEM]
    assert explored.items([ITEM], "bank", run(part="all"), DATA) == [ITEM]


def test_copies_with_their_outcome_are_counted_on_the_exploration_rows():
    from logos_eval.s1.mapping import CONCRETE  # noqa: F401 - the rule names this file

    item = {"id": "exact_duplicates", "level": "must_find", "truth": {"exact_duplicate_rows": 3}}
    data = b"x,y\n1,a\n1,a\n1,b\n2,c\n2,c\n3,d\n4,e\n5,f\n6,g\n1,a\n"  # the last two rows aside
    (counted,) = explored.items([item], "concrete", run(), data)
    assert counted["truth"] == {"exact_duplicate_rows": 2}


def test_a_seal_by_class_is_found_again_class_by_class():
    rows = 50
    frame = __import__("pandas").DataFrame({"y": ["a"] * 30 + ["b"] * 20, "x": list(range(rows))})
    seal = {"method": "random", "fraction": 0.2, "columns": [], "seed": 7, "strata": "y"}
    mask = explored.kept_aside(frame.astype(str), seal)
    assert mask is not None and mask[:30].sum() == 6 and mask[30:].sum() == 4


def test_a_claim_the_key_leaves_open_is_no_alarm():
    from logos_eval.bench.suites import s1

    truth = {"claims": {"data:forbidden_column:spend": {"type": "data", "open": True}},
             "default": {"data": {"fault_present": 0}}}  # fmt: skip
    assert s1._there("data:forbidden_column:spend", truth)
    assert not s1._there("data:forbidden_column:age", truth)


def test_a_claim_that_tells_the_documented_code_again_is_open_on_a_clean_table_only():
    from logos_eval.bench.suites import s1

    cases = s1.Dsw().cases("medium")
    clean = next(c for c in cases if c.id == "clean-001")
    bad = next(c for c in cases if c.id == "faulty-001")
    again = {"id": "data:scale_spread:days_since_contact,f3", "numbers": [7.0]}
    others = [
        {"id": "data:scale_spread:days_since_contact,f3", "numbers": [12.0]},
        {"id": "data:scale_spread:spend,f3", "numbers": [7.0]},
        {"id": "data:forbidden_column:days_since_contact", "numbers": [7.0]},
    ]
    assert s1.follows_code(clean, [again, *others]) == [again["id"]]
    assert s1.follows_code(bad, [again]) == []
