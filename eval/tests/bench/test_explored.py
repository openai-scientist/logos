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
