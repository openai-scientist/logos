"""The harder series: a fault is caught only by a finding that speaks of it, on its columns, with
its rows; and the planted tables hold what the key says."""

import io

import numpy as np
import pandas as pd
import pytest

from logos_eval.data_bench import harder, plain_statistics


def _clean(n: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    whole = rng.gamma(4.0, 30.0, n) + 5
    return pd.DataFrame({
        "part": whole * rng.uniform(0.2, 0.9, n), "whole": whole, "speed": rng.normal(80, 9, n),
        "town": rng.choice(["Hanoi", "Danang", "Saigon"], n), "result": rng.integers(0, 2, n),
    }).round(4).astype(str)  # fmt: skip


@pytest.mark.parametrize("level", harder.LEVELS)
def test_the_key_counts_the_rows_that_differ_from_the_clean_twin(level):
    clean = _clean()
    chosen = harder.plan("t", clean, {"result"})
    made, faults = harder.make("t", level, clean, chosen)
    same = made.iloc[: len(clean)]
    for fault in faults:
        if fault["fault"] == "repeated_rows":
            assert int(made.duplicated().sum()) == fault["rows"]
            continue
        for column in fault["columns"]:
            changed = int((same[column] != clean[column]).sum())
            # the copies of a changed row are counted too
            assert 0 < changed <= fault["rows"]
    assert (made["result"].iloc[: len(clean)] == clean["result"]).all()


FAULT = {"fault": "missing_code", "columns": ["speed"], "rows": 10}


def _finding(kind, columns, **numbers):
    return {"kind": kind, "columns": columns, "numbers": numbers}


@pytest.mark.parametrize(("planted", "clean", "caught", "exact"), [
    ([_finding("end_code", ["speed"], n_rows=10, value=-999)], [], True, True),
    ([_finding("extreme_values", ["speed"], n_beyond=14)],
     [_finding("extreme_values", ["speed"], n_beyond=5)], True, False),
    # as many rows, but the clean twin had them already
    ([_finding("extreme_values", ["speed"], n_beyond=10)],
     [_finding("extreme_values", ["speed"], n_beyond=10)], False, False),
    ([_finding("end_code", ["whole"], n_rows=10, value=-999)], [], False, False),
    # a finding of another thing that counts as many rows
    ([_finding("cross_rule", ["speed", "whole"], n_violations=10, family="not_greater")], [],
     False, False),
    ([_finding("exact_duplicates", ["speed"], n_duplicates=10)], [], False, False),
])  # fmt: skip
def test_only_a_finding_that_speaks_of_the_fault_earns_it(planted, clean, caught, exact):
    said = harder.judge(FAULT, planted, clean)
    assert (said["caught"], said["exact"]) == (caught, exact)


def test_a_contradiction_needs_both_its_columns():
    fault = {"fault": "contradiction", "columns": ["part", "whole"], "rows": 10}
    one = [_finding("cross_rule", ["part", "town"], n_violations=10, family="x")]
    both = [_finding("cross_rule", ["part", "whole"], n_violations=10, family="x")]
    assert not harder.judge(fault, one, [])["caught"] and harder.judge(fault, both, [])["caught"]


def test_plain_statistics_tells_the_easy_faults():
    clean = _clean()
    chosen = {k: v for k, v in harder.plan("t", clean, {"result"}).items() if k != "contradiction"}
    made, faults = harder.make("t", "easy", clean, chosen)
    read = [pd.read_csv(io.StringIO(c.to_csv(index=False))) for c in (made, clean)]
    found = [plain_statistics.findings(f) for f in read]
    assert {f["fault"] for f in faults if harder.judge(f, *found)["caught"]} == set(chosen)


def test_the_core_is_scored_on_the_planted_tables_and_on_the_clean_twin(monkeypatch):
    clean = _clean(400)
    clean.loc[:39, "town"] = "?"  # the twin's own quirk
    monkeypatch.setattr(harder, "load", lambda name: (clean, {
        "missing_code": ["speed"], "label_variant": ["town"], "repeated_rows": []}))  # fmt: skip
    line = harder._table("logos", "t")
    told = harder.summary([line])
    assert not told["broken"] and told["by_fault"]["repeated_rows"]["hard"] == "1/1"
    assert told["by_fault"]["missing_code"]["easy"] == "1/1"
    twin = told["alarms_on_clean_twins"]
    assert twin["by_kind"]["missing_word"] == 1  # over the whole table
    assert twin["planted_columns"]["missing_code"] == "0/1"  # not on the column of the fault

    def breaks(frames):
        raise ValueError("no")

    monkeypatch.setitem(harder.TOOLS, "simple", breaks)
    broken = harder.summary([harder._table("simple", "t")])
    assert broken["broken"] == ["t"] and broken["caught"].startswith("0/")
    assert broken["alarms_on_clean_twins"]["planted_columns"] == {}  # unknown, never none
