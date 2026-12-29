"""Check suite 1.0 on tables with planted truths: each planted problem gives its finding with its
counts, the seal recommendation follows the table's structure and can be made, an outcome is read
without its declared missing codes, and the same file gives the same findings."""

import numpy as np
import pandas as pd
import pytest

from logos_data.record import MemoryRecord
from logos_dataset import suite
from logos_dataset.seal import SealError
from logos_dataset.study import check

MISSING_KINDS = {"missing_word", "co_missing", "little_mcar", "end_code"}


def _planted(n=600, seed=3):
    rng = np.random.default_rng(seed)
    job = rng.choice(["admin", "services", "student"], n).astype(object)
    job[:30] = "unknown"
    pdays = rng.integers(0, 21, n).astype(object)
    pdays[100:140] = 999
    score = rng.normal(50, 10, n).round(1).astype(object)
    score[200:212] = "?"
    slag = np.where(rng.random(n) < 0.45, 0.0, rng.uniform(50, 300, n).round(1))
    frame = pd.DataFrame(
        {
            "job": job,
            "pdays": pdays,
            "score": score,
            "slag": slag,
            "income": rng.uniform(10_000, 110_000, n).round(2),
            "rate": rng.uniform(0.1, 0.6, n).round(3),
            "macro": (np.linspace(90, 95, n) + rng.normal(0, 0.8, n)).round(3),
            "index": (np.linspace(1, 5, n) + rng.normal(0, 0.6, n)).round(3),
            "y": np.where(np.arange(n) < n * 0.7, "no", "yes"),
        }
    )
    frame.iloc[-5:] = frame.iloc[:5].to_numpy()  # five rows copy earlier rows exactly
    return frame


def _run(tmp_path, frame, name="table.csv", **kw):
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return check(path, MemoryRecord(), **kw)


def _of(checked, kind):
    return [f for f in checked.findings if f.kind == kind]


def test_each_planted_problem_gives_its_finding(tmp_path):
    checked = _run(tmp_path, _planted(), outcome="y", positive="yes", seal_text="none")
    words = {f.columns[0]: f.counts["levels"] for f in _of(checked, "missing_word")}
    assert words == {"job": {"unknown": 35}, "score": {"?": 12}}  # 30 planted, 5 copied
    codes = {
        (f.columns[0], f.statistics["value"]): f.counts["n_rows"] for f in _of(checked, "end_code")
    }
    assert codes == {("pdays", 999.0): 40}
    assert not _of(checked, "mixed_types")  # "?" is told once, as a missing word
    typed = _planted().replace({"score": {"?": "12 kg"}})
    (mixed,) = _of(_run(tmp_path, typed, "typed.csv"), "mixed_types")
    assert (mixed.columns, mixed.counts["n_minority"]) == (["score"], 12)
    (copies,) = _of(checked, "exact_duplicates")
    assert copies.counts["n_duplicates"] == 5
    # how a column is spread or moves along the file is on its card, never a finding to judge
    shape = {"drift", "scale_spread", "extreme_values", "rounding", "change_point", "zero_at_end",
             "multivariate_outlier", "structured_text_candidate"}  # fmt: skip
    assert not shape & {f.kind for f in checked.findings}
    (zeros,) = _of(checked, "zero_inflation")
    assert zeros.columns == ["slag"]
    assert not [f for f in checked.findings if f.kind in MISSING_KINDS and "slag" in f.columns]
    (order,) = _of(checked, "sorted_by_outcome")
    assert order.reads_outcome and order.statistics["value"] > 0.5
    (outcome,) = _of(checked, "outcome_profile")
    assert outcome.counts["levels"] == {"no": 425, "yes": 175}
    assert (outcome.counts["n_copy_groups"], outcome.counts["n_copy_groups_apart"]) == (5, 0)
    assert outcome.statistics["positive_share"] == pytest.approx(175 / 600, abs=1e-6)
    along = outcome.statistics["along_the_file"]
    assert along["rows"] == [120] * 5 and along["of"] == "yes"
    assert sum(along["values"]) / 5 == pytest.approx(175 / 600, abs=1e-5)


@pytest.mark.parametrize(("rare", "common", "rows"), [
    ("Euhtyroid", "Euthyroid", 2),  # two letters swapped
    ("marrid", "married", 2),  # one left out
    ("singgle", "single", 2),  # one doubled
    ("type b", "type a", 0),  # another answer
    ("basic.6y", "basic.4y", 0),
    ("form", "from", 0),  # too short to tell a slip from a word
])  # fmt: skip
def test_a_rare_label_one_slip_from_a_common_one_is_that_label(rare, common, rows):
    from logos_dataset.recheck import label_variants

    assert label_variants(pd.Series([common] * 60 + [rare] * 2 + ["other"] * 40))[0] == rows
    # two answers people do give are never joined
    assert label_variants(pd.Series([common] * 60 + [rare] * 40))[0] == 0


def test_the_recommendation_follows_units_and_tells_the_rows(tmp_path):
    rng = np.random.default_rng(9)
    patients = np.repeat(np.arange(150), 4)
    visits = pd.DataFrame(
        {
            "patient": patients,
            "sex": rng.choice(["f", "m"], 150)[patients],
            "birth": rng.integers(1940, 2000, 150)[patients],
            "pressure": rng.normal(120, 15, len(patients)).round(1),
        }
    ).sample(frac=1, random_state=2)
    rec = _run(tmp_path, visits, "v.csv").profile.recommendation
    assert (rec.method, rec.columns) == ("random", []) and "values of patient" in rec.reason
    with pytest.raises(SealError, match="name the one that says the unit"):
        _run(tmp_path, visits, "v.csv", seal_text="by_group:0.2")  # no candidate is taken
    said = _run(tmp_path, visits, "v.csv", roles={"patient": "unit"}).profile.recommendation
    assert (said.method, said.columns) == ("by_group", ["patient"])

    small = pd.DataFrame({"x": rng.normal(size=200).round(3), "z": rng.normal(size=200).round(3)})
    rec = _run(tmp_path, small, "s.csv").profile.recommendation
    assert (rec.method, rec.fraction) == ("random", 0.2) and "200 rows" in rec.reason


def test_the_same_file_and_settings_give_the_same_version_and_findings(tmp_path):
    kw = {"outcome": "y", "seal_text": "random:0.2"}
    first = _run(tmp_path, _planted(), **kw)
    second = _run(tmp_path, _planted(), **kw)
    assert first.profile.columns[0].based_on == second.profile.columns[0].based_on
    assert first.seal.id == second.seal.id
    assert [f.id for f in first.findings] == [f.id for f in second.findings]


def test_rows_recorded_in_another_unit_are_measured_and_a_conversion_clears_them(tmp_path):
    from logos_dataset.recheck import recheck

    frame = _planted()
    rng = np.random.default_rng(5)
    frame["weight"] = rng.normal(70, 8, len(frame)).round(1)
    frame.loc[300:323, "weight"] *= 1_000_000  # 24 rows in milligrams among kilograms
    path = tmp_path / "table.csv"
    frame.to_csv(path, index=False)
    checked = check(path, MemoryRecord())
    (moved,) = [f for f in checked.findings if f.check == "unit_scale"]
    assert moved.columns == ["weight"] and moved.counts["n_scaled"] == 24
    assert moved.statistics["power"] == 1_000_000 and moved.statistics["side"] == "above"
    # no row lies in the gap, read as times the usual weight; the bound parts them wholly
    last, first = moved.statistics["edges"]
    assert first > last * 100_000 and moved.statistics["n_missed"] == 0
    fixed = frame.copy()
    past = fixed["weight"] > moved.statistics["bound"]
    fixed.loc[past, "weight"] /= moved.statistics["power"]
    assert recheck(fixed, moved) == 0
    own_words = moved.model_copy(update={"statistics": {}})  # no bound: nothing to count again
    assert recheck(fixed, own_words) is None
    # a code repeated on many rows is no unit, and a plain column has nothing to report
    frame.loc[300:323, "weight"] = 9_999_999.0
    frame.to_csv(path, index=False)
    assert not [f for f in check(path, MemoryRecord()).findings if f.check == "unit_scale"]


def test_an_outcome_in_two_units_is_found_beside_the_rows_alike_though_no_gap_parts_the_column(
    tmp_path,
):
    """1227-164433-ea23: 1,032 prices of diamonds a hundred times too high, those of small stones
    among the prices of large ones. No check read the outcome's units, and the answer stayed
    open; three stray prices of 1 or 2 at the other end hid them from the first mend."""
    rng = np.random.default_rng(3)
    carat = rng.uniform(0.2, 3, 4000)
    price = 4000 * carat**1.7 * np.exp(rng.normal(0, 0.25, 4000))
    cents = rng.random(4000) < 0.03
    price = np.where(cents, price * 100, price)
    price[:3] = 1
    frame = pd.DataFrame({"carat": carat, "depth": rng.normal(61, 1, 4000), "price": price})
    result = _run(tmp_path, frame, outcome="price", seal_text="random:0.2")
    (found,) = [f for f in result.findings if f.check == "unit_scale"]
    assert found.columns == ["price"] and found.reads_outcome and found.part == "exploration"
    s = found.statistics
    # which column the outcome goes with is not told before the outcome is opened
    assert (s["power"], s["side"], "like" in s) == (100, "above", False)
    assert abs(found.counts["n_scaled"] - cents.sum() * 0.8) < 25
    # real prices as far apart, of stones as large as that, are none
    size = np.exp(rng.normal(3, 1.2, 4000))
    frame = pd.DataFrame({"size": size, "cost": 50 * size * np.exp(rng.normal(0, 0.3, 4000))})
    result = _run(tmp_path, frame, "real.csv", outcome="cost", seal_text="random:0.2")
    assert not [f for f in result.findings if f.check == "unit_scale"]


def test_a_part_above_its_whole_is_told_and_sound_columns_are_not(tmp_path):
    """The order of two columns is told only where their names say they are of one thing: height
    and weight are in one order by size alone."""
    n = 500
    rng = np.random.default_rng(5)
    total = rng.gamma(4.0, 30.0, n) + 5
    frame = pd.DataFrame({
        "free_acid": total * rng.uniform(0.2, 0.95, n), "total_acid": total,
        "height": total * 2 + rng.normal(0, 40, n),
    })  # fmt: skip

    def told(table):
        path = tmp_path / "t.csv"
        table.to_csv(path, index=False)
        found = check(str(path), MemoryRecord(), header=True, source="lab").findings
        return {
            (tuple(f.columns), f.counts["n_violations"])
            for f in found
            if f.statistics.get("family") == "not_greater"
        }

    assert not told(frame)
    parts = frame["free_acid"].copy()
    frame.loc[:3, "free_acid"], frame.loc[:3, "total_acid"] = total[:4], parts[:4]
    assert told(frame) == {(("free_acid", "total_acid"), 4)}


def test_a_text_of_its_own_in_each_row_has_no_effect_to_measure():
    """An id beside a number: nothing is left to divide by, and the effect was not a number."""
    rows = pd.Series([1.0, 2.0, 5.0, 9.0])
    assert suite._epsilon_squared(rows, pd.Series(list("abcd"))) is None
    assert suite._epsilon_squared(rows, pd.Series(list("aabb")))["value"] > 0
