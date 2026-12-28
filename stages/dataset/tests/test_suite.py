"""Check suite 1.0 on tables with planted truths: each planted problem gives its finding with its
counts, the seal recommendation follows the table's structure and can be made, an outcome is read
without its declared missing codes, and the same file gives the same findings."""

import numpy as np
import pandas as pd
import pytest

from logos_data.record import MemoryRecord
from logos_dataset.explain import finding as explain
from logos_dataset.layers import ingest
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


def test_copies_that_do_not_agree_on_the_outcome_are_counted_behind_the_gate(tmp_path):
    rng = np.random.default_rng(8)
    frame = pd.DataFrame({"x": rng.normal(size=300), "y": rng.choice(["no", "yes"], 300)})
    copies = frame.iloc[:6].copy()
    copies.loc[copies.index[:2], "y"] = copies["y"].iloc[:2].map({"no": "yes", "yes": "no"})
    checked = _run(tmp_path, pd.concat([frame, copies]), outcome="y", seal_text="none")
    (outcome,) = _of(checked, "outcome_profile")
    assert (outcome.counts["n_copy_groups"], outcome.counts["n_copy_groups_apart"]) == (6, 2)
    assert outcome.counts["n_copies_with_outcome"] == 4
    assert "6 groups of rows equal on every other column, 2 hold" in explain(outcome).see
    assert "4 rows repeat an earlier one on every column, the outcome" in explain(outcome).see
    (copied,) = _of(checked, "exact_duplicates")
    assert "every column but the outcome" in explain(copied).see


def test_a_stray_mark_is_a_spelling_and_a_sign_with_meaning_is_not():
    from logos_dataset.recheck import spelled

    assert len({spelled(x) for x in ("north", "north.", "_North", " north ;")}) == 1
    apart = ("A", "A+", "A-", "<5", ">5", "5", ".5", "-5", "?", ".")
    assert len({spelled(x) for x in apart}) == len(apart)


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


def test_a_mix_measured_at_several_ages_is_a_repeated_configuration(tmp_path):
    rng = np.random.default_rng(5)
    mixes = (
        pd.DataFrame({f"c{i}": rng.uniform(100, 500, 150).round(1) for i in range(7)})
        .loc[np.repeat(np.arange(150), 4)]
        .reset_index(drop=True)
    )
    mixes["age"] = np.tile([3, 7, 28, 90], 150)
    mixes["strength"] = rng.uniform(10, 80, len(mixes)).round(2)
    shuffled = mixes.sample(frac=1, random_state=1).reset_index(drop=True)
    checked = _run(tmp_path, shuffled, outcome="strength")
    (repeated,) = _of(checked, "repeated_configuration")
    assert repeated.statistics["varies"] == "age"
    assert (repeated.counts["n_configurations"], repeated.counts["n_rows_in_repeated"]) == (
        150,
        600,
    )
    rec = checked.profile.recommendation  # told, never taken for a unit
    assert (rec.method, rec.columns) == ("random", []) and repeated.id in rec.based_on
    assert "c0, c1, c2 and 4 more columns are measured at several age" in rec.reason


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


def test_the_columns_that_change_along_the_file_are_told_with_no_advice(tmp_path):
    rng = np.random.default_rng(2)
    n = 400
    table = pd.DataFrame({"index": np.linspace(90, 95, n).round(3),
                          "rate": (4 - np.arange(n) / 200 + rng.normal(0, 0.4, n)).round(3),
                          "steady": rng.normal(size=n).round(3)})  # fmt: skip
    rec = _run(tmp_path, table, "a.csv").profile.recommendation
    told = next(x for x in rec.reason.split("; ") if x.startswith("along the file"))
    assert "these change: index (+1.00), rate (-0." in told and "steady" not in told
    assert (rec.method, rec.columns) == ("random", [])


def test_an_outcome_is_read_without_its_declared_missing_codes(tmp_path):
    import pyreadstat

    rng = np.random.default_rng(4)
    n = 300
    q = rng.choice([1.0, 2.0], n)
    q[:20] = 9.0
    age = rng.integers(18, 90, n).astype(float)
    age[20:35] = rng.choice([97.0, 98.0, 99.0], 15)
    frame = pd.DataFrame({"q": q, "age": age, "x": rng.normal(size=n).round(3)})
    path = tmp_path / "s.sav"
    pyreadstat.write_sav(
        frame, str(path), missing_ranges={"q": [9.0], "age": [{"lo": 97.0, "hi": 99.0}]}
    )
    checked = check(path, MemoryRecord(), outcome="q", seal_text="none")
    (outcome,) = _of(checked, "outcome_profile")
    assert set(outcome.counts["levels"]) == {"1", "2"} and outcome.counts["n_filled"] == n - 20
    columns = {c.name: c for c in checked.profile.columns}
    assert columns["age"].missing == 15


@pytest.mark.parametrize(
    ("blank", "method", "columns"), [(False, "by_time", ["day"]), (True, "random", [])]
)
def test_the_recommended_seal_can_be_made(tmp_path, blank, method, columns):
    """A day left out makes an order no cut can follow, so none is recommended."""
    from logos_dataset.profile import profile
    from logos_dataset.seal import decide

    rng = np.random.default_rng(6)
    n = 600
    days = pd.date_range("2020-01-01", periods=n, freq="D").strftime("%Y-%m-%d").to_series()
    if blank:
        days.iloc[10] = ""
    frame = pd.DataFrame({"day": days.to_numpy(), "x": rng.normal(size=n).round(3)})
    path = tmp_path / "d.csv"
    frame.to_csv(path, index=False)
    ingested = ingest(path, MemoryRecord())
    rec = profile(ingested, roles={"day": "time"}).recommendation
    made = decide(ingested.frame, ingested.version, rec.method, rec.fraction, rec.columns)
    assert (made.method, made.columns, made.confirmation_rows) == (method, columns, n // 5)


def test_the_same_file_and_settings_give_the_same_version_and_findings(tmp_path):
    kw = {"outcome": "y", "seal_text": "random:0.2"}
    first = _run(tmp_path, _planted(), **kw)
    second = _run(tmp_path, _planted(), **kw)
    assert first.profile.columns[0].based_on == second.profile.columns[0].based_on
    assert first.seal.id == second.seal.id
    assert [f.id for f in first.findings] == [f.id for f in second.findings]


def test_a_label_written_several_ways_counts_its_other_spellings(tmp_path):
    from logos_dataset.recheck import recheck

    frame = _planted()
    region = np.random.default_rng(5).choice(["east", "west", "north"], len(frame)).astype(object)
    region[300:309] = " East"
    region[309:323] = "WEST "
    frame["region"] = region
    checked = _run(tmp_path, frame, outcome="y", positive="yes", seal_text="none")
    (variant,) = _of(checked, "label_variant")
    assert variant.columns == ["region"]
    assert variant.counts["n_in_variants"] == 23 and variant.counts["n_spelled_apart"] == 2
    assert "East" not in str(variant.model_dump())  # no spelling leaves
    fixed = frame.assign(region=frame["region"].str.strip().str.lower())
    assert recheck(fixed, variant) == 0  # joined: nothing left to count
    assert not [
        f for f in checked.findings if f.kind == "label_variant" and f.columns != ["region"]
    ]


def test_cells_an_intake_left_empty_are_reported_by_their_column(tmp_path):
    frame = _planted()
    frame.loc[50:64, "income"] = None  # the Intake could not read these 15 cells ("1.2*")
    path = tmp_path / "table.csv"
    frame.to_csv(path, index=False)
    checked = check(path, MemoryRecord(), unreadable={"income": 15, "gone": 2})
    (lost,) = [f for f in checked.findings if f.check == "intake_cells"]
    assert (lost.kind, lost.columns) == ("mixed_types", ["income"])
    assert lost.counts == {"n_rows": len(frame), "n_minority": 15}
    # the version keeps the cells, so a later run of the suite on it reports them again
    assert checked.profile and lost.based_on
    plain = check(path, MemoryRecord())
    assert not [f for f in plain.findings if f.check == "intake_cells"]


def test_digits_written_with_leading_zeros_are_a_code_not_a_measure(tmp_path):
    frame = _planted()
    frame["zip"] = [f"{i % 400:05d}" for i in range(len(frame))]
    path = tmp_path / "table.csv"
    frame.to_csv(path, index=False)
    checked = check(path, MemoryRecord())
    (column,) = [c for c in checked.profile.columns if c.name == "zip"]
    assert column.role_suggested not in ("continuous", "discrete")
    assert "zip" not in checked.profile.view.numeric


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
    # brought back, they sit in the middle half of the rest; no row lies in the gap
    last, first = moved.statistics["edges"]
    rest = frame["weight"].drop(range(300, 324))
    assert last == pytest.approx(rest.max()) and first > last * 100_000
    assert not ((frame["weight"] > last) & (frame["weight"] < first)).any()
    q1, q3 = moved.statistics["quartiles"]
    assert q1 <= moved.statistics["back_median"] <= q3
    fixed = frame.copy()
    past = fixed["weight"] > moved.statistics["bound"]
    fixed.loc[past, "weight"] /= moved.statistics["power"]
    assert recheck(fixed, moved) == 0
    # a code repeated on many rows is no unit, and a plain column has nothing to report
    frame.loc[300:323, "weight"] = 9_999_999.0
    frame.to_csv(path, index=False)
    assert not [f for f in check(path, MemoryRecord()).findings if f.check == "unit_scale"]


def test_copies_that_hold_a_value_no_other_row_has_are_counted(tmp_path):
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "level": rng.choice(["a", "b"], 200),
            "size": rng.choice(["s", "m"], 200),
            "weight": rng.normal(70, 10, 200).round(4),
        }
    )
    # five rows copied whole: the weight they hold is theirs alone
    copied = pd.concat([frame, frame.iloc[:5]], ignore_index=True)
    (copies,) = _of(_run(tmp_path, copied), "exact_duplicates")
    assert copies.counts["n_duplicates"] == 5
    assert copies.counts["n_only_in_copies"] == 5
    # rows that agree on two labels of two levels each: every value is shared with many rows
    labels = frame[["level", "size"]]
    (agree,) = _of(_run(tmp_path, labels, name="labels.csv"), "exact_duplicates")
    assert agree.counts["n_duplicates"] == 196
    assert agree.counts["n_only_in_copies"] == 0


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
