"""The data core on tables of several structures, with no model and no outcome: a panel, schools
and their students, a log of events, a daily series and a weighted survey, each clean and with
one fact planted.

- With the roles declared, each planted fact gives exactly one finding of its kind, with the
  right count, and the clean table gives none.
- With and without the roles, the findings do not change when the meaning does not: the column
  names (opaque, Vietnamese), the row order (the order findings aside), the column order, the
  delimiter, the encoding; with the roles declared also the format of the unit's codes and of
  the times (a date, a whole year, ``yyyymm``).
- Concrete as its authors publish it: the strength marked a measure, and no outcome declared,
  gives its repeated mixes (skipped when the file is not fetched, see ``test_eda_real``).

Each family changes one thing the checks must not depend on (names, types, order, time units)
and states what must stay the same."""

from collections import Counter
from functools import cache

import numpy as np
import pandas as pd
import pytest

from logos_data.record import MemoryRecord
from logos_dataset.layers import ingest
from logos_dataset.profile import profile
from logos_dataset.study import check
from tests.test_eda_real import RAW, TABLES

pytestmark = pytest.mark.slow

IGNORE = {"clear", "skipped"}
#: Kinds that read the row order: a shuffle of the rows may change them.
ORDER_KINDS = {"drift", "change_point", "sorted_by_outcome", "unit_time_unordered"}


# ---- the families --------------------------------------------------------------------------------


def panel(rng, planted, ids="str", times="wave"):
    """300 people seen in 5 waves; planted: 60 of them leave after the third."""
    rows = []
    for pid in range(300):
        age, sex, base = int(rng.integers(20, 70)), str(rng.choice(["F", "M"])), rng.normal()
        last = 3 if (planted and pid % 5 == 0) else 5
        for w in range(1, last + 1):
            ident = {"str": f"P{pid:04d}", "int": 100000 + pid * 7, "uuid": f"{pid:08x}-aa"}[ids]
            when = {
                "wave": w,
                "date": f"2020-{w:02d}-01",
                "year": 2014 + w,
                "yyyymm": 202000 + w,
            }[times]
            rows.append(
                {
                    "pid": ident,
                    "wave": when,
                    "age_at_entry": age,
                    "sex": sex,
                    "income": round(30000 + 5000 * base + 800 * w + rng.normal(0, 2000), 2),
                }
            )
    return pd.DataFrame(rows)


def schools(rng, planted):
    """2400 students in 80 schools; planted: the school's type varies inside 6 schools."""
    rows = []
    for s in range(80):
        kind = str(rng.choice(["public", "private"]))
        effect = rng.normal(0, 8)
        for k in range(30):
            other = "private" if kind == "public" else "public"
            rows.append(
                {
                    "school_id": f"SCH-{s:03d}",
                    "school_type": other if (planted and s < 6 and k % 4 == 0) else kind,
                    "region": f"R{s % 7}",
                    "student_age": int(rng.integers(14, 18)),
                    "math": round(60 + effect + rng.normal(0, 10), 1),
                }
            )
    return pd.DataFrame(rows)


def events(rng, planted):
    """4000 events of 400 customers; planted: 40 dated 2031 and 5 copied."""
    n = 4000
    customer = rng.integers(0, 400, n)
    ts = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 365 * 24 * 60, n), unit="m")
    frame = pd.DataFrame(
        {
            "customer_id": [f"C{c:04d}" for c in customer],
            "ts": ts.astype(str),
            "amount": np.round(rng.lognormal(3, 1, n), 2),
            "channel": rng.choice(["web", "store", "app"], n),
        }
    )
    if planted:
        frame.loc[rng.choice(n, 40, replace=False), "ts"] = "2031-06-01 00:00:00"
        frame = pd.concat([frame, frame.iloc[:5]], ignore_index=True)
    return frame


def series(rng, planted, times="date"):
    """730 days of a load; planted: a level shift at day 400 and 10 days missing."""
    t = np.arange(730)
    y = 50 + 10 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 3, 730)
    if planted:
        y = y + np.where(t > 400, 15, 0)
    when = {
        "date": pd.date_range("2022-01-01", periods=730, freq="D").strftime("%Y-%m-%d"),
        "year": 1300 + t,
        "yyyymm": [190001 + (i // 12) * 100 + i % 12 for i in t],
    }[times]
    frame = pd.DataFrame({"date": when, "load": y.round(2)})
    return frame.drop(index=range(200, 210)) if planted else frame


def survey(rng, planted):
    """1500 answers of a stratified survey with weights; planted: 12 weights 0 and 3 below."""
    n = 1500
    strata = rng.choice(["urban", "rural"], n, p=[0.8, 0.2])
    w = np.where(strata == "rural", rng.uniform(3, 8, n), rng.uniform(0.2, 1.5, n)).round(4)
    if planted:
        w[:12] = 0.0
        w[12:15] = -1.0
    trait = rng.normal(0, 1, n)
    items = {
        f"q{i}": np.clip(np.round(3 + trait + rng.normal(0, 0.8, n)), 1, 5).astype(int)
        for i in range(1, 7)
    }
    return pd.DataFrame(
        {
            "resp_id": np.arange(n),
            "stratum": strata,
            "psu": rng.integers(1, 60, n),
            "design_weight": w,
            **items,
        }
    )


FAMILIES = {
    "panel": (panel, {"pid": "unit", "wave": "time"}),
    "schools": (schools, {"school_id": "unit"}),
    "events": (events, {"customer_id": "unit", "ts": "time"}),
    "series": (series, {"date": "time"}),
    "survey": (survey, {"design_weight": "weight", "stratum": "stratum", "psu": "cluster"}),
}


def _check(tmp_path, frame, name, roles=None, sep=",", encoding="utf-8"):
    path = tmp_path / f"{name}.csv"
    frame.to_csv(path, index=False, sep=sep, encoding=encoding)
    return check(path, MemoryRecord(), roles=roles)


def _found(checked, mapping=None):
    """The findings as (kind, its columns under their first names), counted."""
    mapping = mapping or {}
    found = {}
    for f in [*checked.profile.findings, *checked.findings]:
        if f.kind not in IGNORE:
            found[(f.check, f.kind, tuple(f.columns))] = f
    return Counter(
        f"{kind}:{','.join(sorted(mapping.get(c, c) for c in columns))}"
        for _, kind, columns in found
    )


# ---- the planted facts ---------------------------------------------------------------------------

FACTS = {
    "panel": ("attrition", ["pid", "wave"], {"n_units": 300, "n_units_left": 60}),
    "schools": (
        "unit_attribute_varies",
        ["school_type", "school_id"],
        {"n_units": 80, "n_units_varying": 6},
    ),
    "series": ("time_gaps", ["date"], {"n_gaps": 1, "n_missing_times": 10, "n_off_step": 0}),
    "survey": (
        "invalid_weights",
        ["design_weight"],
        {"n_invalid": 15, "n_zero": 12, "n_negative": 3},
    ),
}


@pytest.mark.parametrize("name", sorted(FACTS))
def test_each_planted_fact_gives_one_finding_with_its_count_and_the_clean_table_none(
    tmp_path, name
):
    make, roles = FAMILIES[name]
    kind, columns, counts = FACTS[name]
    planted = _check(tmp_path, make(np.random.default_rng(11), True), "planted", roles)
    clean = _check(tmp_path, make(np.random.default_rng(11), False), "clean", roles)
    (found,) = [f for f in planted.findings if f.kind == kind]
    assert found.columns == columns
    assert {k: found.counts[k] for k in counts} == counts
    assert not [f for f in clean.findings if f.kind == kind]


def test_the_attrition_says_when_the_units_left_and_how_many_stay_at_each_wave(tmp_path):
    make, roles = FAMILIES["panel"]
    checked = _check(tmp_path, make(np.random.default_rng(11), True), "panel", roles)
    (found,) = [f for f in checked.findings if f.kind == "attrition"]
    assert found.statistics["left_after"] == {"3": 60}
    assert found.statistics["units_at"] == {"1": 300, "2": 300, "3": 300, "4": 240, "5": 240}


def test_the_weights_report_their_spread_and_leave_the_checks_of_far_values(tmp_path):
    frame = survey(np.random.default_rng(11), False)
    bare = _check(tmp_path, frame, "bare")
    far = ("extreme_values", "multivariate_outlier")
    assert any("design_weight" in f.columns for f in bare.findings if f.kind in far)
    roles = FAMILIES["survey"][1]
    weighted = _check(tmp_path, frame, "weighted", roles)
    assert not any("design_weight" in f.columns for f in weighted.findings if f.kind in far)
    (weights,) = [f for f in weighted.findings if f.check == "weights"]
    w = frame["design_weight"].to_numpy()
    assert weights.statistics["kish_effective_n"] == round(w.sum() ** 2 / (w**2).sum(), 3)
    assert weights.statistics["max_over_min"] == round(w.max() / w.min(), 6)


def test_a_check_without_its_roles_does_not_apply_on_the_coverage_card(tmp_path):
    from logos_dataset.coverage import coverage

    checked = _check(
        tmp_path, schools(np.random.default_rng(11), False), "s", {"school_id": "unit"}
    )
    card = coverage(checked.findings, target="t", suite_version="1.1")
    states = {e["kind"]: (e["state"], e["reasons"]) for e in card.entries}
    assert states["survey_weights"] == ("not_applicable", ["no_role_weight"])
    assert states["time_gaps"] == ("not_applicable", ["no_role_time"])
    assert states["unit_attributes"][0] == "checked"


# ---- the seal from the roles ---------------------------------------------------------------------


def test_a_panel_with_its_unit_is_sealed_by_group_and_a_series_by_time_in_any_format(tmp_path):
    rec = _check(tmp_path, panel(np.random.default_rng(3), False, "int"), "p", {"pid": "unit"})
    assert (rec.profile.recommendation.method, rec.profile.recommendation.columns) == (
        "by_group",
        ["pid"],
    )
    for times in ("year", "yyyymm", "date"):
        frame = series(np.random.default_rng(3), False, times)
        found = _check(tmp_path, frame, times, {"date": "time"}).profile.recommendation
        assert (found.method, found.columns) == ("by_time", ["date"]), times
        bare = _check(tmp_path, frame, f"bare_{times}").profile.recommendation
        if times != "date":  # a whole number is no time until the role says so
            assert bare.method != "by_time"


def test_a_unit_whose_attribute_varies_is_named_and_asked_never_sealed_by_its_configuration(
    tmp_path,
):
    frame = schools(np.random.default_rng(11), True)
    bare = _check(tmp_path, frame, "bare")
    found = bare.profile.recommendation
    assert found.method != "by_group" and found.columns == []
    (unit,) = [f for f in bare.profile.findings if f.kind == "unit_candidate"]
    assert unit.columns == ["school_id"] and unit.id in found.based_on
    assert unit.statistics["attributes_held"] == ["region"]
    assert unit.statistics["attributes_needed"] == 2
    assert unit.statistics["units_varying"]["school_type"] == 6
    assert "school_id" in found.reason and "region" in found.reason
    assert bare.profile.units == []  # a candidate that did not hold names no unit
    declared = _check(tmp_path, frame, "declared", {"school_id": "unit"}).profile.recommendation
    assert (declared.method, declared.columns) == ("by_group", ["school_id"])


def test_concrete_with_its_strength_a_measure_and_no_outcome_is_split_by_its_mixes():
    path = RAW / TABLES["concrete"][0]
    if not path.exists():
        pytest.skip(f"{path} is not fetched")
    record = MemoryRecord()
    ingested = ingest(path, record)
    strength = TABLES["concrete"][1]
    assert profile(ingested).recommendation.method != "by_group"
    found = profile(ingested, None, None, {strength: "measure"})
    (repeated, *_) = [f for f in found.findings if f.kind == "repeated_configuration"]
    assert (repeated.counts["n_configurations"], repeated.counts["n_repeated_configurations"]) == (
        428,
        182,
    )
    assert found.recommendation.method == "by_group"
    assert len(found.recommendation.columns) == 7
    assert all("component" in c for c in found.recommendation.columns)


# ---- the metamorphic relations -------------------------------------------------------------------


@cache
def _base(name, with_roles):
    import tempfile
    from pathlib import Path

    make, roles = FAMILIES[name]
    frame = make(np.random.default_rng(3), True)
    folder = Path(tempfile.mkdtemp())
    return frame, _found(_check(folder, frame, "base", roles if with_roles else None))


def _opaque(frame):
    return {c: f"v{i}" for i, c in enumerate(frame.columns)}


def _vietnamese(frame):
    return {c: f"cột_{i}_đo" for i, c in enumerate(frame.columns)}


RELATIONS = ("opaque names", "Vietnamese names", "rows shuffled", "columns reversed", ";", "utf-16")


@pytest.mark.parametrize("with_roles", [True, False], ids=["roles", "no_roles"])
@pytest.mark.parametrize("relation", RELATIONS)
@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_the_findings_do_not_change_when_the_meaning_does_not(tmp_path, name, relation, with_roles):
    frame, expected = _base(name, with_roles)
    roles = FAMILIES[name][1] if with_roles else None
    mapping: dict[str, str] = {}
    sep, encoding, other = ",", "utf-8", frame
    if relation in ("opaque names", "Vietnamese names"):
        renamed = (_opaque if relation == "opaque names" else _vietnamese)(frame)
        other = frame.rename(columns=renamed)
        mapping = {v: k for k, v in renamed.items()}
        roles = roles and {renamed[c]: r for c, r in roles.items()}
    elif relation == "rows shuffled":
        other = frame.sample(frac=1, random_state=5)
    elif relation == "columns reversed":
        other = frame[list(frame.columns)[::-1]]
    elif relation == ";":
        sep = ";"
    else:
        encoding = "utf-16"
    got = _found(_check(tmp_path, other, "other", roles, sep, encoding), mapping)
    if relation == "rows shuffled":
        expected = Counter(
            {k: v for k, v in expected.items() if k.split(":")[0] not in ORDER_KINDS}
        )
        got = Counter({k: v for k, v in got.items() if k.split(":")[0] not in ORDER_KINDS})
    assert got == expected


@pytest.mark.parametrize("ids", ["int", "uuid"])
def test_with_its_unit_declared_the_format_of_the_codes_changes_nothing(tmp_path, ids):
    roles = FAMILIES["panel"][1]
    base = _found(_check(tmp_path, panel(np.random.default_rng(3), True), "str", roles))
    other = _found(_check(tmp_path, panel(np.random.default_rng(3), True, ids), ids, roles))
    assert other == base


@pytest.mark.parametrize("times", ["year", "yyyymm"])
def test_with_its_time_declared_the_format_of_the_times_changes_nothing(tmp_path, times):
    roles = {"date": "time"}
    base = _found(_check(tmp_path, series(np.random.default_rng(3), True), "date", roles))
    other = series(np.random.default_rng(3), True, times)
    assert _found(_check(tmp_path, other, times, roles)) == base
    roles = FAMILIES["panel"][1]
    waves = _found(_check(tmp_path, panel(np.random.default_rng(3), True), "wave", roles))
    for written in (times, "date"):
        frame = panel(np.random.default_rng(3), True, times=written)
        assert _found(_check(tmp_path, frame, written, roles)) == waves, written
