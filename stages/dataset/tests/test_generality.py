"""The data core on tables of several structures, with no model and no outcome: a panel, schools
and their students, a log of events, a daily series and a weighted survey, each clean and with
one fact planted.

- With the roles declared, each planted fact gives exactly one finding of its kind, with the
  right count, and the clean table gives none.
- With and without the roles, the findings do not change when the meaning does not: the column
  names (opaque, accented), the row order (the order findings aside), the column order, the
  delimiter, the encoding; with the roles declared also the format of the unit's codes and of
  the times (a date, a whole year, ``yyyymm``).

Each family changes one thing the checks must not depend on (names, types, order, time units)
and states what must stay the same."""

from collections import Counter
from functools import cache

import numpy as np
import pandas as pd
import pytest

from logos_data.record import MemoryRecord
from logos_dataset.study import check

pytestmark = pytest.mark.slow

IGNORE = {"clear", "skipped"}
#: Kinds that read the row order: a shuffle of the rows may change them.
ORDER_KINDS = {"drift", "change_point", "sorted_by_outcome", "unit_time_unordered"}


# ---- the families --------------------------------------------------------------------------------


def panel(rng, planted, ids="str", times="wave"):
    """120 people seen in 5 waves; planted: 24 of them leave after the third."""
    rows = []
    for pid in range(120):
        age, sex, base = int(rng.integers(20, 70)), str(rng.choice(["F", "M"])), rng.normal()
        last = 3 if (planted and pid % 5 == 0) else 5
        for w in range(1, last + 1):
            ident = {"str": f"P{pid:04d}", "int": 100000 + pid * 7}[ids]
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
    """960 students in 80 schools; planted: the school's type varies inside 6 schools."""
    rows = []
    for s in range(80):
        kind = str(rng.choice(["public", "private"]))
        effect = rng.normal(0, 8)
        for k in range(12):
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
    """600 events of 60 customers; planted: 20 dated 2031 and 5 copied."""
    n = 600
    customer = rng.integers(0, 60, n)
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
        frame.loc[rng.choice(n, 20, replace=False), "ts"] = "2031-06-01 00:00:00"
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
    """600 answers of a stratified survey with weights; planted: 12 weights 0 and 3 below."""
    n = 600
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
    "panel": (
        "attrition",
        ["pid", "wave"],
        {
            "n_units": 120,
            "n_units_left": 24,
            "left_after": {"3": 24},
            "units_at": {"1": 120, "2": 120, "3": 120, "4": 96, "5": 96},
        },
    ),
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
    told = {**found.statistics, **found.counts}
    assert {k: told[k] for k in counts} == counts
    assert not [f for f in clean.findings if f.kind == kind]


# ---- the metamorphic relations -------------------------------------------------------------------


@cache
def _base(name, with_roles):
    import tempfile
    from pathlib import Path

    make, roles = FAMILIES[name]
    frame = make(np.random.default_rng(3), True)
    folder = Path(tempfile.mkdtemp())
    return frame, _found(_check(folder, frame, "base", roles if with_roles else None))


#: Each family with its columns renamed, reversed and written another way at once; the two that
#: have an order in time with their rows shuffled; the panel with no role declared.
SAME_MEANING = [
    *((name, "columns", True) for name in sorted(FAMILIES)),
    *((name, "rows shuffled", True) for name in ("panel", "series")),
    ("panel", "columns", False),
]


@pytest.mark.parametrize(("name", "relation", "with_roles"), SAME_MEANING)
def test_the_findings_do_not_change_when_the_meaning_does_not(tmp_path, name, relation, with_roles):
    frame, expected = _base(name, with_roles)
    roles = FAMILIES[name][1] if with_roles else None
    mapping: dict[str, str] = {}
    sep, encoding, other = ",", "utf-8", frame
    if relation == "rows shuffled":
        other = frame.sample(frac=1, random_state=5)
    else:
        renamed = {c: f"größe_{i}_é" for i, c in enumerate(frame.columns)}
        other = frame.rename(columns=renamed).iloc[:, ::-1]
        mapping = {v: k for k, v in renamed.items()}
        roles = roles and {renamed[c]: r for c, r in roles.items()}
        sep, encoding = ";", "utf-16"
    got = _found(_check(tmp_path, other, "other", roles, sep, encoding), mapping)
    if relation == "rows shuffled":
        expected = Counter(
            {k: v for k, v in expected.items() if k.split(":")[0] not in ORDER_KINDS}
        )
        got = Counter({k: v for k, v in got.items() if k.split(":")[0] not in ORDER_KINDS})
    assert got == expected
