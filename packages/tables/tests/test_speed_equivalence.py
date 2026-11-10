"""The faster readings of a table give the answers of the plain ones, cell for cell."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

from logos_tables import cross_rules
from logos_tables.blind import associations, leakage_screen, unconfirmed_screen
from logos_tables.firewall import level_labels
from logos_tables.harmonise import normalise_text, numbers_of
from logos_tables.screening import completeness, screening
from tests.screening_args import build

_EDGE = [
    "1", "1.0", " 5", "5 ", "1e3", "-0", "inf", "-inf", "nan", "", "1,000", "0x10", "1_000",
    "+7", ".5", "5.", "9223372036854775807", "9223372036854775808", "abc", None, "True", "1 2",
]  # fmt: skip


@pytest.mark.parametrize("dtype", ["string", "object", "str"])
def test_numbers_are_read_as_pandas_reads_them(dtype):
    for cells in (_EDGE * 3, ["1", "2", "3", "2"], [None, None], []):
        series = pd.Series(cells, dtype=dtype)
        for part in (series, series.dropna()):
            pd.testing.assert_series_equal(pd.to_numeric(part, errors="coerce"), numbers_of(part))


def _crosstab_effect(answered, cells, min_cell, max_levels):
    keep = cells.notna().to_numpy()
    mask = answered[keep]
    table = pd.crosstab(cells[keep].astype(str).to_numpy(), mask)
    if len(table) > max_levels:
        return None
    table = table[table.sum(axis=1) >= min_cell]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    statistic, p_value, _, _ = chi2_contingency(table, correction=False)
    return float(np.sqrt(statistic / table.to_numpy().sum())), float(p_value)


def test_the_effect_of_a_category_on_answering_is_that_of_the_crosstab():
    rng = np.random.default_rng(5)
    n = 600
    answered = rng.random(n) < 0.6
    cells = pd.Series(rng.choice(["a", "b", "c", "d", "rare"], n, p=[0.3, 0.3, 0.2, 0.19, 0.01]))
    cells[rng.random(n) < 0.1] = None
    cells = cells.where(~(cells == "rare") | (np.arange(n) < 3))
    for min_cell, max_levels in ((5, 30), (1, 30), (5, 3)):
        got = completeness._effect(answered, cells, False, min_cell, max_levels)
        assert got == _crosstab_effect(answered, cells, min_cell, max_levels)
    assert got is None  # three levels allowed, four present
    kept = completeness._effect(answered, cells, False, 5, 30)
    assert kept != completeness._effect(answered, cells.where(cells != "a"), False, 5, 30)


def _plain_sums(frame, columns, anchors, a):
    names = sorted(columns)[: cross_rules.MAX_SUM_COLUMNS]
    values = {c: pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float) for c in names}
    found = []
    for total in names:
        others = [c for c in names if c != total]
        for first, second in combinations(others, 2):
            if not cross_rules._touches((total, first, second), anchors):
                continue
            t, p, q = values[total], values[first], values[second]
            both = ~(np.isnan(t) | np.isnan(p) | np.isnan(q))
            rows = int(both.sum())
            if rows < a.min_rows:
                continue
            t, p, q = t[both], p[both], q[both]
            if (p != 0).mean() < cross_rules.PART_NONZERO_MIN:
                continue
            if (q != 0).mean() < cross_rules.PART_NONZERO_MIN:
                continue
            broken = int((np.abs(t - (p + q)) > a.sum_tolerance * np.abs(t)).sum())
            if broken == 0 or cross_rules._share(broken, rows) > a.violation_max:
                continue
            params = {"tolerance": a.sum_tolerance}
            found.append(
                cross_rules._rule("sum_equals", [total, first, second], params, rows, broken)
            )
    return found


def _sum_frame():
    rng = np.random.default_rng(3)
    n = 500
    a, b = rng.integers(1, 50, n).astype(float), rng.integers(1, 50, n).astype(float)
    total = a + b
    total[:4] += 7  # a few rows break the sum
    frame = pd.DataFrame(
        {"total": total, "a": a, "b": b, "c": rng.normal(size=n), "z": np.zeros(n)}
    ).astype(object)
    frame.loc[rng.random(n) < 0.05, "a"] = None
    frame.loc[5, "b"] = "n/a"
    return frame


def _ask(tolerance=1e-6, violation_max=0.05):
    return cross_rules._Ask(
        min_cell=5, min_rows=30, violation_max=violation_max, gate_violation_max=0.1,
        conditional_violation_max=0.1, conditional_outside_max=0.1, sum_tolerance=tolerance,
        start_age=18,
    )  # fmt: skip


def test_a_sum_is_found_as_it_always_was():
    frame, columns = _sum_frame(), ["total", "a", "b", "c", "z"]
    ask = _ask()
    got = cross_rules._sums(frame, columns, {"total", "z"}, ask)
    assert got == _plain_sums(frame, columns, {"total", "z"}, ask)
    assert [r["columns"] for r in got] == [["total", "a", "b"]]
    loose = _ask(tolerance=100.0)
    assert cross_rules._sums(frame, columns, {"total"}, loose) != got


def test_the_checks_that_read_an_outcome_share_one_reading_of_it():
    rng = np.random.default_rng(2)
    n = 400
    y = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "y": y,
            "linked": 0.8 * y + rng.normal(size=n) * 0.7,
            "copy": y * 3 + 1,
            "alone": rng.normal(size=n),
            "words": rng.choice(["p", "q", "r"], n),
        }
    )
    others = ["linked", "copy", "alone", "words"]
    scan = associations(frame, "y", others)
    assert leakage_screen(frame, "y", others, 0.95, scan) == leakage_screen(
        frame, "y", others, 0.95
    )
    assert unconfirmed_screen(frame, "y", others, 0.5, 0.95, scan) == unconfirmed_screen(
        frame, "y", others, 0.5, 0.95
    )
    answer = screening(frame, build(numeric=["y", "linked", "copy", "alone"], outcomes=["y"]))
    found = {
        (f["check_id"], tuple(f["columns"]))
        for f in answer["screening"]["findings"]
        if f["check_id"] in ("leakage", "order_unconfirmed")
    }
    assert found == {("leakage", ("y", "copy")), ("order_unconfirmed", ("y", "linked"))}
    # a scan of another outcome gives other flags
    assert leakage_screen(frame, "y", others, 0.95, associations(frame, "alone", others)) != (
        leakage_screen(frame, "y", others, 0.95)
    )


def _plain_level_labels(frame, min_cell):
    labels = set()
    for column in frame.columns:
        cells = frame[column].dropna().astype(str).value_counts()
        parts = {}
        for cell, n in cells.items():
            if n >= min_cell:
                labels.update((cell, normalise_text(cell)))
            for part in cell.split(";"):
                text = normalise_text(part)
                if text:
                    parts[text] = parts.get(text, 0) + int(n)
        labels.update(text for text, n in parts.items() if n >= min_cell)
    return labels


def test_the_level_labels_are_those_of_the_plain_reading():
    frame = pd.DataFrame(
        {
            "a": ["x; y", "x;y", " x ", "z"] * 5,
            "b": ["x", "y;  z", "’q’", None] * 5,
            "c": range(20),
        }
    )
    assert level_labels(frame, 5) == _plain_level_labels(frame, 5)
    assert level_labels(frame, 5) != level_labels(frame, 6)
