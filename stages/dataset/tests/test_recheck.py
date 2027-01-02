"""A finding's own condition counted again: what verify credits as fixed."""

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import DatasetVersion, Finding
from logos_data.record import MemoryRecord
from logos_dataset.cleaning import Cleaning
from logos_dataset.recheck import breaks, recheck
from logos_dataset.study import check
from logos_dataset.verify import _unit_left


def _finding(kind: str, columns: list[str], **statistics) -> Finding:
    return Finding(check=kind, check_version="1", kind=kind, columns=columns,
                   statistics=statistics, based_on=["v"])  # fmt: skip


def test_a_code_is_fixed_only_when_no_row_holds_it():
    code = _finding("end_code", ["pdays"], value=999.0)
    assert recheck(pd.DataFrame({"pdays": [999, 3, 999]}), code) == 2
    assert recheck(pd.DataFrame({"pdays": [None, 3, None]}), code) == 0
    # an Arrow-backed column after a recode reads the same
    assert recheck(pd.DataFrame({"pdays": pd.Series([999, 3], dtype="int64[pyarrow]")}), code) == 1
    # a dropped column holds the code no more
    assert recheck(pd.DataFrame({"other": [999]}), code) == 0


def test_a_range_is_counted_by_its_own_ends():
    """1227-133939-5ea0: "price below 0" stayed open after a step emptied those cells."""
    prices = pd.DataFrame({"price": ["-5", "0", None, "900"]})
    assert recheck(prices, _finding("out_of_range", ["price"], low=0.0, high=None)) == 1
    assert recheck(prices, _finding("out_of_range", ["price"], low=0.0, high=100.0)) == 2
    assert recheck(prices.iloc[1:], _finding("out_of_range", ["price"], low=0.0)) == 0
    assert recheck(prices, _finding("out_of_range", ["price"])) is None


def test_what_must_hold_is_counted_by_the_part_it_breaks():
    """A short rule says of errors nobody listed that they are wrong: a slip in a code, a city
    that is not that of its postcode, an age no one has. An empty cell breaks nothing."""
    zips = ["10001"] * 5 + ["94110"] * 4 + ["9411x", None]
    city = ["NY"] * 4 + ["NYC"] + ["SF"] * 4 + ["SF", "NY"]
    table = pd.DataFrame({"zip": zips, "city": city, "age": [30] * 9 + [455, None]})
    assert breaks(table, "zip", {"written": "[0-9]{5}"})["written"].to_numpy().nonzero()[0] == [9]
    assert breaks(table, "city", {"follows": "zip"})["follows"].to_numpy().nonzero()[0] == [4]
    ages = breaks(table, "age", {"low": 0, "high": 120, "written": None})
    assert ages.sum().to_dict() == {"low": 0, "high": 1}
    # two rows that differ have no majority to break
    assert not breaks(table.iloc[[3, 4]], "city", {"follows": "zip"}).any(axis=None)
    assert recheck(table, _finding("out_of_range", ["zip"], written="[0-9]{5}")) == 1
    assert recheck(table.iloc[:9], _finding("out_of_range", ["zip"], written="[0-9]{5}")) == 0


def test_duplicates_are_counted_only_while_every_compared_column_is_there():
    twins = _finding("exact_duplicates", ["a", "b"])
    frame = pd.DataFrame({"a": [1, 1, 2, 2], "b": [5, 5, 6, 7]})
    assert recheck(frame, twins) == 1
    assert recheck(frame.drop_duplicates(), twins) == 0
    # without b, rows that differed collide: the old comparison cannot be made again
    assert recheck(frame[["a"]], twins) is None


def _slips(tmp_path, outcome):
    """4,000 prices, some in cents: a cheap thing's cents sit among the units, and one thing is
    truly dear."""
    rng = np.random.default_rng(3)
    carat = rng.uniform(0.2, 3, 4000)
    price = 4000 * carat**1.7 * np.exp(rng.normal(0, 0.15, 4000))
    cents = rng.random(4000) < 0.03
    price = np.where(cents, price * 100, price)
    carat[0], price[0], cents[0] = 2.9, 45_000.0, False
    pd.DataFrame({"carat": carat, "price": price}).to_csv(tmp_path / "t.csv", index=False)
    record = MemoryRecord()
    checked = check(tmp_path / "t.csv", record, outcome="price" if outcome else None,
                    seal_text="random:0.2" if outcome else None)  # fmt: skip
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    (slip,) = [f for f in checked.findings if f.kind == "unit_scale"]
    return cleaning, slip, pd.Series(cents)


@pytest.mark.parametrize("outcome", [False, True])
def test_a_unit_is_mended_only_when_the_very_rows_in_doubt_were(tmp_path, outcome):
    """1227-133939-5ea0: one wrong price was left, and a step in code that touched another row of
    the column was enough to read it as mended."""
    cleaning, slip, cents = _slips(tmp_path, outcome)
    frame = cleaning.frame
    if outcome:
        cents = cents & frame.index.isin(cleaning.exploration(frame).index)
    assert slip.counts["n_scaled"] == cents.sum()

    def left(table):
        return _unit_left(cleaning, table, slip)

    right = frame.assign(price=frame["price"].where(~cents, frame["price"] / 100))
    assert left(frame) == cents.sum() and left(right) == 0  # the truly dear thing stays whole
    # by the bound alone: the cheap ones in cents are missed, the dear ones taken
    past = frame["price"] > slip.statistics["bound"]
    by_bound = left(frame.assign(price=frame["price"].where(~past, frame["price"] / 100)))
    assert by_bound == (past != cents)[cleaning.exploration(frame).index].sum() > 0
    # one is left, and another row is changed: that mends nothing
    one = cents.idxmax()
    almost = right.assign(price=right["price"].where(right.index != one, frame["price"]))
    plain = cleaning.exploration(frame).index.difference(cents[cents].index)[0]
    other = almost.assign(price=almost["price"].where(almost.index != plain, 1.0))
    assert left(almost) == left(other) == 1
    # emptied or dropped, a row is in no unit; the others put in cents instead is a repair too
    assert left(almost.drop(index=one)) == 0
    assert left(almost.assign(price=almost["price"].where(almost.index != one))) == 0
    assert left(frame.assign(price=frame["price"].where(cents, frame["price"] * 100))) == 0
    # put in no unit of the column by another factor, a cap, a zero or a price below it, a row was
    # not put right; nor were the others that were made a hundred times larger
    none = frame["price"] * 0
    for wrong in (frame["price"] / 10, frame["price"] / 10_000, none + 3, none, none - 100):
        assert left(frame.assign(price=frame["price"].where(~cents, wrong))) == cents.sum()
    good = cleaning.exploration(frame).index.difference(cents[cents].index)[:200]
    assert left(right.assign(price=right["price"].where(~right.index.isin(good),
                                                        right["price"] * 100))) == 200  # fmt: skip
    # cents are whole numbers
    assert left(right.assign(price=right["price"].round())) == 0
    capped = right.assign(price=right["price"].clip(upper=right["price"].quantile(0.9)))
    assert left(capped) == (right["price"] > 1.05 * capped["price"])[cents & right.index.isin(
        cleaning.exploration(frame).index)].sum()  # fmt: skip
    # cells that are no number any more, or a column of other values, cannot be followed
    assert left(frame.assign(price=frame["price"].map("{:.2f} USD".format))) is None
    assert left(frame.assign(price=np.log(frame["price"]))) is None
    # rows that cannot be found again are not said to be mended
    lost = slip.model_copy(update={"counts": {**slip.counts, "n_scaled": 7}})
    assert _unit_left(cleaning, right, lost) is None
    assert left(right.set_axis(right.index + 90_000)) is None
