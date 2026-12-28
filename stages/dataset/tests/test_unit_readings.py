"""Which columns may name the unit of a row (``seal.unit_columns``), and what settles one. The
small bench batch held three of four studies at exploration for columns nobody settled (bank:
cons.conf.idx, cons.price.idx, nr.employed; SUPPORT2: adls, adlsc, dzgroup). Their documents say
what they are; their values do not, so a decision clears them and code never does."""

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import DatasetVersion, Finding
from logos_data.params import Params
from logos_data.record import MemoryRecord
from logos_dataset import handoff
from logos_dataset.cleaning import Cleaning
from logos_dataset.dictionary import propose_meaning
from logos_dataset.seal import (
    UNITS_SPLIT,
    unit_columns,
)
from logos_dataset.study import check

FAST = Params(permutations=40)


def _stored(kind: str, column: str, **statistics) -> Finding:
    check_ = "unit_candidates" if kind == "unit_candidate" else "drift"
    return Finding(check=check_, check_version="1", kind=kind, columns=[column],
                   statistics=statistics, based_on=["v"])  # fmt: skip


#: records.jsonl of 1221-152436-eb40, lines 27-35, and of 1221-160327-5f49, lines 55-57
BANK = [
    _stored("unit_candidate", "cons.price.idx", icc_median=0.332),
    _stored("unit_candidate", "cons.conf.idx", icc_median=0.332),
    _stored("unit_candidate", "nr.employed", attributes_held=["emp.var.rate"]),
    *(_stored("drift", c) for c in ("emp.var.rate", "cons.price.idx", "cons.conf.idx")),
]
SUPPORT2 = [
    _stored("unit_candidate", "dzgroup", attributes_held=["dzclass"]),
    _stored("unit_candidate", "adls", attributes_held=["adlsc"]),
    _stored("unit_candidate", "adlsc", attributes_held=["adls"]),
]


def test_the_stored_candidates_stay_open_until_a_decision_settles_them():
    assert unit_columns(BANK, {}) == ["cons.conf.idx", "cons.price.idx", "nr.employed"]
    # the document's reading, column by column (calls.txt: monthly and quarterly indicators)
    said = dict.fromkeys(("cons.price.idx", "cons.conf.idx", "nr.employed"), "measure")
    assert unit_columns(BANK, said) == []
    # or the unit itself (patients.txt: 9105 individual patients, each with its id)
    assert unit_columns(SUPPORT2, {}) == ["adls", "adlsc", "dzgroup"]
    roles = {"id": "unit", "dzgroup": "stratum", "adls": "measure"}
    assert unit_columns(SUPPORT2, roles) == ["adlsc", "id"]
    assert unit_columns(SUPPORT2, roles | {"adlsc": "measure"}) == ["id"]


def test_a_rejected_candidate_is_settled_and_a_declared_unit_hides_no_other():
    patient = _stored("unit_candidate", "patient", icc_median=0.4)
    assert unit_columns([patient], {}) == ["patient"]
    assert unit_columns([patient.model_copy(update={"source": "rejected"})], {}) == []
    assert unit_columns([patient], {"visit": "unit"}) == ["patient", "visit"]


@pytest.mark.parametrize("order", ["one_attribute", "issued_over_time"])
def test_a_visit_id_does_not_settle_a_patient_on_both_sides(tmp_path, order):
    """A patient whose id fixes only the sex, and one whose id is issued in order over time: both
    are doubtful, and naming the visit as the unit left either on both sides with no word."""
    rng = np.random.default_rng(6)
    first = np.sort(rng.integers(0, 1000, 300))
    who = np.repeat(np.arange(300), 4)
    when = first[who] + rng.exponential(120, len(who))
    who = who[np.argsort(when)] if order == "issued_over_time" else rng.permutation(who)
    fixed = {"sex": rng.choice(["f", "m"], 300)}
    if order == "issued_over_time":
        fixed["birth_year"] = rng.integers(1940, 2000, 300)
    n = len(who)
    frame = pd.DataFrame(
        {"visit": np.arange(50000, 50000 + n), "patient": who + 1000}
        | {a: values[who] for a, values in fixed.items()}
        | {"glucose": rng.normal(100, 15, n).round(1),
           "y": np.where(rng.random(n) < 0.3, "yes", "no")}
    )  # fmt: skip
    cleaning = _checked(tmp_path, frame)
    propose_meaning(cleaning, column="visit", meaning="one visit", role="unit", by="ana")
    assert ["patient"] in _split(cleaning)
    kept = _kept(cleaning)
    assert "The declared unit (visit) does not settle patient" in kept["why"]
    assert "the researcher's decision" in kept["why"]
    # the researcher's own decision settles it, and the handoff says whose it was
    propose_meaning(cleaning, column="patient", meaning="who came", role="measure", by="ana")
    kept = _kept(cleaning)
    assert kept["holds"] is True and "patient (measure, by ana)" in kept["why"]


def _checked(tmp_path, frame: pd.DataFrame) -> Cleaning:
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", positive="yes", seal_text="tail_by_order:0.2", p=FAST)
    return Cleaning(record, list(record.items(DatasetVersion))[-1], p=FAST)


def _calls(n_months: int = 24, per_month: int = 60, ids: bool = True, seed: int = 3):
    """Calls in time order: every call of one month shares the month's economic indices, which
    trend over the months, as bank's do."""
    rng = np.random.default_rng(seed)
    month = np.repeat(np.arange(n_months), per_month)
    n = len(month)
    price = (93.0 + 0.08 * np.arange(n_months) + rng.normal(0, 0.02, n_months)).round(3)
    conf = (-46.0 + 0.4 * np.arange(n_months) + rng.normal(0, 0.1, n_months)).round(1)
    rate = (1.4 - 0.3 * (np.arange(n_months) // 3)).round(1)  # one rate for three months
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 90, n),
            "duration": rng.gamma(2.0, 120.0, n).round(0).astype(int),
            "cons_price": price[month],
            "cons_conf": conf[month],
            "emp_rate": rate[month],
            "y": np.where(rng.random(n) < 0.1 + 0.01 * month, "yes", "no"),
        }
    )
    if ids:
        frame.insert(0, "client", np.arange(100000, 100000 + n))
    return frame


def _kept(cleaning: Cleaning) -> dict:
    state = handoff.readiness(cleaning, cleaning.head())
    level = next(x for x in state["levels"] if x["level"] == "confirmation")
    return next(c for c in level["conditions"] if c["name"] == "units_kept_together")


def _split(cleaning: Cleaning) -> list[list[str]]:
    return [x.columns for x in cleaning.limitations() if x.kind == UNITS_SPLIT]


def test_a_monthly_index_lowers_nothing_and_is_told_with_its_numbers(tmp_path):
    cleaning = _checked(tmp_path, _calls(n_months=22))  # the cut of the last fifth is in a month
    kept = _kept(cleaning)
    assert kept["holds"] is True and "role unit if it names the case" in kept["why"]
    document = handoff.handoff(cleaning)
    (told,) = [x for x in document["limitations"] if x["kind"] == UNITS_SPLIT]
    assert "cons_price: 22 values on several rows, 1 of them on both sides" in told["text"]
    assert "the range around a result would be too narrow" in told["text"]
    assert told["columns"] == []  # it limits every result, whatever columns it uses
    assert "cons_price: 22 values" in str(handoff._rows(cleaning, False, None)["understand"])
    propose_meaning(cleaning, column="client", meaning="the client called", role="unit", by="ana")
    for columns in _split(cleaning):  # each index is a feature, by the source document
        for column in columns:
            propose_meaning(cleaning, column=column, meaning="a monthly indicator",
                            role="measure", by="ana")  # fmt: skip
    assert _split(cleaning) == []
    kept = _kept(cleaning)
    assert kept["holds"] is True
    assert kept["why"].startswith("no unit has rows on both sides of the seal")


def test_one_patient_on_both_sides_is_found_and_keeps_the_ceiling(tmp_path):
    """Visits sorted by patient: the cut of the last fifth falls inside one patient's visits."""
    rng = np.random.default_rng(4)
    n_patients, visits = 150, 4
    n = n_patients * visits
    frame = pd.DataFrame(
        {
            "patient": np.repeat(np.arange(1000, 1000 + n_patients), visits),
            "sex": np.repeat(rng.choice(["f", "m"], n_patients), visits),
            "birth_year": np.repeat(rng.integers(1940, 2000, n_patients), visits),
            "glucose": rng.normal(100, 15, n).round(1),
            "y": np.where(rng.random(n) < 0.3, "yes", "no"),
        }
    ).iloc[3:]  # 597 rows: the 119 kept aside start inside patient 1120
    cleaning = _checked(tmp_path, frame.reset_index(drop=True))
    propose_meaning(cleaning, column="patient", meaning="the patient", role="unit", by="ana")
    (split,) = [x for x in cleaning.limitations() if x.kind == UNITS_SPLIT]
    assert split.columns == ["patient"]
    kept = _kept(cleaning)
    assert kept["holds"] is False and "by_group" in kept["why"]
    assert handoff.readiness(cleaning, cleaning.head())["level"] != "confirmation"


@pytest.mark.parametrize("attributes", [("sex", "birth_year"), ("sex",)])
def test_a_returning_customer_is_never_set_aside_by_its_values(tmp_path, attributes):
    """An id issued over time drifts as a monthly index does, and one with a single fixed
    attribute does not hold the unit check: neither is a reason to let the seal split it."""
    rng = np.random.default_rng(5)
    customers = 400
    first = np.sort(rng.integers(0, 1000, customers))
    who = np.repeat(np.arange(customers), 4)
    who = who[np.argsort(first[who] + rng.exponential(120, len(who)))]
    fixed = {"sex": rng.choice(["f", "m"], customers), "birth_year": rng.integers(1940, 2000, 400)}
    n = len(who)
    frame = pd.DataFrame({"customer": who + 1000} | {a: fixed[a][who] for a in attributes})
    frame["spent"] = rng.normal(100, 15, n).round(1)
    frame["y"] = np.where(rng.random(n) < 0.3, "yes", "no")
    cleaning = _checked(tmp_path, frame)
    assert any("customer" in columns for columns in _split(cleaning))
    assert _kept(cleaning)["holds"] is True  # told, not judged, until someone declares it
    # declared the unit, it is still split
    propose_meaning(cleaning, column="customer", meaning="the customer", role="unit", by="ana")
    assert _kept(cleaning)["holds"] is False


def test_repeat_clients_with_no_identifier_are_stated_once_the_shared_columns_are_settled(tmp_path):
    """Bank's calls carry no client id. With the indices settled as measures the level is not held
    back, and the condition says that a client called twice cannot be found."""
    cleaning = _checked(tmp_path, _calls(ids=False))
    for (columns,) in [_split(cleaning)]:
        for column in columns:
            propose_meaning(cleaning, column=column, meaning="a monthly indicator",
                            role="measure", by="ana")  # fmt: skip
    kept = _kept(cleaning)
    assert kept["holds"] is True and "counts rows, not independent cases" in kept["why"]
    assert cleaning.seal is not None and cleaning.seal.method == "tail_by_order"
