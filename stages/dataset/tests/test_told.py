"""What the researcher is told by code: how the file was read, a question only where two readings
fit, a first picture on open rows that follows the table, and a repair as a question."""

import numpy as np
import pandas as pd

from logos_data.objects import DatasetVersion, Look
from logos_data.record import MemoryRecord
from logos_dataset import told
from logos_dataset.cleaning import Cleaning
from logos_dataset.context import settle_context
from logos_dataset.dictionary import add_document
from logos_dataset.impact import examples
from logos_dataset.study import check

N = 400


def _table(tmp_path, outcome, **columns):
    path = tmp_path / "t.csv"
    path.write_bytes(pd.DataFrame(columns).to_csv(index=False).encode())
    record = MemoryRecord()
    check(path, record, outcome=outcome, seal_text="random:0.2")
    return Cleaning(record, next(iter(record.items(DatasetVersion))))


def test_the_card_of_the_reading_asks_only_where_two_readings_fit(tmp_path):
    rng = np.random.default_rng(1)
    both = [f"{d:02d}/{m:02d}/2024" for d, m in rng.integers(1, 13, (N, 2))]
    grouped = ["1,879", "2,300", "4,113", "1,002"] * (N // 4)
    farm = _table(
        tmp_path,
        "y",
        date=both,
        kg=["3.662,94", "2.797,23"] * (N // 2),
        ph=rng.normal(6, 1, N).round(1),
        y=[f"€ {x:.2f}" for x in rng.normal(20, 3, N)],
    )
    card = told.how_read(farm, "farm.csv", {"decimal_comma_columns": ["ph"]})
    said = [e["says"] for e in card["evidence"]]
    assert card["headline"] == "I read farm.csv: 400 rows and 4 columns."
    assert "Numbers still written as text: kg, y." in said
    assert "In kg, the point marks the thousands." in said
    assert card["unsure"] == "In date, is 03/04/2024 the 3rd of April or the 4th of March?"

    days = [f"{d:02d}/01/2024" for d in rng.integers(1, 29, N)]
    clinic = _table(tmp_path, "y", visit=days, cost=grouped, kg=rng.normal(60, 9, N).round(1),
                    y=["yes", "no"] * (N // 2))  # fmt: skip
    card = told.how_read(clinic, "clinic.csv", {})
    said = [e["says"] for e in card["evidence"]]
    assert not card["unsure"] and not told.questions(clinic)
    assert "In visit, the day comes first." in said
    assert "In cost, the comma marks the thousands." in said


def test_a_date_answered_settles_its_finding_without_the_checks(tmp_path):
    rng = np.random.default_rng(1)
    both = [f"{d:02d}/{m:02d}/2024" for d, m in rng.integers(1, 13, (N, 2))]
    work = _table(tmp_path, "y", date=both, y=["yes", "no"] * (N // 2))
    (asked,) = told.questions(work)
    assert told.settle(work, asked["question"], "3 April", "agent") == "date written dd/mm/yyyy"
    (found,) = [f for f in work.findings() if f.kind == "ambiguous_dates"]
    assert found.status == "signal" and "day comes first" in found.reason
    assert not told.questions(work)


def test_the_event_of_a_coded_outcome_is_asked_once_until_somebody_says_it(tmp_path):
    columns = {"age": [*range(20, 60)] * (N // 40), "hospdead": [0, 1] * (N // 2)}
    work = _table(tmp_path, "hospdead", **columns)
    add_document(work.record, "codebook", "hospdead: death in hospital", "file")
    (asked,) = told.questions(work)
    assert asked["question"] == "In hospdead, does 1 mean yes, it happened?"
    assert [o["label"][:3] for o in asked["options"]] == ["Yes", "No,", "Not"]
    told.settle(work, asked["question"], "Not sure", "agent")
    assert not told.questions(work)
    assert told.EVENT_UNSURE in [x.kind for x in work.limitations()]

    work = _table(tmp_path, "hospdead", **columns)
    work.declare_positive("1")  # the agent read it in a source
    assert not told.questions(work)
    assert not told.questions(
        _table(tmp_path, "died", age=columns["age"], died=["yes", "no"] * 200)
    )


def test_the_first_picture_waits_for_the_repairs_and_follows_the_table(tmp_path):
    rng = np.random.default_rng(2)
    price = np.where(np.arange(N) % 2, 300, 200) + rng.integers(0, 50, N)
    price[:40] *= 100
    work = _table(tmp_path, "price", page_media=["photos", "video"] * (N // 2), price=price)
    assert told.first_picture(work, None, opened=False) is None  # nobody said what is compared
    settle_context(work.record, domain="listings", evidence=[{"ref": "column:page_media"}],
                   certainty="settled", by="agent:a", compares="page_media")  # fmt: skip
    first = told.first_picture(work, None, opened=False)
    assert first["picture"]["title"] == "Rows by page_media"
    assert not [x for x in work.record.items(Look) if x.check == "first_look"]
    shown = told.first_picture(work, first, opened=True)
    assert shown["headline"].startswith("First look, not a fair comparison yet")
    assert "your file as uploaded" in shown["picture"]["reads"]
    (look,) = [x for x in work.record.items(Look) if x.check == "first_look"]
    assert "320 of 400 rows are open" in shown["evidence"][1]["says"] and look
    assert told.first_picture(work, shown, opened=True) is None

    step = work.propose("convert_units", ["price"], {"factor": 0.01, "above": 5000},
                        reason="cents", by="a")  # fmt: skip
    assert told.first_picture(work, shown, opened=True) is None  # a repair is still open
    work.approve(step.id, "lead", "right whatever the outcome")
    again = told.first_picture(work, shown, opened=True)
    assert "after 1 approved change" in again["picture"]["reads"]
    assert "no longer hold" in again["evidence"][-1]["says"]
    assert again["picture"]["source"] != shown["picture"]["source"]


def test_a_repair_is_asked_in_the_words_of_the_owner():
    cents = {"kind": "convert_units", "columns": ["price"], "params": {"factor": 0.01}}
    assert told.step_question(cents, 835) == (
        "835 values of price look 100 times too high. Were they typed in cents, or without the "
        "decimal point?"
    )
    assert told.step_question(cents, 3).startswith("A few values")
    twice = {"kind": "drop_duplicates", "columns": [], "params": {}}
    assert told.step_question(twice, 0, 12) == (
        "12 rows repeat another row. Was the same case entered twice?"
    )
    assert told.step_question({"kind": "cast", "columns": ["x"], "params": {}}, 9) is None


def test_dates_in_several_ways_are_said_and_a_repair_shows_cells_before_and_after(tmp_path):
    """A visit date in three formats was read as "words or codes", and its repair named only a
    count of rows."""
    days = pd.date_range("2024-01-01", periods=N)
    ways = np.resize(["%d/%m/%Y", "%d/%m/%Y", "%Y-%m-%d"], N)
    work = _table(tmp_path, "y", visit=[d.strftime(w) for d, w in zip(days, ways, strict=True)],
                  sex=np.resize(["Nam", "nam", "Nữ"], N),
                  note=["seen 01/02/2024"] + ["-"] * (N - 1),
                  y=["yes", "no"] * (N // 2))  # fmt: skip
    said = [e["says"] for e in told.how_read(work, "clinic.csv", {})["evidence"]]
    assert "Dates: visit." in said and "Words or codes, kept as written: sex, note, y." in said
    assert any("more than one way: visit (01/01/2024 and 2024-01-03)" in s for s in said)

    shown = examples(pd.DataFrame({"visit": ["25/03/2024", "2024-03-26"], "y": ["1", "2"]}),
                     pd.DataFrame({"visit": pd.to_datetime(["2024-03-25", "2024-03-26"]),
                                   "y": ["a", "b"]}), "y")  # fmt: skip
    assert shown[0] == {"column": "visit", "before": "25/03/2024", "after": "2024-03-25"}
    assert {x["column"] for x in shown} == {"visit"}  # the outcome's cells stay unseen
