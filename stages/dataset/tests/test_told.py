"""What the researcher is told by code: how the file was read, a question only where two readings
fit, a first picture on open rows that follows the table, and a repair as a question."""

import numpy as np
import pandas as pd

from logos_data.objects import DatasetVersion, Look
from logos_data.record import MemoryRecord
from logos_dataset import told
from logos_dataset.cleaning import Cleaning
from logos_dataset.context import settle_context
from logos_dataset.dictionary import add_document, confirm_role, propose_meaning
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
    assert card["unsure"] == (
        "I read 03/04/2024 in date as 3 April, because most of the world writes the day first, and "
        "nothing in the file says otherwise. Is that right?"
    )

    days = [f"{d:02d}/01/2024" for d in rng.integers(1, 29, N)]
    clinic = _table(tmp_path, "y", visit=days, cost=grouped, kg=rng.normal(60, 9, N).round(1),
                    y=["yes", "no"] * (N // 2))  # fmt: skip
    card = told.how_read(clinic, "clinic.csv", {})
    said = [e["says"] for e in card["evidence"]]
    assert not card["unsure"] and not told.questions(clinic)
    assert "In visit, the day comes first." in said
    assert "In cost, the comma marks the thousands." in said


def test_a_date_is_put_as_a_reading_with_its_reason_and_stays_an_assumption_until_a_source_says_it(
    tmp_path,
):
    rng = np.random.default_rng(1)
    both = [f"{d:02d}/{m:02d}/2024" for d, m in rng.integers(1, 13, (N, 2))]
    seen = [f"01/{d:02d}/2024" for d in rng.integers(1, 29, N)]
    work = _table(tmp_path, "y", date=both, seen=seen, y=["yes", "no"] * (N // 2))
    (asked,) = told.questions(work)
    assert asked["question"] == (
        "I read 03/04/2024 in date as 4 March, because the dates of seen, in the same file, only "
        "read that way. Is that right?"
    )
    assert "options" not in asked and asked["question"] in told.in_words(asked)
    told_so = {"column": "date", "meaning": "the visit", "role": "time", "by": "agent"}
    propose_meaning(work, **told_so, day_first=False)
    assert not told.questions(work)
    assert "date_order_not_confirmed" in [x.kind for x in work.limitations()]
    said = add_document(work.record, "answer", "the month comes first", "researcher")
    propose_meaning(work, **told_so, day_first=False, document_sha256=said.sha256,
                    quote="the month comes first")  # fmt: skip
    assert "date_order_not_confirmed" not in [x.kind for x in work.limitations()]


def test_the_event_of_a_coded_outcome_is_an_assumption_until_somebody_says_it(tmp_path):
    columns = {"age": [*range(20, 60)] * (N // 40), "hospdead": [0, 1] * (N // 2)}
    work = _table(tmp_path, "hospdead", **columns)
    (asked,) = told.questions(work)
    assert asked["question"] == (
        "I take 1 in hospdead to mean it happened and 0 that it did not, because the file marks "
        "it 0 or 1, and 1 is the usual mark for yes. Is that right?"
    )
    first = work.declare_positive("1", assumed=True)
    assert not told.questions(work)
    assert "event_not_confirmed" in [x.kind for x in work.limitations()]
    later = work.declare_positive("1")  # a source or somebody says it
    assert later.version == first.version + 1
    assert "event_not_confirmed" not in [x.kind for x in work.limitations()]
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
    same = {"kind": "map_values", "columns": ["sex"], "params": {"mapping": {"M": "male"}}}
    assert told.step_question(same, 9) == "In sex, do M and male mean the same?"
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


def test_words_quoted_beside_an_assumption_confirm_no_date_order(tmp_path):
    work = _table(tmp_path, "y", date=["03/04/2024"] * N, y=["yes", "no"] * (N // 2))
    said = add_document(work.record, "answer", "I don't know", "researcher")
    made = propose_meaning(
        work, column="date", meaning="the visit", role="time", by="agent:a", day_first=True,
        document_sha256=said.sha256, quote="I don't know", assumed=True,
    )  # fmt: skip
    assert not made.sourced
    assert "date_order_not_confirmed" in [x.kind for x in work.limitations()]


def test_a_meaning_updated_in_part_keeps_its_source_and_who_confirmed_it(tmp_path):
    work = _table(tmp_path, "y", kg=[*range(N)], y=["yes", "no"] * (N // 2))
    said = add_document(work.record, "codebook", "kg: the weight", "upload")
    told_so = {"column": "kg", "meaning": "the weight", "by": "agent:a"}
    propose_meaning(work, **told_so, role="measure", document_sha256=said.sha256,
                    quote="kg: the weight")  # fmt: skip
    confirm_role(work, "kg", "measure", "ana")
    made = propose_meaning(work, **told_so, role="measure", unit="kg")
    assert (made.unit, made.document, made.quote) == ("kg", said.sha256, "kg: the weight")
    assert made.sourced and made.confirmed_by == "ana"
    moved = propose_meaning(work, **told_so, role="other")
    assert moved.sourced and moved.confirmed_by is None


def test_an_assumption_does_not_replace_the_event_somebody_said(tmp_path):
    work = _table(tmp_path, "y", age=[*range(N)], y=["yes", "no"] * (N // 2))
    work.declare_positive("yes")
    assert work.declare_positive("no", assumed=True).value == "yes"
    assert work.positive() == "yes"
    assert "event_not_confirmed" not in [x.kind for x in work.limitations()]


def test_a_guessed_meaning_is_no_evidence_for_a_step(tmp_path):
    work = _table(tmp_path, "y", kg=[*range(N - 1), 999], y=["yes", "no"] * (N // 2))
    told_so = {"column": "kg", "meaning": "the weight, 999 when unknown", "role": "measure"}

    def basis() -> str:
        return work.propose(
            "to_missing", ["kg"], {"values": [999], "reason": "unknown"}, reason="a code",
            by="agent:a", evidence=["column:kg"],
        ).basis  # fmt: skip

    propose_meaning(work, **told_so, by="agent:a")
    confirm_role(work, "kg", "measure", "agent:a")
    assert basis() == "assumption"
    confirm_role(work, "kg", "measure", "ana")
    assert basis() == "evidence"


def test_the_card_of_the_reading_counts_the_numbers_of_a_column_kept_as_words(tmp_path):
    work = _table(tmp_path, "y", kg=[*["12"] * (N - 5), *["12 kg"] * 5],
                  y=["yes", "no"] * (N // 2))  # fmt: skip
    said = " ".join(e["says"] for e in told.how_read(work, "t.csv", {})["evidence"])
    assert "kg (395 of its 400 filled cells)" in said and "Nothing in them was emptied" in said
