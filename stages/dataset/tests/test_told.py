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
from logos_dataset.study import check

N = 400


def _table(tmp_path, outcome, **columns):
    path = tmp_path / "t.csv"
    path.write_bytes(pd.DataFrame(columns).to_csv(index=False).encode())
    record = MemoryRecord()
    check(path, record, outcome=outcome, seal_text="random:0.2")
    return Cleaning(record, next(iter(record.items(DatasetVersion))))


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


def test_the_card_says_when_it_empties_more_values_than_it_names():
    def asked(values, **bounds):
        params = {"values": values, **bounds}
        step = {"kind": "to_missing", "columns": ["albumin"], "params": params}
        return told.step_question(step, 23)

    assert "hold 99 or 30.2. Do these" in asked([99, 30.2])
    assert "or 33.6 or one of 2 other values. Do" in asked([99, 30.2, 30.3, 33.6, 34.6, 35.7])
    assert "hold 99 or a number above 10. Do these" in asked([99], above=10)
