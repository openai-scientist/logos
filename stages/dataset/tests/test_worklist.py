"""The work of each phase is read from the record: what is left, on which objects, with which
tool. Classifying a finding moves it from the diagnosis to the treatment; a step proposed for it
moves it to the researcher's decision."""

import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import DatasetVersion
from logos_data.record import MemoryRecord
from logos_dataset import worklist
from logos_dataset.cleaning import Cleaning, seen_looks
from logos_dataset.context import add_range_check
from logos_dataset.dictionary import add_document, propose_meaning
from logos_dataset.study import check
from logos_dataset.verify import verify
from tests.bank_like import bank_like, checked_bank


def _fresh(tmp_path) -> Cleaning:
    record, version = checked_bank(tmp_path, bank_like(n=400))
    return Cleaning(record, version)


def test_diagnosis_lists_each_unclassified_finding_with_its_readings_and_skill(tmp_path):
    cleaning = _fresh(tmp_path)
    items = worklist.worklist(cleaning, "diagnose", [])
    assert "findings unclassified" in items[0]["text"]
    pdays = [i for i in items if "end_code on pdays" in i["text"]]
    assert pdays and "Skill codes-and-zeros" in pdays[0]["text"]
    assert pdays[0]["tool"] == "data_classify_findings" and pdays[0]["findings"]
    assert "999" not in str([i["text"] for i in items])  # names and ids, never a value of a row


def test_what_each_share_can_read_is_told_before_the_seal_and_says_nothing_of_the_groups(tmp_path):
    """Told in the units of the outcome, to set beside the size that matters. The outcome dealt out
    anew, with a code on a few rows, changes no word that counts: only its spread is read. Rows that
    repeat a unit count as that unit."""
    frame, told = _slow_and_fast(), []
    dealt = frame.y.sample(frac=1, random_state=1).to_numpy()
    coded = np.where(np.arange(300) < 6, 999, dealt)
    for name, y in (("a", frame.y * 10), ("b", dealt * 10), ("c", coded * 10)):
        path = tmp_path / f"{name}.csv"
        frame.assign(y=y).to_csv(path, index=False)
        record = MemoryRecord()
        check(path, record, outcome="y")
        cleaning = Cleaning(record, next(record.items(DatasetVersion)))
        (item,) = [i for i in worklist.worklist(cleaning, "intake", []) if i["tool"] == "data_seal"]
        told.append(item["text"])
    assert told[0] == told[1] and "in the units of y, by the rows kept: 20% (60): 7.2" in told[0]
    assert "20% (60): 7.7" in told[2]  # six cells of 9990 would make its deviation 1,400
    # 300 rows of 30 units reach as far as 30 rows do
    declare = dict(meaning="the pupil", role="unit", by="ana")
    propose_meaning(cleaning, column="unit", **declare)
    (item,) = [i for i in worklist.worklist(cleaning, "intake", []) if i["tool"] == "data_seal"]
    units, rows = item["text"].split("; by the rows, when each unit is found in both groups: ")
    assert "50% (15): 16" in units and "20% (" not in units and "20% (60): 7.7" in rows
    # of two units that cross, the ranges are read over the fewer: 6 here, not 180 pairs of them
    propose_meaning(cleaning, column="task", **declare)
    (item,) = [i for i in worklist.worklist(cleaning, "intake", []) if i["tool"] == "data_seal"]
    assert "6 units are too few" in item["text"] and "smallest difference" in item["text"]


def test_the_spread_told_before_the_seal_holds_for_tails_and_zeros_and_not_for_half_read_text():
    def spread(cells):
        return worklist.spread_of(SimpleNamespace(outcome="y", frame=pd.DataFrame({"y": cells})))

    rng = np.random.default_rng(4)
    zeros = pd.Series(np.where(rng.random(400) < 0.85, 0, rng.integers(1, 60, 400)))
    assert spread(zeros) > 0.9 * zeros.std()  # its middle eight tenths would say a quarter of it
    prices = pd.Series([f"{v:,}" for v in rng.integers(100, 5000, 400)])  # "1,250" beside "900"
    assert spread(prices) is None and spread(pd.Series([None] * 5, dtype="Float64")) is None


def _slow_and_fast():
    rng = np.random.default_rng(2)
    pupils = np.repeat([f"p{i}" for i in range(30)], 10)
    return pd.DataFrame({"unit": pupils,
                         "task": np.tile(list("abcdef"), 50),
                         "y": rng.normal(size=300)})  # fmt: skip


def test_exploration_offers_the_methods_the_columns_allow_and_never_the_outcome(tmp_path):
    cleaning = _fresh(tmp_path)
    items = worklist.worklist(cleaning, "explore", [])
    tools = " ".join(str(i["tool"]) for i in items)
    texts = " ".join(i["text"] for i in items)
    assert "data_look_at_outcome" in tools and "try to break it" in texts
    # with an outcome, the structure of the features is work only where the question asks it
    assert "rules (" in texts and "Only where the research question asks it" in texts
    assert all("y" not in (i.get("columns") or []) for i in items)


@pytest.mark.parametrize(("code", "asked"), [(-1, True), (0, False)])
def test_a_code_in_the_outcome_is_told_or_seen_with_its_rows(tmp_path, code, asked):
    """Every check of codes read the other columns only: a frozen run saw that the resistance of a
    hull went down to -1, asked nobody, and averaged it. A zero may be an amount: it is counted."""
    rng = np.random.default_rng(4)
    y = rng.gamma(4, 5, 300).round(2) + 1
    y[[3, 50, 99, 200, 280]] = code  # the last of them among the rows kept aside
    y[7] = 200.0  # one far value that is no code
    pd.DataFrame({"x": rng.normal(size=300), "y": y}).to_csv(tmp_path / "t.csv", index=False)
    record = MemoryRecord()
    check(tmp_path / "t.csv", record, outcome="y", seal_text="tail_by_order:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    ends = worklist.outcome_range(cleaning)
    assert ends["lowest"][0] == [code, 4] and ends["highest"][0] == [200.0, 1]
    told = [i for i in worklist.worklist(cleaning, "diagnose", []) if "end_code on" in i["text"]]
    assert bool(told) is asked and bool(ends["measured"]) is asked
    if asked:  # nor does the check after a step count those kept aside
        (f,) = [f for f in cleaning.findings() if f.kind == "end_code"]
        step = cleaning.propose("normalize_text", ["x"], reason="r", by="ana", findings=[f.id])
        cleaning.approve(step.id, "binh")
        held = next(c for c in verify(cleaning, cleaning.head()).conditions
                    if c["name"] == "findings")  # fmt: skip
        assert held["rechecked"][f.id] == 4


@pytest.mark.parametrize(
    ("odd", "of", "bounds"),
    [(lambda y: 0.0, "is 0 (24 of 320 rows)", (1, None)),
     (lambda y: y * 10, "the highest", (None, 60)), (lambda y: y, "The lowest y", (0, 60)),
     (lambda y: "?", "The lowest y", (0, 60))],
)  # fmt: skip
def test_what_the_outcome_can_be_is_asked_once_whether_or_not_a_check_found_it_odd(
    tmp_path, odd, of, bounds
):
    """1229-083015-cd63 and 1229-075622-c125, both twice: the ends of the outcome were told as
    something to read, nobody was asked, and 865 prices of 0 and 145 values ten times too large
    were averaged. A plain agent asked, and the person knew."""
    rng = np.random.default_rng(8)
    y = rng.normal(40, 4, 400).round(2).astype(object)
    y[:312:13] = [odd(v) for v in y[:312:13]]  # 24, none among the rows kept aside
    pd.DataFrame({"x": rng.normal(size=400), "y": y}).to_csv(tmp_path / "t.csv", index=False)
    record = MemoryRecord()
    check(tmp_path / "t.csv", record, outcome="y", seal_text="tail_by_order:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))

    def asked(phase):
        return [i["text"] for i in worklist.worklist(cleaning, phase, [])
                if i.get("columns") == ["y"] and i["tool"] == "ask_researcher"]  # fmt: skip

    assert asked("understand") == asked("diagnose") and len(asked("diagnose")) == 1
    assert of in asked("diagnose")[0]
    # a step on another trouble of the outcome answers nothing of it
    other = {"columns": ["y"], "findings": [], "state": "approved"}
    assert "Settle how y" in str(worklist.worklist(cleaning, "diagnose", [other]))
    words = add_document(record, "answer", "They said what it can be.", "researcher")
    said = {"kind": "document", "ref": words.id, "quote": "what it can be"}
    guessed = {"kind": "reasoning", "said": "Anything may be real."}
    # the last range they gave counts: not one reasoned out since, nor an older one classified since
    past, f, _ = (
        add_range_check(cleaning, column="y", low=low, high=high, source=source, evidence=[],
                        reason="their words")
        for low, high, source in ((39, 41, said), (*bounds, said), (-1e6, 1e6, guessed))
    )  # fmt: skip
    past = cleaning.classify(past.id, "signal", "corrected since", "ana")
    # what the outcome can be is no look at how it goes with a column
    assert seen_looks(record) == 0
    assert past.id not in str(worklist.worklist(cleaning, "diagnose", []))
    assert not asked("understand") and not asked("diagnose")
    # what is past it is told until a step answers it or they keep it, to the hand-on
    phases = ("diagnose", "treat", "handoff")
    told = [str(worklist.worklist(cleaning, phase, [])) for phase in phases]
    assert [f.id in t for t in told] == [bounds != (0, 60)] * 3
    step = {"columns": ["y"], "findings": [f.id], "state": "approved"}
    assert f.id not in str(worklist.worklist(cleaning, "treat", [step]))


def test_the_ends_of_the_outcome_are_told_to_the_last_digit(tmp_path):
    """Nobody knows what it can be: the ends of the file, copied from the question, hold every
    row."""
    y = 1.9e10 + np.random.default_rng(3).normal(size=300) * 1e4 / 3
    pd.DataFrame({"x": range(300), "y": y}).to_csv(tmp_path / "t.csv", index=False)
    record = MemoryRecord()
    check(tmp_path / "t.csv", record, outcome="y", seal_text="tail_by_order:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    asked = worklist.told.range_question(cleaning)["question"]
    low, high = (float(re.search(end + r" ([\d,.]+) \(", asked)[1].replace(",", ""))
                 for end in ("in the file is", "the highest"))  # fmt: skip
    source = {"kind": "reasoning", "said": "nobody knows"}
    found = add_range_check(cleaning, column="y", low=low, high=high, source=source, evidence=[],
                            reason="nobody knows")  # fmt: skip
    assert found.counts["n_outside"] == 0 and worklist.told.range_question(cleaning) is None


@pytest.mark.parametrize(
    ("word", "kind", "classes"),
    [("?", "missing_word", False), ("smudged", "mixed_types", False),
     ("unknown", "missing_word", True)],
)  # fmt: skip
def test_words_among_the_values_of_the_outcome_are_told_until_a_step_answers_them(
    tmp_path, word, kind, classes
):
    """1228-213636-0bc8 and two runs of the same table: 40 "?" made classes of 100 numbers. The
    checks of such words read the other columns only, so the outcome was handed on so."""
    rng = np.random.default_rng(6)
    y = [("yes" if v > 0.5 else "no") if classes else f"{v:.2f}" for v in rng.random(300)]
    for i in (3, 50, 99, 200, 280):  # the last of them among the rows kept aside
        y[i] = word
    pd.DataFrame({"x": rng.normal(size=300), "y": y}).to_csv(tmp_path / "t.csv", index=False)
    record = MemoryRecord()
    check(tmp_path / "t.csv", record, outcome="y", seal_text="tail_by_order:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    (f,) = worklist.outcome_findings(cleaning)
    assert (f.kind, f.columns, f.part, f.reads_outcome) == (kind, ["y"], "exploration", True)
    assert 4 in (f.counts.get("n_minority"), f.counts.get("levels", {}).get(word))
    (told,) = [i for i in worklist.worklist(cleaning, "diagnose", []) if f.id in str(i)]
    assert f"{kind} on the outcome y" in told["text"]
    step = {"columns": ["y"], "findings": [f.id], "state": "approved"}
    assert f.id not in str(worklist.worklist(cleaning, "diagnose", [step]))
    # the word written as another is a word still
    renamed = cleaning.propose("map_values", ["y"], {"mapping": {word: "n/a"}}, reason="r",
                               by="ana", findings=[f.id])  # fmt: skip
    cleaning.approve(renamed.id, "binh", "one word for it")
    held = next(c for c in verify(cleaning, cleaning.head()).conditions if c["name"] == "findings")
    assert held["rechecked"][f.id] == 4 and f.id not in held["fixed_ids"]
    cleaning.reject(renamed.id, "binh", "it is no value")
    made = cleaning.propose("to_missing", ["y"], {"values": [word], "reason": "unknown"},
                            reason="r", by="ana", findings=[f.id])  # fmt: skip
    cleaning.approve(made.id, "binh", "it is no value whatever the rest shows")
    held = next(c for c in verify(cleaning, cleaning.head()).conditions if c["name"] == "findings")
    assert held["holds"] and f.id in held["fixed_ids"], held


def test_a_slip_of_unit_in_the_outcome_stays_told_until_a_step_answers_it(tmp_path):
    """1227-180243-fae2: the check measured 836 prices in cents and no tool said so; the assistant
    guessed a bound of its own, and a step on the negative prices hid the outcome's own line."""
    rng = np.random.default_rng(3)
    carat = rng.uniform(0.2, 3, 4000)
    price = 4000 * carat**1.7 * np.exp(rng.normal(0, 0.25, 4000))
    price = np.where(rng.random(4000) < 0.03, price * 100, price)
    pd.DataFrame({"carat": carat, "price": price}).to_csv(tmp_path / "t.csv", index=False)
    record = MemoryRecord()
    checked = check(tmp_path / "t.csv", record, outcome="price", seal_text="random:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    (slip,) = [f for f in checked.findings if f.kind == "unit_scale"]
    measured = worklist.outcome_range(cleaning)["measured"]
    assert f"{slip.statistics['bound']:g} parts them best" in measured[slip.id]
    assert "carat" not in str(measured)  # how the outcome goes with a column is not told

    def told(*steps, phase="diagnose"):
        return [i for i in worklist.worklist(cleaning, phase, list(steps))
                if "unit_scale on the outcome" in i["text"]]  # fmt: skip

    other = {"columns": ["price"], "findings": [], "state": "approved"}
    assert told() and told(other) and told(other, phase="treat")
    assert not told({**other, "findings": [slip.id]})
    cleaning.keep_as_is(slip.id, "large stones", "ana")
    assert not told() and not worklist.outcome_range(cleaning)["measured"]
