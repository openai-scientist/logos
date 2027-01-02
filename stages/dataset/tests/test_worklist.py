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
from logos_dataset.cleaning import Cleaning, CleaningError, seen_looks
from logos_dataset.context import ContextRefused, add_range_check, doubt
from logos_dataset.dictionary import add_document, left_out, propose_meaning, read_levels
from logos_dataset.multiverse import choices_of
from logos_dataset.study import check
from logos_dataset.verify import verify
from tests.bank_like import bank_like, checked_bank


def _fresh(tmp_path) -> Cleaning:
    record, version = checked_bank(tmp_path, bank_like(n=400))
    return Cleaning(record, version)


def test_diagnosis_lists_each_unclassified_finding_with_its_readings_and_skill(tmp_path):
    cleaning = _fresh(tmp_path)
    items = worklist.worklist(cleaning, "diagnose", [])
    assert [i for i in items if "findings unclassified" in i["text"]]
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
     (lambda y: "?", "The lowest y", (0, 60)),
     # 1230-091149-13f3: 148 unknown pays written 15000, well inside the pays others have
     (lambda y: 41.25, "41.25 stands in 24 rows", (0, 60))],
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


@pytest.mark.parametrize("value", [41.25, 999.0])
def test_a_value_they_cannot_say_is_real_is_kept_and_told_no_more(tmp_path, value):
    """"I do not know" left no trace: the plan and the report never heard of the doubt."""
    y = np.random.default_rng(8).normal(40, 4, 400).round(2)
    y[:312:13] = value  # 24, none among the rows kept aside; 999 is one a check finds by itself
    pd.DataFrame({"x": range(400), "y": y}).to_csv(tmp_path / "t.csv", index=False)
    record = MemoryRecord()
    check(tmp_path / "t.csv", record, outcome="y", seal_text="tail_by_order:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    found = {f.id for f in cleaning.findings() if f.kind == "end_code"}
    assert bool(found) is (value == 999)
    with pytest.raises(ContextRefused, match="no open row"):
        doubt(cleaning, [7.0], "nobody knows", "agent:data")
    (f,) = doubt(cleaning, [value], "the researcher does not know", "agent:data")
    assert (f.status, f.statistics["value"], f.columns) == ("unknown", value, ["y"])
    assert f.reads_outcome and bool(f.based_on and set(f.based_on) & found) is bool(found)
    assert [g.id for g in cleaning.findings() if g.kind == "end_code"] == [f.id]
    assert not worklist.outcome_findings(cleaning)
    (choice,) = choices_of(cleaning.steps(), cleaning.findings(), ["y"])
    assert choice["doubted"] == f"{value:g} in y"


def test_the_ends_of_the_outcome_are_told_to_the_last_digit(tmp_path):
    """Nobody knows what it can be: the ends of the file, copied from the question, hold every
    row."""
    y = 1.9e10 + np.random.default_rng(3).normal(size=300) * 1e4 / 3
    pd.DataFrame({"x": range(300), "y": y}).to_csv(tmp_path / "t.csv", index=False)
    record = MemoryRecord()
    check(tmp_path / "t.csv", record, outcome="y", seal_text="tail_by_order:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    asked = worklist.told.range_question(cleaning)["question"]
    assert "one and the same unit" in asked  # no check sees a small factor: only they can say
    low, high = (float(re.search(end + r" ([\d,.]+) \(", asked)[1].replace(",", ""))
                 for end in ("in the file is", "the highest"))  # fmt: skip
    # the limits of the data contract are nobody's answer: the unit is still asked
    add_range_check(cleaning, column="y", low=0, high=1e12, evidence=[], reason="an amount",
                    source={"kind": "contract", "said": "an amount"})  # fmt: skip
    assert "one and the same unit" in worklist.told.range_question(cleaning)["question"]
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


def test_copies_are_told_with_what_the_outcome_says_of_them(tmp_path):
    """Two checks each held half of it: 36 copies were left as they were, "not read with the
    outcome", while the other finding said that all of them agree on it."""
    rng = np.random.default_rng(5)
    rows = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200),
                         "y": rng.normal(size=200)})  # fmt: skip
    pd.concat([rows, rows[:9]]).to_csv(tmp_path / "t.csv", index=False)
    record = MemoryRecord()
    check(tmp_path / "t.csv", record, outcome="y", seal_text="none")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    (told,) = [i["text"] for i in worklist.worklist(cleaning, "diagnose", [])
               if i["text"].startswith("exact_duplicates")]  # fmt: skip
    assert "0 of the 9 groups" in told and "9 rows repeat an earlier one on every column" in told


def test_the_values_someone_read_become_findings_in_any_language(tmp_path):
    """Code knows no word of a language: whoever reads the column says which values are no answer,
    code counts them, and a step answers them. The list of English words finds none of these."""
    rng = np.random.default_rng(3)
    job = np.array(["thợ", "giáo viên", "bác sĩ"])[rng.integers(0, 3, 300)]
    job[:12], job[12:19] = "không rõ", "giao vien"
    pets = np.array(["none", "cat", "dog"])[rng.integers(0, 3, 300)]
    pets = pets.astype(object)
    pets[np.flatnonzero(pets == "cat")[:6]] = " cat"
    days = rng.integers(1, 90, 300)
    days[:9] = 999
    pd.DataFrame({"job": job, "pets": pets, "days": days, "y": rng.normal(size=300)}).to_csv(
        tmp_path / "t.csv", index=False
    )
    record = MemoryRecord()
    check(tmp_path / "t.csv", record, outcome="y", seal_text="tail_by_order:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))

    def unread() -> list[str]:
        items = worklist.worklist(cleaning, "understand", [])
        return next((i["columns"] for i in items if "are not read" in i["text"]), [])

    # an agent that writes no meaning is told all the same, and again where it diagnoses
    assert unread() == ["job", "pets"]
    assert "are not read" in str(worklist.worklist(cleaning, "diagnose", []))
    assert list(worklist.values_to_read(cleaning)["job"].items())[:2] == [
        ("giao vien", 7), ("không rõ", 12)
    ]  # fmt: skip
    for column in ("job", "pets", "days"):
        propose_meaning(cleaning, column=column, meaning=f"the {column}", role="other", by="a")
    assert unread() == ["job", "pets"]
    before = {f.id for f in cleaning.findings()}
    found, absent = read_levels(cleaning, "job", missing=["không rõ", "n/k"], by="a",
                                spellings={"giao vien": "giáo viên"}, reason="r")  # fmt: skip
    assert absent == ["n/k"]
    assert {(f.kind, *f.counts["levels"].items()) for f in found} == {
        ("missing_word", ("không rõ", 12)), ("label_variant", ("giao vien", 7))
    }  # fmt: skip
    assert all(f.status == "error" and f.reason and f.id not in before for f in found)
    # a source that lists the values and not one of them leaves that one to read
    quote = "what they keep (categorical: none, dog)"
    assert list(left_out(cleaning, "pets", quote, [])) == ["cat"]
    assert not left_out(cleaning, "pets", quote, ["cat"])
    assert not left_out(cleaning, "pets", "whether they have a dog", [])  # it lists no values
    read_levels(cleaning, "pets", missing=[], spellings={}, reason="", by="a", all_read=False)
    assert unread() == ["pets"]
    read_levels(cleaning, "pets", missing=[], spellings={}, reason="", by="a")
    assert not unread() and not worklist.values_to_read(cleaning)
    # what a check found already is classified, not found twice
    (code,) = read_levels(cleaning, "days", missing=["999"], spellings={}, reason="r", by="a")[0]
    assert code.check == "end_codes" and code.status == "error"
    assert [f.kind for f in cleaning.findings() if f.columns == ["days"]].count("end_code") == 1

    # read again, nothing is found again, not even once it was kept or rejected
    count = len(cleaning.findings())
    read_levels(cleaning, "job", missing=["không rõ"], spellings={"giao vien": "giáo viên"},
                reason="r", by="a")  # fmt: skip
    # a space is a spelling too, and the check of spellings had seen it
    (space,) = read_levels(cleaning, "pets", missing=[], spellings={" cat": "cat"},
                           reason="r", by="a")[0]  # fmt: skip
    assert space.check == "label_variants" and space.status == "error"
    assert len(cleaning.findings()) == count

    ids = [f.id for f in found]
    steps = worklist.worklist(cleaning, "treat", [])
    assert all(any(i in str(s) for s in steps) for i in ids)
    for kind, params, of in (
        ("to_missing", {"values": ["không rõ"], "reason": "unknown"}, "missing_word"),
        ("map_values", {"mapping": {"giao vien": "giáo viên"}}, "label_variant"),
    ):
        named = [f.id for f in found if f.kind == of]
        made = cleaning.propose(kind, ["job"], params, reason="r", by="a", findings=named)
        cleaning.approve(made.id, "b", "yes")
    held = next(c for c in verify(cleaning, cleaning.head()).conditions if c["name"] == "findings")
    assert set(ids) <= set(held["fixed_ids"])
    with pytest.raises(CleaningError, match="is the outcome"):
        read_levels(cleaning, "y", missing=["0"], spellings={}, reason="r", by="a")
    with pytest.raises(CleaningError, match="holds 'thầy'"):
        read_levels(cleaning, "job", missing=[], spellings={"thợ": "thầy"}, reason="r", by="a")


def test_a_reading_is_corrected_by_the_next_and_backs_no_step_by_itself(tmp_path):
    """What the agent reads is its opinion: a step on it waits for a person, a later reading takes
    the place of an earlier one, and it counts the very cells a step would change."""
    n = 60
    frame = pd.DataFrame({
        "pets": (["none"] * 12 + ["NONE"] * 6 + ["dog", "cat", "fish"] * 20)[:n],
        "typed": (["99", "99.0", "099", "..."] + ["red", "blue", "green"] * 20)[:n],
        "town": (["Z"] * 6 + ["A", "B", "C"] * 20)[:n],
        "y": np.random.default_rng(0).normal(size=n),
    })  # fmt: skip
    frame.to_csv(tmp_path / "t.csv", index=False)
    record = MemoryRecord()
    check(tmp_path / "t.csv", record, outcome="y", seal_text="tail_by_order:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))

    def read(column, missing=(), by="agent:data", **spellings):
        return read_levels(cleaning, column, missing=list(missing), spellings=spellings,
                           reason="r", by=by)[0]  # fmt: skip

    def standing(column):
        return [f for f in cleaning.findings() if f.columns == [column]
                and f.statistics.get("basis") == "read" and f.source != "rejected"]  # fmt: skip

    (typed,) = read("typed", ["99", "99.0", "..."])
    assert typed.counts["levels"] == {"99": 1, "99.0": 1, "...": 1}  # 099 is another writing
    read("town", Z="A")
    (now,) = read("town", Z="B")
    assert [f.statistics["spellings"] for f in standing("town")] == [{"Z": "B"}]
    assert read("town", Z="B") == [now]
    read("town")
    assert not standing("town")

    # a word the list of the check knows, or one it does not: neither says what the word means
    cited = [*read("pets", ["none", "NONE"]), typed]
    for finding, values in zip(cited, (["none", "NONE"], ["99", "99.0", "..."]), strict=True):
        step = cleaning.propose("to_missing", finding.columns,
                                {"values": values, "reason": "no_answer"}, reason="r",
                                by="agent:data", findings=[finding.id],
                                evidence=[finding.id])  # fmt: skip
        assert (step.basis, step.evidence) == ("assumption", [])
    # a person who says so is evidence
    said = cleaning.classify(cited[0].id, "error", "they had no answer", "researcher")
    step = cleaning.propose("to_missing", ["pets"], {"values": ["none"], "reason": "no_answer"},
                            reason="r", by="agent:data", evidence=[said.id])  # fmt: skip
    assert step.basis == "evidence"
    # one who says the values are real speaks against it
    real = cleaning.classify(said.id, "signal", "they own none", "researcher")
    step = cleaning.propose("to_missing", ["pets"], {"values": ["none"], "reason": "no_answer"},
                            reason="r", by="agent:data", evidence=[real.id])  # fmt: skip
    assert step.basis == "assumption"

    propose_meaning(cleaning, column="town", meaning="the town", role="other", by="agent:data")
    read("town")
    meaning = propose_meaning(cleaning, column="town", meaning="the clinic", role="other", by="a")
    assert not meaning.levels_read  # another meaning, and its values are to be read again
