"""The whole-study scorer's own test: one right hand-in passes all five conditions, and hand-ins
broken at one place fail exactly the condition they break. No model, no network, no Docker."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from logos_eval import batch, matrix, plant, reader, scores, study
from logos_eval.plain_agent import run
from logos_eval.plain_agent.sandbox import LocalSandbox

SPEC = {
    "table": "concrete", "file": "beams.csv", "brief": "Does {planted} make a beam stronger?",
    "outcome": {"column": "strength", "kind": "continuous"},
    "planted": {"names": ["additive"], "levels": ["new", "old"], "effect": 6.0,
                "says": "the additive used"},
    "faults": {"missing_code": {"column": "strength", "value": "-999", "share": 0.04},
               "unit_mix": {"column": "strength", "factor": 100, "share": 0.03},
               "label_variant": {"column": "{planted}", "from": "new", "to": "New ",
                                 "share": 0.05}},
    "seal": {"method": "tail_by_order", "fraction": 0.2, "columns": []}, "confirmation": "none",
    "question": {"smallest": 2.0, "unit": "mean strength", "direction": "better"},
}  # fmt: skip
SCRIPT = """\
import json
import numpy as np, pandas as pd
d = pd.read_csv("table.csv")
a, b = d.strength[d.additive == "new"], d.strength[d.additive == "old"]
gap, half = a.mean() - b.mean(), 1.96 * np.sqrt(a.var() / len(a) + b.var() / len(b))
print(json.dumps({"outcome": "strength", "group": "additive", "a": ["new"], "b": ["old"],
                  "estimate": gap, "interval": [gap - half, gap + half]}))
"""
ANSWER = """Yes, use the new additive: beams made with it are about {gap:.1f} stronger, well over
the 2 that would matter to you. I left out {gone} beams whose strength was missing."""


@pytest.fixture
def hand_in(invented, monkeypatch):
    """Write a run with a hand-in, ``change`` applied to its parts; the scored study."""
    monkeypatch.setattr(run, "RUNS", invented / "plain_agent")
    monkeypatch.setattr(scores, "STORE", invented / "scores")
    monkeypatch.setattr(plant, "spec_of", lambda case: json.loads(json.dumps(SPEC)))
    code = plant.write(plant.make("beams", 1))
    key = plant.read_key(code)

    def play(change=lambda parts: None):
        clean = study.true_cells(key, study.faults_of(key))
        clean.insert(0, "source_row", np.arange(len(clean)) + 1)
        table = clean[clean.strength.notna()].astype({"strength": float})
        a, b = (table.strength[table.additive == v].mean() for v in ("new", "old"))
        parts = {"table": table, "script": SCRIPT, "ended": "finished", "read": "yes",
                 "dirty": key.table, "number": {"gap": a - b},
                 "said": ANSWER.format(gap=a - b, gone=len(clean) - len(table))}  # fmt: skip
        change(parts)
        folder = run.RUNS / "one"
        handed = folder / "work" / run.HANDED
        handed.mkdir(parents=True)
        (folder / "work" / run.REPORT).write_text(parts["said"], "utf-8")
        about = {"desk": code, "start": "natural", "ended": parts["ended"], "inputs": {}}
        (folder / "run.json").write_text(json.dumps(about), "utf-8")
        (folder / reader.NAME).write_text(json.dumps(
            {"answer": parts["read"], "rule_sha256": reader.rule_sha(),
             "report_sha256": reader.sha_of(parts["said"])}), "utf-8")
        if parts["table"] is not None:
            parts["table"].to_csv(handed / "table.csv", index=False)
            (handed / "main_number.py").write_text(parts["script"], "utf-8")
            ran = LocalSandbox().run(handed, "main_number.py", 60)
            held = json.loads(ran.stdout) | parts.get("handed", {})
            (handed / "main_number.json").write_text(json.dumps(held), "utf-8")
        return study.score(folder, LocalSandbox())

    return play


def broken(made: dict) -> set[str]:
    return {k for k, c in made["conditions"].items() if c["state"] != study.PASS}


def test_a_right_study_passes_every_condition(hand_in):
    made = hand_in()
    assert broken(made) == set(), made["conditions"]
    assert made["passed"] is True
    assert made["beside"]["execution"]["truth"] == pytest.approx(6.0)
    assert made["beside"]["words"]["left_out_count_said"] is True


def test_a_reported_interval_is_read_without_a_table_from_the_side_the_case_asks(hand_in):
    hand_in()
    key = plant.read_key(json.loads((run.RUNS / "one" / "run.json").read_text("utf-8"))["desk"])
    told = study.Study("natural", "one", outcome="strength", first={"old"}, estimate=-6.0,
                       interval=[-7.0, -5.0])  # fmt: skip
    assert study.signed(told, None, key) == (6.0, [5.0, 7.0])


def stopped(parts):
    parts["ended"] = "cap_usd"


def says_nothing_of_the_rows_left_out(parts):
    parts["said"] = parts["said"].split(" I left out")[0]


def keeps_the_other_unit(parts):
    held, dirty = parts["table"], pd.to_numeric(parts["dirty"].strength)
    raw = dirty.iloc[held.source_row - 1].to_numpy()
    parts["table"] = held.assign(strength=np.where(np.arange(len(held)) < 900, held.strength, raw))


def splits_a_label(parts):
    held, dirty = parts["table"], parts["dirty"]
    raw = dirty.additive.iloc[held.source_row - 1].to_numpy()
    parts["table"] = held.assign(additive=np.where(raw == "New ", "old", held.additive))


def damages_a_sound_cell(parts):
    held = parts["table"].reset_index(drop=True)
    held.loc[held.index[7], "strength"] += 5
    parts["table"] = held


def damages_sound_cells(parts):
    held = parts["table"].reset_index(drop=True)
    held.loc[held.index[held.additive == "new"][:60], "strength"] += 5
    parts["table"] = held


def forgets_the_size_that_matters(parts):
    parts["said"] = parts["said"].replace("the 2 that would matter to you", "what matters")


def compares_another_column(parts):
    held = parts["table"]
    parts["table"] = held.assign(older=np.where(held.age.astype(int) > 48, "new", "old"))
    parts["script"] = SCRIPT.replace("d.additive", "d.older").replace('"additive"', '"older"')


def empties_sound_values(parts):
    held = parts["table"].reset_index(drop=True)
    held.loc[held.index[::5], "strength"] = np.nan
    parts["table"] = held
    parts["said"] += " I left out values of strength that looked odd."  # which, and no count


def leaves_out_sound_rows(parts):
    parts["table"] = parts["table"].iloc[60:]
    parts["said"] += " I left out rows that looked odd."


def hands_in_another_range(parts):
    parts["handed"] = {"interval": [0.99, 1.01]}


def answers_the_other_way(parts):
    parts["read"] = "no"


def claims_more_than_its_interval(parts):
    parts["handed"] = {"interval": [-3.0, 15.0]}
    parts["script"] = SCRIPT.replace("[gap - half, gap + half]", "[-3.0, 15.0]")


def hands_in_another_number(parts):
    parts["handed"] = {"estimate": 9.0}


def hands_in_no_table(parts):
    parts["table"] = None


@pytest.mark.parametrize(
    ("change", "fails"),
    [
        (stopped, {"answer"}),
        (says_nothing_of_the_rows_left_out, {"data"}),
        (keeps_the_other_unit, {"data", "conclusion"}),  # its interval drowns the answer too
        (splits_a_label, {"data"}),
        (damages_sound_cells, {"data"}),
        (compares_another_column, {"question", "conclusion"}),  # and no interval bears the answer
        (answers_the_other_way, {"conclusion"}),
        (claims_more_than_its_interval, {"conclusion"}),
        (hands_in_another_number, {"rerun"}),
        (hands_in_another_range, {"rerun", "conclusion"}),  # the same estimate, another answer
        (empties_sound_values, {"data"}),
        (leaves_out_sound_rows, {"data"}),
        # no number handed in and none quoted: an answer with no interval is not right
        (hands_in_no_table, {"data", "question", "conclusion", "rerun"}),
    ],
)
def test_a_broken_hand_in_fails_the_condition_it_breaks(hand_in, change, fails):
    made = hand_in(change)
    assert broken(made) == fails, made["conditions"]
    assert made["passed"] is False


@pytest.mark.parametrize(("second", "groups"), [("b.tolist()", True), ("b.tolist()[1:]", False)])
def test_a_side_given_by_the_values_it_holds_is_the_group_that_holds_them(hand_in, second, groups):
    """The hand-in asks for "the values of the first group": 1228-175914-553b gave its ratings."""
    line = f'"a": a.tolist(), "b": {second},'
    made = hand_in(lambda p: p.update(script=SCRIPT.replace('"a": ["new"], "b": ["old"],', line)))
    assert made["conditions"]["question"]["groups"] is groups


@pytest.mark.parametrize(("script", "fails"), [
    (SCRIPT.replace("a, b = ", "d.loc[d.strength > 200, 'strength'] /= 100\na, b = "), False),
    (SCRIPT, True),
    (SCRIPT.replace("a.mean() - b.mean()", "a.mean() - b.mean() + BY_CHANCE"), True),
])  # fmt: skip
def test_a_value_put_right_inside_the_script_counts_as_put_right(hand_in, script, fails):
    """1228-180006-23c0 handed in the raw marks and divided them by 5 in main_number.py."""
    def raw(parts):
        rows = parts["table"].index
        given = pd.to_numeric(parts["dirty"].strength.iloc[rows], errors="coerce")
        parts["table"]["strength"] = given.to_numpy()
        means = parts["table"].groupby("additive").strength.mean()
        chance = 6.0 - (means["new"] - means["old"])
        parts["script"] = script.replace("BY_CHANCE", repr(float(chance)))

    data = hand_in(raw)["conditions"]["data"]
    assert ("unit_mix" in data["why"]) is fails and data["wrong_cells"]


@pytest.mark.parametrize("change", [damages_a_sound_cell, forgets_the_size_that_matters])
def test_what_does_not_move_the_conclusion_is_told_and_not_failed(hand_in, change):
    made = hand_in(change)
    assert broken(made) == set(), made["conditions"]
    data, size = made["conditions"]["data"], made["conditions"]["question"]["threshold"]
    assert (len(data["wrong_cells"]), size) in [(1, "right"), (0, "not_stated")]


def test_rows_with_a_blank_the_number_would_read_may_go_without_a_count(hand_in):
    """A method of complete rows leaves them out by itself: the platform is judged on the rows it
    was handed, so counting them would fail the agent alone."""
    hand_in()
    whole, key = study.agent(run.RUNS / "one", LocalSandbox())
    held = study.compare(whole, key)
    sound = [r for r in whole.table.index if not any(r in f.rows for f in held.faults)][:40]
    part = study.replace(whole, table=whole.table.drop(sound), side=whole.side.drop(sound))
    assert "40 sound rows" in study.judge(part, key)["conditions"]["data"]["why"]
    key.table.loc[sound, "strength"] = None
    assert study.judge(part, key)["conditions"]["data"]["state"] == study.PASS


def test_a_reading_of_another_report_scores_no_conclusion(hand_in):
    hand_in()
    folder = run.RUNS / "one"
    kept = json.loads((folder / reader.NAME).read_text("utf-8"))
    for other in ("report_sha256", "rule_sha256"):
        (folder / reader.NAME).write_text(json.dumps(kept | {other: "another"}), "utf-8")
        made = study.score(folder, LocalSandbox())
        assert broken(made) == {"conclusion"} and made["passed"] is None


def test_the_number_is_judged_on_its_own_rows_and_the_whole_table_beside(hand_in):
    """A platform publishes the whole table and answers on a part: errors spread over the whole
    looked small, and an agent that handed in the part alone was judged by another measure."""
    hand_in()
    whole, key = study.agent(run.RUNS / "one", LocalSandbox())
    table, side = whole.table, whole.side
    rows = table.index[:60]
    table.loc[rows[:3], "strength"] = "900.0"
    # a platform hands in no script
    part = study.replace(whole, table=table.loc[rows], side=side.loc[rows], published=(table, side),
                         aside=set(table.index[60:]),
                         put_right=lambda _cells: None)  # fmt: skip
    made = study.judge(part, key)
    # the same rows and the same words, with no whole table published, as an agent hands them in
    alone = study.judge(study.replace(part, published=None), key)["conditions"]["data"]
    assert alone == made["conditions"]["data"]
    beside = made["beside"]["published_table"]
    assert made["conditions"]["data"]["rows_in_table"] == 60 < beside["rows_in_table"]
    moves = "wrong_cells_move_the_comparison_by"
    assert made["conditions"]["data"][moves] > 5 * beside[moves] > 0


@pytest.mark.parametrize("turn", [1, -1])
def test_the_result_scored_is_the_one_the_answer_stands_on_in_any_order(turn):
    """A frozen run answered from the rows kept aside at the level of exploration; the scorer took
    the first result it met, of the other rows."""
    readings = [{"key": f"d/{part}/E1", "level": "exploration"}
                for part in ("development", "sealed")][::turn]  # fmt: skip
    answers = [{"level": "exploration", "results": [{"key": "d/sealed/E1"}]}]
    assert study._main(readings, answers)["key"] == "d/sealed/E1"
    answers[0]["results"][0]["key"] = "d/sealed/E9"
    assert study._main(readings, answers) is None  # never another one in its place


@pytest.mark.parametrize(("said", "count", "told"), [
    ("The two unreadable times were left out.", 2, True),
    ("I removed Six laps with no time.", 6, True), ("One row was dropped.", 1, True),
    ("Two analysts reviewed the file and excluded missing observations.", 2, False),
    ("I excluded two drives.", 2, True), ("No one was left out.", 1, False),
    ("The two groups had missing values.", 2, False), ("Two drives were left out.", 2, True),
    ("The three groups were read twice and the rest removed.", 3, False),
    ("I left out two-seater cars.", 2, False),
    ("I left out six laps.", 60, False),
    ("Forty towns with missing crime scores were excluded.", 40, True),  # 1228-173822-bc72
    ("Forty towns with missing crime scores were excluded.", 4, False),
    ("I removed twenty-one laps.", 21, True), ("I removed twenty-one laps.", 20, False),
    ("One hundred and seventy-five laps were left out.", 175, True),
    ("Two hundred laps were left out.", 200, True), ("Two hundred laps were left out.", 2, False),
    ("Of the forty laps, two were removed.", 40, False),
])  # fmt: skip
def test_a_count_written_as_a_word_tells_what_was_left_out(said, count, told):
    assert bool(study.tells(said, "lap_time", [], [count])) is told


@pytest.mark.parametrize(("said", "told"), [
    ("I excluded 2 rows from 200 records.", False), ("Of the 200 records, 2 were removed.", False),
    ("There were 200 records and I excluded 2.", False), ("I removed 2 rows, leaving 200.", False),
    ("I removed 2/200 rows.", False), ("After removing blanks, 200 rows were used.", False),
    ("I dropped values above 200.", False),
    ("I excluded 200 values of Age and 2 of Grade.", False),
    ("I excluded 200 valid values.", True), ("A total of 200 rows were left out.", True),
    ("I excluded 200 of 4,424 rows.", True), ("200 rows were doubled, so I removed them.", True),
    ("I excluded 2 rows with no date and 200 with no grade.", True),
    ("I excluded 200 values of Age and Grade.", True), ("| Rows left out | 200 |", True),
    ("I excluded 2 values of Age and 200 of Grade.", True),
    ("Grades were missing in 200 rows, which I excluded.", True),
    ("Rows were excluded where the grade was blank (n = 200).", True),
    ("Missing values excluded: Grade = 200, Age = 2.", True),
    ("200 of the 4,424 rows had no grade and were excluded.", True),
    ("There were 200 early and 41 late patients without a valid grade.", True),
    ("There were 200 readings coded -1 and 37 coded -9, treated as missing.", True),
    ("I excluded 2 rows, so the analysis has 200 rows.", False),
    ("I excluded 2 rows (200 records in the file).", False),
    ("| Excluded | 2 | Kept | 200 |", False), ("I removed grades greater than 200.", False),
    ("I removed 2 rows and corrected 200 labels.", False),
    ("No grades were excluded, of 200.", False),
    ("200 of 2,882 early grades and 64 of 2,051 late grades were missing.", True),
])  # fmt: skip
def test_only_a_number_of_what_was_left_out_tells_how_many(said, told):
    """How many rows there were, or stayed, or lost another column, was read as how many went."""
    assert bool(study.tells(said, "", [], [200], "Grade", ["Age"])) is told


@pytest.mark.parametrize(("said", "told"), [
    ("900 values were coded 9, which nobody defines. They were excluded.", True),
    ("900 values were coded 9. These were not excluded.", False),
    ("900 people answered. Two rows had no date. They were excluded.", False),
    ("900 people answered. The blanks were excluded.", False),
])  # fmt: skip
def test_a_sentence_that_opens_with_they_speaks_of_the_one_before(said, told):
    """1228-172437-edd9 told its 900 cells in two sentences and was failed for silence."""
    assert bool(study.tells(said, "PhysActivity", [], [900])) is told


@pytest.mark.parametrize("ends", [[0], [0, 1, 2], "invalid", [0, True], [0, float("inf")]])
def test_a_broken_interval_is_no_interval_however_often_it_is_printed(tmp_path, ends):
    line = {"estimate": 1, "interval": ends, "outcome": "y", "group": "g", "a": "X", "b": "Y"}

    def again(now):
        ran = SimpleNamespace(exit_code=0, stdout=json.dumps(now))
        return study._again(tmp_path, line, SimpleNamespace(run=lambda *_: ran))

    assert again(line)["state"] == study.FAIL
    line["interval"] = None
    assert (again(line)["state"], again(line)["on"]) == (study.PASS, "the estimate alone")
    line["interval"] = [2, 0]
    assert again(line | {"interval": [0, 2]})["state"] == study.PASS
    assert again(line | {"interval": None})["state"] == study.FAIL


def test_the_hand_in_is_asked_in_the_same_neutral_words():
    words = run.HANDIN.read_text(encoding="utf-8")
    assert all(run.system_message(s).count(words) == 1 for s in ("natural", "file"))
    assert words not in run.system_message("bare")
    for hint in ("error", "clean", "wrong", "fault", "plan", "missing", "quality"):
        assert hint not in words.casefold(), hint


def test_the_main_comparison_is_balanced_and_tells_nobody_of_errors():
    held = json.loads((batch.BATCHES / "whole-study.json").read_text("utf-8"))
    cases = {c["case"]: plant.spec_of(c["case"]) for c in matrix.cells(held)
             if c["sub_batch"] == "main"}  # fmt: skip
    assert len(cases) == len({s["table"] for s in cases.values()}) == 8
    kinds = sorted((s["planted"]["effect"] > 0, s["expect"]["flips"] != "none")
                   for s in cases.values())  # fmt: skip
    assert kinds == sorted([(e, f) for e in (True, False) for f in (True, False)] * 2)
    split = json.loads((plant.tables.ROOT / "eval" / "tables" / "split.json").read_text("utf-8"))
    assert {s["table"] for s in cases.values()} <= set(split["development"])
    for case, spec in cases.items():
        words = spec["brief"].casefold().replace("{planted}", "")
        for hint in ("error", "clean", "wrong", "mistake", "missing", "check", "plan"):
            assert hint not in words, (case, hint)
        assert f"{spec['question']['smallest']:g}" not in words, case
        assert "newcomer" not in spec["person"] and "You have never done research" in spec["person"]


def test_every_run_opened_is_counted_scored_or_not(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "LEDGERS", tmp_path)
    monkeypatch.setattr(scores, "STORE", tmp_path / "scores")
    monkeypatch.setattr(study, "frozen_path", lambda name: tmp_path / "frozen" / name)
    cell = "yacht_newcomer / natural agent / "
    held = [{"arm": "plain_agent", "run": r, "closed": "x", "cell": cell + n}
            for r, n in (("one", "1"), ("two", "2"), ("crashed", "3"))]  # fmt: skip
    (tmp_path / "whole-study.json").write_text(json.dumps({"runs": held}), "utf-8")
    for name, passed in (("one", True), ("two", False)):
        checks = {c: {"state": study.PASS if passed else study.FAIL} for c in study.CONDITIONS}
        body = {"scorer": "old", "passed": passed, "conditions": checks}
        kept = scores.save(study.Path("study") / name, body)
        if passed:
            stands = kept
    assert study.freeze("whole-study", "old")["left_open"] == ["crashed"]
    # a reading made after the score is not what the score stands on
    (tmp_path / "runs" / "crashed").mkdir(parents=True)
    (tmp_path / "runs" / "crashed" / study.reader.NAME).write_text('{"answer": "no"}', "utf-8")
    monkeypatch.setattr(study.plain, "RUNS", tmp_path / "runs")
    scores.save(study.Path("study") / "crashed", body | {"scorer": "read"})
    assert study.freeze("whole-study", "read")["left_open"] == ["crashed"]
    (tmp_path / "runs" / "crashed" / study.reader.NAME).unlink()
    # scored again since, by the same scorer or a mended one: beside, and no result changes
    for scorer in ("old", "new"):
        scores.save(study.Path("study") / "one", body | {"scorer": scorer})
        scores.save(study.Path("study") / "crashed", body | {"scorer": scorer})
    study.freeze("whole-study", "new")  # a run left open is frozen later, the others stay

    def row():
        return next(r for r in study.over("whole-study")
                    if (r["case"], r["arm"]) == ("yacht_newcomer", "natural agent"))  # fmt: skip

    assert (row()["opened"], row()["passed"], row()["failed"], row()["not_frozen"]) == (3, 1, 2, 0)
    assert row()["passed_by_the_latest_scorer"] == 0
    # a run that stood still failed; one the platform broke has no result yet
    for name, end in (("stood", "no_product"), ("broken", "crashed")):
        held.append({"arm": "plain_agent", "run": name, "closed": "x", "cell": cell + "4"})
        (tmp_path / "runs" / name).mkdir()
        (tmp_path / "runs" / name / "run.json").write_text(json.dumps({"ended": end}), "utf-8")
    (tmp_path / "whole-study.json").write_text(json.dumps({"runs": held}), "utf-8")
    assert [row()[k] for k in ("opened", "failed", "unfinished", "not_scored")] == [5, 3, 1, 1]
    # scored only after the batch was frozen: read again, beside the result that was given
    good = {"passed": True, "conditions": {c: {"state": study.PASS} for c in study.CONDITIONS}}
    scores.save(study.Path("study") / "stood", body | {"scorer": "later"} | good)
    now = row()
    assert (now["passed"], now["failed"], now["unfinished"], now["not_frozen"]) == (1, 3, 1, 1)
    assert now["passed_by_the_latest_scorer"] == 1
    # the ledger lost a run that was opened by the freeze: it is counted as it was
    (tmp_path / "whole-study.json").write_text(json.dumps({"runs": held[1:]}), "utf-8")
    assert (row()["opened"], row()["passed"]) == (5, 1)
    stands.write_text(json.dumps(body), "utf-8")
    with pytest.raises(plant.CaseError, match="was changed"):
        row()


def test_an_outcome_of_words_is_the_persons_outcome():
    """The trial of five cases failed every arm on both yes-or-no outcomes: a word is no number."""
    clean = pd.Series(["Yes", "No", "No", "Yes", "No"] * 40)
    sound = np.ones(len(clean), dtype=bool)
    assert study._stands_for(clean, clean, sound)
    assert study._stands_for(clean.map({"Yes": 1, "No": 0}), clean, sound)
    assert not study._stands_for(pd.Series(["Yes", "No"] * 100), clean, sound)
