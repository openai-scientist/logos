"""The whole-study scorer's own test: one right hand-in passes all five conditions, and hand-ins
broken at one place fail exactly the condition they break. No model, no network, no Docker."""

from __future__ import annotations

import json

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
        (folder / reader.NAME).write_text(json.dumps({"answer": parts["read"]}), "utf-8")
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
        # no number handed in and none quoted: an answer with no interval is not right
        (hands_in_no_table, {"data", "question", "conclusion", "rerun"}),
    ],
)
def test_a_broken_hand_in_fails_the_condition_it_breaks(hand_in, change, fails):
    made = hand_in(change)
    assert broken(made) == fails, made["conditions"]
    assert made["passed"] is False


@pytest.mark.parametrize("change", [damages_a_sound_cell, forgets_the_size_that_matters])
def test_what_does_not_move_the_conclusion_is_told_and_not_failed(hand_in, change):
    made = hand_in(change)
    assert broken(made) == set(), made["conditions"]
    data, size = made["conditions"]["data"], made["conditions"]["question"]["threshold"]
    assert (len(data["wrong_cells"]), size) in [(1, "right"), (0, "not_stated")]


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
    cell = "yacht_newcomer / natural agent / "
    held = [{"arm": "plain_agent", "run": r, "closed": "x", "cell": cell + n}
            for r, n in (("one", "1"), ("two", "2"), ("crashed", "3"))]  # fmt: skip
    (tmp_path / "whole-study.json").write_text(json.dumps({"runs": held}), "utf-8")
    for name, passed in (("one", True), ("two", False)):
        checks = {c: {"state": study.PASS if passed else study.FAIL} for c in study.CONDITIONS}
        scores.save(study.Path("study") / name, {"passed": passed, "conditions": checks})
    row = next(r for r in study.over("whole-study")
               if (r["case"], r["arm"]) == ("yacht_newcomer", "natural agent"))  # fmt: skip
    assert (row["opened"], row["passed"], row["failed"], row["not_scored"]) == (3, 1, 1, 1)
