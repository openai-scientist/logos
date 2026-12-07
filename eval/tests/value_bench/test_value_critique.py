"""The critic's score on a synthetic set with its ground truth: a planted error the assistant
missed is "phản biện đúng", a clean cell the critic changed is "trợ lý đúng" and a false alarm,
and nobody is right by default. ``--critic off`` runs the LOGOS arm without its critic, under its
own name."""

from __future__ import annotations

import numpy as np
import pandas as pd

from logos_eval.value_bench import __main__ as cli
from logos_eval.value_bench import arms, run, stage_scores


def _tables():
    clean = pd.DataFrame({"_row": [0, 1, 2, 3], "pdays": [5.0, np.nan, 7.0, 9.0],
                          "age": [30, 40, 50, 60]})  # fmt: skip
    # row 1: a coded missing value (999) planted in pdays
    ledger = pd.DataFrame(
        {"_row": [1], "column": ["pdays"], "kind": ["disguised_missing"], "truth": ["nan"]}
    )
    assistant = clean.assign(pdays=[5.0, 999.0, 7.0, 9.0])  # missed the planted error
    critic = clean.assign(age=[30, 40, 50, 65])  # fixed it, but changed a clean age
    return clean, ledger, assistant, critic


def test_a_missed_error_and_a_false_alarm_are_scored_each_on_its_side():
    clean, ledger, assistant, critic = _tables()
    scores = stage_scores.critique(
        clean,
        ledger,
        assistant,
        critic,
        [{"column": "pdays", "rows": [1]}, {"column": "age", "rows": [3]}],
    )
    assert scores == {
        "critic_right": {"count": 1, "of": 2},
        "assistant_right": {"count": 1, "of": 2},
        "both_wrong": {"count": 0, "of": 2},
        "false_alarms": {"count": 1, "of": 2},
    }


def test_when_both_sides_are_wrong_neither_is_right():
    clean, ledger, assistant, _ = _tables()
    critic = clean.assign(pdays=[5.0, 0.0, 7.0, 9.0])  # "fixed" it to a wrong value
    scores = stage_scores.critique(
        clean, ledger, assistant, critic, [{"column": "pdays", "rows": [1]}]
    )
    assert scores["both_wrong"] == {"count": 1, "of": 1}
    assert scores["false_alarms"] == {"count": 0, "of": 1}  # the cell was a planted error


def test_critic_off_selects_the_logos_arm_without_its_critic(monkeypatch, capsys):
    asked = {}

    def fake_run(set_name, arm, repeats, out, approval, chosen=None):
        asked.update(set=set_name, arm=arm, chosen=chosen)
        return "report", True

    monkeypatch.setattr(run, "run", fake_run)
    assert cli.main(["run", "--arm", "logos", "--set", "dev", "--critic", "off"]) == 0
    assert asked == {"set": "dev", "arm": "logos_critic_off", "chosen": arms.CRITIC_OFF}
    assert cli.main(["run", "--arm", "library", "--critic", "off"]) == 2
    assert "--critic off" in capsys.readouterr().err
