"""The weaknesses that cost a grade point (imprecision, an unconfirmed timing label, a comparison
fork that places the effect elsewhere against the margin) and the word table for a grade and an
interval position."""

import re

import pytest
from logos_contract.handoff import AnalysisPlan

from logos_execution import judging
from logos_execution.report import certainty_words
from logos_execution.report.grade import UNCONFIRMED_LABEL_NOTE, UNCONFIRMED_LABEL_REASON, grade
from tests.report import support as s

CAUSAL = re.compile(
    r"\b(causes?|caused|causing|because of|due to|leads? to|results? in|makes?|drives?|"
    r"affects?|affected|effects?|impacts?|increases?|reduces?)\b",
    re.I,
)
NARROW = s.estimate(0.1, -0.4, 0.4, 0.5)  # the interval lies inside the margin of 0.5
CROSSING = s.estimate(0.8, 0.3, 1.3, 0.01)  # the interval crosses the margin of 0.5


def plan_with(timing_confirmed=None, fork=False) -> AnalysisPlan:
    raw = s.plan_json()
    main = raw["hypotheses"][0]["program"]
    if timing_confirmed is not None:
        raw["robustness"]["H1"]["timing_confirmed"] = timing_confirmed
    if fork:
        raw["robustness"]["H1"]["forks"].append(
            {
                "name": "wide_adjustment",
                "change": "comparison",
                "program": {**main, "experiment_id": "H1-fork-wide_adjustment", "covariates": []},
                "comparison": "adjustment_set",
            }
        )
    return AnalysisPlan.model_validate(raw)


def judged(monkeypatch, main, plan, fork=None):
    results = {
        "H1-main": s.result("H1-main", "H1", main),
        "H2-main": s.result("H2-main", "H2", None),
        "H3-main": s.result("H3-main", "H3", None),
    }
    if fork is not None:
        results["H1-fork-wide_adjustment"] = s.result(
            "H1-fork-wide_adjustment", "H1", fork, kind="fork"
        )
    stored = {}
    monkeypatch.setattr(judging, "plan_of", lambda _ws: plan)
    monkeypatch.setattr(judging, "snapshot_of", lambda _ws: s.snapshot())
    monkeypatch.setattr(judging.handoff, "all_results", lambda _ws: results)
    monkeypatch.setattr(judging, "put", lambda _ws, name, value: stored.update({name: value}))
    judging.judge_results(None)
    verdict = next(v for v in stored["verdicts"] if v["experiment_id"] == "H1-main")
    return verdict, stored["grades"]["H1-main"]


def test_each_weakness_given_to_grade_costs_one_point_with_its_reason():
    got = grade("supported", [], False, False, weaknesses=["first", "second"])
    assert got["points"] == 2 and got["reasons"] == ["first", "second"]
    assert grade("supported", [], True, True, weaknesses=["a", "b", "c"])["points"] == 0


def test_an_interval_that_crosses_the_margin_costs_a_point(monkeypatch):
    _, base = judged(monkeypatch, s.SUPPORTED, plan_with())
    verdict, got = judged(monkeypatch, CROSSING, plan_with())
    assert got["points"] == base["points"] - 1
    assert any(r.startswith("imprecise") and "crosses the margin 0.5" in r for r in got["reasons"])
    assert not any(r.startswith("imprecise") for r in base["reasons"])


def timing_plan(timing_confirmed=False) -> AnalysisPlan:
    raw = s.plan_json()
    main = raw["hypotheses"][0]["program"]
    raw["robustness"]["H1"]["timing_confirmed"] = timing_confirmed
    raw["robustness"]["H1"]["timing_unconfirmed"] = ["WorkExp"]
    raw["robustness"]["H1"]["forks"].append(
        {
            "name": "timing_unconfirmed_set",
            "change": "adds the unconfirmed columns",
            "program": {**main, "experiment_id": "H1-fork-wide_adjustment"},
            "comparison": "unconfirmed_timing",
        }
    )
    return AnalysisPlan.model_validate(raw)


def test_an_unconfirmed_label_whose_fork_agrees_is_a_note_and_costs_no_point(monkeypatch):
    _, base = judged(monkeypatch, s.SUPPORTED, timing_plan(True), fork=s.SUPPORTED)
    _, got = judged(monkeypatch, s.SUPPORTED, timing_plan(), fork=s.SUPPORTED)
    assert got["points"] == base["points"]
    assert UNCONFIRMED_LABEL_REASON not in got["reasons"]
    assert UNCONFIRMED_LABEL_NOTE in got["notes"]


def test_an_unconfirmed_label_without_a_fork_result_is_a_note(monkeypatch):
    _, base = judged(monkeypatch, s.SUPPORTED, plan_with(timing_confirmed=True))
    _, got = judged(monkeypatch, s.SUPPORTED, plan_with(timing_confirmed=False))
    assert got["points"] == base["points"]
    assert UNCONFIRMED_LABEL_REASON not in got["reasons"] and UNCONFIRMED_LABEL_NOTE in got["notes"]


def test_an_unconfirmed_label_whose_fork_disagrees_costs_a_point(monkeypatch):
    # positive control: the same plan costs a point once the fork reaches another verdict
    _, base = judged(monkeypatch, s.SUPPORTED, timing_plan(True), fork=s.INCONCLUSIVE)
    verdict, got = judged(monkeypatch, s.SUPPORTED, timing_plan(), fork=s.INCONCLUSIVE)
    assert verdict["verdict"] == "supported" and verdict["timing_withheld"] == "inconclusive"
    assert UNCONFIRMED_LABEL_REASON in got["reasons"]
    assert got["points"] == base["points"] - 1
    assert UNCONFIRMED_LABEL_NOTE not in got.get("notes", [])


def test_a_fork_whose_interval_reaches_past_the_margin_costs_one_point(monkeypatch):
    # the planned set is equivalent; the fork's interval reaches past the margin of 0.5, so it
    # moves the claim from inside the margin to across it, inside the planned interval or not
    same = s.estimate(0.05, -0.4, 0.4, 0.5)
    other = s.estimate(-0.05, -0.6, 0.5, 0.5)
    _, base = judged(monkeypatch, NARROW, plan_with(fork=True), fork=same)
    verdict, got = judged(monkeypatch, NARROW, plan_with(fork=True), fork=other)
    assert "adjustment_flips" in verdict["flags"]
    assert got["points"] == base["points"] - 1
    assert got["reasons"][-1] == verdict["adjustment_note"]


def test_a_fork_with_the_other_sign_that_keeps_the_claim_costs_no_point(monkeypatch):
    # both sets are inconclusive, their intervals across zero and the margin: the point estimate
    # changes sign, the claim does not, so nothing is lost
    planned = s.estimate(0.2, -0.7, 1.1, 0.4)
    other = s.estimate(-0.1, -1.0, 0.8, 0.8)
    _, base = judged(monkeypatch, planned, plan_with(fork=True), fork=planned)
    verdict, got = judged(monkeypatch, planned, plan_with(fork=True), fork=other)
    assert verdict["verdict"] == "inconclusive" and "adjustment_flips" not in verdict["flags"]
    assert got["points"] == base["points"]
    # positive control: a fork with the other sign that is contradicted moves the claim
    verdict, got = judged(monkeypatch, planned, plan_with(fork=True), fork=s.CONTRADICTED)
    assert "adjustment_flips" in verdict["flags"]
    assert got["points"] == base["points"] - 1


def test_a_fork_with_the_other_sign_inside_the_margin_costs_no_point(monkeypatch):
    # both intervals lie inside the margin of 0.5: both sets say the difference is smaller than it
    same = s.estimate(0.05, -0.4, 0.4, 0.5)
    other = s.estimate(-0.05, -0.4, 0.4, 0.5)
    _, base = judged(monkeypatch, NARROW, plan_with(fork=True), fork=same)
    verdict, got = judged(monkeypatch, NARROW, plan_with(fork=True), fork=other)
    assert got["points"] == base["points"]
    assert "adjustment_flips" not in verdict["flags"]


def test_a_flip_is_counted_once(monkeypatch):
    # the other sign and outside the planned interval: the flag costs the point, nothing else does
    _, base = judged(monkeypatch, s.SUPPORTED, plan_with(fork=True), fork=s.SUPPORTED)
    verdict, got = judged(
        monkeypatch, s.SUPPORTED, plan_with(fork=True), fork=s.estimate(-0.4, -0.9, 0.1, 0.2)
    )
    assert "adjustment_flips" in verdict["flags"]
    assert got["points"] == base["points"] - 1
    assert got["reasons"].count(verdict["adjustment_note"]) == 1


@pytest.mark.parametrize(
    ("main", "cell"),
    [(s.SUPPORTED, "A/beyond"), (NARROW, "A/inside"), (CROSSING, "B/crossing")],
)
def test_the_verdict_carries_the_word_cell_of_its_grade_and_interval(monkeypatch, main, cell):
    verdict, got = judged(monkeypatch, main, plan_with())
    assert verdict["certainty_cell"] == cell and cell[0] == got["grade"]
    assert cell in certainty_words.WORDS


def test_the_table_has_every_cell_and_no_sentence_names_a_cause():
    keys = {f"{g}/{p}" for g in "ABCD" for p in certainty_words.POSITIONS}
    assert set(certainty_words.WORDS) == keys
    for key, text in certainty_words.WORDS.items():
        assert not CAUSAL.search(text), key
    assert CAUSAL.search("remote work causes lower pay")  # the matcher finds a causal verb


def test_the_words_weaken_as_the_grade_falls():
    words = certainty_words.WORDS
    assert " is associated with " in words["A/beyond"]
    assert "probably associated" in words["B/beyond"]
    assert "may be associated" in words["C/beyond"]
    assert words["D/beyond"].startswith("It is uncertain whether")


def test_the_position_is_read_from_the_interval_and_the_margin():
    assert certainty_words.position(s.SUPPORTED, 0.5) == "beyond"
    assert certainty_words.position(s.estimate(-0.9, -1.2, -0.7, 0.01), 0.5) == "beyond"
    assert certainty_words.position(NARROW, 0.5) == "inside"
    assert certainty_words.position(CROSSING, 0.5) == "crossing"
    assert certainty_words.cell_key("A", NARROW, 0.5) == "A/inside"
