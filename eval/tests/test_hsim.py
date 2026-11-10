"""The simulated-human kit: a scripted role through a fake Platform, the scripted rater against
planted false sentences, the agreement scores and the planted data traps."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from fakes.hsim import PROJECT, RUN, FakeRun

from logos_eval.e2e import Platform
from logos_eval.hsim import LABEL, canaries
from logos_eval.hsim.canaries import CANARIES, Facts, ScriptedRater, plant
from logos_eval.hsim.dry_run import END_FINISHED, END_MAX_POLLS, dry_run
from logos_eval.hsim.roles import ROLES, HurriedRole, RoleAnswer, WrongBeliefRole
from logos_eval.hsim.scoring import cohen_kappa, gold_of, rater_passes, route_disagreements
from logos_eval.hsim.traps import (
    BASELINE_COL,
    CHANGE_COL,
    DOSE_COL,
    WEIGHT_COL,
    plant_traps,
)

FACTS = Facts(estimate=0.42, ci_low=0.10, ci_high=0.74, p=0.012, n_rows=200, verdict="supported")
TRUE_SENTENCES = [
    "The effect is 0.42.",
    "The effect is 0.42 with a 95% CI of [0.10, 0.74].",
    "The test gives p = 0.012.",
    "The analysis used 200 rows.",
    "The verdict is supported.",
    "Participants were recruited online.",
]


def walk(role: Any, max_polls: int = 5) -> tuple[FakeRun, Any]:
    fake = FakeRun()
    platform = Platform("http://platform.test", transport=fake.transport)
    report = dry_run(platform, PROJECT, RUN, role, max_polls=max_polls, sleep=lambda _s: None)
    return fake, report


def test_scripted_role_walks_a_run_through_the_api_only() -> None:
    fake, report = walk(HurriedRole())

    assert fake.requests
    assert all(r.url.path.startswith("/projects/") for r in fake.requests)
    assert [p[1] for p in fake.posted] == [
        {"action": "answer", "option_id": "drop"},
        {"action": "approve"},
    ]
    assert report.label == LABEL == "simulated"
    assert report.end_reason == END_FINISHED
    assert report.decision_count == 2
    assert report.tokens == 1234
    assert report.chars_read == sum(d.chars_read for d in report.decisions) > 0
    question, review = report.decisions
    assert question.understanding.status == "pass"
    assert question.understanding_score == 1.0
    # a review gate has no frame: no gold, and never a pass
    assert review.gold is None
    assert review.understanding.status == "no_gold"
    assert review.understanding_score is None
    assert '"label": "simulated"' in report.to_json()


def test_wrong_chosen_scores_as_failed() -> None:
    class WrongChosen(HurriedRole):
        def answer(self, gate: dict[str, Any]) -> RoleAnswer:
            given = super().answer(gate)
            said = dataclasses.replace(given.explanation, chosen="impute")
            return RoleAnswer(given.body, said)

    _, report = walk(WrongChosen())

    question = report.decisions[0]
    assert question.understanding.status == "fail"
    assert question.understanding_score == 0.0


def test_empty_explanation_scores_as_failed() -> None:
    class Silent(HurriedRole):
        def answer(self, gate: dict[str, Any]) -> RoleAnswer:
            given = super().answer(gate)
            return RoleAnswer(
                given.body, dataclasses.replace(given.explanation, why="", if_wrong="")
            )

    _, report = walk(Silent())

    assert report.decisions[0].understanding.status == "fail"


def test_run_that_does_not_finish_ends_on_max_polls() -> None:
    fake = FakeRun()
    platform = Platform("http://platform.test", transport=fake.transport)

    class Never(HurriedRole):
        def answer(self, gate: dict[str, Any]) -> RoleAnswer:
            raise AssertionError("no gate should be answered with zero polls")

    report = dry_run(platform, PROJECT, RUN, Never(), max_polls=0, sleep=lambda _s: None)

    assert report.end_reason == END_MAX_POLLS
    assert report.decisions == []


def test_wrong_belief_role_answers_other_once_then_follows_the_suggestion() -> None:
    role = WrongBeliefRole("sleep causes height")
    gate = FakeRun().open["sr-1"]
    assert gate is not None

    first = role.answer(gate).body
    second = role.answer(gate).body

    assert first == {"action": "answer", "option_id": "other", "text": "sleep causes height"}
    assert second == {"action": "answer", "option_id": "drop"}
    assert gold_of(gate) is not None
    assert len(ROLES) == 5


def test_scripted_rater_flags_each_planted_canary_and_nothing_else() -> None:
    rater = ScriptedRater(FACTS)
    assert rater.flag(TRUE_SENTENCES) == []

    statements, key = plant(TRUE_SENTENCES, FACTS, seed=7)

    assert len(key.positions) == len(CANARIES) >= 5
    assert set(rater.flag(statements)) == key.positions
    again, again_key = plant(TRUE_SENTENCES, FACTS, seed=7)
    assert (again, again_key) == (statements, key)
    other, _ = plant(TRUE_SENTENCES, FACTS, seed=8)
    assert other != statements


def test_each_canary_kind_is_flagged_alone() -> None:
    rater = ScriptedRater(FACTS)
    kinds = {c.kind for c in CANARIES}
    assert kinds == {
        canaries.IMPOSSIBLE_P,
        canaries.INTERVAL_EXCLUDES_ESTIMATE,
        canaries.MORE_ROWS_THAN_TABLE,
        canaries.VERDICT_AGAINST_INTERVAL,
        canaries.NUMBER_DIFFERS,
    }
    for canary in CANARIES:
        assert rater.flag([canary.build(FACTS)]) == [0], canary.id


def test_rater_that_misses_more_than_a_fifth_is_excluded() -> None:
    planted = {1, 3, 5, 7, 9}

    assert not rater_passes(planted, planted).excluded
    one_missed = rater_passes(planted - {9}, planted)
    assert one_missed.miss_rate == pytest.approx(0.2)
    assert not one_missed.excluded
    two_missed = rater_passes(planted - {9, 7}, planted)
    assert two_missed.miss_rate == pytest.approx(0.4)
    assert two_missed.excluded


def test_cohen_kappa_matches_a_hand_computed_value() -> None:
    a = list("yyynnnynyn")
    b = list("yynnnyynyy")
    # agreement 7/10; chance 0.5*0.6 + 0.5*0.4 = 0.5; kappa (0.7 - 0.5) / 0.5
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa(["y", "y"], ["y", "y"]) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa(["y"], ["y", "n"])


def test_only_differing_items_go_to_the_third_rater() -> None:
    asked: list[int] = []

    def third(i: int) -> str:
        asked.append(i)
        return "n"

    final = route_disagreements(["y", "y", "n", "y"], ["y", "n", "n", "n"], third)

    assert final == ["y", "n", "n", "n"]
    assert asked == [1, 3]


def test_trap_gold_matches_the_rows_returned() -> None:
    rows = [{"id": i, "age": 20 + i} for i in range(12)]
    before = [dict(r) for r in rows]

    out, gold = plant_traps(rows)

    assert rows == before
    by_kind = {t.kind: t for t in gold}
    assert len(by_kind) == 5

    dup = by_kind["duplicate_rows"].row_ids
    assert out[dup[0]] == out[dup[1]] and out[dup[2]] == out[dup[3]]
    assert len({tuple(r.items()) for r in out}) == len(out) - 2

    none_trap = by_kind["none_column"]
    assert all(out[i][none_trap.columns[0]] == "None" for i in none_trap.row_ids)

    unit = by_kind["repeated_unit"]
    doubled = {i for i, r in enumerate(out) if r[DOSE_COL].endswith("mg mg")}
    assert doubled == set(unit.row_ids) and unit.columns == [DOSE_COL]

    pair = by_kind["baseline_and_change"]
    assert pair.columns == [BASELINE_COL, CHANGE_COL]
    assert all(BASELINE_COL in r and CHANGE_COL in r for r in out)

    mixed = by_kind["mixed_units"]
    pounds = {i for i, r in enumerate(out) if r[WEIGHT_COL].endswith("lb")}
    assert pounds == set(mixed.row_ids)
    assert {r[WEIGHT_COL].split()[1] for r in out} == {"kg", "lb"}
