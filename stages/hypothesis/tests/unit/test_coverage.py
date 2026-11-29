"""A selection accounts for every testable target: a hypothesis exists on it, or not_studied names
it with a reason. Code lists the targets; the reasons are free text."""

from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract import InteractionMode
from logos_engine.harness import Actor, Workspace
from logos_engine.testing.gate import answered

from logos_hypothesis.evidence.models import Concept, Peco, Protocol
from logos_hypothesis.hypotheses import (
    SET_BY_POLICY,
    approve_handed_set,
    assume_handed_set,
    check_selected_set,
    handed_set_lines,
    handover_selection,
    set_awaits_approval,
)
from logos_hypothesis.settings import HypothesisSettings

PROTOCOL = Protocol(
    version=1,
    question="What relates to exam scores and wellbeing?",
    peco=Peco(population="students", exposure="habits", comparator="none", outcome="results"),
    exposures=[
        Concept(key="study", label="Study", columns=["study_hours"]),
        Concept(key="sleep", label="Sleep", columns=["sleep_hours"]),
    ],
    outcomes=[
        Concept(key="exam", label="Exam", columns=["exam_score"]),
        Concept(key="wellbeing", label="Wellbeing", columns=["wellbeing_score"]),
    ],
    inclusion=["empirical"],
    exclusion=["editorial"],
    sources=["openalex"],
    search_strings=["study exam", "sleep exam", "study wellbeing", "sleep wellbeing"],
    locked=True,
)
ROWS = [
    ("student_id", "key"),
    ("study_hours", "exposure"),
    ("sleep_hours", "covariate"),
    ("tutoring_attended", "covariate"),
    ("coffee_cups", "exposure"),
    ("record_batch", "filter"),
    ("final_course_mark", "covariate"),
    ("exam_score", "outcome"),
    ("wellbeing_score", "outcome"),
]


def snapshot(extra: int = 0) -> dict[str, Any]:
    rows = [{"column": c, "role": r} for c, r in ROWS]
    rows += [{"column": f"extra_{i:02d}", "role": "covariate"} for i in range(extra)]
    return {
        "id": "snap",
        "version": 1,
        "dictionary": rows,
        "data_checks": [
            {
                "id": "leakage:final_course_mark",
                "kind": "leakage_flag",
                "columns": ["final_course_mark"],
            }
        ],
    }


class _Ctx:
    engine_key = "hypothesis"
    language = "en"
    settings = HypothesisSettings()

    def write(self, name: str, value: Any) -> None:
        return None


def hypothesis(number: int, exposure: str, outcome: str, columns: tuple[str, str]) -> dict:
    return {
        "id": f"H{number}",
        "statement": f"{exposure} relates to {outcome}.",
        "claim_key": f"{exposure}|{outcome}|>0",
        "exposure": exposure,
        "outcome": outcome,
        "prediction": "> 0",
        "variables": {"exposure": [columns[0]], "outcome": [columns[1]], "covariates": []},
    }


def workspace(extra: int = 0, with_dataset: bool = True) -> Workspace:
    """Three of the four cells have a hypothesis; sleep x wellbeing has none."""
    ws = Workspace(_Ctx())  # type: ignore[arg-type]
    ws.put("protocol", PROTOCOL.model_dump(mode="json"), Actor.code)
    if with_dataset:
        ws.put("snapshot", snapshot(extra), Actor.code)
    ws.put(
        "hypotheses",
        [
            hypothesis(1, "study", "exam", ("study_hours", "exam_score")),
            hypothesis(2, "sleep", "exam", ("sleep_hours", "exam_score")),
            hypothesis(3, "study", "wellbeing", ("study_hours", "wellbeing_score")),
        ],
        Actor.code,
    )
    return ws


CELL = "Sleep x Wellbeing"


def test_a_set_handed_over_without_a_selection_still_names_what_it_leaves_out():
    # a live run ended on its time limit before any selection: the set it published named no
    # part of the question it left out
    ws = workspace()
    handed = handover_selection(ws)
    assert handed is not None and handed["ids"] == ["H1", "H2", "H3"]
    targets = {r["target"] for r in handed["not_studied"]}
    assert {CELL, "tutoring_attended", "coffee_cups"} <= targets
    assert all(r["reason"].strip() for r in handed["not_studied"])


def test_the_set_handed_over_is_approved_only_by_the_researchers_accept():
    ws = workspace()
    assert not check_selected_set(ws).ok
    assert "H1, H2, H3" in handed_set_lines(ws)[0]
    assert set_awaits_approval(ws)  # the review question is asked again while this holds
    answered(
        ws.ctx, option_id="accept", label="accept", text="", by="researcher", gate_id="ask_user-3"
    )
    approve_handed_set(ws, "ask_user-3")
    stored = ws.get("selected_set")
    assert stored["approved_by"] == "researcher" and stored["gate_id"] == "ask_user-3"
    assert check_selected_set(ws).ok and handed_set_lines(ws) == []
    assert not set_awaits_approval(ws)


@pytest.mark.parametrize(
    ("mode", "accepted", "assumed"),
    [
        (InteractionMode.auto, False, 1),
        (InteractionMode.light, False, 0),
        (InteractionMode.auto, True, 0),
    ],
)
def test_an_auto_run_that_hands_over_an_unapproved_set_says_so_once(mode, accepted, assumed):
    ws = workspace()
    said: list[str] = []
    ctx = SimpleNamespace(mode=mode, assume=lambda question, *rest: said.append(question))
    if accepted:
        answered(
            ws.ctx,
            option_id="accept",
            label="accept",
            text="",
            by="researcher",
            gate_id="ask_user-1",
        )
        approve_handed_set(ws, "ask_user-1")
    assume_handed_set(ctx, ws)  # type: ignore[arg-type]
    assert said == [SET_BY_POLICY] * assumed
    assert not check_selected_set(ws).ok or accepted  # the gap stays: nothing was approved


def test_a_name_that_is_no_target_is_refused_with_the_targets_that_may_be_named():
    from logos_hypothesis import coverage

    ws = workspace()
    found = coverage.problems(ws, [{"target": "walking group x mobility", "reason": "r"}], ["H1"])
    [refusal] = [f for f in found if f.startswith("not_studied names things")]
    assert "walking group x mobility" in refusal
    assert CELL in refusal and "coffee_cups" in refusal  # the targets that may be named
