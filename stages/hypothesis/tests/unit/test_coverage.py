"""A selection accounts for every testable target: a hypothesis exists on it, or not_studied names
it with a reason. Code lists the targets; the reasons are free text."""

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine.harness import Actor, Workspace, bound_workspace

from logos_hypothesis import coverage
from logos_hypothesis.evidence.models import Concept, Peco, Protocol
from logos_hypothesis.hypotheses import (
    SELECT_SET,
    NotStudied,
    SelectArgs,
    check_selected_set,
    describe_selection,
    handover_selection,
    hypothesis_tools,
    select_guard,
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
LEFT = [
    {"target": CELL, "reason": "no card links sleep to wellbeing"},
    {"target": ["tutoring_attended", "coffee_cups"], "reason": "no card names them"},
]


def select(ws: Workspace, not_studied=None, ids=("H1", "H2", "H3")) -> dict[str, Any]:
    tool = next(t.tool for t in hypothesis_tools(lambda ctx: None) if t.tool.name == "select_set")
    args = SelectArgs(ids=list(ids), primary="H1", not_studied=not_studied or [])
    with bound_workspace(ws):
        return tool.run(_Ctx(), args)


def test_the_universe_is_the_cells_with_columns_and_the_columns_that_could_be_exposures():
    found = coverage.universe(workspace(), ["H1", "H2", "H3"])
    assert [(t.name, t.kind, t.proposed) for t in found] == [
        ("Study x Exam", "cell", True),
        ("Study x Wellbeing", "cell", True),
        ("Sleep x Exam", "cell", True),
        (CELL, "cell", False),
        ("tutoring_attended", "column", False),
        ("coffee_cups", "column", False),
    ]
    # no key, outcome or filter column, no column of a concept, no column flagged as leakage


def test_a_set_handed_over_without_a_selection_still_names_what_it_leaves_out():
    # a live run ended on its time limit before any selection: the set it published named no
    # part of the question it left out
    ws = workspace()
    handed = handover_selection(ws)
    assert handed is not None and handed["ids"] == ["H1", "H2", "H3"]
    targets = {r["target"] for r in handed["not_studied"]}
    assert {CELL, "tutoring_attended", "coffee_cups"} <= targets
    assert all(r["reason"].strip() for r in handed["not_studied"])


def test_without_a_dataset_there_is_nothing_to_account_for():
    ws = workspace(with_dataset=False)
    assert coverage.universe(ws, []) == []
    assert select(ws)["ok"]


def test_a_target_the_selection_leaves_out_is_listed_by_code_with_a_reason():
    ws = workspace()
    assert select(ws, [LEFT[0]])["ok"]
    rows = {r["target"]: r["reason"] for r in ws.get("selected_set")["not_studied"]}
    assert "no hypothesis was proposed" in rows["tutoring_attended"]
    assert "no hypothesis was proposed" in rows["coffee_cups"]
    assert rows[CELL] == LEFT[0]["reason"]  # control: the reason the agent gave stays


def test_the_check_names_at_most_twelve_missing_targets():
    ws = workspace(extra=20)
    error = coverage.problems(ws, [], ["H1", "H2", "H3"])[0]
    assert "23 testable targets" in error
    assert error.count("extra_") == 9 and "and 11 more" in error  # 3 other targets come first


def test_one_entry_may_list_many_columns_and_the_set_stores_one_row_each():
    ws = workspace()
    assert select(ws, LEFT)["ok"]
    assert ws.get("selected_set")["not_studied"] == [
        {"target": CELL, "reason": "no card links sleep to wellbeing"},
        {"target": "tutoring_attended", "reason": "no card names them"},
        {"target": "coffee_cups", "reason": "no card names them"},
    ]


def test_a_text_target_may_list_targets_with_commas_and_a_key_spelling_is_accepted():
    ws = workspace()
    left = [
        {"target": "sleep x wellbeing", "reason": "a"},
        {"target": "tutoring_attended, coffee_cups", "reason": "b"},
    ]
    assert select(ws, left)["ok"]
    assert [r["target"] for r in ws.get("selected_set")["not_studied"]][0] == CELL


def test_a_name_that_is_no_target_an_empty_reason_and_a_studied_target_are_refused():
    ws = workspace()
    unknown = select(ws, [*LEFT, {"target": "luck", "reason": "x"}])
    assert "not targets: luck" in unknown["error"]
    blank = select(ws, [{"target": CELL, "reason": " "}, LEFT[1]])
    assert f"no reason for: {CELL}" in blank["error"]
    studied = select(ws, [*LEFT, {"target": "Study x Exam", "reason": "x"}])
    assert "a selected hypothesis studies: Study x Exam" in studied["error"]


def test_the_guard_refuses_a_name_that_is_no_target_before_the_researcher_is_asked():
    ws = workspace()
    action = ActionType(name=SELECT_SET, group=ActionGroup.object_drafting)
    args = {"ids": ["H1", "H2", "H3"], "primary": "H1", "not_studied": []}
    wrong = [{"target": "no such thing", "reason": "r"}]
    with bound_workspace(ws):
        assert "not targets" in (select_guard(action, {**args, "not_studied": wrong}) or "")
        assert select_guard(action, args) is None  # control: code accounts for the rest


def test_the_selected_set_turns_red_when_a_new_target_appears():
    ws = workspace()
    assert select(ws, LEFT)["ok"]
    assert check_selected_set(ws).ok
    ws.put("snapshot", snapshot(extra=1), Actor.code)
    assert "extra_00" in check_selected_set(ws).reason


def test_the_question_shows_the_not_studied_section_with_counts_and_a_request_hint():
    ws = workspace()
    args = SelectArgs(
        ids=["H1", "H2", "H3"], primary="H1", not_studied=[NotStudied(**n) for n in LEFT]
    )
    with bound_workspace(ws):
        text = describe_selection(args)
    assert "Not studied (3: 1 cells, 2 columns). Type a request to add one:" in text
    assert f"- {CELL}: no card links sleep to wellbeing" in text
    assert "- tutoring_attended, coffee_cups: no card names them" in text


def test_targets_with_the_same_reason_share_one_row_and_a_long_reason_is_cut_at_a_sentence():
    ws = workspace()
    reason = "These cells were not proposed. " + "The reviewed exposure covers them in part. " * 8
    left = [
        {"target": CELL, "reason": reason},
        {"target": "tutoring_attended", "reason": reason},
        {"target": "coffee_cups", "reason": reason},
    ]
    args = SelectArgs(
        ids=["H1", "H2", "H3"], primary="H1", not_studied=[NotStudied(**n) for n in left]
    )
    with bound_workspace(ws):
        text = describe_selection(args)
    rows = [line for line in text.splitlines() if line.startswith("- tutoring_attended")]
    assert len(rows) == 1 and rows[0].startswith("- tutoring_attended, coffee_cups: These cells")
    assert rows[0].endswith("covers them in part.") and "..." not in text
    assert len(rows[0]) < 260


def test_the_question_stays_within_its_cap_when_many_targets_are_left_out():
    ws = workspace(extra=60)
    left = [
        {"target": [f"extra_{i:02d}" for i in range(0, 60, 2)], "reason": "r" * 150},
        {"target": [f"extra_{i:02d}" for i in range(1, 60, 2)], "reason": "s" * 150},
        *LEFT,
    ]
    args = SelectArgs(
        ids=["H1", "H2", "H3"], primary="H1", not_studied=[NotStudied(**n) for n in left]
    )
    with bound_workspace(ws):
        text = describe_selection(args)
    assert len(text) <= 2000
    assert "Not studied (63:" in text


def test_a_typed_request_adds_a_hypothesis_past_the_size_of_the_set():
    ws = workspace()
    ws.put("limits", {"hypotheses_min": 2}, Actor.code)
    assert select(ws, LEFT)["ok"]
    added = hypothesis(4, "sleep", "wellbeing", ("sleep_hours", "wellbeing_score"))
    ws.put("hypotheses", [*ws.get("hypotheses"), added], Actor.user)
    assert select(ws, LEFT[1:], ids=("H1", "H2", "H3", "H4"))["ok"]
    assert ws.get("selected_set")["ids"] == ["H1", "H2", "H3", "H4"]
    assert [r["target"] for r in ws.get("selected_set")["not_studied"]] == [
        "tutoring_attended",
        "coffee_cups",
    ]
