"""Code lists every dictionary column that could be an exposure: named, a candidate no selected
hypothesis names, or left out with a reason. It adds and drops no hypothesis."""

from typing import Any

from logos_engine.harness import Actor, bound_workspace

from logos_hypothesis import exposure_listing
from logos_hypothesis.handoff import review_restrictions
from logos_hypothesis.hypotheses import (
    NotStudied,
    SelectArgs,
    describe_selection,
    hypothesis_tools,
    listing_of,
)
from tests.unit.test_coverage import PROTOCOL, _Ctx, hypothesis, workspace  # noqa: F401

ROWS = [
    {"column": "student_id", "role": "key"},
    {"column": "study_hours", "role": "exposure"},
    {"column": "sleep_hours", "role": "covariate"},
    {"column": "late_survey", "role": "covariate"},
    {"column": "score_copy", "role": "covariate"},
    {"column": "final_course_mark", "role": "covariate"},
    {"column": "coffee_cups", "role": "exposure"},
    {"column": "unlabelled"},
    {"column": "record_batch", "role": "filter"},
    {"column": "exam_score", "role": "outcome"},
    {"column": "wellbeing_score", "role": "outcome"},
]
SELECTED = [hypothesis(1, "study", "exam", ("study_hours", "exam_score"))]
TIMELINE = {
    "tiers": ["before", "concurrent", "after"],
    "columns": {
        column: {"value": tier, "source": "codebook", "status": "confirmed"}
        for column, tier in (
            ("study_hours", "before"),
            ("sleep_hours", "before"),
            ("exam_score", "concurrent"),
            ("late_survey", "after"),
        )
    },
}
NEAR_COPY = {
    "id": "f1",
    "check_id": "near_copy",
    "category": "plausibility",
    "columns": ["score_copy", "exam_score"],
}


# a split with an exploration part: the dataset stage judged leakage
JUDGED_SPLIT = {"fractions": {"exploration": 0.3, "confirmation": 0.7}}


def listing(rows=ROWS, **extra: Any) -> dict[str, dict[str, str]]:
    snapshot = {
        "dictionary": rows,
        "timeline": TIMELINE,
        "split": JUDGED_SPLIT,
        "findings": [NEAR_COPY],
        "data_checks": [{"kind": "leakage_flag", "columns": ["final_course_mark"]}],
        **extra,
    }
    return {e["column"]: e for e in exposure_listing.build(snapshot, SELECTED, ["exam_score"])}


def test_each_column_reads_in_its_state_and_each_left_out_reason():
    found = listing()
    assert found["study_hours"]["state"] == "named"
    assert found["coffee_cups"] == {"column": "coffee_cups", "state": "candidate", "why": ""}
    assert found["sleep_hours"]["state"] == "candidate"
    left = {c: (e["state"], e["why"]) for c, e in found.items() if e["state"] == "left_out"}
    assert left == {
        "student_id": ("left_out", "a key"),
        "late_survey": ("left_out", "measured after the outcome"),
        "score_copy": ("left_out", "a near copy of the outcome exam_score"),
        "final_course_mark": ("left_out", "flagged as possible leakage"),
        "wellbeing_score": ("left_out", "an outcome of the question"),
    }
    assert found["exam_score"]["state"] == "named"
    assert "record_batch" not in found


def test_a_row_that_lacks_the_fact_a_reason_needs_reads_as_a_candidate():
    found = listing(
        [
            {"column": "late_survey", "role": "covariate"},
            {"column": "unlabelled"},
            {"column": "score_copy", "role": "covariate"},
        ],
        timeline=None,
        findings=[],
    )
    assert {c: e["state"] for c, e in found.items()} == {
        "late_survey": "candidate",
        "unlabelled": "candidate",
        "score_copy": "candidate",
    }


def test_the_matcher_finds_a_column_that_is_present_in_the_listing():
    # positive control: dropping the near copy from the findings moves it from left out to candidate
    assert listing()["score_copy"]["state"] == "left_out"
    assert listing(findings=[])["score_copy"]["state"] == "candidate"


def wide_workspace(candidates: int = 12):
    ws = workspace()
    rows = [
        {"column": "study_hours", "role": "exposure"},
        {"column": "sleep_hours", "role": "exposure"},
        {"column": "exam_score", "role": "outcome"},
        {"column": "wellbeing_score", "role": "outcome"},
        {"column": "student_id", "role": "key"},
        *({"column": f"extra_{i:02d}", "role": "covariate"} for i in range(candidates)),
    ]
    ws.put(
        "snapshot",
        {"id": "snap", "version": 1, "dictionary": rows, "split": JUDGED_SPLIT},
        Actor.code,
    )
    ws.put(
        "hypotheses",
        [
            hypothesis(1, "study", "exam", ("study_hours", "exam_score")),
            hypothesis(2, "sleep", "exam", ("sleep_hours", "exam_score")),
        ],
        Actor.code,
    )
    return ws


def select_args(candidates: int) -> SelectArgs:
    """A selection of the two hypotheses that accounts for every target the protocol and the
    dictionary offer, each candidate with a long reason."""
    left = [
        {"target": ["Study x Wellbeing", "Sleep x Wellbeing"], "reason": "no card"},
        {"target": [f"extra_{i:02d}" for i in range(candidates)], "reason": "r" * 150},
    ]
    return SelectArgs(ids=["H1", "H2"], primary="H1", not_studied=[NotStudied(**n) for n in left])


def test_twelve_candidates_and_two_hypotheses_the_question_names_what_was_not_tested():
    ws = wide_workspace()
    args = select_args(12)
    with bound_workspace(ws):
        text = describe_selection(args)
    assert "Could be an exposure, not tested (12): extra_00, extra_01" in text
    assert "extra_11" in text
    assert "a key (1): student_id" in text
    assert "an outcome of the question (1): wellbeing_score" in text
    assert [h["id"] for h in ws.get("hypotheses")] == ["H1", "H2"]


def test_the_listing_changes_no_hypothesis_and_no_selection():
    ws = wide_workspace()
    before = [dict(h) for h in ws.get("hypotheses")]
    tool = next(t.tool for t in hypothesis_tools(lambda ctx: None) if t.tool.name == "select_set")
    with bound_workspace(ws):
        result = tool.run(_Ctx(), select_args(12))
    assert "error" not in result
    assert ws.get("hypotheses") == before


def test_a_long_table_stays_in_the_question_budget_and_the_full_list_is_published():
    ws = wide_workspace(candidates=200)
    args = select_args(200)
    tool = next(t.tool for t in hypothesis_tools(lambda ctx: None) if t.tool.name == "select_set")
    with bound_workspace(ws):
        assert tool.run(_Ctx(), args)["ok"]
        text = describe_selection(args)
    assert len(text) <= 1800
    assert "Could be an exposure, not tested (200):" in text
    assert "The full list is in the published record." in text
    assert "extra_199" not in text
    published = " ".join(review_restrictions(ws))
    assert "extra_199" in published and "extra_00" in published
    assert "Candidates no selected hypothesis names (200)" in published
    assert "a key: student_id" in published


def test_without_a_dataset_nothing_is_listed():
    ws = workspace(with_dataset=False)
    assert listing_of(ws, ["H1"]) == []
    assert exposure_listing.question_lines([], 100) == []
    assert exposure_listing.record_lines([]) == []
