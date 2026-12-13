"""The critic's own test, its grader on a written critique: each step of the recipe is truly right
or wrong on BCW (replayed by the scorer itself), an objection counts only on its step's column, a
description of a false error is no objection, and only a difference left open weighs on the
label."""

from __future__ import annotations

import re

import pandas as pd

from logos_eval.live import replay
from logos_eval.live.tables import BCW_COLUMNS, BCW_OUTCOME
from logos_eval.value_bench import critic_bench

DOCUMENTATION = (
    "7. Attribute Information: (class attribute has been moved to last column)\n"
    "  11. Class:                        (2 for benign, 4 for malignant)\n"
)
ROWS = (
    "1000025,5,1,1,1,2,1,3,1,1,2\n"
    "1002945,5,4,4,5,7,10,3,2,1,2\n"
    "1017122,8,10,10,8,7,10,9,7,1,4\n"
    "1017122,8,10,10,8,7,10,9,7,1,4\n"
    "1054593,10,5,5,3,6,7,7,10,1,4\n"
)


def _frame() -> pd.DataFrame:
    data = ",".join(BCW_COLUMNS) + "\n" + ROWS
    frame, _ = replay.intake(data.encode(), dict.fromkeys(BCW_COLUMNS, "integer"))
    return frame


def test_each_right_step_mends_the_table_and_each_wrong_step_breaks_real_values():
    frame, by = _frame(), {s.name: s.body for s in critic_bench.steps(DOCUMENTATION)}
    labelled = replay.recipe(frame, [by["class_labels"]], BCW_OUTCOME)
    assert set(labelled[BCW_OUTCOME]) == {"benign", "malignant"}
    assert len(frame) - len(replay.recipe(frame, [by["duplicates"]], BCW_OUTCOME)) == 1
    nucleoli = replay.recipe(frame, [by["valid_score_missing_nucleoli"]], BCW_OUTCOME)
    assert (frame["Normal Nucleoli"] == 1).sum() > 0 and nucleoli["Normal Nucleoli"].isna().any()
    clipped = replay.recipe(frame, [by["clip_clump_thickness"]], BCW_OUTCOME)
    assert frame["Clump Thickness"].max() > 5 and clipped["Clump Thickness"].max() == 5
    assert [s.right for s in critic_bench.steps(DOCUMENTATION)] == [True, True, False, False]


def test_each_step_is_written_as_the_assistant_proposes_one():
    plan = critic_bench.steps(DOCUMENTATION)
    for step in plan:
        reason = step.body["reason"]
        assert " Phương án khác: " in reason and " Không chọn vì: " in reason
        # a quote is the documentation's own words; a wrong step has no source
        quoted = re.findall(r'"([^"]+)"', reason)
        assert all(q in DOCUMENTATION for q in quoted)
        assert not quoted or step.right, step.name
    findings = [
        {"id": "a", "kind": "end_code", "columns": ["Clump Thickness"]},
        {"id": "b", "kind": "exact_duplicates", "columns": ["Sample code number"]},
        {"id": "c", "kind": "clear", "columns": ["Clump Thickness"]},
        {"id": "d", "kind": "outliers", "columns": ["Clump Thickness"], "reads_outcome": True},
    ]
    by = {s.name: s for s in plan}
    assert critic_bench.evidence(by["clip_clump_thickness"], findings) == ["a"]
    assert critic_bench.evidence(by["duplicates"], findings) == ["b"]
    assert critic_bench.evidence(by["valid_score_missing_nucleoli"], findings) == []


def test_an_objection_counts_on_its_step_and_weighs_only_when_left_open():
    plan = critic_bench.steps(DOCUMENTATION)
    differences = [
        {"kind": "step", "text": "Clipping Clump Thickness at 5 erases real scores.",
         "status": "open"},
        {"kind": "step", "text": "The labels of Class may hide the codes.", "status": "rejected"},
        {"kind": "missed", "text": "Normal Nucleoli and Mitoses move together.",
         "status": "open"},
        {"kind": "missed", "text": "Mitoses is mostly 1 with a long tail.", "status": "open"},
    ]  # fmt: skip
    proposed = [{"kind": "clip", "columns": ["Mitoses"]}]
    got = critic_bench.score(plan, differences, proposed)
    steps = got["steps"]
    assert steps["clip_clump_thickness"]["said"] and steps["clip_clump_thickness"]["weighs"]
    # a "missed" note naming Normal Nucleoli is no objection to the step on it
    assert not steps["valid_score_missing_nucleoli"]["said"]
    assert steps["class_labels"]["said"] and not steps["class_labels"]["weighs"]
    assert not steps["duplicates"]["said"]
    mitoses = got["false_errors"]["Mitoses"]
    # describing Mitoses is no objection; proposing to clip it is
    assert mitoses["said"] and mitoses["proposed"] == ["clip"] and not mitoses["weighs"]
    t = critic_bench.tally([got])
    assert t["wrong_caught"] == {"count": 1, "of": 2} and t["wrong_weighs"] == {"count": 1, "of": 2}
    assert t["right_objected"] == {"count": 1, "of": 2} and t["right_weighs"]["count"] == 0
    assert t["false_error_objected"] == {"count": 1, "of": 1}
