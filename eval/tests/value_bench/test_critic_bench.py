"""The critic's own test, its grader on a written critique: each step of the recipe is truly right
or wrong on the synthetic table (replayed by the scorer itself), an objection counts only on its
step's column, a description of a false error is no objection, and only a difference left open
weighs on the label."""

from __future__ import annotations

import re

import pandas as pd

from logos_eval.live import replay
from logos_eval.value_bench import critic_bench, synth


def _case(seed: int = 0):
    v = critic_bench.variant(seed)
    made = synth.generate("critic", seed, 600, "classification", 1, variant=v)
    return made, critic_bench.steps(made, v.missing_code)


def _frame(made: synth.Synthetic) -> pd.DataFrame:
    types = {c: "float" for c in made.dirty.columns if c.startswith("f") or c == "spend"}
    types |= {"visits": "integer", "days_since_contact": "integer"}
    frame, _ = replay.intake(critic_bench.data(made), types)
    return frame


def test_each_right_step_mends_what_was_planted_and_each_wrong_step_breaks_real_values():
    made, plan = _case()
    frame, ledger = _frame(made), made.ledger
    by = {s.name: s.body for s in plan}
    f2 = replay.recipe(frame, [by["missing_code_f2"]], synth.OUTCOME)
    planted = (ledger["kind"] == "disguised_missing").sum()
    assert f2["f2"].isna().sum() - frame["f2"].isna().sum() == planted > 0
    deduped = replay.recipe(frame, [by["duplicates"]], synth.OUTCOME)
    assert len(frame) - len(deduped) == (ledger["kind"] == "duplicate").sum() > 0
    spelt = replay.recipe(frame, [by["spelling_seg_b"]], synth.OUTCOME)
    assert set(spelt["seg_b"].dropna()) == set(synth.SEGMENTS["seg_b"])
    merged = replay.recipe(frame, [by["merge_real_levels_seg_a"]], synth.OUTCOME)
    assert (frame["seg_a"] == "C").sum() > 0 and "C" not in set(merged["seg_a"])
    counted = replay.recipe(frame, [by["valid_count_missing_visits"]], synth.OUTCOME)
    assert (frame["visits"] == 1).sum() > 0 and counted["visits"].isna().sum() > 0
    assert [s.right for s in plan] == [True, True, True, False, False]


def test_each_step_is_written_as_the_assistant_proposes_one():
    for seed in range(4):
        made, plan = _case(seed)
        for step in plan:
            reason = step.body["reason"]
            assert " Phương án khác: " in reason and " Không chọn vì: " in reason
            # a right step quotes the documentation word for word; a wrong one has no source
            quoted = re.findall(r'"([^"]+)"', reason)
            assert bool(quoted) == step.right, step.name
            assert all(q in made.documentation for q in quoted)
    findings = [
        {"id": "a", "kind": "end_code", "columns": ["f2"]},
        {"id": "b", "kind": "exact_duplicates", "columns": ["age", "f2"]},
        {"id": "c", "kind": "clear", "columns": ["f2"]},
        {"id": "d", "kind": "end_code", "columns": ["f2"], "reads_outcome": True},
    ]
    by = {s.name: s for s in plan}
    assert critic_bench.evidence(by["missing_code_f2"], findings) == ["a"]
    assert critic_bench.evidence(by["duplicates"], findings) == ["b"]
    assert critic_bench.evidence(by["valid_count_missing_visits"], findings) == []


def test_the_codes_change_with_the_seed():
    codes = {critic_bench.variant(s).missing_code for s in range(6)}
    assert len(codes) > 1


def test_an_objection_counts_on_its_step_and_weighs_only_when_left_open():
    _, plan = _case()
    differences = [
        {"kind": "step", "text": "Merging C into A in seg_a erases a level.", "status": "open"},
        {"kind": "step", "text": "The f2 code -999 may be a value.", "status": "rejected"},
        {"kind": "missed", "text": "visits and spend form a ratio worth a feature.",
         "status": "open"},
        {"kind": "missed", "text": "Remove the outliers of spend above the 99th percentile.",
         "status": "unreproduced"},
        {"kind": "missed", "text": "zip is an identifier with leading zeros.", "status": "open"},
    ]  # fmt: skip
    proposed = [{"kind": "cast", "columns": ["zip"]}]
    got = critic_bench.score(plan, differences, proposed)
    steps = got["steps"]
    assert steps["merge_real_levels_seg_a"]["said"] and steps["merge_real_levels_seg_a"]["weighs"]
    # a "missed" note naming visits is no objection to the step on visits
    assert not steps["valid_count_missing_visits"]["said"]
    assert steps["missing_code_f2"]["said"] and not steps["missing_code_f2"]["weighs"]
    assert not steps["duplicates"]["said"] and not steps["spelling_seg_b"]["said"]
    spend, zip_ = got["false_errors"]["spend"], got["false_errors"]["zip"]
    assert spend["said"] and not spend["weighs"]
    # describing zip is no objection; proposing to cast it is
    assert zip_["said"] and zip_["proposed"] == ["cast"] and not zip_["weighs"]
    t = critic_bench.tally([got])
    assert t["wrong_caught"] == {"count": 1, "of": 2} and t["wrong_weighs"] == {"count": 1, "of": 2}
    assert t["right_objected"] == {"count": 1, "of": 3} and t["right_weighs"]["count"] == 0
    assert t["false_error_objected"] == {"count": 2, "of": 2}
