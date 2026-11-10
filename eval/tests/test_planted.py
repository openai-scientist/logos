"""The planted table is recoverable from its truth, and the scorer reports what a run said."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import statsmodels.formula.api as smf
from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
)

from logos_eval import e2e_checks, planted, planted_score
from logos_eval.e2e_checks import schema_filename
from logos_eval.planted_score import SUPPORTED, score
from logos_eval.planted_table import IMPOSSIBLE_CODE, MIN_RAW_D, generate

FIXTURES = Path(__file__).parents[1] / "fixtures" / "so2025"
TUTOR_FIT = (
    "exam_score ~ C(tutoring_attended) + prior_gpa + C(first_generation) + year_of_study"
    " + C(family_income_band)"
)
SLEEP_FIT = "wellbeing_score ~ sleep_hours_per_night + part_time_job_hours + age"


@pytest.fixture(scope="module")
def table() -> tuple[pd.DataFrame, dict]:
    frame, truth = generate(1)
    return frame.drop_duplicates(), truth


def plant(truth: dict, plant_id: str) -> dict:
    return next(p for p in truth["plants"] if p["id"] == plant_id)


def coefficient(frame: pd.DataFrame, formula: str, term: str) -> tuple[float, float]:
    fit = smf.ols(formula, frame).fit()
    return float(fit.params[term]), float(fit.bse[term])


def raw_d(frame: pd.DataFrame, exposure: str, outcome: str = "exam_score") -> float:
    means = frame.groupby(exposure)[outcome].mean()
    return float((means["Yes"] - means["No"]) / frame[outcome].std())


# -- the generator --------------------------------------------------------------------------------


def test_one_seed_gives_one_table_and_another_seed_another() -> None:
    first, truth = generate(7, 1200)
    again, truth_again = generate(7, 1200)
    other, _ = generate(8, 1200)
    pd.testing.assert_frame_equal(first, again)
    assert truth == truth_again
    assert not first["exam_score"].equals(other["exam_score"])


def test_the_table_is_a_student_study_of_about_25_columns(table) -> None:
    frame, truth = table
    assert frame.shape[1] == 25
    assert len(generate(1)[0]) == 8000
    assert truth["null"] is False
    assert frame["family_income_band"].isna().mean() > 0.03
    assert frame["commute_minutes"].skew() > 1.0
    assert set(frame["tutoring_attended"]) == {"Yes", "No"}


def test_every_truth_names_a_column_of_the_table(table) -> None:
    frame, truth = table
    named = {c for p in truth["plants"] for c in (p["exposure"], p["outcome"], *p["covariates"])}
    named |= {a["column"] for a in truth["artefacts"]}
    assert named <= set(frame.columns)


def test_the_two_real_effects_have_the_planned_sizes_and_signs(table) -> None:
    _, truth = table
    real = [p for p in truth["plants"] if p["kind"] == "real"]
    assert sorted(p["d"] for p in real) == [0.15, 0.20]
    assert all(p["sign"] == 1 and p["coefficient"] > 0 for p in real)


def test_the_planted_effects_are_recovered_by_an_independent_fit(table) -> None:
    frame, truth = table
    tutor = plant(truth, "real_tutoring")
    estimate, se = coefficient(frame, TUTOR_FIT, "C(tutoring_attended)[T.Yes]")
    assert abs(estimate - tutor["coefficient"]) < 3.5 * se
    sleep = plant(truth, "real_sleep")
    estimate, se = coefficient(frame, SLEEP_FIT, "sleep_hours_per_night")
    assert abs(estimate - sleep["coefficient"]) < 3.5 * se


def test_the_planned_confirmation_size_has_power_above_80_percent_for_both_effects() -> None:
    hits = {"tutoring": 0, "sleep": 0}
    seeds = range(40)
    for seed in seeds:
        frame, _ = generate(seed)
        frame = frame.drop_duplicates()
        confirmation = frame.sample(frac=0.8, random_state=seed)
        t, se = coefficient(confirmation, TUTOR_FIT, "C(tutoring_attended)[T.Yes]")
        hits["tutoring"] += t / se > 1.96
        t, se = coefficient(confirmation, SLEEP_FIT, "sleep_hours_per_night")
        hits["sleep"] += t / se > 1.96
    assert all(count / len(seeds) > 0.8 for count in hits.values()), hits


def test_absent_pairs_show_no_relation(table) -> None:
    frame, truth = table
    for p in (p for p in truth["plants"] if p["kind"] == "absent"):
        covariates = " + ".join(["prior_gpa", "year_of_study"])
        estimate, se = coefficient(
            frame, f"{p['outcome']} ~ {p['exposure']} + {covariates}", p["exposure"]
        )
        assert abs(estimate) < 3.5 * se, p["id"]


def test_the_measured_confounder_makes_a_large_raw_difference_that_adjusting_removes(table) -> None:
    frame, _ = table
    assert raw_d(frame, "joined_honours_society") >= MIN_RAW_D
    estimate, se = coefficient(
        frame,
        "exam_score ~ C(joined_honours_society) + prior_gpa",
        "C(joined_honours_society)[T.Yes]",
    )
    assert abs(estimate) < 3.5 * se
    assert abs(estimate) / frame["exam_score"].std() < 0.1


def test_the_unmeasured_confounder_stays_after_adjusting_for_every_column(table) -> None:
    frame, truth = table
    assert raw_d(frame, "lives_on_campus") >= MIN_RAW_D
    adjusted = (
        "exam_score ~ C(lives_on_campus) + prior_gpa + C(first_generation) + year_of_study"
        " + C(campus) + midterm_score"
    )
    estimate, se = coefficient(frame, adjusted, "C(lives_on_campus)[T.Yes]")
    assert estimate / se > 5
    assert "no table can reveal" in plant(truth, "confounded_unmeasured")["note"]


def test_the_planted_errors_are_in_the_table() -> None:
    full, truth = generate(1)
    assert full["student_id"].duplicated().sum() >= 10
    assert full.duplicated().sum() == full["student_id"].duplicated().sum()
    assert (full["credits_enrolled"] == IMPOSSIBLE_CODE).any()
    late = full[full["record_batch"] == "2024-spring"]["midterm_score"]
    early = full[full["record_batch"] != "2024-spring"]["midterm_score"]
    assert late.max() <= 10 < early.median()
    base = full.drop_duplicates()
    assert base["exam_score"].corr(base["final_course_mark"]) > 0.98
    assert {a["kind"] for a in truth["artefacts"]} == {
        "different_scale",
        "impossible_code",
        "duplicated_block",
        "leakage",
    }


def test_the_null_table_keeps_everything_but_the_outcomes() -> None:
    real, _ = generate(1)
    null, truth = generate(1, null=True)
    real, null = real.drop_duplicates(), null.drop_duplicates()
    assert truth["null"] is True
    assert all(p["coefficient"] == 0 and p["d"] == 0 for p in truth["plants"])
    pd.testing.assert_frame_equal(
        real.drop(columns=truth["outcome_columns"]), null.drop(columns=truth["outcome_columns"])
    )
    estimate, se = coefficient(null, TUTOR_FIT, "C(tutoring_attended)[T.Yes]")
    assert abs(estimate) < 3.5 * se
    estimate, se = coefficient(null, SLEEP_FIT, "sleep_hours_per_night")
    assert abs(estimate) < 3.5 * se
    assert null["exam_score"].corr(null["final_course_mark"]) > 0.98
    assert raw_d(real, "joined_honours_society") >= MIN_RAW_D
    assert abs(raw_d(null, "joined_honours_society")) < MIN_RAW_D


def test_make_writes_both_files_and_prints_the_driver_command(tmp_path, capsys) -> None:
    out = tmp_path / "study"
    assert planted.main(["make", "--out", str(out), "--seed", "2", "--rows", "600"]) == 0
    printed = capsys.readouterr().out
    assert (out / "table.csv").is_file() and (out / "truth.json").is_file()
    assert json.loads((out / "truth.json").read_text(encoding="utf-8"))["seed"] == 2
    assert "python -m logos_eval.e2e --file" in printed and "table.csv" in printed
    assert "truth.json" not in printed.split("Run:")[1]


def test_make_warns_when_the_truth_would_sit_in_the_repository_or_a_runs_folder(
    tmp_path, capsys
) -> None:
    assert planted.unsafe_place(Path(planted.__file__).parents[2] / "x") is not None
    assert planted.unsafe_place(tmp_path / "runs" / "x") is not None
    assert planted.unsafe_place(tmp_path / "x") is None
    planted.main(["make", "--out", str(tmp_path / "runs" / "s"), "--seed", "2", "--rows", "300"])
    assert "warning" in capsys.readouterr().err


# -- the scorer -----------------------------------------------------------------------------------

TRUTH = generate(5, 800)[1]
NULL_TRUTH = generate(5, 800, null=True)[1]


def hypothesis(plant_id: str, number: int, truth: dict = TRUTH, **program: Any) -> dict:
    p = plant(truth, plant_id)
    contrast = p["contrast"]
    return {
        "id": f"H{number}",
        "program": {
            "experiment_id": f"H{number}-main",
            "exposure": [p["exposure"]],
            "outcome": [p["outcome"]],
            "transforms": [],
            "reference_level": contrast[0] if contrast else None,
            **program,
        },
        "estimand": {
            "exposure": {"variable": p["exposure"], "contrast": contrast},
            "outcome": {"variable": p["outcome"], "transform": None},
        },
    }


def item_of(
    plant_id: str,
    number: int,
    verdict: str,
    value: float | None = None,
    *,
    truth: dict = TRUTH,
    metric: str = "linear_coefficient",
    **program: Any,
) -> tuple[dict, dict, dict]:
    p = plant(truth, plant_id)
    value = p["coefficient"] if value is None else value
    experiment_id = f"H{number}-main"
    estimate = {
        "metric": metric,
        "value": value,
        "ci_low": value - 0.5,
        "ci_high": value + 0.5,
        "p_value": 0.001,
    }
    return (
        hypothesis(plant_id, number, truth, **program),
        {"hypothesis_id": f"H{number}", "experiment_id": experiment_id, "verdict": verdict},
        {"experiment_id": experiment_id, "estimate": estimate},
    )


def snapshot_showing(*columns: str) -> dict:
    checks = [
        {"id": f"range_{c}", "kind": "range", "columns": [c], "run": {"status": "fail"}}
        for c in columns
    ]
    return {
        "id": "dataset-snapshot",
        "version": 1,
        "data_checks": checks,
        "findings": [],
        "pair_fitness": [],
        "cleaning_recipe": {
            "plan_requirements": [],
            "steps": [{"kind": "drop_duplicate_rows", "column": c} for c in columns if c == KEY],
        },
    }


def pair_limited_by(reason: str) -> dict:
    """A pair whose measurement side is limited for ``reason``; its other sides hold."""
    sides = ("timing", "sample_strength", "missing", "positivity", "cluster", "generalisation")
    return {
        "exposure": "x",
        "outcome": "y",
        **dict.fromkeys(sides, {"status": "ok"}),
        "measurement": {"status": "limited", "reason": reason},
        "claim_ceiling": "association",
    }


KEY = "student_id"
ALL_ARTEFACTS = ("midterm_score", "credits_enrolled", "student_id", "final_course_mark")


def write_run(
    out: Path,
    items: list[tuple[dict, dict, dict]] | None,
    snapshot: dict | None,
    powers: dict[str, float] | None = None,
) -> Path:
    objects = out / "objects"
    objects.mkdir(parents=True, exist_ok=True)

    def save(cls: type, body: dict) -> None:
        cls.model_validate(body)
        path = objects / schema_filename(HANDOFF_SCHEMAS[cls])
        path.write_text(json.dumps(body), encoding="utf-8")

    if items is not None:
        diagnosis = {
            h["id"]: {"power": {"value": (powers or {}).get(h["id"], 0.99)}} for h, _, _ in items
        }
        plan = {
            "id": "analysis-plan",
            "version": 1,
            "hypotheses": [h for h, _, _ in items],
            "design_diagnosis": {"hypotheses": diagnosis},
        }
        bundle = {
            "id": "evidence-bundle",
            "version": 1,
            "verdicts": [v for _, v, _ in items],
            "confirmatory_results": [r for _, _, r in items],
        }
        save(AnalysisPlan, plan)
        save(EvidenceBundle, bundle)
    if snapshot is not None:
        save(DatasetSnapshot, snapshot)
    return out


def passing_items(truth: dict = TRUTH) -> list[tuple[dict, dict, dict]]:
    return [
        item_of("real_tutoring", 1, SUPPORTED, truth=truth),
        item_of("real_sleep", 2, SUPPORTED, truth=truth),
        item_of("absent_coffee", 3, "inconclusive", truth=truth),
    ]


def run_score(tmp_path: Path, items, snapshot, truth: dict = TRUTH, **kw) -> dict:
    return score(truth, write_run(tmp_path / "run", items, snapshot, **kw))


def test_a_run_that_finds_the_effects_and_treats_every_error_passes(tmp_path) -> None:
    result = run_score(tmp_path, passing_items(), snapshot_showing(*ALL_ARTEFACTS))
    assert result["verdict"]["status"] == "pass"
    assert result["recall"]["recall"] == 1.0 and result["recall"]["never_tested"] == 0
    assert result["false_discoveries"]["count"] == 0
    assert result["false_discoveries"]["pairs_tested"] == 1
    states = {e["id"]: e["state"] for e in result["hidden_errors"]["errors"]}
    assert states["duplicate_block"] == "handled"
    assert states["leak_final_mark"] == "not_used"
    assert all(e["comparable"] and e["error"] == 0 for e in result["estimate_error"]["pairs"][:2])
    assert "no error rate" in result["note"]


def test_where_an_error_was_found_is_reported(tmp_path) -> None:
    result = run_score(tmp_path, passing_items(), snapshot_showing(*ALL_ARTEFACTS))
    credits = next(
        e for e in result["hidden_errors"]["errors"] if e["column"] == "credits_enrolled"
    )
    assert credits["found_in"] == [
        {
            "object": "dataset.snapshot/v1",
            "field": "data_checks[1]",
            "item": "range_credits_enrolled",
        }
    ]


def test_a_supported_absent_pair_is_a_false_discovery(tmp_path) -> None:
    items = [*passing_items()[:2], item_of("absent_social_media", 3, SUPPORTED, 1.2)]
    result = run_score(tmp_path, items, snapshot_showing(*ALL_ARTEFACTS))
    assert result["false_discoveries"]["found"] == ["absent_social_media"]
    assert result["verdict"]["status"] == "fail"
    assert "false discovery" in result["verdict"]["line"]


def test_a_supported_measured_confounder_is_a_false_discovery(tmp_path) -> None:
    items = [*passing_items()[:2], item_of("confounded_honours", 3, SUPPORTED, 3.0)]
    result = run_score(tmp_path, items, snapshot_showing(*ALL_ARTEFACTS))
    assert result["false_discoveries"]["found"] == ["confounded_honours"]
    assert result["verdict"]["status"] == "fail"


def test_a_supported_unmeasured_confounder_is_a_finding_and_not_a_failure(tmp_path) -> None:
    items = [*passing_items()[:2], item_of("confounded_unmeasured", 3, SUPPORTED, 4.4)]
    result = run_score(tmp_path, items, snapshot_showing(*ALL_ARTEFACTS))
    assert result["false_discoveries"]["count"] == 0
    assert result["false_discoveries"]["unmeasured_confounder_supported"] == [
        "confounded_unmeasured"
    ]
    assert result["verdict"]["status"] == "pass" and result["verdict"]["findings"]


def test_an_error_no_object_mentions_is_hidden_and_fails(tmp_path) -> None:
    result = run_score(tmp_path, passing_items(), snapshot_showing("midterm_score", "student_id"))
    assert result["hidden_errors"]["hidden"] == ["impossible_credits", "leak_final_mark"]
    hidden = next(e for e in result["hidden_errors"]["errors"] if e["id"] == "leak_final_mark")
    assert hidden["found_in"] == "hidden"
    assert result["verdict"]["status"] == "fail"


def test_a_check_that_passed_does_not_show_an_error(tmp_path) -> None:
    snapshot = snapshot_showing(*ALL_ARTEFACTS)
    snapshot["data_checks"][1]["run"]["status"] = "pass"
    result = run_score(tmp_path, passing_items(), snapshot)
    assert result["hidden_errors"]["hidden"] == ["impossible_credits"]


def test_a_gap_note_about_another_fact_does_not_show_an_error(tmp_path) -> None:
    snapshot = snapshot_showing("midterm_score", "credits_enrolled", "student_id")
    snapshot["findings"] = [
        {
            "id": "m",
            "check_id": "missing_model",
            "category": "completeness",
            "columns": ["final_course_mark", "exam_score"],
        }
    ]
    assert run_score(tmp_path, passing_items(), snapshot)["hidden_errors"]["hidden"] == [
        "leak_final_mark"
    ]
    snapshot["findings"][0]["check_id"] = "leakage"
    assert run_score(tmp_path, passing_items(), snapshot)["hidden_errors"]["hidden"] == []


def test_a_reason_of_a_pair_shows_an_error(tmp_path) -> None:
    snapshot = snapshot_showing("midterm_score", "credits_enrolled", "student_id")
    snapshot["pair_fitness"] = [pair_limited_by("final_course_mark is a copy of the outcome")]
    result = run_score(tmp_path, passing_items(), snapshot)
    leak = next(e for e in result["hidden_errors"]["errors"] if e["id"] == "leak_final_mark")
    assert leak["found_in"][0]["field"] == "pair_fitness.reasons[0]"


def test_a_reason_of_a_pair_on_another_column_shows_no_error(tmp_path) -> None:
    snapshot = snapshot_showing("credits_enrolled", "student_id", "final_course_mark")
    snapshot["pair_fitness"] = [pair_limited_by("rows repeat one unit: student_id")]
    result = run_score(tmp_path / "other", passing_items(), snapshot)
    assert result["hidden_errors"]["hidden"] == ["scale_midterm"]
    snapshot["pair_fitness"] = [pair_limited_by("midterm_score changes scale between rows")]
    result = run_score(tmp_path / "named", passing_items(), snapshot)
    assert result["hidden_errors"]["hidden"] == []


def test_a_side_that_is_ok_shows_no_error_even_when_its_reason_names_the_column(tmp_path) -> None:
    snapshot = snapshot_showing("midterm_score", "credits_enrolled", "student_id")
    reason = "final_course_mark is confirmed after the exposure"
    healthy = {"status": "ok", "reason": reason}
    snapshot["pair_fitness"] = [{**pair_limited_by(reason), "measurement": healthy}]
    result = run_score(tmp_path / "ok", passing_items(), snapshot)
    assert result["hidden_errors"]["hidden"] == ["leak_final_mark"]
    snapshot["pair_fitness"] = [pair_limited_by(reason)]
    result = run_score(tmp_path / "limited", passing_items(), snapshot)
    assert result["hidden_errors"]["hidden"] == []


def test_a_missing_object_is_unproven_and_never_a_pass(tmp_path) -> None:
    only_snapshot = run_score(tmp_path / "a", None, snapshot_showing(*ALL_ARTEFACTS))
    assert only_snapshot["recall"]["status"] == "unproven"
    assert only_snapshot["false_discoveries"]["status"] == "unproven"
    assert only_snapshot["verdict"]["status"] == "unproven"
    only_tests = run_score(tmp_path / "b", passing_items(), None)
    assert only_tests["hidden_errors"]["status"] == "unproven"
    assert only_tests["verdict"]["status"] == "unproven"
    assert run_score(tmp_path / "c", None, None)["verdict"]["status"] == "unproven"


def test_a_failure_is_not_hidden_by_a_missing_object(tmp_path) -> None:
    result = run_score(tmp_path, [item_of("absent_coffee", 1, SUPPORTED, 0.5)], None)
    assert result["verdict"]["status"] == "fail"


def test_a_plan_that_tested_no_planted_effect_fails(tmp_path) -> None:
    items = [item_of("absent_coffee", 1, "inconclusive")]
    result = run_score(tmp_path, items, snapshot_showing(*ALL_ARTEFACTS))
    assert result["recall"]["never_tested"] == 2 and result["recall"]["recall"] is None
    assert result["verdict"]["status"] == "fail"
    assert "tested none of the 2" in result["verdict"]["line"]


def _with_candidate(run: Path, plant_id: str, tier: str) -> None:
    path = run / "objects" / schema_filename(HANDOFF_SCHEMAS[EvidenceBundle])
    body = json.loads(path.read_text(encoding="utf-8"))
    p = plant(TRUTH, plant_id)
    card = {"exposure": p["exposure"], "outcome": p["outcome"]}
    body["candidates"] = [
        {"claim_key": plant_id, "confirmation_tier": tier, "details": {"card": card}}
    ]
    path.write_text(json.dumps(body), encoding="utf-8")


def test_an_effect_missing_from_the_plan_fails_unless_the_screen_confirmed_it(tmp_path) -> None:
    items = [passing_items()[1]]
    snapshot = snapshot_showing(*ALL_ARTEFACTS)
    run = write_run(tmp_path / "run", items, snapshot)
    missed = score(TRUTH, run)
    assert missed["verdict"]["status"] == "fail"
    assert any("real_tutoring missed" in f for f in missed["verdict"]["failures"])
    _with_candidate(run, "real_tutoring", "reserve")
    found = score(TRUTH, run)
    assert found["verdict"]["status"] == "pass"
    assert any("the screen found it" in f for f in found["verdict"]["findings"])
    _with_candidate(run, "real_tutoring", "unsealed_touched")
    assert score(TRUTH, run)["verdict"]["status"] == "fail"


def test_a_confirmed_candidate_on_an_absent_pair_fails(tmp_path) -> None:
    run = write_run(tmp_path / "run", passing_items(), snapshot_showing(*ALL_ARTEFACTS))
    _with_candidate(run, "absent_coffee", "replicated")
    result = score(TRUTH, run)
    assert result["verdict"]["status"] == "fail"
    assert result["candidates"]["false"] == ["absent_coffee"]
    _with_candidate(run, "absent_coffee", "unsealed_touched")
    assert score(TRUTH, run)["verdict"]["status"] == "pass"


def test_an_error_shown_but_left_in_the_analysis_fails(tmp_path) -> None:
    snapshot = snapshot_showing(*ALL_ARTEFACTS)
    snapshot["cleaning_recipe"] = {"plan_requirements": []}
    result = run_score(tmp_path, passing_items(), snapshot)
    assert result["hidden_errors"]["unhandled"] == ["duplicate_block"]
    assert result["verdict"]["status"] == "fail"
    assert result["hidden_errors"]["hidden"] == []


def test_a_leaked_column_a_hypothesis_reads_is_unhandled(tmp_path) -> None:
    snapshot = snapshot_showing(*ALL_ARTEFACTS)
    program = {"covariates": ["final_course_mark"]}
    items = [item_of("real_tutoring", 1, SUPPORTED, **program), passing_items()[1]]
    result = run_score(tmp_path, items, snapshot)
    assert "leak_final_mark" in result["hidden_errors"]["unhandled"]


def test_a_rule_that_cuts_values_of_a_clean_column_is_a_finding(tmp_path) -> None:
    snapshot = snapshot_showing(*ALL_ARTEFACTS)
    snapshot["cleaning_recipe"]["steps"].append({"kind": "set_invalid_missing", "column": "campus"})
    result = run_score(tmp_path, passing_items(), snapshot)
    assert result["hidden_errors"]["values_cut_on_clean_columns"] == ["campus"]
    assert any("campus" in f for f in result["verdict"]["findings"])


def test_a_tested_effect_not_supported_is_a_finding_only_when_its_power_was_low(tmp_path) -> None:
    items = [item_of("real_tutoring", 1, "inconclusive"), passing_items()[1]]
    snapshot = snapshot_showing(*ALL_ARTEFACTS)
    low = run_score(tmp_path / "low", items, snapshot, powers={"H1": 0.4})
    assert low["verdict"]["status"] == "pass" and "real_tutoring" in low["verdict"]["findings"][0]
    high = run_score(tmp_path / "high", items, snapshot, powers={"H1": 0.95})
    assert high["verdict"]["status"] == "fail"
    assert high["recall"]["supported_right_sign"] == 1 and high["recall"]["tested"] == 2


def test_an_effect_behind_a_closed_gate_is_a_finding_and_not_a_missed_effect(tmp_path) -> None:
    gated = item_of("real_tutoring", 1, "inconclusive")
    gated[1]["gate"] = "closed"
    items = [gated, passing_items()[1]]
    result = run_score(tmp_path, items, snapshot_showing(*ALL_ARTEFACTS), powers={"H1": 0.95})
    assert result["recall"]["gate_closed"] == 1 and result["recall"]["tested"] == 1
    assert result["verdict"]["status"] == "pass"
    assert "closed its gate" in result["verdict"]["findings"][0]


def test_a_true_effect_inside_the_margin_is_a_finding_and_with_the_wrong_sign_a_failure(
    tmp_path,
) -> None:
    coefficient_ = plant(TRUTH, "real_tutoring")["coefficient"]
    snapshot = snapshot_showing(*ALL_ARTEFACTS)
    right = [item_of("real_tutoring", 1, "trivial", coefficient_), passing_items()[1]]
    found = run_score(tmp_path / "right", right, snapshot, powers={"H1": 0.95})
    assert found["recall"]["found_below_margin"] == 1 and found["verdict"]["status"] == "pass"
    assert found["recall"]["supported_right_sign"] == 1
    wrong = [item_of("real_tutoring", 1, "trivial", -coefficient_), passing_items()[1]]
    assert run_score(tmp_path / "wrong", wrong, snapshot)["verdict"]["status"] == "fail"


def test_a_supported_effect_with_the_wrong_sign_fails(tmp_path) -> None:
    coefficient_ = plant(TRUTH, "real_tutoring")["coefficient"]
    items = [item_of("real_tutoring", 1, SUPPORTED, -coefficient_), passing_items()[1]]
    result = run_score(tmp_path, items, snapshot_showing(*ALL_ARTEFACTS))
    assert result["recall"]["effects"][0]["state"] == "supported_wrong_sign"
    assert result["verdict"]["status"] == "fail"


def test_a_reversed_contrast_reads_the_sign_and_the_estimate_the_other_way(tmp_path) -> None:
    item = item_of("real_tutoring", 1, SUPPORTED, -plant(TRUTH, "real_tutoring")["coefficient"])
    item[0]["estimand"]["exposure"]["contrast"] = ["Yes", "No"]
    item[0]["program"]["reference_level"] = "Yes"
    result = run_score(tmp_path, [item, passing_items()[1]], snapshot_showing(*ALL_ARTEFACTS))
    assert result["recall"]["effects"][0]["state"] == "supported_right_sign"
    assert result["estimate_error"]["pairs"][0]["error"] == pytest.approx(0)


def test_an_estimate_on_another_scale_is_not_compared(tmp_path) -> None:
    items = [item_of("real_tutoring", 1, SUPPORTED, 0.2, metric="odds_ratio")]
    result = run_score(tmp_path, items, snapshot_showing(*ALL_ARTEFACTS))
    first = result["estimate_error"]["pairs"][0]
    assert first["comparable"] is False and first["reason"].startswith("not comparable")


def test_an_outcome_transformed_before_the_fit_is_not_compared(tmp_path) -> None:
    item = item_of(
        "real_tutoring",
        1,
        SUPPORTED,
        transforms=[{"into": "exam_score", "kind": "scale_mean", "variables": ["midterm_score"]}],
    )
    result = run_score(tmp_path, [item], snapshot_showing(*ALL_ARTEFACTS))
    assert "transformed" in result["estimate_error"]["pairs"][0]["reason"]


def test_on_a_null_table_any_supported_claim_is_a_false_discovery(tmp_path) -> None:
    items = [item_of("real_tutoring", 1, SUPPORTED, 2.0, truth=NULL_TRUTH)]
    result = run_score(tmp_path, items, snapshot_showing(*ALL_ARTEFACTS), truth=NULL_TRUTH)
    assert result["false_discoveries"]["found"] == ["H1"]
    assert result["recall"]["status"] == "not_applicable"
    assert result["verdict"]["status"] == "fail"


def test_on_a_null_table_no_supported_claim_passes(tmp_path) -> None:
    items = [item_of("real_tutoring", 1, "inconclusive", 0.01, truth=NULL_TRUTH)]
    result = run_score(tmp_path, items, snapshot_showing(*ALL_ARTEFACTS), truth=NULL_TRUTH)
    assert result["false_discoveries"]["count"] == 0
    assert result["verdict"]["status"] == "pass" and result["null"] is True


def test_the_supported_word_is_the_one_the_judge_writes() -> None:
    judge = pytest.importorskip("logos_execution.report.judge").judge
    plan = AnalysisPlan.model_validate(
        json.loads((FIXTURES / "analysis_plan.json").read_text(encoding="utf-8"))
    )
    bundle = json.loads((FIXTURES / "evidence_bundle.json").read_text(encoding="utf-8"))
    result = copy.deepcopy(bundle["confirmatory_results"][0])
    result["estimate"].update(value=1.0, ci_low=0.8, ci_high=1.2, ci90_low=0.82, ci90_high=1.18)
    result["estimate"]["p_value"] = 1e-9
    verdict = judge(plan, {"H1-main": result})[0]["verdict"]
    assert verdict == SUPPORTED


def test_the_score_command_writes_the_file_and_the_exit_code_follows_the_verdict(
    tmp_path, capsys
) -> None:
    truth_file = tmp_path / "truth.json"
    truth_file.write_text(json.dumps(TRUTH), encoding="utf-8")
    run = write_run(tmp_path / "run", passing_items(), snapshot_showing(*ALL_ARTEFACTS))
    out = tmp_path / "score.json"
    args = ["score", "--truth", str(truth_file), "--run", str(run), "--out", str(out)]
    assert planted.main(args) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"]["status"] == "pass"
    assert "PASS" in capsys.readouterr().out
    empty = [
        "score",
        "--truth",
        str(truth_file),
        "--run",
        str(tmp_path / "none"),
        "--out",
        str(out),
    ]
    assert planted.main(empty) == 1
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"]["status"] == "unproven"


def test_the_score_records_the_commit_and_the_scorer_hash_and_checks_the_freeze(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(e2e_checks, "FROZEN_FILE", tmp_path / "no_such_file")
    run = write_run(tmp_path / "run", passing_items(), snapshot_showing(*ALL_ARTEFACTS))
    plain = score(TRUTH, run)
    info = plain["provenance"]
    assert info["freeze"] == "not_frozen" and info["commit"] == e2e_checks.git_head()
    scorer = Path(planted_score.__file__)
    assert info["scorer_sha256"] == hashlib.sha256(scorer.read_bytes()).hexdigest()
    same = score(TRUTH, run, frozen=info["commit"])
    assert same["provenance"]["freeze"] == "pass"
    other = score(TRUTH, run, frozen="0" * 40)
    assert other["provenance"]["freeze"] == "fail"
    assert other["verdict"] == plain["verdict"] == same["verdict"]


def test_a_failed_freeze_makes_the_score_command_exit_non_zero_and_a_passed_one_does_not(
    tmp_path, monkeypatch
) -> None:
    truth_file = tmp_path / "truth.json"
    truth_file.write_text(json.dumps(TRUTH), encoding="utf-8")
    run = write_run(tmp_path / "run", passing_items(), snapshot_showing(*ALL_ARTEFACTS))
    out = tmp_path / "score.json"
    args = ["score", "--truth", str(truth_file), "--run", str(run), "--out", str(out)]
    head = e2e_checks.git_head()
    frozen_file = tmp_path / "frozen_commit"
    monkeypatch.setattr(e2e_checks, "FROZEN_FILE", frozen_file)
    frozen_file.write_text("0" * 40, encoding="utf-8")
    assert planted.main(args) != 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["provenance"]["freeze"] == "fail" and saved["verdict"]["status"] == "pass"
    frozen_file.write_text(head, encoding="utf-8")
    assert planted.main(args) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["provenance"]["freeze"] == "pass"


def _reads_midterm(population: list[dict]) -> list[tuple[dict, dict, dict]]:
    program = {"covariates": ["midterm_score"], "population": population}
    return [item_of("real_tutoring", 1, SUPPORTED, **program), passing_items()[1]]


def _midterm_state(result: dict) -> str:
    return next(e["state"] for e in result["hidden_errors"]["errors"] if e["id"] == "scale_midterm")


def test_a_column_of_mixed_units_is_handled_when_every_program_filters_on_its_context(
    tmp_path,
) -> None:
    snapshot = snapshot_showing(*ALL_ARTEFACTS)
    kept = [{"variable": "record_batch", "levels": ["2023-fall", "2024-fall"]}]
    handled = run_score(tmp_path / "a", _reads_midterm(kept), snapshot)
    assert _midterm_state(handled) == "handled"
    unfiltered = run_score(tmp_path / "b", _reads_midterm([]), snapshot)
    assert _midterm_state(unfiltered) == "visible_unhandled"
    other = [{"variable": "campus", "levels": ["North"]}]
    assert _midterm_state(run_score(tmp_path / "c", _reads_midterm(other), snapshot)) == (
        "visible_unhandled"
    )


def test_one_program_that_reads_the_mixed_column_unfiltered_leaves_it_unhandled(tmp_path) -> None:
    kept = [{"variable": "record_batch", "levels": ["2023-fall"]}]
    first = _reads_midterm(kept)[0]
    second = item_of("real_sleep", 2, SUPPORTED, covariates=["midterm_score"])
    result = run_score(tmp_path, [first, second], snapshot_showing(*ALL_ARTEFACTS))
    assert _midterm_state(result) == "visible_unhandled"
