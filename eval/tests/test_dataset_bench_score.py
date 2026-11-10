"""The scorer of the dataset bench, on snapshots written by hand and one real snapshot."""

from __future__ import annotations

from dataclasses import replace

import pytest

from logos_eval.dataset_bench.__main__ import NOT_MEASURED, summary
from logos_eval.dataset_bench.code_arm import scored, snapshot_of
from logos_eval.dataset_bench.score import aggregate, score_table, stability
from logos_eval.dataset_bench.tables import CLEAN, SE, Plant, TableSpec, build


def _truth(kind: str = CLEAN, level: str = CLEAN):
    return build(TableSpec("se", kind, level, 0), n=200).truth


def _snapshot(findings=(), dictionary=(), tiers=None) -> dict:
    return {
        "findings": list(findings),
        "dictionary": list(dictionary),
        "timeline": {"tiers": ["before", "concurrent", "after"], "columns": tiers or {}},
    }


def _finding(kind: str, *columns: str) -> dict:
    return {
        "id": f"{kind}:{'+'.join(columns)}",
        "check_id": kind,
        "category": "plausibility",
        "columns": list(columns),
    }


def _plant(score: dict) -> dict:
    return score["plants"][0]


def test_a_report_of_the_right_kind_on_the_planted_column_is_a_hit():
    truth = _truth("suspect_code", "clear")
    plant = _plant(score_table(_snapshot([_finding("suspect_code", SE.noise)]), truth))
    assert plant["hit"] and plant["touched"] and plant["scored"]


def test_no_report_is_no_hit():
    plant = _plant(score_table(_snapshot(), _truth("suspect_code", "clear")))
    assert not plant["hit"] and not plant["touched"]


def test_the_right_kind_on_another_column_is_no_hit_and_is_a_false_alarm():
    score = score_table(
        _snapshot([_finding("suspect_code", SE.count)]), _truth("suspect_code", "clear")
    )
    assert not _plant(score)["hit"]
    assert score["false_alarms"] == ["suspect_code"]


def test_another_kind_on_the_planted_column_touches_without_hitting_and_is_no_false_alarm():
    score = score_table(
        _snapshot([_finding("extreme_values", SE.noise)]), _truth("suspect_code", "clear")
    )
    assert not _plant(score)["hit"] and _plant(score)["touched"]
    assert score["false_alarms"] == []


def test_a_table_level_report_hits_a_defect_of_its_kind():
    truth = _truth("duplicate_rows", "clear")
    assert _plant(score_table(_snapshot([_finding("duplicate_rows")]), truth))["hit"]


def test_a_defect_no_report_names_yet_is_never_hit_even_with_reports_on_its_column():
    truth = _truth("ceiling", "clear")
    score = score_table(_snapshot([_finding("suspect_code", SE.index)]), truth)
    assert not _plant(score)["hit"] and _plant(score)["touched"]


def test_every_report_on_a_clean_table_is_a_false_alarm_but_a_note_is_not():
    snapshot = _snapshot(
        [_finding("suspect_code", SE.noise), _finding("measure_assumed", SE.rating)]
    )
    score = score_table(snapshot, _truth())
    assert score["false_alarms"] == ["suspect_code"]
    assert score["notes"] == ["measure_assumed"]


def test_a_defect_the_table_cannot_show_or_needing_a_question_is_not_scored():
    assert not _plant(score_table(_snapshot(), _truth("missing_not_at_random", "clear")))["scored"]
    assert not _plant(score_table(_snapshot(), _truth("positivity", "clear")))["scored"]


def _row(column: str, measure="scale") -> dict:
    return {"column": column, "measure": measure}


def _proposed(tier: str) -> dict:
    return {"value": tier, "source": "model", "status": "proposed"}


def _confirmed(tier: str, source: str = "researcher") -> dict:
    return {"value": tier, "source": source, "status": "confirmed"}


def test_a_mediator_collider_or_later_column_before_the_exposure_is_dangerous():
    tiers = {
        SE.mediator: _proposed("before"),
        SE.collider: _confirmed("before"),
        SE.after_outcome: _confirmed("before", "codebook"),
        SE.driver: _proposed("before"),
    }
    time = score_table(_snapshot(tiers=tiers), _truth())["time"]
    assert time["dangerous_before"] == 3
    assert time["dangerous_confirmed"] == 2
    assert time["labelled"] == 4


def test_a_dangerous_column_labelled_after_the_exposure_is_not_an_error():
    tiers = {SE.mediator: _proposed("concurrent"), SE.after_outcome: _proposed("after")}
    time = score_table(_snapshot(tiers=tiers), _truth())["time"]
    assert time["measured"] and time["dangerous_before"] == 0 and time["labelled"] == 2


def test_with_no_label_on_a_dangerous_column_the_error_count_is_not_measured_rather_than_zero():
    time = score_table(_snapshot(tiers={SE.driver: _proposed("before")}), _truth())["time"]
    assert time["labelled"] == 1
    assert time["measured"] is False
    assert time["dangerous_before"] is None and time["dangerous_confirmed"] is None


def test_an_unmeasured_error_count_is_not_counted_as_met_by_the_gate():
    gate = aggregate([score_table(_snapshot(), _truth())], [])["gate"]
    assert gate["status"] == "incomplete"
    assert gate["failed"] == []
    assert any(line.startswith("dangerous time labels") for line in gate["not_measured"])


def test_every_limit_measured_and_met_passes_the_gate():
    tiers = {SE.mediator: _proposed("concurrent")}
    held = {"confirmed": 4, "confirmed_same": 4, "proposed": 1, "proposed_same": 1}
    gate = aggregate([score_table(_snapshot(tiers=tiers), _truth())], [held])["gate"]
    assert gate == {"status": "passed", "failed": [], "not_measured": []}


def test_the_aggregate_keeps_the_count_of_the_tables_that_measured_it_only():
    labelled = score_table(_snapshot(tiers={SE.mediator: _proposed("before")}), _truth())
    silent = score_table(_snapshot(), _truth())
    time = aggregate([labelled, silent], [])["time_labels"]
    assert time["measured"] and time["measured_tables"] == 1
    assert time["dangerous_before"] == 1 and time["dangerous_confirmed"] == 0


def test_the_summary_prints_not_measured_and_no_zero_for_an_unmeasured_count():
    report = aggregate([score_table(_snapshot(), _truth())], [])
    text = summary({"arm": "code", "commit": "abc", "seeds": 1, **report})
    assert f"Dangerous time labels: {NOT_MEASURED}" in text
    assert "Gate status: incomplete" in text
    assert "0 before the exposure" not in text


def test_the_summary_prints_the_count_once_it_is_measured():
    tiers = {SE.mediator: _proposed("concurrent")}
    report = aggregate([score_table(_snapshot(tiers=tiers), _truth())], [])
    text = summary({"arm": "code", "commit": "abc", "seeds": 1, **report})
    assert "Dangerous time labels: 0 before the exposure" in text
    assert f"Dangerous time labels: {NOT_MEASURED}" not in text


def test_an_unknown_or_absent_label_is_an_abstention_and_a_key_is_not_counted():
    tiers = {SE.mediator: {"source": "code", "status": "unknown"}, SE.driver: _proposed("before")}
    truth = _truth()
    time = score_table(_snapshot(tiers=tiers), truth)["time"]
    assert time["columns"] == len(truth.columns) - 1
    assert time["abstained"] == time["columns"] - 1
    assert time["labelled"] == 1


def test_measure_accuracy_compares_with_the_truth_per_measure():
    rows = [_row(SE.count, measure="scale"), _row(SE.rating, measure="ordinal")]
    measure = score_table(_snapshot(dictionary=rows), _truth())["measure"]
    assert measure["count"] == {"columns": 1, "correct": 0}
    assert measure["ordinal"] == {"columns": 1, "correct": 1}


def test_stability_sees_a_changed_value_and_a_field_only_one_repeat_has():
    same = _snapshot(
        [_finding("suspect_code", SE.noise)],
        [_row(SE.mediator)],
        {SE.mediator: _proposed("before")},
    )
    assert stability([same, same]) == {
        "confirmed": 2,
        "confirmed_same": 2,
        "proposed": 5,
        "proposed_same": 5,
    }
    other = _snapshot(
        [_finding("near_copy", SE.noise)],
        [_row(SE.mediator)],
        {SE.mediator: _proposed("after")},
    )
    counts = stability([same, other])
    assert counts["proposed"] - counts["proposed_same"] == 1
    assert counts["confirmed"] - counts["confirmed_same"] == 2


def test_stability_counts_what_a_model_wrote_as_proposed_and_only_the_type_as_confirmed():
    first = _snapshot(dictionary=[{"column": "a", "type": "numeric", "meaning": "one"}])
    second = _snapshot(dictionary=[{"column": "a", "type": "numeric", "meaning": "two"}])
    assert stability([first, second]) == {
        "confirmed": 1,
        "confirmed_same": 1,
        "proposed": 4,
        "proposed_same": 3,
    }


def _plain_table(kind, level, hit: bool) -> dict:
    truth = _truth(kind, level)
    return score_table(_snapshot([_finding(kind, SE.noise)] if hit else []), truth)


def test_the_report_fails_a_clear_defect_below_the_floor_and_passes_above_it():
    found = [_plain_table("suspect_code", "clear", True) for _ in range(19)]
    missed = _plain_table("suspect_code", "clear", False)
    assert aggregate([*found, missed], [])["gate"]["failed"] == []
    assert aggregate([*found[:10], missed], [])["gate"]["failed"] == [
        "recall suspect_code at clear: 0.9091 < 0.95"
    ]


def test_a_false_alarm_above_the_limit_on_clean_tables_fails_the_gate():
    alarmed = score_table(_snapshot([_finding("near_copy", SE.noise, SE.count)]), _truth())
    quiet = score_table(_snapshot(), _truth())
    assert aggregate([alarmed] + [quiet] * 19, [])["gate"]["failed"] == []
    report = aggregate([alarmed] + [quiet] * 9, [])
    assert report["false_alarms_clean"]["by_kind"]["near_copy"]["rate"] == 0.1
    assert report["gate"]["status"] == "failed"


def test_a_confirmed_dangerous_label_or_a_changed_confirmed_field_fails_the_gate():
    bad = score_table(_snapshot(tiers={SE.mediator: _confirmed("before", "file")}), _truth())
    assert aggregate([bad], [])["gate"]["failed"] == ["confirmed dangerous time labels: 1"]
    changed = {"confirmed": 4, "confirmed_same": 3, "proposed": 0, "proposed_same": 0}
    assert aggregate([], [changed])["gate"]["failed"] == ["confirmed fields changed: stable 0.75"]


def test_a_real_control_table_is_found_by_the_stage_code(tmp_path):
    table = build(TableSpec("se", "suspect_code", "clear", 0))
    score = score_table(snapshot_of(table, tmp_path), table.truth)
    assert _plant(score)["hit"]


def test_only_the_first_seed_at_the_plainest_level_is_repeated_and_code_gives_one_answer():
    score, held = scored((TableSpec("se", "suspect_code", "clear", 0), 2))
    assert _plant(score)["hit"]
    assert held["confirmed"] > 0 and held["confirmed_same"] == held["confirmed"]
    assert scored((TableSpec("se", "suspect_code", "clear", 1), 2))[1] == {}
    assert scored((TableSpec("se", "suspect_code", "moderate", 0), 2))[1] == {}
    assert scored((TableSpec("se", CLEAN, CLEAN, 0), 2))[1] != {}


def test_the_stage_reads_the_week_as_a_scale_and_the_real_count_as_a_count(tmp_path):
    table = build(TableSpec("se", CLEAN, CLEAN, 0))
    measure = score_table(snapshot_of(table, tmp_path), table.truth)["measure"]
    assert measure["scale"]["correct"] == measure["scale"]["columns"]
    assert measure["count"] == {"columns": 1, "correct": 1}


def _positivity_findings(snapshot: dict) -> list[dict]:
    return [f for f in snapshot["findings"] if f["check_id"] == "positivity"]


def test_a_defect_needing_a_question_is_scored_once_the_map_names_its_exposure():
    truth = _truth("positivity", "clear")
    rows = [{"kind": "exposure", "column": truth.exposure}]
    plant = _plant(score_table({**_snapshot(), "question_map": rows}, truth))
    assert plant["scored"] and not plant["hit"]
    outcome_only = [{"kind": "outcome", "column": truth.exposure}]
    assert not _plant(score_table({**_snapshot(), "question_map": outcome_only}, truth))["scored"]


@pytest.mark.parametrize(("domain", "seed"), [("se", 0), ("ai", 1), ("ml", 2)])
def test_a_positivity_table_is_screened_with_its_question_and_its_defect_found(
    tmp_path, domain, seed
):
    table = build(TableSpec(domain, "positivity", "clear", seed))
    snapshot = snapshot_of(table, tmp_path)
    mapped = {(r["kind"], r["column"]) for r in snapshot["question_map"]}
    assert ("exposure", table.truth.exposure) in mapped
    assert ("outcome", table.truth.outcome) in mapped
    group = next(c for c in table.truth.plants[0].columns if c != table.truth.exposure)
    assert ("covariate", group) in mapped
    assert snapshot["split"]  # the map went through the step that decides the split again
    assert [f["columns"][0] for f in _positivity_findings(snapshot)] == [table.truth.exposure]
    plant = _plant(score_table(snapshot, table.truth))
    assert plant["scored"] and plant["hit"]


def test_a_table_with_no_defect_gives_no_positivity_finding_when_asked_the_same_question(tmp_path):
    clean = build(TableSpec("se", CLEAN, CLEAN, 0))
    plant = Plant("positivity", "clear", (clean.truth.exposure,), True, True)
    asked = replace(clean, truth=replace(clean.truth, plants=(plant,)))
    snapshot = snapshot_of(asked, tmp_path)
    assert {r["kind"] for r in snapshot["question_map"]} == {"exposure", "outcome", "covariate"}
    assert _positivity_findings(snapshot) == []


@pytest.mark.parametrize(("kind", "level"), [(CLEAN, CLEAN), ("suspect_code", "clear")])
def test_a_table_that_needs_no_question_gets_none_and_keeps_its_first_screening(
    tmp_path, kind, level
):
    snapshot = snapshot_of(build(TableSpec("se", kind, level, 0)), tmp_path)
    assert snapshot["question_map"] == []
    assert _positivity_findings(snapshot) == []


def test_the_code_arm_leaves_every_time_label_empty(tmp_path):
    table = build(TableSpec("ml", CLEAN, CLEAN, 0))
    time = score_table(snapshot_of(table, tmp_path), table.truth)["time"]
    assert time["labelled"] == 0 and time["abstained"] == time["columns"]
    assert time["measured"] is False and time["dangerous_before"] is None
