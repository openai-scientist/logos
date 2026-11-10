import re

import pandas as pd

from logos_eval.utility_bench import real, survey_key


def _fact(column="JobSat", gate="TBranch", levels=("Yes",), year="2024"):
    return {
        "year": year,
        "column": column,
        "gate_column": gate,
        "gate_levels": list(levels),
    }


def _finding(check_id, *columns, **more):
    return {"check_id": check_id, "columns": list(columns), **more}


def test_a_range_a_list_and_a_plain_name_expand_to_their_columns():
    assert survey_key.expand("Knowledge_1..Knowledge_3") == [
        "Knowledge_1",
        "Knowledge_2",
        "Knowledge_3",
    ]
    assert survey_key.expand("JobSatPoints_1, _4, _10") == [
        "JobSatPoints_1",
        "JobSatPoints_4",
        "JobSatPoints_10",
    ]
    assert survey_key.expand("JobSat") == ["JobSat"]


def test_the_key_states_its_documents_and_a_quote_for_every_fact():
    key = survey_key.load_key()
    assert all(re.fullmatch(r"[0-9a-f]{64}", d["sha256"]) for d in key["documents"])
    assert all(f["quote"] and f["locator"] for f in key["facts"])
    assert len(survey_key.facts_of(key, "2024")) == 32
    assert len(survey_key.facts_of(key, "2025")) == 4
    jobsat = next(f for f in survey_key.facts_of(key, "2024") if f["column"] == "JobSat")
    assert jobsat["gate_column"] == "TBranch" and jobsat["gate_levels"] == ["Yes"]


def test_a_finding_that_names_the_column_the_gate_and_the_closed_levels_meets_the_fact():
    snapshot = {"findings": [_finding("gated_missing", "JobSat", "TBranch", levels=["No"])]}
    done = survey_key.score([_fact()], snapshot, ["JobSat", "TBranch"])
    row = done["rows"][0]
    assert (row["reported"], row["gated"], row["gate_named"], row["levels_ok"]) == (
        True,
        True,
        True,
        True,
    )
    assert done["levels_ok"] == 1


def test_levels_that_contain_the_gates_own_answer_are_not_right():
    snapshot = {"findings": [_finding("gated_missing", "JobSat", "TBranch", levels=["Yes"])]}
    row = survey_key.score([_fact()], snapshot, ["JobSat", "TBranch"])["rows"][0]
    assert row["gated"] and row["gate_named"] and row["levels_ok"] is False


def test_a_finding_about_another_column_or_another_kind_meets_nothing():
    other = {"findings": [_finding("gated_missing", "WorkExp", "TBranch", levels=["No"])]}
    row = survey_key.score([_fact()], other, ["JobSat", "TBranch", "WorkExp"])["rows"][0]
    assert not row["reported"] and not row["gated"]
    kind = {"findings": [_finding("rare_event", "JobSat", "TBranch")]}
    assert not survey_key.score([_fact()], kind, ["JobSat", "TBranch"])["rows"][0]["reported"]
    assert survey_key.score([_fact()], {}, ["JobSat"])["rows"][0]["reported"] is False


def test_a_model_of_the_missing_cells_counts_as_reported_but_not_as_gated():
    snapshot = {"findings": [_finding("missing_model", "JobSat", "TBranch")]}
    row = survey_key.score([_fact()], snapshot, ["JobSat", "TBranch"])["rows"][0]
    assert row["reported"] and row["gate_named"] and not row["gated"]


def test_a_column_the_file_does_not_hold_is_not_scored():
    done = survey_key.score([_fact("Absent")], {"findings": []}, ["JobSat"])
    assert done["in_table"] == 0 and done["rows"][0] == {"column": "Absent", "in_table": False}


def test_a_value_outside_the_gates_answer_shows_that_the_key_and_the_file_disagree():
    frame = pd.DataFrame({"TBranch": ["Yes", "No", "No", "Yes"], "JobSat": [5.0, None, 7.0, None]})
    assert real.key_is_consistent(frame, [_fact()]) == {
        "columns_that_contradict_the_key": ["JobSat"]
    }
    kept = frame.assign(JobSat=[5.0, None, None, 3.0])
    assert real.key_is_consistent(kept, [_fact()]) == {"columns_that_contradict_the_key": []}
