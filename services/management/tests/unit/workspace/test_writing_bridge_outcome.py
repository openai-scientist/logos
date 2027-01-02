"""The writing bridge defines the outcome as the Data Workspace did, so the editor does not hold
the paper for a record without one."""

from datetime import UTC, datetime, timedelta

from management.workspace.writing import bridge
from management.workspace.writing.bridge import (
    _chosen_why,
    _class_word,
    _data_facts,
    _metric_definition,
    _outcome,
    _step,
    _tuning,
)
from management.workspace.writing.sources import lock_times


def test_the_outcome_is_defined_from_the_data_dictionary_and_its_positive_class():
    data = {
        "outcome": "col10",
        "outcome_kind": "binary",
        "positive_class": "4",
        "dictionary": [
            {"column": "col1", "meaning": "Cytology score, 1 to 10."},
            {"column": "col10", "meaning": "Diagnosis: 2 benign, 4 malignant."},
        ],
    }
    got = _outcome(data)
    assert got == {
        "column": "col10",
        "kind": "binary",
        "positive_class": "4",
        "meaning": "Diagnosis: 2 benign, 4 malignant",
        "positive_word": "malignant",
        "definition": "Diagnosis: 2 benign, 4 malignant (column col10); class 4 is counted as "
        "positive.",
    }


def test_no_outcome_column_gives_no_definition():
    assert _outcome({"dictionary": []}) is None


def test_a_class_the_dictionary_gives_no_word_for_is_said_by_its_code():
    # COIL: "class 1 is counted as positive" was read as "1 is", and Methods scored "the
    # predicted probability of is"
    outcome = _outcome(
        {
            "outcome": "caravan",
            "positive_class": "1",
            "dictionary": [
                {"column": "caravan", "meaning": "Number of mobile home policies; binary outcome."}
            ],
        }
    )
    assert _class_word(outcome) == "class 1"
    assert "predicted probability of class 1 and the outcome" in _metric_definition(
        "brier", outcome
    )
    # a scale's bounds are no code of the class
    assert _class_word({"positive_class": "1", "meaning": "A score, 1 to 10"}) == "class 1"
    assert _class_word({"positive_class": "2", "meaning": "1 = good, 2 = bad"}) == "bad"


def _contents(sealed_read: bool) -> dict:
    rows = [{"part": "development", "config": "guess", "metric": "prevalence", "score": 0.1}]
    if sealed_read:
        rows.append({"part": "sealed", "config": "guess", "metric": "prevalence", "score": 0.2})
    return {
        "data": {
            "rows": 100,
            "sealed": {"rows": 30},
            "findings": [
                {
                    "check": "outcome_profile",
                    "part": "exploration",
                    "statistics": {"positive_share": 0.1},
                }
            ],
        },
        "designs": [{"design": "d1"}],
        "tables": [{"design": "d1", "key": "main_models", "rows": rows}],
    }


def test_the_positive_rows_of_the_file_add_up_from_its_two_parts():
    assert _data_facts(_contents(True), []) == {"positive_rows": 13, "positive_rate": 0.13}


def test_the_share_of_one_part_is_not_given_as_the_file_s():
    assert _data_facts(_contents(False), []) == {}


def test_a_plan_that_tunes_nothing_says_none(monkeypatch):
    monkeypatch.setattr(bridge._SPLIT, "held", dict(bridge._AT_RANDOM))
    assert _tuning({"validation": {"tuning": "none"}}, {}, "brier") == "none"
    assert _tuning({"validation": {}}, {}, "brier") == "none"
    tuned = _tuning({"validation": {"tuning": "small_random_search"}}, {}, "brier")
    assert tuned["procedure"] == "small random search"


def test_the_record_says_which_rows_the_models_of_the_sealed_rows_learned_on(monkeypatch):
    """The harness fits a sealed run on every development row; the Methods told only the folds."""
    monkeypatch.setattr(bridge._SPLIT, "held", dict(bridge._AT_RANDOM))
    folds = bridge._learned_on(False)
    assert "sealed" not in folds
    whole = f"{folds} and, for the models scored on the sealed rows, every development row"
    assert bridge._learned_on(True) == whole
    plan = {"validation": {"tuning": "small_random_search"}}
    assert _tuning(plan, {}, "brier")["data"] == folds
    assert _tuning(plan, {}, "brier", True)["data"] == whole


def test_the_plan_s_own_reason_for_not_tuning_is_carried_and_the_standard_s_is_not():
    own = {"field": "validation.tuning", "set_by": "deviation", "why": "One penalty, C = 1."}
    assert _chosen_why({"choices": [own]}, "validation.tuning") == "One penalty, C = 1."
    assert _chosen_why({"choices": [{**own, "set_by": "standard"}]}, "validation.tuning") is None
    assert _chosen_why({}, "validation.tuning") is None


def test_a_learned_step_is_named_by_what_it_does():
    assert _step("impute_missing") == "imputation of missing values"
    assert _step("a_new_step") == "a new step"


def test_the_lock_is_the_one_the_runs_started_under_and_a_later_one_is_told_apart():
    start = datetime(2026, 12, 23, 5, 42, tzinfo=UTC)
    early, late = start - timedelta(minutes=1), start + timedelta(minutes=5)
    got = lock_times({"d1": [early], "d2": [early - timedelta(hours=1), early, late]}, start)
    assert got["locked_at"] == early
    assert got["relocked"] == [{"design": "d2", "at": late}]
    # a design first locked after the first run is no second lock: the plan was late
    got = lock_times({"d1": [early], "d2": [late]}, start)
    assert got["locked_at"] == late and got["relocked"] == []
    assert lock_times({}, start)["locked_at"] is None
