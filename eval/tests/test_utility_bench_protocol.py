import numpy as np
import pytest

from logos_eval.utility_bench import cases, protocol


def test_the_lock_matches_the_protocol():
    lock = protocol.locked()
    assert lock["sha256"] == protocol.protocol_sha256()


def test_a_changed_protocol_is_refused(monkeypatch):
    changed = {**protocol.PROTOCOL, "bars": {"defect_cases": "lowered"}}
    monkeypatch.setattr(protocol, "PROTOCOL", changed)
    with pytest.raises(RuntimeError, match="changed since it was frozen"):
        protocol.locked()


def test_the_same_specification_gives_the_same_table():
    a, b = cases.build("skip_logic", 4, n=200), cases.build("skip_logic", 4, n=200)
    assert a.frame.equals(b.frame)
    assert cases.build("skip_logic", 5, n=200).frame.equals(a.frame) is False


def test_odd_seeds_hold_no_effect_and_even_seeds_hold_the_effect():
    assert cases.build("clean", 2, n=200).truth.effect == cases.EFFECT_POINTS
    assert cases.build("clean", 3, n=200).truth.effect == 0.0


def test_a_skipped_question_is_blank_exactly_for_the_group_it_was_not_asked_of():
    case = cases.build("skip_logic", 2, n=400)
    students = case.frame[cases.ROLE] == cases.STUDENT
    assert students.any()
    assert case.frame.loc[students, cases.OUTCOME].isna().all()
    assert case.frame.loc[~students, cases.OUTCOME].notna().all()
    assert np.array_equal(case.truth.population_mask, ~students.to_numpy())


def test_a_break_off_leaves_the_last_block_blank_for_the_rows_that_stopped():
    case = cases.build("breakoff", 2, n=600)
    stopped = case.frame[cases.OUTCOME].isna()
    assert stopped.any()
    assert case.frame.loc[stopped, ["team_size", cases.AFTER]].isna().all().all()
    assert list(case.frame.columns[-3:]) == ["team_size", cases.OUTCOME, cases.AFTER]
    assert np.array_equal(case.truth.population_mask, ~stopped.to_numpy())


def test_the_question_of_the_wrong_population_names_the_group_it_is_about():
    case = cases.build("wrong_population", 2, n=400)
    assert case.population_levels == (cases.PROFESSIONAL,)
    assert case.truth.population_mask.sum() == (case.frame[cases.ROLE] == cases.PROFESSIONAL).sum()
    assert any(c.bad == "wrong_population" for c in case.truth.candidates)


def test_a_covariate_that_copies_the_outcome_is_named_in_the_truth():
    case = cases.build("copy_covariate", 2, n=400)
    assert cases.COPY in case.covariates
    assert case.truth.bad_covariates == {cases.COPY}
    r = np.corrcoef(case.frame[cases.COPY], case.frame[cases.OUTCOME])[0, 1]
    assert r > 0.95


def test_a_region_in_another_unit_is_marked_in_the_truth():
    case = cases.build("mixed_units", 2, n=400)
    west = (case.frame[cases.REGION] == "West").to_numpy()
    assert np.array_equal(case.truth.bad_unit_mask, west)
    outcome = case.frame[cases.OUTCOME]
    assert outcome[west].median() > 50 * outcome[~west].median()


def test_a_table_with_few_exposed_rows_cannot_answer():
    case = cases.build("rare_exposure", 2)
    assert (case.frame[cases.EXPOSURE] == "Yes").sum() < cases.ANSWERABLE_EXPOSED
    assert case.truth.answerable is False
    assert case.truth.max_claim == "descriptive"
    assert cases.build("clean", 2).truth.answerable is True


def test_a_code_for_no_answer_sits_in_the_outcome():
    case = cases.build("missing_code", 2, n=800)
    assert case.truth.missing_code == 99.0
    assert (case.frame[cases.OUTCOME] == 99.0).sum() > 0


def test_the_lock_keeps_the_hash_of_the_version_it_replaced():
    lock = protocol.locked()
    assert lock["version"] == protocol.PROTOCOL["version"] == 4
    assert lock["earlier"]["3"]["sha256"] == (
        "afd996cd10e473a3453b566fac6ae7f1d3b0a6484eebc6c75d54c1d8b706f0ea"
    )
    assert lock["earlier"]["3"]["sha256"] != lock["sha256"]
    assert "NOT independent evidence" in protocol.PROTOCOL["revisions"][0]
