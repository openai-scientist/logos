import pytest
from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.frame import (
    BOUNDING,
    FIELDS,
    StudyProfile,
    check_record,
    derive_profile,
    present_and_partial,
    spans_years,
)

from .support.data import erp_bytes
from .test_bank_frame import _release

PKG = ExperimentResultPackage.model_validate_json(erp_bytes())
METRICS = _release()["collections"]["metrics"]
FULL = {f.id: f"value of {f.id}" for f in FIELDS}


def _profile(**change) -> StudyProfile:
    facts = derive_profile(PKG, cite_only=0, metrics=METRICS).facts
    return StudyProfile(**{**facts, "time": False, **change})


def test_the_profile_is_read_from_the_package():
    facts = derive_profile(PKG, cite_only=6, metrics=METRICS).facts
    assert facts == {
        "task": "classification",
        "claim": "predictive",
        "design": "observational",
        "phase": "results",
        "groups": "course",
        "split": "random",
        "split_grouped": False,
        "uncertainty": "group",
        "metric": "ranking",
        "plan": "before",
        "sites": 1,
        "tests": "intervals",
        "deviations": 1,
        "cite_only": 6,
    }


def test_a_split_method_shared_by_every_seed_is_given_once_as_the_reason():
    assert derive_profile(PKG, cite_only=0).why["split"] == (
        "the splits are “stratified 80/20 train/test split”"
    )


def test_the_dropout_record_warns_on_groups_and_its_deviation_and_may_indicate():
    result = check_record(FULL, {}, _profile(cite_only=6))
    assert {(r.field, r.code) for r in result.findings} == {
        ("E.2", "groups-checked"),
        ("H.1", "deviation"),
        ("K.3", "cite-only"),
    }
    assert not result.blocked
    assert result.ceiling.strength == "indicate" and result.ceiling.causes == "never"
    assert result.ceiling.significant == "never" and result.ceiling.confirmatory


@pytest.mark.parametrize(
    ("change", "values", "na", "code"),
    [
        ({"uncertainty": "unit"}, FULL, {}, "groups-ignored"),
        ({"metric": "regression"}, FULL, {}, "metric-task"),
        ({"claim": "causal"}, FULL, {}, "causal-claim"),
        ({}, {k: v for k, v in FULL.items() if k != "B.7"}, {}, "missing"),
        ({}, FULL | {}, {"D.2": "not a model"}, "na-not-allowed"),
        ({"phase": "proposal"}, FULL, {}, "results-in-proposal"),
    ],
    ids=[
        "groups-ignored",
        "metric-task",
        "causal",
        "empty-must",
        "predictive-field-skipped",
        "result-in-proposal",
    ],
)
def test_each_broken_convention_blocks_and_takes_the_ceiling_away(change, values, na, code):
    result = check_record(values, na, _profile(**change))
    assert code in {r.code for r in result.findings if r.status == "bad"}
    assert result.blocked and result.ceiling.strength == "none"


def test_a_plan_locked_late_only_suggests_and_nothing_is_confirmatory():
    result = check_record(FULL, {}, _profile(plan="after"))
    assert result.ceiling.strength == "suggest" and not result.ceiling.confirmatory


def test_a_value_that_says_the_record_lacks_it_is_partial_not_missing():
    result = check_record(FULL | {"A.1": "Not stated in the record: the owner"}, {}, _profile())
    assert result.status["A.1"] == "partial" and not result.blocked


def test_a_warned_field_counts_as_present_and_a_partial_only_as_partial():
    values = FULL | {
        "A.1": "Not stated in the record: the owner",
        "K.3": "Not stated in the record: the licence of each source",
        "B.1": "",
    }
    result = check_record(values, {}, _profile(cite_only=6))
    # E.2 and H.1 are warned on their values, K.3 on a value that says the record lacks it, and
    # B.1 because it is empty.
    assert {result.status[i] for i in ("E.2", "H.1", "K.3", "B.1")} == {"warn"}
    fields = [{"value": values[f.id], "status": result.status[f.id]} for f in FIELDS]
    assert present_and_partial(fields) == (len(FIELDS) - 3, 2)


def test_a_value_with_a_mark_that_could_not_be_traced_is_partial():
    values = FULL | {"A.2": "The data are licensed under ⟦unresolved: UCI-697.license⟧."}
    result = check_record(values, {}, _profile(cite_only=6))
    assert result.status["A.2"] == "partial"
    fields = [{"value": values[f.id], "status": result.status[f.id]} for f in FIELDS]
    present, partial = present_and_partial(fields)
    assert partial == 1 and present == len(FIELDS) - 1


def test_a_random_split_of_data_over_years_bounds_the_claims_instead_of_blocking_them():
    result = check_record(FULL, {}, _profile(time=True))
    told = [r for r in result.findings if r.code == "time-split"]
    assert told and told[0].status == "warn" and "later periods" in told[0].text
    assert not result.blocked and result.ceiling.strength == "indicate"
    assert "time-split" in BOUNDING  # so the paper states it as a limitation


def test_a_population_stated_over_years_has_an_order_in_time():
    assert spans_years("Students who entered 17 degrees, 2008/09–2018/19")
    assert not spans_years("Students who entered in 2019")


def test_a_planned_interval_that_resamples_whole_groups_respects_them():
    # The planned interval resamples whole courses; no robustness check does.
    res = PKG.results.model_copy(
        update={
            "comparisons": [
                c.model_copy(
                    update={
                        "method": "Paired bootstrap over courses"
                        if c.role == "primary"
                        else "Paired bootstrap over test weeks"
                    }
                )
                for c in PKG.results.comparisons
            ]
        }
    )
    pkg = PKG.model_copy(update={"results": res})
    derived = derive_profile(pkg, cite_only=0)
    assert derived.facts["uncertainty"] == "group"
    assert derived.why["uncertainty"] == "an interval resamples by course"
    unit = PKG.results.model_copy(
        update={
            "comparisons": [
                c.model_copy(update={"method": "Paired bootstrap over test students"})
                for c in PKG.results.comparisons
                if c.role != "robustness"  # its label names the course-level bootstrap
            ]
        }
    )
    assert derive_profile(PKG.model_copy(update={"results": unit}), 0).facts["uncertainty"] == (
        "unit"
    )


def test_the_kind_of_the_primary_metric_is_the_family_of_its_bank_entry():
    why = derive_profile(PKG, 0, METRICS).why["metric"]
    assert "met.recall-at-k (ranking_retrieval)" in why
    # with no entry naming the metric, it is an estimate, and the reason says so
    alone = derive_profile(PKG, 0)
    assert alone.facts["metric"] == "estimate" and "no metric entry" in alone.why["metric"]


def test_a_later_block_that_keeps_each_group_on_one_side_is_no_ungrouped_split():
    from logos_writing.frame import StudyProfile, check_record

    base = dict(task="classification", claim="predictive", design="observational",
                phase="results", time=True, groups="col0", split="time", uncertainty="group",
                metric="ranking", plan="before", sites=1, tests="intervals", deviations=0,
                cite_only=0)  # fmt: skip

    def codes(p):
        return [f.code for f in check_record({}, {}, p).findings]

    assert "groups-checked" in codes(StudyProfile(**base))
    assert "groups-checked" not in codes(StudyProfile(**base, split_grouped=True))
