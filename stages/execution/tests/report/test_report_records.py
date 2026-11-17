import numpy as np
import pytest
from logos_analysis.registry import REGISTRY
from logos_contract.artifacts.evidence import EvidenceRecords, claim_key, claim_scope
from logos_contract.handoff import ConfirmationTier, LaneCandidate
from scipy import stats

from logos_execution.report.records import (
    WIRE_VERDICT,
    Unconfirmed,
    directional_p,
    e_value,
    evidence_records,
    p_kind_of,
)
from tests.report import scenario
from tests.report import support as s

VALIDATION = {"H1": "v" * 64}
SPLIT = s.lock().split_digest
PRIMARY = "a" * 64
CONFIRMATORY = f"confirmatory:{PRIMARY}:{SPLIT}"
RESERVE = f"reserve:{PRIMARY}:{SPLIT}"
CANDIDATES_TESTED = 5


def records_of(p):
    return evidence_records(
        "run-1",
        p["plan"],
        p["verdicts"],
        p["results"],
        p["grades"],
        s.lock(),
        p["candidates"],
        scenario.SNAPSHOT_SHA,
        VALIDATION,
        CANDIDATES_TESTED,
        PRIMARY,
    )


def test_records_validate_and_cover_mains_forks_replications_and_candidates():
    p = scenario.parts()
    out = records_of(p)
    EvidenceRecords.model_validate(out.model_dump(by_alias=True, mode="json"))
    ids = [r.analysis_id for r in out.records]
    assert ids == ["H1-main", "H2-main", "H3-main", "H1-fork-1", "H1-validation", "C1", "C2"]
    assert all(r.record_id == f"run-1/{r.analysis_id}" for r in out.records)
    assert {r.rule_id for r in out.records} == {"verdict/4"}
    assert {r.grade_rule for r in out.records} == {"grade/4"}
    assert {r.computed_by for r in out.records} == {"registry"}
    assert {r.seal_id for r in out.records} == {s.lock().id}
    assert {r.spec_sha256 for r in out.records} == {s.lock().spec_hash}
    assert all(r.negative_control is None for r in out.records)
    assert out.next_step is None


def test_a_record_keeps_the_adjustment_flags_of_its_verdict():
    p = scenario.parts()
    flags = ["adjustment_dependent", "adjustment_flips"]
    p["verdicts"] = [
        {**v, "flags": flags} if v["hypothesis_id"] == "H1" else v for v in p["verdicts"]
    ]
    out = records_of(p)
    assert next(r for r in out.records if r.analysis_id == "H1-main").flags == flags
    EvidenceRecords.model_validate(out.model_dump(by_alias=True, mode="json"))


def test_a_record_carries_the_numbers_roles_and_claim_key_of_its_program():
    by_id = {r.analysis_id: r for r in records_of(scenario.parts()).records}
    h1 = by_id["H1-main"]
    assert (h1.estimate, h1.ci_low, h1.ci_high, h1.p, h1.n) == (0.8, 0.6, 1.0, 0.001, 1000)
    assert h1.role == "primary" and by_id["H2-main"].role == "secondary"
    assert by_id["H1-fork-1"].role == "exploratory"
    assert h1.claim_key == claim_key(["RemoteWork"], ["JobSat_score"], "> 0")
    assert h1.sesoi == 0.5 and h1.family == "linear_regression"
    # Holm across the family of three (p 0.001, 0.001, 0.02) takes the small p values to 0.003
    assert by_id["H2-main"].p_adj == pytest.approx(0.003)


def test_a_record_carries_the_scope_of_its_estimand_and_population():
    p = scenario.parts()
    _replicated(p)
    by_id = {r.analysis_id: r for r in records_of(p).records}
    h1 = p["plan"].hypotheses[0]
    estimand = h1["estimand"]
    main = claim_scope(
        estimand.get("effect_measure"), estimand.get("summary_measure"), h1["program"]["population"]
    )
    subgroup = claim_scope(
        estimand.get("effect_measure"),
        estimand.get("summary_measure"),
        [*h1["program"]["population"], {"variable": "Country", "levels": ["Germany"]}],
    )
    assert by_id["H1-main"].claim_scope == main
    assert by_id["C1"].claim_scope == subgroup != main  # a subgroup is another population
    assert by_id["C3"].claim_scope == by_id["C3-validation"].claim_scope == subgroup
    assert all(r.claim_scope and len(r.claim_scope) == 12 for r in by_id.values())


def test_another_population_of_the_same_claim_key_gets_another_scope():
    p = scenario.parts()
    narrowed = p["plan"].model_copy(deep=True)
    narrowed.hypotheses[0]["program"]["population"] = [
        *narrowed.hypotheses[0]["program"]["population"],
        {"variable": "Age", "min": 18.0, "max": 30.0},
    ]
    wide = records_of(p).records[0]
    narrow = records_of({**p, "plan": narrowed}).records[0]
    assert wide.claim_key == narrow.claim_key and wide.claim_scope != narrow.claim_scope


def test_confirmatory_only_for_main_programs():
    by_id = {r.analysis_id: r for r in records_of(scenario.parts()).records}
    assert [k for k, r in by_id.items() if r.confirmatory] == ["H1-main", "H2-main", "H3-main"]


def test_e_value_only_where_the_rows_are_fresh():
    by_id = {r.analysis_id: r for r in records_of(scenario.parts()).records}
    assert by_id["H1-main"].e_value == pytest.approx(0.5 * 0.0005**-0.5)  # one-sided: p / 2
    assert by_id["H3-main"].e_value == pytest.approx(0.5 * 0.02**-0.5)  # "!= 0": two-sided p
    assert by_id["H1-validation"].e_value == pytest.approx(0.5 * 0.0015**-0.5)
    assert by_id["C1"].e_value == pytest.approx(0.5 * 0.01**-0.5 / CANDIDATES_TESTED)
    assert by_id["H1-fork-1"].e_value is None
    assert by_id["C2"].e_value is None  # unsealed rows are not fresh
    assert e_value(None) is None


def test_a_p_value_of_zero_gives_a_large_finite_e_value():
    strongest = e_value(0.0)
    assert strongest is not None and np.isfinite(strongest)
    assert strongest > e_value(1e-300) > e_value(1e-12)


def _replicated(p):
    replication = {"computed": True, "estimate": 0.2, "n": 400, "p_one_sided": 0.02}
    first = p["candidates"][0].details
    p["candidates"].append(
        LaneCandidate(
            claim_key="remotework*country|jobsat|>0",
            confirmation_tier=ConfirmationTier.replicated,
            details={
                **first,
                "experiment_id": "C3",
                "card": {**first["card"], "confirmation": {"replication": replication}},
            },
        )
    )
    p["grades"]["C3"] = p["grades"]["C1"]


def test_every_record_whose_test_used_rows_carries_them_whatever_its_e_value():
    p = scenario.parts()
    _replicated(p)
    by_id = {r.analysis_id: r for r in records_of(p).records}
    assert {k: r.evidence_rows for k, r in by_id.items()} == {
        "H1-main": CONFIRMATORY,
        "H2-main": CONFIRMATORY,
        "H3-main": CONFIRMATORY,
        "H1-fork-1": CONFIRMATORY,
        "H1-validation": "validation:" + "v" * 64,
        "C1": RESERVE,
        "C2": None,  # tested on rows already unsealed, not on fresh rows
        "C3": RESERVE,
        "C3-validation": "validation:" + "v" * 64,
    }
    assert by_id["H1-fork-1"].e_value is None  # a fork has no e-value but owns its rows


def test_rows_name_the_primary_file_and_the_split():
    p = scenario.parts()
    first = records_of(p).records[0].evidence_rows
    out = evidence_records(
        "run-1", p["plan"], p["verdicts"], p["results"], p["grades"], s.lock(),
        p["candidates"], scenario.SNAPSHOT_SHA, VALIDATION, CANDIDATES_TESTED, "b" * 64,
    )  # fmt: skip
    assert first == CONFIRMATORY
    assert out.records[0].evidence_rows == f"confirmatory:{'b' * 64}:{SPLIT}"


def test_a_snapshot_without_a_primary_file_gives_no_confirmatory_or_reserve_rows():
    p = scenario.parts()
    out = evidence_records(
        "run-1", p["plan"], p["verdicts"], p["results"], p["grades"], s.lock(), p["candidates"],
        scenario.SNAPSHOT_SHA, VALIDATION, CANDIDATES_TESTED, None,
    )  # fmt: skip
    by_id = {r.analysis_id: r for r in out.records}
    assert by_id["H1-main"].evidence_rows is None and by_id["C1"].evidence_rows is None
    assert by_id["H1-validation"].evidence_rows == "validation:" + "v" * 64


def test_a_replicated_candidate_gives_a_reserve_record_and_a_validation_record():
    p = scenario.parts()
    _replicated(p)
    by_id = {r.analysis_id: r for r in records_of(p).records}
    reserve, validation = by_id["C3"], by_id["C3-validation"]
    assert reserve.e_value == pytest.approx(0.5 * 0.01**-0.5 / CANDIDATES_TESTED)
    assert validation.e_value == pytest.approx(0.5 * 0.02**-0.5)  # a single test: not divided
    assert validation.record_id == "run-1/C3-validation"
    assert validation.claim_key == reserve.claim_key
    assert (validation.estimate, validation.n, validation.p) == (0.2, 400, 0.02)
    assert (validation.grade, validation.role) == (reserve.grade, "exploratory")
    assert not validation.confirmatory and validation.verdict == "supported"


def test_a_validation_record_without_a_source_digest_has_no_rows_and_no_e_value():
    p = scenario.parts()
    _replicated(p)
    out = evidence_records(
        "run-1", p["plan"], p["verdicts"], p["results"], p["grades"], s.lock(), p["candidates"],
        "5" * 64, {}, CANDIDATES_TESTED, PRIMARY,
    )  # fmt: skip
    by_id = {r.analysis_id: r for r in out.records}
    for key in ("H1-validation", "C3-validation"):
        assert by_id[key].e_value is None and by_id[key].evidence_rows is None
    assert by_id["H1-main"].e_value is not None and by_id["C3"].e_value is not None


def _failed(experiment_id, p_one_sided, replication=None, computed=True):
    """A candidate tested on the reserve rows that earned no tier."""
    test = {"computed": computed, "estimate": 0.1, "n": 300, "p_one_sided": p_one_sided}
    estimate = {
        "metric": "interaction_coefficient",
        "value": 0.1,
        "ci_low": None,
        "ci_high": None,
        "p_value": p_one_sided,
        "n_used": 300,
    }
    return Unconfirmed(
        claim_key="remotework*site|jobsat|>0",
        details={
            "experiment_id": experiment_id,
            "hypothesis_id": "H1",
            "result": {"estimate": estimate if computed else None},
            "p_adjusted": None,
            "card": {"confirmation": {"part": "reserve", "test": test, "replication": replication}},
        },
    )


def _records_with(p, unconfirmed):
    p["grades"].update({u.details["experiment_id"]: p["grades"]["C2"] for u in unconfirmed})
    return evidence_records(
        "run-1", p["plan"], p["verdicts"], p["results"], p["grades"], s.lock(), p["candidates"],
        scenario.SNAPSHOT_SHA, VALIDATION, CANDIDATES_TESTED, PRIMARY, unconfirmed,
    )  # fmt: skip


def test_a_candidate_that_failed_on_the_reserve_rows_gets_a_reserve_record():
    p = scenario.parts()
    by_id = {r.analysis_id: r for r in _records_with(p, [_failed("C9", 0.8)]).records}
    assert by_id["C1"].e_value is not None  # the tiered candidate
    failed = by_id["C9"]
    assert failed.e_value == pytest.approx(0.5 * 0.8**-0.5 / CANDIDATES_TESTED)
    assert failed.e_value < 1
    assert failed.evidence_rows == RESERVE and failed.claim_key == "remotework*site|jobsat|>0"
    assert failed.verdict == "insufficient" and not failed.confirmatory and failed.p == 0.8


def test_a_candidate_whose_reserve_test_was_not_computed_owns_the_reserve_rows_without_an_e_value():
    p = scenario.parts()
    record = _records_with(p, [_failed("C9", 0.8, computed=False)]).records[-1]
    assert (record.analysis_id, record.e_value, record.evidence_rows) == ("C9", None, RESERVE)
    assert record.verdict == "not_tested"


def test_a_candidate_that_failed_to_replicate_gets_a_validation_record():
    p = scenario.parts()
    replication = {"computed": True, "estimate": -0.1, "n": 400, "p_one_sided": 0.9, "tier": None}
    first = p["candidates"][0].details
    p["candidates"][0] = LaneCandidate(
        claim_key=p["candidates"][0].claim_key,
        confirmation_tier=ConfirmationTier.reserve,
        details={**first, "card": {**first["card"], "confirmation": {"replication": replication}}},
    )
    by_id = {r.analysis_id: r for r in records_of(p).records}
    failed = by_id["C1-validation"]
    assert failed.e_value == pytest.approx(0.5 * 0.9**-0.5) and failed.e_value < 1
    assert failed.evidence_rows == "validation:" + "v" * 64
    assert failed.verdict == "insufficient" and failed.p == 0.9


def _reserve_factors(p_values: np.ndarray, record_failures: bool) -> np.ndarray:
    """The factor each candidate gives its own claim key, as the records code writes it: a
    candidate without a record or without an e-value gives 1. A candidate is tiered when its
    Bonferroni-adjusted p is below 0.05; ``record_failures`` False drops the others."""
    p = scenario.parts()
    template = p["candidates"][0]
    factors = []
    for row in p_values:
        tiered, failed = [], []
        for i, value in enumerate(row):
            estimate = {**template.details["result"]["estimate"], "p_value": value}
            details = {
                **template.details,
                "experiment_id": f"N{i}",
                "result": {"estimate": estimate},
            }
            p["grades"][f"N{i}"] = p["grades"]["C1"]
            if min(1.0, value * len(row)) < 0.05:
                tiered.append(
                    LaneCandidate(
                        claim_key=f"null|{i}",
                        confirmation_tier=ConfirmationTier.reserve,
                        details=details,
                    )
                )
            elif record_failures:
                failed.append(Unconfirmed(claim_key=f"null|{i}", details=details))
        out = evidence_records(
            "run-1", p["plan"], [], {}, p["grades"], s.lock(), tiered,
            scenario.SNAPSHOT_SHA, VALIDATION, len(row), PRIMARY, failed,
        )  # fmt: skip
        by_key = {r.claim_key: r.e_value for r in out.records}
        factors += [by_key.get(f"null|{i}") or 1.0 for i in range(len(row))]
    return np.array(factors)


def test_under_the_null_failed_reserve_tests_must_be_recorded_to_keep_the_factor_at_most_one():
    p_values = np.random.default_rng(20261029).uniform(size=(300, 5))
    assert _reserve_factors(p_values, record_failures=True).mean() <= 1.0
    # positive control: recording only the tiered candidates makes a failed test count as 1, so
    # no factor is below 1 and the mean exceeds it
    skipped = _reserve_factors(p_values, record_failures=False)
    assert skipped.min() >= 1.0 and skipped.mean() > 1.0


def _with_estimate(p, estimate):
    p["results"]["H1-main"] = {**p["results"]["H1-main"], "estimate": estimate}
    for verdict in p["verdicts"]:
        if verdict["experiment_id"] == "H1-main":
            verdict["p"] = estimate["p_value"]
    return {r.analysis_id: r for r in records_of(p).records}["H1-main"]


def test_an_estimate_against_the_claimed_direction_lowers_the_evidence_on_a_symmetric_test():
    agreeing = _with_estimate(scenario.parts(), s.estimate(0.8, 0.6, 1.0, 0.001))
    assert agreeing.e_value == pytest.approx(0.5 * 0.0005**-0.5)  # positive control
    contradicted = _with_estimate(scenario.parts(), s.CONTRADICTED)  # linear regression, p 0.001
    assert contradicted.e_value == pytest.approx(0.5 * (1 - 0.0005) ** -0.5)
    assert contradicted.e_value < 1
    assert contradicted.evidence_rows == CONFIRMATORY


def _with_family(p, family, estimate):
    p["plan"].hypotheses[0]["program"]["family"] = family
    return _with_estimate(p, estimate)


def test_an_exact_test_uses_the_two_sided_p_when_the_sign_agrees_and_p_one_when_it_does_not():
    agreeing = _with_family(scenario.parts(), "fisher_exact", s.estimate(0.8, 0.6, 1.0, 0.04))
    assert agreeing.e_value == pytest.approx(e_value(0.04))
    against = _with_family(scenario.parts(), "fisher_exact", s.estimate(-0.8, -1.0, -0.6, 0.04))
    assert against.e_value == pytest.approx(e_value(1.0)) == pytest.approx(0.5)
    assert against.evidence_rows == CONFIRMATORY


def test_an_omnibus_test_of_a_negative_effect_has_no_e_value_but_owns_its_rows():
    def with_direction(direction):
        p = scenario.parts()
        for hypothesis in p["plan"].hypotheses:
            if hypothesis["id"] == "H1":
                hypothesis["decision_rule"]["direction"] = direction
        return _with_family(p, "anova", s.estimate(0.3, 0.1, 0.5, 0.01))

    assert with_direction("> 0").e_value == pytest.approx(e_value(0.01))
    negative = with_direction("< 0")
    assert negative.e_value is None and negative.evidence_rows == CONFIRMATORY


def test_a_result_computed_by_a_fallback_family_uses_the_p_kind_of_that_family():
    p = scenario.parts()
    p["results"]["H1-main"] = {**p["results"]["H1-main"], "fallback": "fisher_exact"}
    p["results"]["H1-main"]["estimate"] = s.estimate(-0.8, -1.0, -0.6, 0.04)
    h1 = {r.analysis_id: r for r in records_of(p).records}["H1-main"]
    assert h1.e_value == pytest.approx(0.5)  # the exact rule, not the symmetric 1 - p / 2


def test_an_equivalence_claim_has_no_e_value_but_owns_its_rows():
    p = scenario.parts()
    for hypothesis in p["plan"].hypotheses:
        if hypothesis["id"] == "H1":
            hypothesis["decision_rule"]["direction"] = "≈ 0"
    h1 = {r.analysis_id: r for r in records_of(p).records}["H1-main"]
    assert h1.e_value is None and h1.evidence_rows == CONFIRMATORY


@pytest.mark.parametrize(
    ("kind", "direction", "value", "expected"),
    [
        ("symmetric", ">0", 0.4, 0.01),
        ("symmetric", ">0", -0.4, 0.99),
        ("symmetric", "< 0", -0.4, 0.01),
        ("symmetric", "<0", 0.4, 0.99),
        ("symmetric", ">0", 0.0, 0.99),
        ("exact", ">0", 0.4, 0.02),
        ("exact", ">0", -0.4, 1.0),
        ("exact", "<0", -0.4, 0.02),
        ("exact", "<0", 0.4, 1.0),
        ("omnibus", ">0", 0.4, 0.02),
        ("omnibus", "<0", 0.4, None),
        ("symmetric", "≠ 0", -0.4, 0.02),
        ("exact", "!=0", 0.4, 0.02),
        ("omnibus", "!=0", 0.4, 0.02),
        ("symmetric", "≈0", 0.0, None),
        ("exact", "≈0", 0.4, None),
        ("omnibus", "≈0", 0.4, None),
        (None, ">0", 0.4, None),
    ],
)
def test_the_p_that_tests_a_direction(kind, direction, value, expected):
    assert directional_p(0.02, value, direction, kind) == expected
    assert directional_p(None, value, direction, kind) is None


def test_every_registry_family_has_a_p_kind_the_records_read():
    for family, entry in REGISTRY.items():
        assert p_kind_of(family.value) == entry.p_kind
    assert p_kind_of("rank_family") is None and p_kind_of(None) is None


def _null_factors(skip_wrong_sign: bool) -> np.ndarray:
    """The factor one row set gives a claim > 0 under the null: a z test of a null effect."""
    z = np.random.default_rng(20261029).standard_normal(5000)
    factors = []
    for value in z:
        two_sided = float(2 * stats.norm.sf(abs(value)))
        if skip_wrong_sign:  # the earlier rule: no e-value, so the product skips the record
            found = e_value(two_sided / 2) if value > 0 else None
        else:
            found = e_value(directional_p(two_sided, value, ">0", "symmetric"))
        factors.append(1.0 if found is None else found)
    return np.array(factors)


def test_under_the_null_the_mean_factor_of_a_symmetric_test_is_at_most_one():
    assert _null_factors(skip_wrong_sign=False).mean() <= 1.1
    # positive control: skipping a wrong-sign record makes the factor 1 and the mean exceed 1
    assert _null_factors(skip_wrong_sign=True).mean() > 1.15


def test_flags_grade_and_reasons_come_from_the_judge_and_grade_functions():
    by_id = {r.analysis_id: r for r in records_of(scenario.parts()).records}
    h1 = by_id["H1-main"]
    assert h1.flags == ["not_robust"]
    assert h1.grade == "B" and len(h1.grade_reasons) == 1
    assert by_id["C1"].grade_reasons and by_id["C1"].grade == "B"


@pytest.mark.parametrize("bundle_verdict", list(WIRE_VERDICT))
def test_every_bundle_verdict_maps_to_a_wire_verdict(bundle_verdict):
    p = scenario.parts()
    verdict = {
        **p["verdicts"][0],
        "verdict": bundle_verdict,
        "flags": [],
    }
    out = evidence_records(
        "run-1",
        p["plan"],
        [verdict],
        p["results"],
        p["grades"],
        s.lock(),
        [],
        scenario.SNAPSHOT_SHA,
        VALIDATION,
        CANDIDATES_TESTED,
        PRIMARY,
    )
    assert out.records[0].verdict == WIRE_VERDICT[bundle_verdict]
    assert set(WIRE_VERDICT.values()) <= {
        "supported",
        "trivial",
        "not_supported",
        "insufficient",
        "not_tested",
    }
    assert WIRE_VERDICT["contradicted"] == WIRE_VERDICT["equivalent"] == "not_supported"
    assert WIRE_VERDICT["inconclusive"] == "insufficient"
    assert WIRE_VERDICT["not_computed"] == "not_tested"


def test_a_candidate_on_unsealed_rows_is_not_a_confirmation():
    by_id = {r.analysis_id: r for r in records_of(scenario.parts()).records}
    assert by_id["C1"].verdict == "supported"
    assert by_id["C2"].verdict == "insufficient"


def test_a_diagnostic_without_a_wire_name_is_dropped_and_noted_as_a_deviation():
    p = scenario.parts()
    p["results"]["H1-main"]["diagnostics"] = [
        {"check": "vif", "value": 1.3, "bad": False},
        {"check": "vif_above_10", "value": 3.0, "bad": False},
    ]
    p["results"]["H1-main"]["fallback"] = "rank_family"
    h1 = records_of(p).records[0]
    assert [d.check for d in h1.diagnostics] == ["vif_above_10"]
    assert any("vif" in d and "no wire name" in d for d in h1.deviations)
    assert "fallback used: rank_family" in h1.deviations


def test_a_record_without_a_grade_is_refused():
    p = scenario.parts()
    del p["grades"]["H2-main"]
    with pytest.raises(ValueError, match="H2-main"):
        records_of(p)
