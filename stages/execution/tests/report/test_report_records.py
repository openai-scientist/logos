import numpy as np
import pytest
from logos_analysis.registry import REGISTRY
from logos_contract.artifacts.evidence import EvidenceRecords, claim_key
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
    assert {r.rule_id for r in out.records} == {"verdict/5"}
    assert {r.grade_rule for r in out.records} == {"grade/7"}
    assert {r.computed_by for r in out.records} == {"registry"}
    assert {r.seal_id for r in out.records} == {s.lock().id}
    assert {r.spec_sha256 for r in out.records} == {s.lock().spec_hash}
    assert all(r.negative_control is None for r in out.records)
    assert out.next_step is None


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
