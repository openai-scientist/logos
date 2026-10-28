import pytest
from logos_contract.artifacts.evidence import EvidenceRecords, claim_key

from logos_execution.report.records import WIRE_VERDICT, e_value, evidence_records
from tests.report import scenario
from tests.report import support as s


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
    )


def test_records_validate_and_cover_mains_forks_replications_and_candidates():
    p = scenario.parts()
    out = records_of(p)
    EvidenceRecords.model_validate(out.model_dump(by_alias=True, mode="json"))
    ids = [r.analysis_id for r in out.records]
    assert ids == ["H1-main", "H2-main", "H3-main", "H1-fork-1", "H1-validation", "C1", "C2"]
    assert all(r.record_id == f"run-1/{r.analysis_id}" for r in out.records)
    assert {r.rule_id for r in out.records} == {"verdict/3"}
    assert {r.grade_rule for r in out.records} == {"grade/2"}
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
    assert by_id["H2-main"].p_adj == pytest.approx(0.002)


def test_confirmatory_only_for_main_programs():
    by_id = {r.analysis_id: r for r in records_of(scenario.parts()).records}
    assert [k for k, r in by_id.items() if r.confirmatory] == ["H1-main", "H2-main", "H3-main"]


def test_e_value_only_where_the_rows_are_fresh():
    by_id = {r.analysis_id: r for r in records_of(scenario.parts()).records}
    assert by_id["H1-main"].e_value == pytest.approx(0.5 * 0.001**-0.5)
    assert by_id["H1-validation"].e_value == pytest.approx(0.5 * 0.003**-0.5)
    assert by_id["C1"].e_value == pytest.approx(0.5 * 0.01**-0.5)
    assert by_id["H1-fork-1"].e_value is None
    assert by_id["C2"].e_value is None  # unsealed rows are not fresh
    assert e_value(None) is None and e_value(0.0) is None


def test_flags_grade_and_reasons_come_from_the_judge_and_grade_functions():
    by_id = {r.analysis_id: r for r in records_of(scenario.parts()).records}
    h1 = by_id["H1-main"]
    assert h1.flags == ["not_robust"]
    assert h1.grade == "C" and len(h1.grade_reasons) == 2
    assert by_id["C1"].grade_reasons and by_id["C1"].grade == "C"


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
