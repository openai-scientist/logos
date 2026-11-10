"""A program locked on another method version of its family than the registry runs gives one
deviation line per family and version in the bundle, named in the student report; it is not a
failure, and a plan that recorded no version gives none."""

import dataclasses

from logos_analysis.registry import contract
from logos_contract.artifacts import AnalysisFamily
from logos_contract.handoff import AnalysisPlan

from logos_execution.report.bundle import METHOD_VERSION, method_version_deviations
from logos_execution.report.student import student_report_md
from tests.report import scenario
from tests.report import support as s

LINEAR = AnalysisFamily.linear_regression


def _versioned(locked: int) -> AnalysisPlan:
    """The fixture plan with every linear regression program locked on ``locked``."""
    raw = s.plan_json()
    for hypothesis in raw["hypotheses"]:
        forks = (raw["robustness"].get(hypothesis["id"]) or {}).get("forks") or []
        for program in [hypothesis["program"], *(f["program"] for f in forks)]:
            if program["family"] == LINEAR.value:
                program["method_version"] = locked
    return AnalysisPlan.model_validate(raw)


def _newer_registry(monkeypatch) -> int:
    newer = contract.CONTRACTS[LINEAR].version + 1
    changed = dataclasses.replace(contract.CONTRACTS[LINEAR], version=newer)
    monkeypatch.setitem(contract.CONTRACTS, LINEAR, changed)
    return newer


def test_a_plan_on_the_registry_version_or_without_one_gives_no_line():
    assert method_version_deviations(s.plan()) == []
    assert method_version_deviations(_versioned(contract.CONTRACTS[LINEAR].version)) == []


def test_a_newer_registry_version_gives_one_line_naming_every_program(monkeypatch):
    locked = contract.CONTRACTS[LINEAR].version
    newer = _newer_registry(monkeypatch)
    plan = _versioned(locked)
    (line,) = method_version_deviations(plan)
    assert (line["kind"], line["type"]) == (METHOD_VERSION, METHOD_VERSION)
    assert (line["locked_version"], line["registry_version"]) == (locked, newer)
    assert {"H1-main", "H2-main", "H3-main"} <= set(line["programs"])
    assert f"method version {locked} of linear_regression" in line["reason"]
    assert f"now runs version {newer}" in line["reason"]


def test_the_line_is_in_the_bundle_and_the_student_report(monkeypatch):
    _newer_registry(monkeypatch)
    plan = _versioned(1)
    bundle, _ = scenario.bundle(plan=plan)
    lines = [d for d in bundle.deviation_log if d.get("kind") == METHOD_VERSION]
    assert len(lines) == 1
    report = student_report_md(bundle, plan, [])
    assert f"Method changed after the lock: {lines[0]['reason']}" in report


def test_a_report_without_a_version_change_does_not_mention_one():
    bundle, parts = scenario.bundle()
    assert "Method changed" not in student_report_md(bundle, parts["plan"], [])
