"""A package whose producer states the verdict of each hypothesis: the paper keeps that verdict,
with its name, instead of deciding it again from the interval."""

import json

from logos_contract.artifacts import ExperimentResultPackage, check_result_package

from logos_writing.evidence import (
    TESTED,
    VERDICT_WORDS,
    build_evidence,
    judge_hypotheses,
    required_verdicts,
)

from .support.data import erp_bytes


def _pkg(change=None) -> ExperimentResultPackage:
    doc = json.loads(erp_bytes())
    if change:
        change(doc)
    return ExperimentResultPackage.model_validate(doc)


def _row(hypothesis_id: str, verdict: str, **more) -> dict:
    return {
        "hypothesis_id": hypothesis_id,
        "verdict": verdict,
        "reason": f"{hypothesis_id}: the producer's reason",
        "analysis_ids": [],
        "comparison_ids": [],
    } | more


def _state(*rows: dict):
    def change(doc: dict) -> None:
        doc["results"]["verdicts"] = list(rows)

    return change


def _by_id(pkg: ExperimentResultPackage):
    judgements, _ = judge_hypotheses(pkg)
    return {j.hypothesis_id: j for j in judgements}


def test_a_package_without_verdicts_is_judged_by_the_interval_as_before():
    found = _by_id(_pkg())
    assert {h: j.verdict for h, j in found.items()} == {
        "H1": "supported",
        "H2": "not_shown",
        "H4": "not_shown",
        "H3": "deferred",
        "H5": "deferred",
        "H6": "deferred",
    }
    assert found["H1"].comparison_ids == ["A1"]


def test_a_stated_verdict_is_kept_with_its_name_and_its_reason():
    pkg = _pkg(
        _state(
            _row("H1", "equivalent", analysis_ids=["A1"], comparison_ids=["A1"]),
            _row("H2", "trivial"),
            _row("H4", "contradicted"),
        )
    )
    assert check_result_package(pkg) == []
    found = _by_id(pkg)
    assert found["H1"].verdict == "equivalent" and found["H2"].verdict == "trivial"
    assert found["H4"].verdict == "contradicted"
    assert found["H1"].reason == "H1: the producer's reason"
    assert (found["H1"].analysis_ids, found["H1"].comparison_ids) == (["A1"], ["A1"])
    assert found["H1"].priority == "primary" and found["H1"].statement


def test_a_stated_verdict_does_not_replace_the_one_a_hypothesis_without_a_row_gets():
    found = _by_id(_pkg(_state(_row("H1", "not_shown"))))
    assert found["H1"].verdict == "not_shown"
    assert found["H2"].verdict == "not_shown" and found["H2"].reason.startswith("A2:")


def test_a_deferred_hypothesis_stays_deferred_whatever_a_row_says():
    found = _by_id(_pkg(_state(_row("H3", "supported"))))
    assert found["H3"].verdict == "deferred"


def test_equivalent_and_trivial_are_tested_and_have_a_word_of_their_own():
    assert {"equivalent", "trivial"} <= set(TESTED)
    assert VERDICT_WORDS["equivalent"] == "equivalent" and VERDICT_WORDS["trivial"] == "trivial"
    pkg = _pkg(_state(_row("H1", "equivalent"), _row("H2", "trivial"), _row("H4", "supported")))
    judgements, _ = judge_hypotheses(pkg)
    assert required_verdicts(judgements, pkg) == ["H1", "H2", "H4"]


def test_the_ledger_prints_the_stated_verdict_word_for_a_hypothesis():
    evidence = build_evidence(_pkg(_state(_row("H1", "equivalent"))))
    assert evidence.ledger["H1.verdict"].value == "equivalent"
    assert any("H1" in o.what and "equivalent" in o.what for o in evidence.obligations)


def _exploratory(doc: dict) -> None:
    """A hypothesis that the plan labelled exploratory: its only analysis is exploratory and the
    hypothesis is not primary, as the producer states it."""
    for analysis in doc["protocol"]["specification"]["analyses"]:
        if analysis["analysis_id"] == "A1":
            analysis["analysis_class"] = "exploratory"
    for hypothesis in doc["protocol"]["specification"]["hypotheses"]:
        if hypothesis["hypothesis_id"] == "H1":
            hypothesis["priority"] = "secondary"
    for run in doc["execution"]["runs"]:
        if run["job_id"].startswith("GB-ES1/") or run["job_id"].startswith("GB-E/"):
            run["phase"] = "exploratory"


def test_an_exploratory_hypothesis_with_a_stated_verdict_is_tested_not_untested():
    def untested(doc: dict) -> None:
        _exploratory(doc)

    def stated(doc: dict) -> None:
        _exploratory(doc)
        _state(_row("H1", "supported", analysis_ids=["A1"], comparison_ids=["A1"]))(doc)

    without = _by_id(_pkg(untested))["H1"]
    assert without.verdict == "untested"
    given = _by_id(_pkg(stated))["H1"]
    assert given.verdict == "supported" and given.verdict in TESTED
    assert given.priority == "secondary" and given.comparison_ids == ["A1"]
