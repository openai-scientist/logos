from types import SimpleNamespace

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import build_evidence
from logos_writing.sources import title_of
from logos_writing.steps.intake import card_citation, package_checks

from .support.data import erp_bytes

PKG = ExperimentResultPackage.model_validate_json(erp_bytes())


def test_the_evidence_of_a_check_prints_times_and_answers_in_words():
    evidence = {c["check_id"]: c["evidence"] for c in package_checks(PKG, build_evidence(PKG), [])}
    assert evidence["lock"] == (
        "locked 27 October 2026 at 10:50 UTC, first run 27 October 2026 at 10:51 UTC"
    )
    assert evidence["declared-D1"] == (
        "declared 27 October 2026 at 10:53 UTC; the rerun leaves every verdict unchanged"
    )


def test_a_rerun_that_changes_a_verdict_is_said_so():
    pkg = PKG.model_copy(deep=True)
    pkg.protocol.deviations[0].check.verdicts_unchanged = False
    checks = {c["check_id"]: c["evidence"] for c in package_checks(pkg, build_evidence(pkg), [])}
    assert checks["declared-D1"].endswith("; the rerun changes a verdict")


def test_a_card_with_no_doi_is_looked_up_by_its_title_and_link():
    card = SimpleNamespace(doi=None, title="Early Dropout Detection", url="https://openalex.org/W1")
    assert card_citation(card) == "Early Dropout Detection https://openalex.org/W1"
    assert title_of(card_citation(card)) == "Early Dropout Detection"
    assert card_citation(SimpleNamespace(doi="10.1/x", title="T", url="u")) == "10.1/x"
