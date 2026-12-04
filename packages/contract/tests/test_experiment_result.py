import json
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from logos_contract.artifacts import (
    ExperimentResultPackage,
    check_result_package,
)

FIXTURE = Path(__file__).parent / "fixtures" / "experiment_result_dropout.json"
Doc = dict


def _doc() -> Doc:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _problems(change: Callable[[Doc], None]) -> list[str]:
    doc = _doc()
    change(doc)
    return check_result_package(ExperimentResultPackage.model_validate(doc))


def test_a_real_package_is_complete_and_every_id_resolves():
    pkg = ExperimentResultPackage.model_validate(_doc())
    assert pkg.status == "complete"
    assert check_result_package(pkg) == []


def test_the_object_round_trips_without_loss():
    doc = _doc()
    dumped = ExperimentResultPackage.model_validate(doc).model_dump(
        mode="json", by_alias=True, exclude_unset=True
    )
    assert dumped == doc


def test_the_claim_kind_of_an_association_study_is_association_and_a_stray_word_is_not():
    doc = _doc()
    doc["protocol"]["specification"]["claim_kind"] = "association"
    pkg = ExperimentResultPackage.model_validate(doc)
    assert pkg.protocol.specification.claim_kind == "association"
    assert check_result_package(pkg) == []
    doc["protocol"]["specification"]["claim_kind"] = "associates"
    with pytest.raises(ValidationError):
        ExperimentResultPackage.model_validate(doc)


def test_a_complete_package_with_a_failed_gate_missing_item_or_unverified_file_is_rejected():
    def change(doc: Doc) -> None:
        doc["quality"]["gates"][3]["status"] = "failed"
        doc["quality"]["validation"]["missing_items"].append(
            {"item": "entry year", "required_by": "H3", "action": "add the column"}
        )
        doc["artifacts"][0]["checksum_verified"] = False

    assert _problems(change) == [
        "a complete package has no missing items",
        "a complete package verifies every checksum: plan",
        "a complete package has no pending or failed gate: QG04",
    ]

    def partial(doc: Doc) -> None:
        change(doc)
        doc["status"] = "partial"

    assert _problems(partial) == []


def _verdict(hypothesis_id: str = "H1", **extra: object) -> dict:
    return {
        "hypothesis_id": hypothesis_id,
        "verdict": "supported",
        "reason": "the locked rule reads the interval as supported",
        "analysis_ids": ["A1"],
        "comparison_ids": ["A1"],
        **extra,
    }


def _add_verdicts(*rows: dict) -> Callable[[Doc], None]:
    def change(doc: Doc) -> None:
        doc["results"]["verdicts"] = list(rows)

    return change


def test_verdicts_round_trip_and_resolve():
    doc = _doc()
    _add_verdicts(_verdict(), _verdict("H2", verdict="equivalent"))(doc)
    pkg = ExperimentResultPackage.model_validate(doc)
    assert check_result_package(pkg) == []
    assert pkg.model_dump(mode="json", by_alias=True, exclude_unset=True) == doc


def test_the_trace_of_the_session_must_name_an_artifact_of_the_package():
    def names(artifact_id: str) -> Callable[[Doc], None]:
        def change(doc: Doc) -> None:
            doc["provenance"]["trace_artifact_id"] = artifact_id

        return change

    assert _problems(names("trace-t01")) == []  # positive control: the id resolves
    assert _problems(names("trace-none")) == ["provenance names unknown artifact: trace-none"]


def _computed(analysis_id: str, code_id: str) -> Callable[[Doc], None]:
    """The first comparison, moved to an analysis and computed by code, with no run."""

    def change(doc: Doc) -> None:
        c = doc["results"]["comparisons"][0]
        c.update(analysis_id=analysis_id, run_ids=[], excluded=[], computed_by=code_id)

    return change


def test_an_added_analysis_computed_by_named_code_needs_no_run():
    assert _problems(_computed("A5", "run_all")) == []


def test_a_locked_analysis_is_never_computed_outside_the_matrix():
    found = _problems(_computed("A1", "run_all"))
    assert any("only an analysis added after the lock may be" in p for p in found)


def test_the_code_that_computed_an_estimate_is_one_the_package_names():
    found = _problems(_computed("A5", "no_such_code"))
    assert any("no_such_code" in p for p in found)
