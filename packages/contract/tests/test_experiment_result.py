import json
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from logos_contract.artifacts import (
    PLATFORM_EXPERIMENT_RESULT,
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


def test_schema_id():
    assert PLATFORM_EXPERIMENT_RESULT == "platform.experiment_result/v1"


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


def test_a_real_package_keeps_runs_attempts_and_planned_comparisons():
    pkg = ExperimentResultPackage.model_validate(_doc())
    assert len(pkg.design.jobs) == len(pkg.execution.runs) == len(pkg.execution.attempts) == 20
    assert len(pkg.results.observations) == 60
    by_id = {c.comparison_id: c for c in pkg.results.comparisons}
    assert (by_id["A1"].estimate, by_id["A1"].ci_low, by_id["A1"].ci_high) == (
        0.111268,
        0.092098,
        0.129054,
    )
    assert by_id["A1"].run_ids == [f"t{i:02d}" for i in range(6, 16)]
    rule = pkg.protocol.specification.analyses[0].decision
    assert rule is not None and (rule.direction, rule.min_effect) == ("greater", 0.05)
    lock = pkg.protocol.lock
    assert lock is not None and lock.frozen_at < pkg.execution.started_at
    assert [a.analysis_id for a in pkg.results.added_analyses] == ["A5"]
    hypotheses = pkg.protocol.specification.hypotheses
    assert [h.hypothesis_id for h in hypotheses if h.status == "deferred"] == ["H3", "H5", "H6"]


def test_shape_errors_are_rejected_before_the_rules():
    doc = _doc()
    doc["results"]["observations"][0]["status"] = "lost"
    with pytest.raises(ValidationError):
        ExperimentResultPackage.model_validate(doc)
    doc = _doc()
    doc["artifacts"][0]["sha256"] = "not-a-hash"
    with pytest.raises(ValidationError):
        ExperimentResultPackage.model_validate(doc)


def _set(path: str, value: object) -> Callable[[Doc], None]:
    def change(doc: Doc) -> None:
        *head, last = path.split(".")
        node = doc
        for key in head:
            node = node[int(key)] if key.isdigit() else node[key]
        node[int(last) if last.isdigit() else last] = value

    return change


def _retry_as_a_new_run(doc: Doc) -> None:
    doc["execution"]["runs"].append({**doc["execution"]["runs"][0], "run_id": "t01b"})


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (
            _set("results.comparisons.0.analysis_id", "A9"),
            "comparison A1 names unknown analysis: A9",
        ),
        (
            lambda d: d["results"]["comparisons"][0]["run_ids"].append("t99"),
            "comparison A1 names unknown run: t99",
        ),
        (_set("execution.runs.0.job_id", "XX/1"), "run t01 names unknown job: XX/1"),
        (
            _set("results.observations.0.attempt_id", "t02.1"),
            "observation t01.recall_at_20: attempt t02.1 belongs to run t02",
        ),
        (
            _set("results.observations.0.status", "not_recorded"),
            "observation t01.recall_at_20 has a value exactly when it is recorded",
        ),
        (
            _retry_as_a_new_run,
            "job LR-E/1 v1 has 2 runs; a retry is an attempt of the same run, never a new run",
        ),
        (_set("execution.runs.0.status", "failed"), "run t01 is failed without a reason"),
        (
            _set("results.added_analyses.0.analysis_class", "confirmatory"),
            "analysis A5 was added after the lock, so it is exploratory",
        ),
        (
            _set("protocol.specification.analyses.0.hypothesis_ids", []),
            "primary hypothesis H1 has no confirmatory analysis",
        ),
        (
            _set("results.comparisons.0.estimate", 0.2),
            "comparison A1: the estimate lies outside its interval",
        ),
        (_set("protocol.lock.matrix_sha256", "0" * 64), "the lock is bound to another matrix"),
        (_set("artifacts.1.included", False), "artifact trace-t01 is withheld without a reason"),
        (_set("schema", "rrp/v2"), "schema rrp/v2 is not platform.experiment_result/v1"),
    ],
    ids=[
        "unknown-analysis",
        "unknown-run",
        "unknown-job",
        "attempt-of-another-run",
        "value-not-recorded",
        "retry-as-new-run",
        "failed-without-reason",
        "added-confirmatory",
        "primary-without-analysis",
        "estimate-outside-interval",
        "lock-other-matrix",
        "withheld-without-reason",
        "other-schema",
    ],
)
def test_each_broken_package_names_exactly_what_broke(change, problem):
    assert _problems(change) == [problem]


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


def test_confirmatory_runs_of_a_complete_package_need_a_lock():
    assert _problems(_set("protocol.lock", None)) == ["confirmatory runs need a protocol lock"]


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


def test_the_old_package_has_no_verdicts():
    assert ExperimentResultPackage.model_validate(_doc()).results.verdicts == []


def test_verdicts_round_trip_and_resolve():
    doc = _doc()
    _add_verdicts(_verdict(), _verdict("H2", verdict="equivalent"))(doc)
    pkg = ExperimentResultPackage.model_validate(doc)
    assert check_result_package(pkg) == []
    assert pkg.model_dump(mode="json", by_alias=True, exclude_unset=True) == doc


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (_add_verdicts(_verdict("H99")), "verdict of H99 names unknown hypothesis: H99"),
        (
            _add_verdicts(_verdict(), _verdict()),
            "verdict of H1 appears twice",
        ),
        (
            _add_verdicts(_verdict(analysis_ids=["A99"])),
            "verdict of H1 names unknown analysis: A99",
        ),
        (
            _add_verdicts(_verdict(comparison_ids=["C99"])),
            "verdict of H1 names unknown comparison: C99",
        ),
    ],
    ids=["unknown-hypothesis", "twice", "unknown-analysis", "unknown-comparison"],
)
def test_a_broken_verdict_names_what_broke(change, problem):
    assert _problems(change) == [problem]


def test_an_unknown_verdict_word_is_a_shape_error():
    doc = _doc()
    _add_verdicts(_verdict(verdict="inconclusive"))(doc)
    with pytest.raises(ValidationError):
        ExperimentResultPackage.model_validate(doc)


def test_a_package_may_leave_the_assurance_level_null():
    doc = _doc()
    doc["protocol"]["specification"]["assurance_target"] = None
    doc["quality"]["assurance"]["target"] = None
    pkg = ExperimentResultPackage.model_validate(doc)
    assert pkg.protocol.specification.assurance_target is None
    assert pkg.quality.assurance.target is None
    assert check_result_package(pkg) == []
    assert pkg.model_dump(mode="json", by_alias=True, exclude_unset=True) == doc
