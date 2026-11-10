from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from logos_eval import e2e_checks as checks
from logos_eval import e2e_replication as replication

FIXTURES = Path(__file__).parents[1] / "fixtures" / "so2025"
FILES = {
    "dataset.snapshot/v1": "dataset_snapshot.json",
    "experiment_design.plan/v1": "analysis_plan.json",
    "execution.bundle/v1": "evidence_bundle.json",
}
CANDIDATE = {
    "claim_key": "RemoteWork|JobSat|>0",
    "confirmation_tier": "replicated",
    "details": {},
}


def objects() -> dict[str, Any]:
    return {
        schema: json.loads((FIXTURES / name).read_text(encoding="utf-8"))
        for schema, name in FILES.items()
    }


def validation_sha(found: dict[str, Any]) -> str:
    sources = found["dataset.snapshot/v1"]["sources"]
    return next(s["sha256"] for s in sources if s["role"] == "validation")


def test_a_validation_result_on_a_second_file_passes_and_says_no_candidate_was_carried() -> None:
    found = objects()
    check = replication.check_replication(found, validation_sha(found))
    assert check.status == checks.PASS
    assert "no candidate reached the tier replicated" in check.reason
    assert check.detail["results"] >= 1 and check.detail["replicated_candidates"] == []


def test_a_candidate_at_the_tier_replicated_passes_and_is_named() -> None:
    found = objects()
    found["execution.bundle/v1"]["candidates"] = [CANDIDATE]
    check = replication.check_replication(found)
    assert check.status == checks.PASS
    assert CANDIDATE["claim_key"] in check.reason


def test_the_same_file_twice_fails() -> None:
    found = objects()
    sources = found["dataset.snapshot/v1"]["sources"]
    primary = next(s for s in sources if s["role"] == "primary")
    next(s for s in sources if s["role"] == "validation")["sha256"] = primary["sha256"]
    check = replication.check_replication(found)
    assert check.status == checks.FAIL and "same file" in check.reason


def test_a_snapshot_without_a_validation_source_fails() -> None:
    found = objects()
    found["dataset.snapshot/v1"]["sources"] = [
        s for s in found["dataset.snapshot/v1"]["sources"] if s["role"] != "validation"
    ]
    check = replication.check_replication(found)
    assert check.status == checks.FAIL and "no validation source" in check.reason


def test_a_given_file_that_is_not_the_validation_source_fails() -> None:
    check = replication.check_replication(objects(), "f" * 64)
    assert check.status == checks.FAIL and "--validation-file" in check.reason


def test_a_plan_without_external_validation_or_without_a_result_fails() -> None:
    found = objects()
    found["experiment_design.plan/v1"]["external_validation"] = None
    assert replication.check_replication(found).status == checks.FAIL
    found = objects()
    found["execution.bundle/v1"]["robustness"] = [
        e for e in found["execution.bundle/v1"]["robustness"] if e.get("kind") != "validation"
    ]
    check = replication.check_replication(found)
    assert check.status == checks.FAIL and "no result" in check.reason


def test_a_missing_object_is_unproven_never_a_pass() -> None:
    found = copy.deepcopy(objects())
    del found["execution.bundle/v1"]
    assert replication.check_replication(found).status == checks.UNPROVEN
    assert replication.check_replication({}).status == checks.UNPROVEN


def test_extend_proof_adds_the_check_and_a_failing_one_fails_the_overall_result(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    (out / checks.OBJECTS_DIR).mkdir(parents=True)
    for schema, name in FILES.items():
        (out / checks.OBJECTS_DIR / checks.schema_filename(schema)).write_text(
            (FIXTURES / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    other = tmp_path / "other.csv"
    other.write_text("a\n1\n", encoding="utf-8")
    proof: dict[str, Any] = {"checks": [], "overall": checks.PASS}
    check = replication.extend_proof(proof, out, other)
    assert check.status == checks.FAIL
    assert proof["checks"][-1]["key"] == replication.KEY and proof["overall"] == checks.FAIL
