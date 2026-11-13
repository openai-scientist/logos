"""The tried ledger counts tests and procedures apart; the hypothesis artifact lists its scans."""

import pytest
from pydantic import ValidationError

from logos_contract.artifacts import ExplorationScan, HypothesesArtifact, TriedCount

BASE = {"snapshot_sha256": "s", "rows": "r", "procedure": "exposure_scan"}


def test_a_ledger_without_procedures_counts_a_procedure_for_each_test():
    assert TriedCount.model_validate({**BASE, "count": 46}).procedures == 46


def test_a_screen_of_many_tests_is_one_procedure_when_the_ledger_says_so():
    found = TriedCount.model_validate({**BASE, "count": 46, "procedures": 1})
    assert (found.count, found.procedures) == (46, 1)
    assert found.model_dump(mode="json")["procedures"] == 1


def test_a_count_of_zero_procedures_is_refused():
    with pytest.raises(ValidationError, match="procedures"):
        TriedCount.model_validate({**BASE, "count": 3, "procedures": 0})


_SCAN = {
    "scan_id": "scan-1",
    "op": "exposure_scan",
    "args_digest": "a" * 64,
    "rows_digest": "b" * 64,
    "rows": 300,
    "pairs_tested": 12,
}


def test_the_hypothesis_artifact_lists_its_scans_and_leaves_the_list_out_when_empty():
    plain = HypothesesArtifact(hypotheses=[])
    assert "exploration_scans" not in plain.model_dump(mode="json")
    listed = HypothesesArtifact(hypotheses=[], exploration_scans=[ExplorationScan(**_SCAN)])
    assert listed.model_dump(mode="json")["exploration_scans"][0]["pairs_tested"] == 12
