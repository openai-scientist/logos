"""The input step of the writing stage reads a package whose verdicts carry the layers of the
execution stage (assessment, second path and claim acceptance) without an error."""

from __future__ import annotations

import json
from types import SimpleNamespace

from logos_contract import PLATFORM_EXPERIMENT_RESULT

from logos_writing.steps.common import package_of
from tests.support.data import erp_bytes


def test_a_package_with_the_layers_of_the_execution_stage_loads(tmp_path):
    document = json.loads(erp_bytes())
    document["results"]["verdicts"] = [
        {
            "hypothesis_id": "H1",
            "verdict": "supported",
            "reason": "the estimate lies beyond the margin",
            "analysis_ids": ["A1"],
            "comparison_ids": ["A1"],
            "assessment": {
                "value": "inconclusive",
                "codes": ["not_computed"],
                "reason": "computed once: the second computation did not run",
            },
            "second_path": {"status": "unproven", "reason": "the file was not sent"},
            "claim_acceptance": {
                "accepted": True,
                "teach_back": "It shows an association and not a cause.",
                "by": "user",
                "at": "2026-11-16T00:00:00.000000Z",
            },
        }
    ]
    path = tmp_path / "package.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    def found(schema: str):
        return SimpleNamespace(path=path) if schema == PLATFORM_EXPERIMENT_RESULT else None

    package = package_of(SimpleNamespace(input=found, exists=lambda *_: False))  # type: ignore[arg-type]
    (verdict,) = package.results.verdicts
    assert verdict.model_extra["claim_acceptance"]["accepted"] is True
    assert verdict.model_extra["second_path"]["status"] == "unproven"
