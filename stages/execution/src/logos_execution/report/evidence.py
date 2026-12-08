"""The evidence state of one main program, read from the facts the run holds."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from logos_analysis.evidence_state import evidence_state
from logos_analysis.finding import computation_state
from logos_analysis.verdict import unsealed_before

from logos_execution.report.judge import untrusted_checks


def evidence_of(
    verdict: Mapping[str, Any] | None, result: Mapping[str, Any] | None, experiment_id: str = ""
) -> dict[str, Any]:
    """The evidence state of one main program: its layer 1 and verdict word (``verdict``), its
    computation state, its bad diagnostics (``result``), its realised power and the claim
    assessment of its verdict row. A program with no
    verdict row was never judged."""
    return evidence_state(
        status=(verdict or {}).get("execution_status"),
        verdict=(verdict or {}).get("verdict"),
        computation=computation_state(result),
        bad_diagnostics=untrusted_checks(result),
        power=(verdict or {}).get("realised_power"),
        planned=(verdict or {}).get("planned_power"),
        unsealed=unsealed_before(verdict),
        experiment_id=(verdict or {}).get("experiment_id") or experiment_id,
        assessment=(verdict or {}).get("assessment"),
    )
