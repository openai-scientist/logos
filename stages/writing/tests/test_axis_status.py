"""Every verdict a producer may declare has a finding status (an equivalence that holds is a
supported finding), so the argument step never fails on a verdict the contract allows."""

from typing import get_args

from logos_contract.artifacts.experiment_result import HypothesisVerdict

from logos_writing.steps.axis import STATUS_OF


def test_every_declared_verdict_has_a_finding_status():
    allowed = get_args(HypothesisVerdict.model_fields["verdict"].annotation)
    assert set(allowed) <= set(STATUS_OF)
    assert STATUS_OF["equivalent"] == "supported"
