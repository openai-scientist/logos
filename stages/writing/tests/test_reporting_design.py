"""The reporting checklists of a study include the standards the Writing Bank ties to its design:
a records study the bank ties to STROBE answers STROBE whatever its claim."""

from __future__ import annotations

from types import SimpleNamespace

from logos_writing.package.reporting import standards_for
from logos_writing.steps.common import design_standards


def _spec(claim_kind: str, methods=("observational_evaluation",)):
    return SimpleNamespace(
        claim_kind=claim_kind, classification=SimpleNamespace(methods=list(methods), design=None)
    )


def test_the_designs_standard_is_answered_beside_those_the_record_names():
    assert standards_for(_spec("predictive")) == ("TRIPOD+AI",)
    assert standards_for(_spec("predictive"), ["std.strobe"]) == ("TRIPOD+AI", "STROBE")
    # one the record already names is not listed twice
    assert standards_for(_spec("associative"), ["STROBE statement"]) == ("STROBE",)


def test_the_standards_follow_the_design_chosen_at_the_frame_else_the_plans():
    bank = SimpleNamespace(
        collections={
            "designs": [{"id": "rd.records", "standards": ["std.strobe"]}],
            "standards": [{"id": "std.strobe", "name": "STROBE"}],
        },
        designs={},
    )
    pkg = SimpleNamespace(
        protocol=SimpleNamespace(
            specification=SimpleNamespace(classification=SimpleNamespace(design="rd.records"))
        )
    )
    assert design_standards(bank, pkg) == ["STROBE"]
    assert design_standards(None, pkg) == []
