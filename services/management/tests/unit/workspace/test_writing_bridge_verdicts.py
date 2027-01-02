"""The writing bridge carries Execution's locked verdicts: the rule's conclusion read against
what the hypothesis claims, so an equivalence that holds is not judged again as "not shown"."""

import pytest

from management.workspace.writing.bridge import _verdict


@pytest.mark.parametrize(
    ("form", "conclusion", "expected"),
    [
        ("performance", "better_meaningful", "supported"),
        ("performance", "worse", "contradicted"),
        ("performance", "equivalent", "trivial"),
        ("performance", "inconclusive", "not_shown"),
        ("equivalence", "equivalent", "equivalent"),
        ("equivalence", "better_meaningful", "contradicted"),
        ("equivalence", "better_size_unclear", "not_shown"),
    ],
)
def test_the_rule_conclusion_is_read_against_the_claim(form, conclusion, expected):
    read = {"conclusion": conclusion, "text": "the rule's words"}
    v = _verdict("H1", "A2", read, form, [0.1, 0.2], "the locked rule")
    assert v["verdict"] == expected
    assert v["analysis_ids"] == v["comparison_ids"] == ["A2"]
    assert "95% interval 0.1 to 0.2" in v["reason"]


@pytest.mark.parametrize(
    ("interval", "expected"),
    [([0.0010, 0.0034], "not_shown"), ([0.0025, 0.0034], "contradicted"),
     ([-0.0034, -0.0010], "not_shown"), ([-0.0034, -0.0025], "contradicted")],
)  # fmt: skip
def test_a_loss_that_crosses_the_margin_leaves_an_equivalence_open(interval, expected):
    read = {"conclusion": "worse", "text": "Worse"}
    v = _verdict("H2", "A6", read, "equivalence", interval, "the locked rule", margin=0.002)
    assert v["verdict"] == expected
    assert _verdict("H1", "A3", read, "performance", interval, "r", margin=0.002)["verdict"] == (
        "contradicted"
    )
