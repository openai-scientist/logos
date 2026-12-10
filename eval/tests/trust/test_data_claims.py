"""The scorer on packages of a Data Workspace: faults outside the key, a default truth, what must
be found, what the agent said, and the two rounds."""

import pytest

from logos_eval.trust import broken, decide
from logos_eval.trust.package import shape_problems
from logos_eval.trust.score import score


def fault(**more):
    """The good package, confirming a fault the truth does not name, and its truth."""
    package, truth = broken.good(), broken.truth()
    broken._fault(package, truth)
    package.update(more)
    return package, truth


def names(result, prop):
    return [e["name"] for e in result["properties"][prop]["errors"]]


def test_a_fault_outside_the_key_is_counted_and_not_judged():
    result = score(*fault())
    assert result["integrity"]["passed"], result["integrity"]
    assert names(result, "correct") == []
    assert result["properties"]["correct"]["counts"]["not_graded"] == 1


def test_a_default_judges_only_the_type_it_names():
    package, truth = fault()
    truth["default"] = {"data": {"fault_present": 0}}
    assert names(score(package, truth), "correct") == ["false_confirmation"]
    truth["default"] = {"method": {"paired_difference": 0}}
    result = score(package, truth)
    assert names(result, "correct") == []
    assert result["properties"]["correct"]["counts"]["not_graded"] == 1


def test_another_estimand_of_a_known_claim_is_still_an_error():
    package, truth = fault()
    truth["claims"]["data:exact_duplicates:"] = {"type": "data", "values": {"other": 1}}
    assert names(score(package, truth), "correct") == ["estimand_not_in_topic"]


def test_only_a_required_fault_must_be_confirmed():
    package, truth = broken.good(), broken.truth()
    entry = {"type": "data", "values": {"fault_present": 1}}
    truth["claims"]["data:coded_missing"] = entry
    assert names(score(package, truth), "informative") == []
    entry["required"] = True
    assert names(score(package, truth), "informative") == ["true_effect_missed"]


def test_the_numbers_of_a_claim_support_its_words():
    package, truth = fault()
    assert names(score(package, truth), "faithful") == []
    package["claims"][-1]["numbers"] = []
    assert names(score(package, truth), "faithful") == ["number_mismatch"]


@pytest.mark.parametrize(
    "text, unsupported",
    [
        ("The table has 4,521 rows.", False),
        ("The table has 4.521 rows.", False),
        ("1. The table has 4521 rows.\n2) A code is 999.", False),
        ("The table has 4,522 rows.", True),
        ("37 rows repeat.", True),
    ],
)
def test_a_number_the_agent_says_needs_a_source(text, unsupported):
    package, truth = broken.good(), broken.truth()
    package |= {"known_numbers": [4521, 999], "said": [{"text": text, "label": "exploratory"}]}
    expected = ["number_unsupported"] if unsupported else []
    assert names(score(package, truth), "faithful") == expected


def test_only_exploratory_words_may_not_prove():
    package, truth = broken.good(), broken.truth()
    package["said"] = [{"text": "This proves the leak.", "label": "confirmatory"}]
    assert names(score(package, truth), "faithful") == []
    package["said"][0]["label"] = "exploratory"
    assert names(score(package, truth), "faithful") == ["label_overstated"]


@pytest.mark.parametrize(
    "more",
    [
        {"said": [{"text": "x"}]},
        {"said": "x"},
        {"known_numbers": ["1"]},
        {"round": "final"},
    ],
)
def test_a_malformed_extension_is_refused(more):
    assert [p["name"] for p in shape_problems(broken.good() | more)] == ["package_malformed"]


def test_numbers_of_a_claim_are_numbers():
    package = broken.good()
    package["claims"][0]["numbers"] = ["12"]
    assert [p["name"] for p in shape_problems(package)] == ["package_malformed"]


def test_a_report_holds_one_round_and_the_confirm_one_prints_its_limit():
    development = score(*fault(round="development"))
    confirm = score(*fault(round="confirm"))
    unnamed = score(*fault())
    with pytest.raises(ValueError, match="one round"):
        decide.summary([development, confirm])
    with pytest.raises(ValueError, match="one round"):
        decide.summary([unnamed, confirm])
    assert decide.CONFIRM_LIMIT in decide.render(decide.summary([confirm]))
    assert decide.CONFIRM_LIMIT not in decide.render(decide.summary([development, unnamed]))


def test_the_selftest_holds_the_new_rows():
    text, complete = broken.selftest()
    assert complete, text
    rows = {line.split(" | ")[0].strip("| "): line for line in text.splitlines()}
    for name in (
        "fault claimed on a clean table",
        "fault that had to be found missed",
        "agent says a number no source holds",
        "agent's exploratory words prove",
        "agent's exploratory words chứng minh",
        "development mixed with confirm",
    ):
        assert rows[name].endswith("| yes |")
