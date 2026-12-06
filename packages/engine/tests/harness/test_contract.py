import pytest

from logos_engine.context import Answer
from logos_engine.harness import (
    Actor,
    CheckResult,
    ContractItem,
    ItemState,
    ItemStatus,
    evaluate,
    no_unreferenced_digits,
    prose_numbers,
    references_resolve,
)


def _boom(ws):
    return CheckResult(1 / 0 > 0)


def _green(ws):
    return CheckResult(True)


def test_raising_check_turns_red_with_type(ws):
    status = evaluate([ContractItem("x", "f", _boom)], ws, {})
    assert status["x"].state is ItemState.red
    assert status["x"].reason == "check raised ZeroDivisionError"


def test_needs_you_stays_until_a_user_put(ws):
    prev = {"x": ItemStatus(key="x", state="needs_you", reason="budget")}
    item = ContractItem("x", "f", _green)
    assert evaluate([item], ws, prev)["x"].state is ItemState.needs_you
    ws.put("f", {"a": 1}, Actor.agent)
    assert evaluate([item], ws, prev)["x"].state is ItemState.needs_you
    given = Answer(option_id="pick", label="pick", text="", by="researcher", gate_id="g1")
    ws.put("f", {"a": 2}, Actor.user, answer=given)
    assert evaluate([item], ws, prev)["x"].state is ItemState.green


def test_digit_check_names_the_digit():
    r = no_unreferenced_digits("pay rose by 12 percent ({{ref:h2.est}})", allowed=lambda t: False)
    assert not r.ok and "12" in r.reason


def test_digit_check_ignores_references_and_allowed_numbers():
    assert no_unreferenced_digits("rose ({{ref:h2.est}})", allowed=lambda t: False).ok
    assert no_unreferenced_digits("in 2024", allowed=lambda t: t == "2024").ok


@pytest.mark.parametrize(
    ("text", "typed", "ok"),
    [
        # a number the agent wrote as a result is still refused (positive control)
        ("pay rose by 12 percent", [], False),
        ("G3 rose by 12 percent", [], False),
        ("the estimate for H1 is 0.4", [], False),
        # a number inside a name of an object names it
        ("G3 differs by group, as G1 and G2 do; H1 holds", [], True),
        ("G3, G1 and G2 are grades ({{ref:h1.est}})", [], True),
        # a name is matched whole: G30 is not the column G3
        ("the column G30 rose", [], False),
        # a number the researcher typed is theirs; another is not
        ("a pass mark of 10 is yours", ["pass at 10"], True),
        ("a pass mark of 11 is yours", ["pass at 10"], False),
    ],
)
def test_prose_numbers_refuses_a_result_and_lets_a_name_or_the_researchers_number_pass(
    text, typed, ok
):
    assert prose_numbers(text, ["G1", "G2", "G3", "H1"], typed).ok is ok


def test_references_resolve_lists_the_missing():
    r = references_resolve(["a", "b", "c"], {"a"})
    assert not r.ok and "b" in r.reason and "c" in r.reason
    assert references_resolve(["a"], {"a"}).ok
