from logos_engine.harness import (
    Actor,
    CheckResult,
    ContractItem,
    ItemState,
    ItemStatus,
    evaluate,
    no_unreferenced_digits,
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
    ws.put("f", {"a": 2}, Actor.user)
    assert evaluate([item], ws, prev)["x"].state is ItemState.green


def test_digit_check_names_the_digit():
    r = no_unreferenced_digits("pay rose by 12 percent ({{ref:h2.est}})", allowed=lambda t: False)
    assert not r.ok and "12" in r.reason


def test_digit_check_ignores_references_and_allowed_numbers():
    assert no_unreferenced_digits("rose ({{ref:h2.est}})", allowed=lambda t: False).ok
    assert no_unreferenced_digits("in 2024", allowed=lambda t: t == "2024").ok


def test_references_resolve_lists_the_missing():
    r = references_resolve(["a", "b", "c"], {"a"})
    assert not r.ok and "b" in r.reason and "c" in r.reason
    assert references_resolve(["a"], {"a"}).ok
