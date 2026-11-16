import json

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
from logos_engine.store import encode


def _boom(ws):
    return CheckResult(1 / 0 > 0)


def _green(ws):
    return CheckResult(True)


def test_raising_check_turns_red_with_type(ws):
    status = evaluate([ContractItem("x", "f", _boom)], ws, {})
    assert status["x"].state is ItemState.red
    assert status["x"].reason == "check raised ZeroDivisionError"


def test_raising_check_does_not_stop_the_other_items(ws):
    status = evaluate([ContractItem("x", "f", _boom), ContractItem("y", "g", _green)], ws, {})
    assert status["y"].state is ItemState.green


def test_needs_you_stays_until_a_user_put(ws):
    prev = {"x": ItemStatus(key="x", state="needs_you", reason="budget")}
    item = ContractItem("x", "f", _green)
    assert evaluate([item], ws, prev)["x"].state is ItemState.needs_you
    ws.put("f", {"a": 1}, Actor.agent)
    assert evaluate([item], ws, prev)["x"].state is ItemState.needs_you
    ws.put("f", {"a": 2}, Actor.user)
    assert evaluate([item], ws, prev)["x"].state is ItemState.green


def test_spent_tokens_carry_over(ws):
    prev = {"x": ItemStatus(key="x", state="red", reason="r", spent_tokens=70)}
    assert evaluate([ContractItem("x", "f", _green)], ws, prev)["x"].spent_tokens == 70


def test_not_applicable_is_its_own_state(ws):
    item = ContractItem("x", "f", lambda ws: CheckResult(True, not_applicable=True))
    assert evaluate([item], ws, {})["x"].state is ItemState.not_applicable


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


def test_workspace_versions_are_append_only(ws, ctx):
    assert ws.put("protocol", {"a": 1}, Actor.agent) == 1
    assert ws.put("protocol", {"a": 2}, Actor.user) == 2
    assert ws.get("protocol") == {"a": 2} and ws.history("protocol") == [1, 2]
    assert ctx.writes["protocol.v1.json"] == {"a": 1}
    assert ctx.writes["protocol.v2.json"] == {"a": 2}
    assert ws.get("missing") is None and ws.history("missing") == []


def test_a_number_none_or_text_is_saved_as_json_the_store_can_write(ws, ctx):
    for name, value in (("kappa", 0.4), ("empty", None), ("flag", True), ("label", "x")):
        ws.put(name, value, Actor.agent)
        assert json.loads(encode(ctx.writes[f"{name}.v1.json"])) == value


def test_an_object_reads_in_the_step_that_put_it_as_a_later_step_reloads_it(ws):
    """A list built in the order of a mapping's keys must be the same in both steps."""
    words = {"race": "before", "age": "before"}
    ws.put("timing", {"words": words, "pair": ("a", "b")}, Actor.user)
    held = ws.get("timing")
    reloaded = json.loads(encode(held).decode())
    assert list(held["words"]) == list(reloaded["words"]) == ["age", "race"]
    assert held == reloaded and held["pair"] == ["a", "b"]
    # the stored version shares nothing with the caller's object
    words["sex"] = "before"
    assert "sex" not in ws.get("timing")["words"]
    # positive control: the caller's own mapping keeps the order it was written in
    assert list(words) == ["race", "age", "sex"]
