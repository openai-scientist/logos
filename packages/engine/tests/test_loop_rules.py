"""The shared loop rules: final-turn projection, result cap, identical-call memo."""

from logos_engine import loop_rules as rules


def test_final_turn_when_the_projection_passes_the_budget():
    messages = [{"role": "user", "content": "x" * 4000}]  # about 1000 tokens
    kw = {"messages": messages, "reply_cap": 100, "turn": 1, "max_turns": 12}
    assert rules.needs_final_turn(used=0, budget=2000, **kw) is False
    assert rules.needs_final_turn(used=1000, budget=2000, **kw) is True


def test_final_turn_on_the_last_allowed_turn():
    kw = {"used": 0, "messages": [], "reply_cap": 0, "budget": 10**6, "max_turns": 3}
    assert rules.needs_final_turn(turn=2, **kw) is False
    assert rules.needs_final_turn(turn=3, **kw) is True


def test_final_notice_and_forced_choice_name_the_tool():
    assert "submit" in rules.final_notice("submit")["content"]
    assert rules.forced_choice("submit") == {"type": "function", "function": {"name": "submit"}}


def test_cap_result_keeps_short_text_and_marks_a_cut():
    assert rules.cap_result("abc", 5) == "abc"
    cut = rules.cap_result("a" * 20, 5)
    assert cut.startswith("aaaaa…") and "20 chars" in cut


def test_call_memo_matches_canonical_arguments():
    memo = rules.CallMemo()
    memo.add("read", {"b": 1, "a": [1, 2]}, 2)
    assert memo.seen("read", {"a": [1, 2], "b": 1}) == 2
    assert memo.seen("read", {"a": [1], "b": 1}) is None and memo.seen("search", {"b": 1}) is None
    assert "turn 2" in memo.pointer(2)["repeated"]
