from __future__ import annotations

from logos_hypothesis.llm.parsing import strip_thinking_tags


def test_strip_thinking_tags() -> None:
    assert strip_thinking_tags("<think>x</think>answer") == "answer"
    assert strip_thinking_tags("<think>never closed") == ""
    assert strip_thinking_tags("[thinking] hmm\n\nanswer") == "answer"


def test_clean_text_is_returned_unchanged() -> None:
    text = "def f():\n    pass\n\n\ndef g():\n    pass\n"
    assert strip_thinking_tags(text) == text
    assert strip_thinking_tags("") == ""
