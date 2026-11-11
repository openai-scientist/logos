"""A question in plain words: a rewrite is kept only when it says what the words of code said."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from logos_engine.context import AskOption
from logos_engine.harness.calls import system_of

from logos_dataset import plain

QUESTION = "Decision: confirm what RemoteWork means. The data shows 480 rows."
OPTIONS = [
    AskOption(id="approve", label="Approve (recommended)", description="The agent goes ahead."),
    AskOption(id="reject", label="Reject", description="Nothing is run."),
]
HEADER = "Key column"


def said(**changes: Any) -> dict[str, Any]:
    base = {
        "question": "Is it right that RemoteWork tells where people work, in 480 rows?",
        "options": [
            {"id": "approve", "label": "Yes (recommended)", "description": "Keep this meaning."},
            {"id": "reject", "label": "No", "description": "Change it first."},
        ],
    }
    return {**base, **changes}


def test_a_rewrite_that_says_the_same_is_kept():
    assert plain.problems(QUESTION, OPTIONS, HEADER, said()) == []
    question, options = plain.kept_or_original(QUESTION, OPTIONS, HEADER, said())
    assert question.startswith("Is it right") and options[0].label == "Yes (recommended)"


def test_a_changed_number_gives_back_the_words_of_code():
    other = said(question="Is it right that RemoteWork tells where people work, in 481 rows?")
    assert any("numbers" in p for p in plain.problems(QUESTION, OPTIONS, HEADER, other))
    assert plain.kept_or_original(QUESTION, OPTIONS, HEADER, other) == (QUESTION, OPTIONS)


def test_a_lost_column_name_gives_back_the_words_of_code():
    other = said(question="Is it right that the work column tells where people work, in 480 rows?")
    assert any("RemoteWork" in p for p in plain.problems(QUESTION, OPTIONS, HEADER, other))
    assert plain.kept_or_original(QUESTION, OPTIONS, HEADER, other) == (QUESTION, OPTIONS)


def test_other_ids_a_new_number_in_an_option_and_a_broken_frame_are_each_refused():
    ids = said(options=[{**o, "id": "x" + o["id"]} for o in said()["options"]])
    assert plain.problems(QUESTION, OPTIONS, HEADER, ids)
    number = said()
    number["options"][1]["description"] = "Change it first; 99 rows wait."
    assert any("number" in p for p in plain.problems(QUESTION, OPTIONS, HEADER, number))
    unmarked = said()
    unmarked["options"][0]["label"] = "Yes"
    assert any("recommended" in p for p in plain.problems(QUESTION, OPTIONS, HEADER, unmarked))
    assert plain.problems(QUESTION, OPTIONS, HEADER, {"question": 1}) != []


async def test_the_model_rewrite_is_used_when_it_passes_and_dropped_when_it_does_not(monkeypatch):
    ctx = SimpleNamespace(settings=SimpleNamespace(plain_questions=True))
    answers = [said(), said(question="Is it right, in 999 rows?")]

    async def run_call(ctx, spec, **kwargs):
        out = answers.pop(0)
        return SimpleNamespace(output=SimpleNamespace(**out))

    monkeypatch.setattr(plain, "call", run_call)
    question, _ = await plain.reword(ctx, QUESTION, OPTIONS, HEADER)
    assert question.startswith("Is it right that RemoteWork")
    assert await plain.reword(ctx, QUESTION, OPTIONS, HEADER) == (QUESTION, OPTIONS)


async def test_with_the_setting_off_no_model_is_asked(monkeypatch):
    ctx = SimpleNamespace(settings=SimpleNamespace(plain_questions=False))

    async def run_call(ctx, spec, **kwargs):
        raise AssertionError("no model call expected")

    monkeypatch.setattr(plain, "call", run_call)
    assert await plain.reword(ctx, QUESTION, OPTIONS, HEADER) == (QUESTION, OPTIONS)


async def test_the_prompt_of_the_rewrite_holds_every_rule_word_for_word(monkeypatch):
    ctx = SimpleNamespace(settings=SimpleNamespace(plain_questions=True))
    seen: dict[str, Any] = {}

    async def run_call(ctx, spec, **kwargs):
        seen.update(kwargs, spec=spec)
        return None  # no answer passes: the words of code stand

    monkeypatch.setattr(plain, "call", run_call)
    assert await plain.reword(ctx, QUESTION, OPTIONS, HEADER) == (QUESTION, OPTIONS)
    system = system_of(seen["spec"], seen["system"])  # the call builds the prompt this way
    assert seen["spec"].rules == plain.RULES
    assert all(f"- {rule.text}" in system for rule in plain.RULES)
