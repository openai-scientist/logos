import json

import pytest

from logos_engine.testing.replay import ReplayLLM, shape

TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "parameters": {
            "type": "object",
            "properties": {"b": {}, "a": {}},
            "required": ["a"],
        },
    },
}
BODY = {
    "choices": [
        {
            "message": {
                "content": "hi",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "finish", "arguments": '{"a": 1}'}}
                ],
            }
        }
    ],
    "usage": {"prompt_tokens": 4, "completion_tokens": 2},
}


def record(text="hi", tools=None, tool_choice="required") -> dict:
    body = json.loads(json.dumps(BODY))
    body["choices"][0]["message"]["content"] = text
    return {
        "request": {
            "model": "m",
            "messages": [],
            "tools": tools or [TOOL],
            "tool_choice": tool_choice,
        },
        "status": 200,
        "response": body,
    }


def test_shape_lists_names_sorted_properties_required_and_choice():
    assert shape([TOOL], "required") == {
        "tools": [{"name": "finish", "properties": ["a", "b"], "required": ["a"]}],
        "tool_choice": "required",
    }


def test_replay_returns_recorded_replies_in_order():
    replay = ReplayLLM([record("one"), record("two")])
    first = replay.complete([], [TOOL])
    second = replay.complete([], [TOOL])
    assert (first.content, second.content) == ("one", "two")
    assert first.tool_calls[0].name == "finish"
    assert (first.usage.input_tokens, first.usage.output_tokens) == (4, 2)
    with pytest.raises(AssertionError):
        replay.complete([], [TOOL])


def test_replay_fails_on_a_changed_tool_schema():
    replay = ReplayLLM([record()])
    changed = json.loads(json.dumps(TOOL))
    changed["function"]["parameters"]["properties"]["c"] = {}
    with pytest.raises(AssertionError) as exc:
        replay.complete([], [changed])
    assert "finish" in str(exc.value)
    assert "properties" in str(exc.value)


def test_from_dir_reads_numbered_files(tmp_path):
    for n, text in ((10, "ten"), (2, "two"), (1, "one")):
        (tmp_path / f"{n:03d}.json").write_text(json.dumps(record(text)))
    replay = ReplayLLM.from_dir(tmp_path)
    assert [replay.complete([], [TOOL]).content for _ in range(3)] == ["one", "two", "ten"]
