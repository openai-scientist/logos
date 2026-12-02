"""Each Writing Bank technique of a step the plan took is read against the plan and the record:
the writer is given only those that apply, with their ground; a draft "yes" stands only when a
second reader bears it out; what cannot be settled is a checklist suggestion."""

from __future__ import annotations

from types import SimpleNamespace

from logos_writing.steps.bank_writing import _read_techniques
from logos_writing.technique_reading import (
    SecondTechniqueRead,
    TechniqueRead,
    bank_feedback,
    checklist_items,
    read_problems,
    read_techniques,
)

CTX = SimpleNamespace(settings=SimpleNamespace(verify_model_role="review"))
PLAN = [{"paragraph_id": "discussion-1", "section_id": "discussion", "job": "x", "moves": ["m2"]}]
STUDY = {"protocol": {"population": "all rows"}}


def _items():
    return [
        {"id": "tq.a", "name": "A", "status": "draft", "section": "discussion", "step": "s1"},
        {"id": "tq.b", "name": "B", "status": "draft", "section": "discussion", "step": "s1"},
        {"id": "tq.c", "name": "C", "status": "approved", "section": "discussion", "step": "s2"},
        {"id": "tq.d", "name": "D", "status": "draft", "section": "discussion", "step": "s2"},
    ]


def _ask(first: dict, agree: dict[str, bool], seen: list):
    def ask(ctx, name, *, role, system, task, schema, check):
        seen.append((name, task))
        if schema is TechniqueRead:
            out = schema.model_validate(first)
            return out, check(out, True)
        verdicts = [{"key": r["key"], "agree": agree.get(r["key"], True)} for r in task["readings"]]
        return SecondTechniqueRead.model_validate({"verdicts": verdicts}), []

    return ask


def _reading(key, applies, refs=("discussion-1",)):
    return {"key": key, "applies": applies, "ground": "the job", "refs": list(refs)}


def test_a_draft_yes_stands_only_when_a_second_reader_bears_it_out():
    seen: list = []
    first = {
        "readings": [
            _reading("discussion/s1/tq.a", "yes"),
            _reading("discussion/s1/tq.b", "yes"),
            _reading("discussion/s2/tq.c", "yes"),
            _reading("discussion/s2/tq.d", "no", refs=("protocol.nowhere",)),
        ]
    }
    agree = {"discussion/s1/tq.b": False}
    table = read_techniques(_ask(first, agree, seen), CTX, _items(), PLAN, STUDY, {})
    by = {r["technique"]: r for r in table}
    assert by["tq.a"]["applies"] == "yes" and by["tq.b"]["applies"] == "unclear"
    # an approved entry's "yes" needs no second reader; only draft ones were sent
    assert by["tq.c"]["applies"] == "yes"
    assert {r["key"] for r in seen[1][1]["readings"]} == {
        "discussion/s1/tq.a",
        "discussion/s1/tq.b",
    }
    # a "no" on a ground the record does not hold is unclear
    assert by["tq.d"]["applies"] == "unclear"
    assert any("'B'" in i for i in checklist_items(table))
    assert [f["technique"] for f in bank_feedback(table)] == ["tq.a"]


def test_code_checks_every_technique_is_read_on_a_ground_the_plan_or_record_holds():
    out = TechniqueRead.model_validate(
        {"readings": [_reading("k1", "yes", refs=()), _reading("k9", "no", refs=("nope",))]}
    )
    found = read_problems(out, ["k1", "k2"], STUDY, {}, {"discussion-1"})
    assert any("read k2" in p for p in found)
    assert any("k9 is not one of" in p for p in found)
    assert any("k1: name in refs" in p for p in found)
    assert any("holds nope" in p for p in found)


def test_the_writer_is_given_only_the_techniques_that_apply_with_their_ground():
    table = [
        {
            "technique": "tq.a",
            "section": "discussion",
            "step": "s1",
            "applies": "yes",
            "ground": "g",
        },
        {"technique": "tq.b", "section": "discussion", "step": "s1", "applies": "no", "ground": ""},
    ]
    guide = {
        "moves": [
            {
                "move": "m2",
                "steps": [{"step": "s1", "techniques": [{"id": "tq.a"}, {"id": "tq.b"}]}],
            }
        ]
    }
    (step,) = _read_techniques(guide, "discussion", table)["moves"][0]["steps"]
    assert step["techniques"] == [{"id": "tq.a", "ground": "g"}]


def test_nothing_to_read_asks_nothing():
    seen: list = []
    assert read_techniques(_ask({"readings": []}, {}, seen), CTX, [], PLAN, STUDY, {}) == []
    assert seen == []
