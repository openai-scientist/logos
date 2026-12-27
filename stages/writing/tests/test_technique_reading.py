"""Each Writing Bank technique of a step the plan took is read against the plan and the record:
the writer is given only those that apply, with their ground; a draft "yes" stands only when a
second reader bears it out; what cannot be settled is a checklist suggestion."""

from __future__ import annotations

from types import SimpleNamespace

from logos_writing.steps.bank_writing import _read_techniques
from logos_writing.technique_reading import (
    TECHNIQUES_A_CALL,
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


def _many(n: int, section: str = "introduction") -> list[dict]:
    return [
        {"id": f"tq.{k}", "name": f"T{k}", "status": "draft", "section": section, "step": "s1"}
        for k in range(n)
    ]


def _answers(seen: list):
    """A reader that applies each technique it is given, and a second one that agrees."""

    def ask(ctx, name, *, role, system, task, schema, check):
        seen.append((name, len(task["techniques"]), [p["paragraph_id"] for p in task["plan"]]))
        ref = task["plan"][0]["paragraph_id"]
        if schema is TechniqueRead:
            out = schema.model_validate(
                {"readings": [_reading(t["key"], "yes", (ref,)) for t in task["techniques"]]}
            )
            assert check(out, False) == []
            return out, []
        verdicts = [{"key": r["key"], "agree": True} for r in task["readings"]]
        return SecondTechniqueRead.model_validate({"verdicts": verdicts}), []

    return ask


def test_the_techniques_of_a_long_section_are_read_in_parts_each_once():
    """COIL run c8ae194c: forty techniques of the Introduction in one answer, 65 seconds, and
    their check 43 more."""
    plan = [
        {"paragraph_id": f"{s}-1", "section_id": s, "job": "x", "moves": ["m1"]}
        for s in ("introduction", "discussion")
    ]
    seen: list = []
    table = read_techniques(
        _answers(seen), CTX, _many(30) + _many(3, "discussion"), plan, STUDY, {}
    )
    assert [r["applies"] for r in table] == ["yes"] * 33
    assert len({r["key"] for r in table}) == 33
    # Each part holds its own techniques and the paragraphs of its own section only.
    assert sorted(x for x in seen if "check" not in x[0]) == [
        ("technique-read-discussion", 3, ["discussion-1"]),
        *(
            (f"technique-read-introduction-{k + 1}", len(part), ["introduction-1"])
            for k, n in enumerate(range(0, 30, TECHNIQUES_A_CALL))
            if (part := range(30)[n : n + TECHNIQUES_A_CALL])
        ),
    ]


def test_a_reading_begun_with_its_section_is_taken_up_unless_the_section_changed():
    from logos_writing.parallel import Ahead
    from logos_writing.technique_reading import begin_reading

    ctx = SimpleNamespace(settings=SimpleNamespace(verify_model_role="review", parallel_calls=4))
    plan = [
        {"paragraph_id": f"{s}-1", "section_id": s, "job": "x", "moves": ["m1"]}
        for s in ("introduction", "discussion")
    ]
    seen: list = []
    ask = _answers(seen)
    with Ahead(ctx) as ahead:
        for p in plan:
            begin_reading(
                ahead, ask, ctx, p["section_id"], _many(2, p["section_id"]), [p], STUDY, {}
            )
        # The Discussion was planned again after its reading began.
        settled = [plan[0], {**plan[1], "job": "another"}]
        items = _many(2) + _many(2, "discussion")
        table = read_techniques(ask, ctx, items, settled, STUDY, {}, ahead=ahead)
    assert [r["applies"] for r in table] == ["yes"] * 4
    reads = [name for name, *_ in seen if "check" not in name]
    assert sorted(reads) == [
        "technique-read-discussion",
        "technique-read-discussion",
        "technique-read-introduction",
    ]
