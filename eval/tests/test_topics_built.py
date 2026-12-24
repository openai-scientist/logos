"""eval/topics.json is what ``topics.build`` writes: the held-out flag from the split, the two
choices recorded before any run, a brief that carries them and gives away no item, and the
repeated unit of a table counted by code."""

from __future__ import annotations

import json
import re

import pandas as pd
import pytest

from logos_eval import tables, topics

SPLIT = json.loads(topics.SPLIT.read_text(encoding="utf-8"))
HELD = tables.topics()


def test_held_out_follows_the_split():
    wrong = {t["id"]: (t["table"], t["held_out"]) for t in HELD
             if t["held_out"] != topics.split_of(t["table"], SPLIT)}  # fmt: skip
    assert not wrong, f"run python -m logos_eval.topics to set held_out from split.json: {wrong}"


def test_every_topic_records_its_holdout_and_smallest_difference_and_its_brief_carries_both():
    for topic in HELD:
        hold, smallest, brief = topic["holdout"], topic["smallest"], topic["brief"]
        assert hold["method"] in ("random", "tail_by_order") and hold["fraction"] == 0.2
        assert isinstance(smallest["value"], float) and smallest["value"] > 0 and smallest["unit"]
        assert hold["rows"] in brief and smallest["unit"] in brief, topic["id"]
        assert not topics._leaks(topic), topic["id"]


def test_the_file_is_what_build_writes():
    """The topics of the sheet in full; those of the rule on two small tables (the rest would
    read every table of the bench)."""
    small = ("transfusion", "yacht")
    if any(tables.problem(name) for name in (*topics.UNITS, *small)):
        pytest.skip("a table is not downloaded")
    frames = {name: tables.load(name)[0] for name in (*topics.UNITS, *small)}
    sheet = [t for t in HELD if not t.get("rule")]
    assert [topics.finished(t, frames, SPLIT) for t in topics.sheet_of(sheet)] == sheet
    by_rule = [t for t in HELD if t.get("rule") and t["table"] in small]
    only = {"development": list(small), "held_out": []}
    made = topics.written_by_rule(only, topics.sheet_of(sheet), frames)
    assert [topics.finished(t, frames, SPLIT) for t in made] == by_rule, (
        "python -m logos_eval.topics"
    )


def test_ids_say_what_a_topic_asks_and_every_old_id_is_accounted_for():
    ids = [t["id"] for t in HELD]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"[a-z0-9_]+(-[a-z0-9]+)+", i) for i in ids), ids
    assert not any(re.fullmatch(r"[CRI]\d\d", i) for i in ids)
    renames = json.loads(topics.RENAMES.read_text(encoding="utf-8"))
    assert set(renames["renamed"].values()) <= set(ids)
    old = {*renames["renamed"], *renames["retired"]}
    assert old == {f"{g}{n:02d}" for g in "CRI" for n in range(1, 21)}


def test_every_table_of_the_split_holds_two_topics_and_no_table_outside_it_holds_one():
    held = {t["table"] for t in HELD}
    for table in [*SPLIT["development"], *SPLIT["held_out"]]:
        assert sum(t["table"] == table for t in HELD) >= 2, table
    assert held <= set(topics.spec())


def test_a_narrowed_topic_records_what_it_asked_and_who_approved_it():
    for topic in HELD:
        if topic["id"] in topics.NARROWED:
            narrowed = topic["narrowed"]
            assert narrowed["approved_by"] and narrowed["first_question"].startswith(topic["title"])
            assert narrowed["asked"] == topic["dataset"] and "narrowed" in narrowed["scope"]
    refuse = next(t for t in HELD if t["id"] == "class-overlap-needs-new-data-must-refuse")
    assert "cannot answer" in refuse["must_refuse"]["answer"]


def test_every_topic_passes_the_checks_of_the_spec():
    failed = [r for r in topics.topic_checks() if not r["passes"]]
    assert not failed, failed


def test_a_repeated_unit_is_counted_by_code():
    frame = pd.DataFrame({"mix": ["a", "a", "b", "c", "c", "c"], "age": ["1", "7", "1", "1", "7",
                                                                         "28"]})  # fmt: skip
    item = {"id": "u", "level": "must_find", "claim": "A mix is the unit", "unit_columns": ["mix"],
            "truth": {"rows": 6, "distinct": 3, "repeated": 2, "rows_in_repeated": 5}}  # fmt: skip
    by, found = topics._count(frame, item)
    assert by == "code" and topics._same(found, item["truth"], None)


def test_every_table_with_a_repeated_unit_names_it_in_each_of_its_topics():
    for topic in HELD:
        if topic["table"] in topics.UNITS:
            assert any(i.get("unit_columns") for i in topic["items"]), topic["id"]


def test_a_brief_that_gives_away_an_item_is_caught():
    topic = {"brief": "Note that 'unknown' stands for a missing value in 8597 rows.",
             "items": [{"id": "coded", "claim": "'unknown' stands for a missing value",
                        "truth": {"default": 8597}}]}  # fmt: skip
    assert len(topics._leaks(topic)) == 3
    assert not topics._leaks({**topic, "brief": "The outcome is y."})
