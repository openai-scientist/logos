"""The catalog of sixty topics and the held-out split."""

import json
from collections import Counter

import pytest

from logos_eval.trust import topics as t

TOPICS = t.load_topics()
SEEN = t.seen_datasets()
SPLIT = json.loads(t.SPLIT_PATH.read_text(encoding="utf-8"))
HELD = set(SPLIT["topics"])
BY_ID = {topic["id"]: topic for topic in TOPICS}


def _datasets(ids):
    return {d for i in ids for d in BY_ID[i]["datasets"]}


def test_sixty_topics_twenty_of_each_type_each_with_a_dataset():
    assert len(TOPICS) == 60 and len(BY_ID) == 60
    assert Counter(x["type"] for x in TOPICS) == {k: 20 for k in t.TYPES}
    assert all(x["datasets"] for x in TOPICS)


def test_every_label_resolves_to_the_stored_datasets():
    for topic in TOPICS:
        datasets, generator, suite = t.resolve(topic["dataset_label"], topic["id"])
        assert (datasets, generator, suite) == (
            topic["datasets"],
            topic["generator"],
            topic["suite"],
        )


def test_an_unknown_label_is_refused():
    with pytest.raises(t.TopicsError, match="no entry"):
        t.resolve("UCI Something Else", "C99")


def test_no_dataset_is_in_both_sets():
    development = set(BY_ID) - HELD
    assert not _datasets(HELD) & _datasets(development)
    assert _datasets(HELD) == set(SPLIT["datasets"])


def test_every_seen_dataset_is_development_and_comes_from_the_key():
    keys = json.loads(t.SEEN_PATH.read_text(encoding="utf-8"))["datasets"]
    assert {n for k in keys for n in t.SEEN_KEYS[k]} == SEEN
    assert not SEEN & _datasets(HELD)
    for key, entry in keys.items():
        for project in entry["projects"]:
            assert set(t.SEEN_KEYS[key]) & set(BY_ID[project]["datasets"]), (key, project)


def test_a_key_with_no_catalog_name_is_refused(tmp_path):
    path = tmp_path / "answers.json"
    path.write_text(json.dumps({"datasets": {"new": {}}}), encoding="utf-8")
    with pytest.raises(t.TopicsError, match="new"):
        t.seen_datasets(path)


def test_suite_topics_are_development_with_development_datasets_only():
    suites = {x["id"] for x in TOPICS if x["suite"]}
    assert suites == {"C20", "R20", "I18", "I20"}
    assert not suites & HELD
    assert _datasets(suites) <= _datasets(set(BY_ID) - HELD)


def test_generators_split_by_whether_a_real_dataset_comes_with_them():
    for topic_id in ("C14", "R12", "I04"):
        assert BY_ID[topic_id]["datasets"] == [f"synthetic:{topic_id}"]
    assert BY_ID["R15"]["datasets"] == ["energy_efficiency"] and BY_ID["R15"]["generator"]
    assert BY_ID["I19"]["datasets"] == ["satimage"] and BY_ID["I19"]["generator"]


def test_topics_that_share_a_dataset_are_on_the_same_side():
    for group in t.components(TOPICS):
        assert len({x["id"] in HELD for x in group}) == 1


def test_the_held_out_set_meets_the_rule():
    assert t.MIN_TOPICS <= len(HELD) <= t.MAX_TOPICS
    assert SPLIT["components"] >= t.MIN_COMPONENTS
    counts = Counter(BY_ID[i]["type"] for i in HELD)
    assert all(counts[k] >= t.MIN_PER_TYPE for k in t.TYPES)


def test_the_draw_repeats_and_the_rule_text_is_the_seed():
    assert t.draw(TOPICS, SEEN) == SPLIT
    changed = t.RULE_TEXT + "One more sentence.\n"
    assert t.seed_of(changed) != t.seed_of()
    assert t.draw(TOPICS, SEEN, changed)["rule_sha256"] != SPLIT["rule_sha256"]


def test_a_draw_that_cannot_meet_the_rule_stops_with_the_reason():
    everything_seen = {d for x in TOPICS for d in x["datasets"]}
    with pytest.raises(t.TopicsError, match="held-out topics"):
        t.draw(TOPICS, everything_seen)


def test_the_sealed_split_matches_the_recorded_hash():
    assert t.check() == t.split_digest(SPLIT)


def test_a_changed_split_no_longer_matches(tmp_path):
    changed = dict(SPLIT, topics=SPLIT["topics"][:-1])
    path = tmp_path / "split.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(t.TopicsError, match="records"):
        t.check(path)


def test_the_check_command_reports_a_match(capsys):
    assert t.main(["split", "--check"]) == 0
    assert "matches" in capsys.readouterr().out
