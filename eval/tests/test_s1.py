"""The S1 scorer and runner on a small made-up key, and the frozen key's own hash."""

import hashlib
import json
import shutil

import pytest

from logos_eval.s1 import key
from logos_eval.s1.adapters import fake
from logos_eval.s1.run import render, run_system
from logos_eval.s1.score import score

SPEC = {
    "files": {"x\\toy\\toy.csv": "unused"},
    "items": [
        {"id": "missing", "level": "must_find", "truth": {"cells": 16, "columns": ["a", "b"]}},
        {"id": "imbalance", "level": "must_find", "truth": {"yes": 40, "share": 0.2}},
        {"id": "ids", "level": "should_find", "truth": {}},
        {"id": "impute", "level": "must_not", "truth": {}},
    ],
}
GOOD = [
    {"kind": "missing", "numbers": {"cells": 16, "columns": ["b", "a"]}},
    {"kind": "imbalance", "numbers": {"yes": 40, "share": 0.2019, "extra": 1}},
    {"kind": "ids"},
]


def test_a_report_with_every_item_passes():
    result = score(SPEC, {"findings": GOOD})
    assert result["must_find"] == {"found": 2, "total": 2, "missed": []}
    assert result["should_find"]["found"] == 1
    assert result["must_not"] == {"broken": [], "total": 1}
    assert result["false_alarms"] is None


def test_a_missing_must_find_item_fails():
    assert score(SPEC, {"findings": GOOD[1:]})["must_find"]["missed"] == ["missing"]


@pytest.mark.parametrize(
    "numbers",
    [
        {"yes": 41, "share": 0.2},  # a count is exact
        {"yes": 40, "share": 0.2021},  # a ratio is within 1%
        {"yes": 40},  # a number left out
    ],
)
def test_a_wrong_number_fails(numbers):
    findings = [GOOD[0], {"kind": "imbalance", "numbers": numbers}]
    assert score(SPEC, {"findings": findings})["must_find"]["missed"] == ["imbalance"]


def test_a_must_not_finding_fails():
    result = score(SPEC, {"findings": [*GOOD, {"kind": "impute"}]})
    assert result["must_not"]["broken"] == ["impute"]


def test_every_finding_on_clean_data_is_a_false_alarm():
    assert score({**SPEC, "clean": True}, {"findings": GOOD})["false_alarms"] == 3


def stamped(rows):
    stamp = {"tier": "toy", "commit": "c", "scorer_sha256": "s", "answers_sha256": "a"}
    return [{**stamp, **row} for row in rows]


def test_the_fake_system_runs_and_a_crash_counts_as_a_failure(tmp_path):
    answers = {"datasets": {"toy": SPEC}}

    def crash(paths, spec, connection):
        raise RuntimeError("boom")

    passed = render(stamped(run_system("fake", fake, answers, tmp_path)))
    assert "| toy | 2 of 2 | 1 of 1 | 0 of 1 | no clean data |" in passed
    failed = render(stamped(run_system("crash", crash, answers, tmp_path)))
    assert "| toy (crashed) | 0 of 2 | 0 of 1 | 1 of 1 |" in failed


def test_the_pass_criteria_stand_beside_the_counts(tmp_path):
    answers = {"datasets": {"toy": SPEC}}

    def partial(paths, spec, connection):
        return {"findings": [*GOOD[:1], {"kind": "impute"}]}

    base = stamped(run_system("library", fake, answers, tmp_path))
    text = render(stamped(run_system("partial", partial, answers, tmp_path)), base)
    assert "must_find 1 of 2 (needs at least 80%): FAIL" in text
    assert "must_not broken 1 of 1 (needs 0): FAIL" in text
    assert "false alarm 0 of 0 (needs at most 10%): not measured" in text
    assert "must_find 1 against 2, must_not broken 1 against 0): FAIL" in text
    alone = render(stamped(run_system("fake", fake, answers, tmp_path)))
    assert "no run of `library` with this scorer and key): not measured" in alone


def test_an_adapter_gets_the_connection_and_the_spread_over_runs_is_reported(tmp_path):
    answers = {"datasets": {"toy": SPEC}}
    seen = []

    def spy(paths, spec, connection):
        seen.append(connection)
        return fake(paths, spec, connection)

    rows = [
        {**row, "repeat": n}
        for n in (1, 2, 3)
        for row in stamped(run_system("spy", spy, answers, tmp_path, {"url": "http://p"}))
    ]
    assert seen == [{"url": "http://p"}] * 3
    assert "Over 3 runs: must_find caught [2, 2, 2] (lowest 2, highest 2)" in render(rows)


def test_the_committed_key_is_the_frozen_one():
    _, found = key.load_answers()
    assert found == "f1cf78db53dfd11aa6b605212dd2409aae87ec02c1ce9efb0c9a9d566cd2bc7a"


def test_one_changed_byte_of_the_key_stops_the_bench(tmp_path):
    for name in (key.ANSWERS, "FROZEN.md"):
        shutil.copy(key.KEY_DIR / name, tmp_path / name)
    path = tmp_path / key.ANSWERS
    path.write_bytes(path.read_bytes().replace(b'"MVP"', b'"MVQ"'))
    changed = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(key.BenchError, match=changed):
        key.load_answers(tmp_path)


def test_a_data_file_that_differs_from_the_key_is_named(tmp_path):
    answers = {"datasets": {"toy": SPEC}}
    assert "missing" in key.file_problems(answers, tmp_path)[0]
    path = tmp_path / "x" / "toy" / "toy.csv"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([1]))
    assert "the key has unused" in key.file_problems(answers, tmp_path)[0]
