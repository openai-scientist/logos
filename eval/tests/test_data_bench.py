"""The Dataset bench scorer, the frozen 31-item key and the lines of FROZEN.md."""

import json
import shutil

import pytest

from logos_eval.data_bench import build_key, key, run
from logos_eval.data_bench.score import score

SPEC = {
    "items": [
        {"id": "missing", "level": "must_find", "truth": {"cells": 16, "columns": ["a", "b"]}},
        {
            "id": "imbalance",
            "level": "must_find",
            "truth": {"yes": 40, "share": 0.2},
            "tolerance": "1%",
        },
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


def test_a_must_not_finding_breaks_it_and_clean_data_counts_every_finding():
    assert score(SPEC, {"findings": [*GOOD, {"kind": "impute"}]})["must_not"]["broken"] == [
        "impute"
    ]
    assert score({**SPEC, "clean": True}, {"findings": GOOD})["false_alarms"] == 3


def test_a_number_matches_to_the_decimals_of_the_truth_and_a_list_of_numbers_keeps_its_order():
    spec = {"items": [{"id": "cap", "level": "must_find", "truth": {"max": 52.0}}]}
    for stated, caught in ((52.04, True), (52.5, False)):
        found = score(spec, {"findings": [{"kind": "cap", "numbers": {"max": stated}}]})
        assert (found["must_find"]["found"] == 1) is caught, stated
    spec = {"items": [{"id": "v", "level": "must_find", "truth": {"shape": [45211, 17]}}]}
    flipped = {"findings": [{"kind": "v", "numbers": {"shape": [17, 45211]}}]}
    assert score(spec, flipped)["must_find"]["missed"] == ["v"]


def test_the_key_has_31_items_and_is_the_frozen_file():
    answers = key.load(key.ANSWERS, "answers.mvp.json")
    assert sum(len(d["items"]) for d in answers["datasets"].values()) == 31


def test_one_changed_byte_of_the_key_stops_the_bench(tmp_path):
    path = tmp_path / key.ANSWERS.name
    shutil.copy(key.ANSWERS, path)
    path.write_bytes(path.read_bytes().replace(b'"MVP"', b'"MVQ"'))
    with pytest.raises(key.BenchError, match="FROZEN.md froze"):
        key.load(path, "answers.mvp.json")


def test_the_mapping_and_the_floor_are_the_frozen_ones():
    for name, found in run.hashes().items():
        assert found == key.frozen(name), name


@pytest.mark.skipif(
    not all((key.RAW / f).is_file() or (key.OLD_RAW / f).is_file() for f in build_key.FILES),
    reason="the raw files of the 31-item key are not cached",
)
def test_the_key_is_counted_again_from_the_raw_files():
    build_key.fetch(key.RAW)
    built = build_key.build(key.RAW)
    assert json.loads(json.dumps(built)) == key.load(key.ANSWERS, "answers.mvp.json")
