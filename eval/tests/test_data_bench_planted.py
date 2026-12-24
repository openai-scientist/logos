"""Planted tables and their clean twins, and the floor's counts on them, without the profiler."""

import json
import shutil

import pytest

from logos_eval import tables
from logos_eval.data_bench import key, planted, run

SMALL = ("wine", "bcw_diag", "auto_mpg")


@pytest.fixture(scope="module")
def frozen():
    return planted.frozen_key()


@pytest.mark.parametrize("table", SMALL)
def test_a_pair_is_made_again_as_frozen_and_its_counts_are_those_of_the_file(table, frozen):
    clean, made, _, entry = planted.checked_pair(table, frozen)
    assert planted.csv_bytes(clean) == tables.paths(table)[0].read_bytes()
    items = {i["id"]: i for i in planted.json_of(entry)["items"]}
    faults = entry["faults"]
    if spec := faults.get("missing_code"):
        assert spec["value"] not in set(clean[spec["column"]])
        held = (made[spec["column"]] == spec["value"]).sum()
        assert items["missing_code"]["truth"]["n_rows"] == held
    if "repeated_rows" in faults:
        assert not clean.duplicated().any()
        assert items["repeated_rows"]["truth"]["n_rows"] == made.duplicated().sum()
    if spec := faults.get("label_variant"):
        assert spec["to"] not in set(clean[spec["column"]])


def test_the_whole_planted_key_covers_every_public_table(frozen):
    assert list(frozen["datasets"]) == planted.public_tables()
    twins = {t: e["clean_sha256"] for t, e in frozen["datasets"].items()}
    assert key.digest(twins) == key.frozen("clean twins")


def test_a_changed_planted_key_stops_the_bench(tmp_path):
    path = tmp_path / "answers.json"
    shutil.copy(key.PLANTED, path)
    path.write_bytes(path.read_bytes().replace(b'"seed": ', b'"seed": 1'))
    with pytest.raises(key.BenchError, match="FROZEN.md froze"):
        key.load(path, "planted/answers.json")


def _found(kind, column, **numbers):
    return {
        "kind": kind,
        "file": "x",
        "columns": [] if column is None else [column],
        "numbers": numbers,
    }


def _stating(entry):
    """Findings that state every planted fault, in the words the mapping reads."""
    out = []
    for item in [i for i in entry["items"] if i["level"] == "must_find"]:
        n = item["truth"]["n_rows"]
        if item["id"] == "missing_code":
            out.append(_found("end_code", item["columns"][0], n_rows=n))
        elif item["id"] == "unit_mix":
            out.append(_found("extreme_values", item["columns"][0], n_beyond=n))
        elif item["id"] == "label_variant":
            out.append(_found("label_variant", item["columns"][0], n_in_variants=n))
        elif item["id"] == "repeated_rows":
            out.append(_found("exact_duplicates", None, n_duplicates=n))
    return out


def test_stating_every_fault_catches_it_and_the_same_words_on_the_twin_are_false_alarms(frozen):
    entry = planted.json_of(frozen["datasets"]["bcw_diag"])
    stated = _stating(entry)
    row = run.floor_row("bcw_diag", entry, {"planted": stated, "clean": stated})
    assert (row["caught"], row["missed"]) == (row["of"], [])
    assert row["false_alarms"] == len(stated) and row["must_not_broken"] == []
    zeros = next(i for i in entry["items"] if i["id"] == "real_zeros")
    held = [_found("missing_values", zeros["columns"][-1], n_missing=1)]
    row = run.floor_row("bcw_diag", entry, {"planted": held, "clean": []})
    assert row["must_not_broken"] == ["real_zeros"] and row["caught"] == 0


def test_the_floor_runs_each_table_and_a_crash_catches_nothing():
    for name in ("wine", "auto_mpg"):  # an absent table would read as the crash
        tables.load(name)
    seen = []

    def profiler(frames):
        seen.append({name: len(frame) for name, frame in frames.items()})
        if len(seen) == 2:
            raise RuntimeError("boom")
        dirty = frames["planted"]
        n = int(dirty.duplicated().sum())
        return {"planted": [_found("exact_duplicates", None, n_duplicates=n)], "clean": []}

    first, crashed = run.run_floor(["wine", "auto_mpg"], profiler)
    assert seen[0]["planted"] > seen[0]["clean"]
    assert (first["caught"], first["false_alarms"], first["error"]) == (1, 0, None)
    assert first["planted_sha256"] == key.frozen("planted/answers.json")
    assert crashed["caught"] == 0 and crashed["false_alarms"] is None
    assert "boom" in crashed["error"] and crashed["missed"]
    json.dumps([first, crashed])  # a row is plain JSON
