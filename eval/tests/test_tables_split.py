"""The 45 tables of spec 5: the spec sheet, the sources, the split and its hash agree with the
rule, after the input audit's removals and replacements."""

import hashlib
import json
import random
import sys

import pytest

from logos_eval import tables

sys.path.insert(0, str(tables.ROOT / "eval" / "tables"))
import build  # noqa: E402

SPEC = json.loads(build.SPEC.read_text(encoding="utf-8"))["tables"]
SPLIT = json.loads(build.SPLIT.read_text(encoding="utf-8"))
SOURCES = json.loads(build.SOURCES.read_text(encoding="utf-8"))
OLD = set(build.OLD)
NEW = {n for n in tables.OPENML_SETS if n not in build.OPENML_OLD} | set(tables.UCI_NEW)


def test_spec_sheet_has_one_full_row_per_table():
    names = [r["table"] for r in SPEC]
    assert len(names) == len(set(names)) == 45
    assert set(names) == OLD | NEW and len(NEW) == 27 and len(tables.UCI_NEW) == 18
    assert not set(names) & (set(build.REMOVED) | set(build.LEFT_45))
    for r in SPEC:
        assert len(r["sha256"]) == len(r["documentation_sha256"]) == 64
        assert r["rows"] > 0 and r["columns"] > 1 and 0 <= r["missing_share"] < 1
        assert r["outcome_type"] in {"binary", "multiclass", "continuous", "imbalanced"}
        assert r["licence"] and r["domain"]


def test_every_table_has_traceable_sources():
    assert SOURCES["built_with"]["pandas"]
    assert set(SOURCES["tables"]) == OLD | NEW
    for name, s in SOURCES["tables"].items():
        assert s["licence"] and s["licence"] != "Public" and s["licence_evidence"]
        assert s["paid_batches"] == (s["licence"] != build.UNCLEAR)
        if name not in build.GENERATED:
            assert s["url"] and s["id"] and s["version"] and s["files"]
            assert all(len(f["sha256"]) == 64 for f in s["files"])
    # a table whose licence no source states leaves the 45, with the evidence of the search
    assert not {n for n, s in SOURCES["tables"].items() if not s["paid_batches"]}
    assert {"california", "diabetes", "electricity"} <= set(SOURCES["removed"])


def test_dropped_columns_are_gone():
    for name, structure in build.STRUCTURE.items():
        if name in tables.OPENML_SETS and structure.get("dropped"):
            row = next(r for r in SPEC if r["table"] == name)
            header = tables.paths(name)[0].open(encoding="utf-8").readline().strip()
            assert not set(structure["dropped"]) & set(header.split(",")), row["table"]


def test_split_is_the_spec_rule_and_its_hash_holds():
    body = {k: v for k, v in SPLIT.items() if k != "sha256"}
    assert hashlib.sha256(build.canonical(body)).hexdigest() == SPLIT["sha256"]
    dev, held = set(SPLIT["development"]), set(SPLIT["held_out"])
    assert len(dev) == 26 and len(held) == 19 and not dev & held and dev | held == OLD | NEW
    assert {"wine_quality", "airfoil"} <= dev
    want = sorted(random.Random(SPLIT["seed"]).sample(sorted(NEW), 19 - len(build.HELD_OLD)))
    assert SPLIT["held_out_new"] == want and held == set(build.HELD_OLD) | set(want)


def test_frozen_hashes_cover_the_new_tables():
    frozen = tables.frozen()
    for r in SPEC:
        assert frozen[r["table"]] == (r["sha256"], r["documentation_sha256"])


@pytest.mark.skipif(not tables.PUBLIC.is_dir(), reason="the public tables are not fetched")
def test_cached_new_tables_are_the_frozen_ones():
    assert {n: tables.problem(n) for n in sorted(NEW)} == dict.fromkeys(sorted(NEW))


@pytest.mark.skipif(not tables.PUBLIC.is_dir(), reason="the public tables are not fetched")
def test_arff_cells_carry_no_quotes():
    for name in ("wilt", "fps_benchmark"):
        assert '"""' not in tables.paths(name)[0].read_text(encoding="utf-8")
