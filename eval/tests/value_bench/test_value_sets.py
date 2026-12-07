"""Building, splitting and sealing the sets."""

from __future__ import annotations

import hashlib
import json
import random

import numpy as np
import pandas as pd
import pytest
from conftest import SMALL
from scipy.stats import chi2_contingency, spearmanr

from logos_eval.s1.key import BenchError
from logos_eval.value_bench import run, sets, synth


def test_build_dev_gives_the_same_hash_again(tmp_path):
    _, first = sets.build("dev", tmp_path / "a")
    _, second = sets.build("dev", tmp_path / "b")
    assert first == second


def test_every_planted_part_is_where_the_manifest_says(small):
    _, root, manifest, _ = small
    for name, seed, rows, task, patterns in SMALL:
        made = synth.generate(name, seed, rows, task, patterns)
        answers = manifest["datasets"][name]
        dirty = made.dirty.set_index("_row")
        clean = made.clean.set_index("_row")
        errors = made.ledger[~made.ledger["kind"].isin({"duplicate", "keep_code"})]
        assert len(errors) > 0
        for r, column, shown in zip(errors["_row"], errors["column"], errors["dirty"], strict=True):
            assert str(dirty.at[r, column]) == shown
            assert str(clean.at[r, column]) != shown
        duplicates = made.ledger[made.ledger["kind"] == "duplicate"]
        assert set(duplicates["_row"]) == set(dirty.index) - set(clean.index)
        y = clean[synth.OUTCOME]
        assert spearmanr(clean[synth.POST_EVENT], y).statistic > 0.8
        hidden = clean["spend"] / clean["visits"]
        assert spearmanr(hidden, y).pvalue < 1e-6
        assert answers["post_event"] == [synth.POST_EVENT]
        assert len(answers["patterns"]) == patterns
        for p in answers["patterns"]:
            inside = y[clean[p["column"]] == p["level"]].mean()
            outside = y[clean[p["column"]] != p["level"]].mean()
            assert (inside > outside) == (p["direction"] == "+")
        # what the arm gets plus what is held out is the whole dirty table, without overlap
        given = pd.read_csv(root / "arm" / name / "data.csv")["_row"]
        held = pd.read_csv(root / "sealed" / name / "holdout.csv")["_row"]
        assert set(given).isdisjoint(held) and len(given) + len(held) == len(dirty)


def test_a_pure_noise_set_has_no_real_pattern(small):
    _, _, manifest, _ = small
    made = synth.generate("t_noise", 9, 600, "classification", 0)
    assert manifest["datasets"]["t_noise"]["patterns"] == []
    assert manifest["datasets"]["t_noise"]["pure_noise"] is True
    for column in synth.SEGMENTS:
        table = pd.crosstab(made.clean[column], made.clean[synth.OUTCOME])
        assert chi2_contingency(table).pvalue > 0.01, column


def test_a_script_sentence_not_in_the_documentation_stops_the_harness(small, tmp_path):
    out, root, manifest, _ = small
    copy = tmp_path / "dev"
    import shutil

    shutil.copytree(root, copy)
    path = copy / "sealed" / "manifest.json"
    changed = json.loads(path.read_text(encoding="utf-8"))
    script = changed["datasets"]["t_renewal"]["script"]
    script.append(["method", synth.DOCUMENT, "Impute f3 with its median."])
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(BenchError, match="does not say"):
        sets.load("dev", tmp_path)


def test_a_changed_file_stops_the_harness(small, tmp_path):
    import shutil

    _, root, _, _ = small
    shutil.copytree(root, tmp_path / "dev")
    (tmp_path / "dev" / "sealed" / "t_noise" / "holdout.csv").write_text("_row\n1\n")
    with pytest.raises(BenchError, match="changed"):
        sets.load("dev", tmp_path)


RULES = "the rules of the draw"
POOL = {
    "C": ["c1", "c2", "c3", "small"],
    "R": ["r1", "r2", "r3", "closed"],
    "I": ["c1", "c2", "c3", "i1", "i2"],
}


@pytest.fixture
def sources(tmp_path, monkeypatch):
    """A pool of made-up candidates with the metadata their sources would give."""
    pool = tmp_path / "official_real.json"
    pool.write_text(json.dumps({"rules": RULES, "pool": POOL}), encoding="utf-8")
    names = sorted({n for group in POOL.values() for n in group})
    measured = {n: {"rows": 600, "columns": 4, "licence": "CC BY 4.0", "from": n} for n in names}
    measured["small"]["rows"] = 499
    measured["closed"]["licence"] = "CC BY-NC 4.0"
    monkeypatch.setattr(sets, "POOL_FILE", pool)
    monkeypatch.setattr(sets, "SOURCES", {n: ("made-up", n) for n in names})
    monkeypatch.setattr(sets, "measure", measured.__getitem__)

    def table_of(name):
        y = ["no", "yes"] * 300 if name[0] != "r" else list(range(600))
        return pd.DataFrame({"a": range(600), "y": y}), ["y"], f"About {name}."

    monkeypatch.setattr(sets, "table_of", table_of)
    return measured


def test_the_draw_filters_on_what_was_measured_and_comes_out_the_same(sources):
    first = sets.draw()
    assert set(first["excluded"]) == {"small", "closed"}
    assert "499 rows" in first["excluded"]["small"]
    assert sets.draw() == first
    rng = random.Random(int(hashlib.sha256(RULES.encode()).hexdigest(), 16))
    assert first["picked"]["C"] == rng.sample(["c1", "c2", "c3"], 2)
    drawn = [n for names in first["picked"].values() for n in names]
    assert len(set(drawn)) == 6
    sources["small"]["rows"] = 500
    assert "small" not in sets.draw()["excluded"]


def test_build_official_writes_the_draw_into_the_manifest(sources, tmp_path, monkeypatch):
    sealed = []
    monkeypatch.setattr(sets, "seal_official", sealed.append)
    monkeypatch.setattr(sets, "OFFICIAL_SYNTHETIC", [])
    root, digest = sets.build("official", tmp_path / "a")
    assert sets.build("official", tmp_path / "b")[1] == digest and sealed == [digest, digest]
    manifest = json.loads((root / "sealed" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["draw"] == sets.draw()
    assert len(manifest["datasets"]) == 6
    name = manifest["draw"]["picked"]["C"][0]
    data = pd.read_csv(root / "arm" / name / "data.csv")
    assert set(data["y"]) == {0, 1} and "_row" in data


def test_build_official_refuses_a_target_the_locked_procedure_cannot_score(
    sources, tmp_path, monkeypatch
):
    monkeypatch.setattr(sets, "OFFICIAL_SYNTHETIC", [])
    three = pd.DataFrame({"y": ["a", "b", "c"] * 200})
    monkeypatch.setattr(sets, "table_of", lambda name: (three, ["y"], ""))
    with pytest.raises(BenchError, match="3 classes"):
        sets.build("official", tmp_path)
    monkeypatch.setattr(sets, "table_of", lambda name: (three, ["y", "z"], ""))
    with pytest.raises(BenchError, match="takes one"):
        sets.build("official", tmp_path)


def test_build_official_refuses_without_the_candidate_pool(tmp_path, monkeypatch):
    monkeypatch.setattr(sets, "POOL_FILE", tmp_path / "none.json")
    with pytest.raises(BenchError, match="no candidate pool"):
        sets.build("official", tmp_path)


def test_the_official_hash_is_sealed_once_and_a_different_one_refused(tmp_path, monkeypatch):
    path = tmp_path / "BENCHMARKS.md"
    path.write_text(f"{sets.OFFICIAL_LINE} `{sets.UNSEALED}`\n", encoding="utf-8")
    monkeypatch.setattr(sets, "BENCHMARKS", path)
    sets.seal_official("a" * 64)
    assert sets.recorded(sets.OFFICIAL_LINE) == "a" * 64
    sets.seal_official("a" * 64)
    with pytest.raises(BenchError, match="sealed"):
        sets.seal_official("b" * 64)


def test_an_official_run_without_a_signed_cost_approval_is_refused(tmp_path):
    with pytest.raises(BenchError, match="no cost approval"):
        run.run("official", "library", approval=tmp_path / "cost-approval.json")
    (tmp_path / "estimate.json").write_text("{}", encoding="utf-8")
    unsigned = {"name": "", "date": "2026-12-08", "approved_usd": 10, "estimate_sha256": "x"}
    (tmp_path / "cost-approval.json").write_text(json.dumps(unsigned), encoding="utf-8")
    with pytest.raises(BenchError, match="lacks name"):
        run.run("official", "library", approval=tmp_path / "cost-approval.json")
    signed = {**unsigned, "name": "someone"}
    (tmp_path / "cost-approval.json").write_text(json.dumps(signed), encoding="utf-8")
    with pytest.raises(BenchError, match="another estimate"):
        run.run("official", "library", approval=tmp_path / "cost-approval.json")


def test_the_holdout_split_follows_the_structure():
    frame = pd.DataFrame({"t": np.arange(100)[::-1], "g": np.repeat(np.arange(20), 5)})
    kept, held = sets.split(frame, {"kind": "order", "column": "t"}, 0)
    assert frame.loc[held, "t"].min() > frame.loc[kept, "t"].max()
    kept, held = sets.split(frame, {"kind": "group", "column": "g"}, 0)
    assert set(frame.loc[kept, "g"]).isdisjoint(frame.loc[held, "g"])
