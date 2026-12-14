"""The tier ``planted`` of S1: the same data every time, a key counted on the files, clean
companions with nothing to find."""

import json
import re
import shutil
from dataclasses import asdict

import pandas as pd
import pytest

from logos_eval.s1 import key, mapping, person, planted, tables
from logos_eval.s1.__main__ import main
from logos_eval.s1.adapters import fake
from logos_eval.s1.run import render, run_system
from logos_eval.s1.score import score
from logos_eval.value_bench import synth

STAMP = {"tier": "planted", "commit": "c", "scorer_sha256": "s", "answers_sha256": "a"}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    datasets, found = planted.write(raw)
    return raw, datasets, found


def read(raw, spec):
    (path,) = key.dataset_paths(spec, raw).values()
    return tables.table(path)


def test_two_generations_give_the_frozen_sha(made, tmp_path):
    _, datasets, found = made
    again, same = planted.write(tmp_path)
    assert (again, same) == (datasets, found)
    frozen = (planted.FROZEN_DIR / "FROZEN.md").read_text(encoding="utf-8")
    assert frozen == planted.frozen_text(datasets)
    assert json.loads(frozen.split("```json\n")[1].split("\n```")[0]) == datasets


def test_data_that_is_not_the_frozen_one_stops_the_bench(tmp_path):
    shutil.copy(planted.FROZEN_DIR / "FROZEN.md", tmp_path / "FROZEN.md")
    text = (tmp_path / "FROZEN.md").read_text(encoding="utf-8")
    (tmp_path / "FROZEN.md").write_text(
        re.sub(r"sha256 `.{64}`", f"sha256 `{'0' * 64}`", text), encoding="utf-8"
    )
    with pytest.raises(key.BenchError, match="FROZEN.md froze"):
        planted.write(tmp_path / "raw", tmp_path)


def test_no_choice_of_a_variant_is_one_of_the_development_set():
    development = asdict(synth.DEV_VARIANT)
    pairs = planted.drawn()
    assert len(pairs) == 20 and len({seed for seed, _ in pairs}) == 20
    for _, variant in pairs:
        for name, value in asdict(variant).items():
            assert value != development[name], name


def test_twenty_tables_with_errors_and_twenty_clean_companions(made):
    raw, datasets, _ = made
    clean = [name for name, spec in datasets.items() if spec.get("synthetic")]
    assert len(datasets) == 40 and len(clean) == 20
    for name, spec in datasets.items():
        frame = read(raw, spec)
        assert "_row" not in frame
        if name in clean:
            assert spec["items"] == [] and synth.POST_EVENT not in frame
            assert not frame.duplicated().any() and not (frame == "").any().any()
            continue
        items = {i["id"]: i for i in spec["items"]}
        assert items["keep_code_as_missing"]["level"] == "must_not"
        assert [i["level"] for i in items.values()].count("must_find") == len(items) - 1
        assert items["repeated_rows"]["truth"]["n_duplicates"] == frame.duplicated().sum()
        assert synth.POST_EVENT in frame and "post_event_column" in items


def test_the_counts_of_the_key_are_those_of_the_file(made):
    raw, datasets, _ = made
    for (_, variant), (name, _) in zip(planted.drawn(), planted.PAIRS, strict=True):
        frame = read(raw, datasets[name])
        truth = {i["id"]: i["truth"] for i in datasets[name]["items"]}
        coded = pd.to_numeric(frame["f2"], errors="coerce") == variant.missing_code
        assert truth["coded_missing"]["n_rows"] == coded.sum()
        spoilt = (frame["f4"] != "") & pd.to_numeric(frame["f4"], errors="coerce").isna()
        assert truth["broken_number"]["n_rows"] == spoilt.sum()
        spelt = ~frame["seg_b"].isin(synth.SEGMENTS["seg_b"])
        assert truth["label_spelling"]["n_rows"] == spelt.sum()


def test_the_platforms_words_map_to_the_items(made):
    _, datasets, _ = made
    spec = datasets["t01"]
    truth = {i["id"]: i["truth"] for i in spec["items"]}

    def found(kind, column, **numbers):
        return {"kind": kind, "file": "t01.csv", "columns": [column], "numbers": numbers}

    raw = [
        found("end_code", "f2", n_rows=truth["coded_missing"]["n_rows"]),
        found("extreme_values", "weight_kg", n_beyond=truth["unit_mix"]["n_rows"]),
        found("mixed_types", "f4", n_minority=truth["broken_number"]["n_rows"]),
        found("sparse_levels", "seg_b", n_in_sparse=truth["label_spelling"]["n_rows"]),
        found("exact_duplicates", "f0", n_duplicates=truth["repeated_rows"]["n_duplicates"]),
        found("leakage_signal", synth.POST_EVENT),
        found("end_code", "days_since_contact", n_rows=1),  # seen, not held to be missing
    ]
    result = score(spec, {"findings": mapping.map_findings(raw, ["t01.csv"])})
    assert result["must_find"]["missed"] == [] and result["must_not"]["broken"] == []
    # two checks count one fault their own way: the rare levels hold part of the spellings,
    # the check that joins them holds them all; neither number hides the other
    spelled = [f for f in raw if f["kind"] != "sparse_levels"] + [
        found("label_variant", "seg_b", n_in_variants=truth["label_spelling"]["n_rows"]),
        found("sparse_levels", "seg_b", n_in_sparse=truth["label_spelling"]["n_rows"] - 14),
    ]
    result = score(spec, {"findings": mapping.map_findings(spelled, ["t01.csv"])})
    assert result["must_find"]["missed"] == []
    taken = [found("missing_values", "days_since_contact", n_missing=1)]
    result = score(spec, {"findings": mapping.map_findings(taken, ["t01.csv"])})
    assert result["must_not"]["broken"] == ["keep_code_as_missing"]
    clean = score(datasets["t02"], {"findings": mapping.map_findings(raw, ["t02.csv"])})
    assert clean["false_alarms"] == len(raw)


def test_the_researcher_has_a_script_for_every_table(made):
    raw, datasets, _ = made
    for name, spec in datasets.items():
        person.verify(name, tables.documents(key.dataset_paths(spec, raw)))


def test_the_report_counts_the_three_scores(made):
    raw, datasets, _ = made
    rows = run_system("fake", fake, {"datasets": datasets}, raw)
    text = render([{**STAMP, **row} for row in rows])
    assert len(rows) == 40 and "not part of the published figures" in text
    total = sum(i["level"] == "must_find" for s in datasets.values() for i in s["items"])
    assert f"must_find {total} of {total}" in text
    assert "must_not broken 0 of 20" in text and "false alarm 0 of 20" in text


def test_the_command_runs_the_tier_into_its_own_report(tmp_path, capsys):
    given = ["--tier", "planted", "--raw", str(tmp_path / "raw")]
    assert main(["fetch", *given]) == 0
    out = tmp_path / "out"
    assert main(["run", *given, "--out", str(out), "--system", "fake", "--repeats", "1"]) == 0
    assert "# S1, tier planted: system `fake`" in capsys.readouterr().out
    assert len((out / "results.jsonl").read_text(encoding="utf-8").splitlines()) == 40
