"""The kits: a wrong hash fails the build, a right hash passes, and the frozen kits keep their
counts, labels, claims and draws. No test reaches the network or reads a downloaded table."""

from __future__ import annotations

import importlib.util
import json
import random
import re
import sys
from pathlib import Path

import pytest

from logos_eval.bench.answer import Answer
from logos_eval.bench.score import (
    CORRECT,
    NO_ANSWER,
    NOTHING_TESTED,
    WRONG,
    Claim,
    score_significance,
)

_PATH = Path(__file__).resolve().parents[2] / "kits" / "kits.py"
_SPEC = importlib.util.spec_from_file_location("logos_kits", _PATH)
assert _SPEC and _SPEC.loader
kits = importlib.util.module_from_spec(_SPEC)
sys.modules["logos_kits"] = kits
_SPEC.loader.exec_module(kits)

HEX64 = re.compile(r"^[0-9a-f]{64}$")
AMBIGUOUS = {2, 5, 6, 15, 17, 26, 32}


# -- hash check on a small synthetic kit --------------------------------------------------------


def _toy_kit(tmp_path: Path, *, sha256: str | None = None) -> tuple[Path, Path, Path]:
    """A kit of one source file served from disk. Returns the kits dir, the cache and the file."""
    source = tmp_path / "source.txt"
    source.write_bytes(b"1 2 3\n4 5 6\n")
    kits_dir = tmp_path / "kits"
    (kits_dir / "toy").mkdir(parents=True)
    entry = {
        "name": "source.txt",
        "url": source.as_uri(),
        "sha256": sha256 or kits.sha256_bytes(source.read_bytes()),
    }
    kit = {"kit": "toy", "files": [entry], "tasks": []}
    (kits_dir / "toy" / "kit.json").write_text(json.dumps(kit), encoding="utf-8")
    return kits_dir, tmp_path / "cache", source


def test_right_hash_passes_and_the_file_is_cached(tmp_path: Path) -> None:
    kits_dir, cache, source = _toy_kit(tmp_path)
    built = kits.build_kit("toy", cache, kits_dir)
    assert [p.read_bytes() for p in built] == [source.read_bytes()]


def test_wrong_hash_fails_and_keeps_no_file(tmp_path: Path) -> None:
    kits_dir, cache, _ = _toy_kit(tmp_path, sha256="0" * 64)
    with pytest.raises(kits.KitError, match="differs from the pinned"):
        kits.build_kit("toy", cache, kits_dir)
    assert not (cache / "toy" / "source.txt").exists()


def test_a_changed_source_fails_after_a_good_build(tmp_path: Path) -> None:
    kits_dir, cache, source = _toy_kit(tmp_path)
    kits.build_kit("toy", cache, kits_dir)
    source.write_bytes(b"changed upstream\n")
    (cache / "toy" / "source.txt").write_bytes(b"damaged in the cache\n")
    with pytest.raises(kits.KitError, match="differs from the pinned"):
        kits.build_kit("toy", cache, kits_dir)


def test_a_damaged_cache_file_is_replaced_from_the_source(tmp_path: Path) -> None:
    kits_dir, cache, source = _toy_kit(tmp_path)
    kits.build_kit("toy", cache, kits_dir)
    (cache / "toy" / "source.txt").write_bytes(b"damaged\n")
    kits.build_kit("toy", cache, kits_dir)
    assert (cache / "toy" / "source.txt").read_bytes() == source.read_bytes()


def test_an_unreachable_source_is_an_error(tmp_path: Path) -> None:
    kits_dir, cache, source = _toy_kit(tmp_path)
    source.unlink()
    with pytest.raises(kits.KitError, match="cannot download"):
        kits.build_kit("toy", cache, kits_dir)


def test_join_checks_its_hash(tmp_path: Path) -> None:
    cache = tmp_path / "joined"
    cache.mkdir()
    (cache / "a.txt").write_text("1.0e+000 2.5e+000\n", encoding="ascii")
    (cache / "b.txt").write_text("0.0e+000 4.0e+000\n", encoding="ascii")
    entry = {"name": "ab.csv", "parts": ["a.txt", "b.txt"], "columns": ["x", "y"]}
    body = kits.join_csv_bytes(entry, cache)
    assert body == b"x,y\n1,2.5\n0,4\n"
    kits._join_csv({**entry, "sha256": kits.sha256_bytes(body)}, cache)
    with pytest.raises(kits.KitError, match="differs from the pinned"):
        kits._join_csv({**entry, "sha256": "f" * 64}, cache)
    (cache / "a.txt").write_text("1 2 3\n", encoding="ascii")
    with pytest.raises(kits.KitError, match="not n x 2"):
        kits.join_csv_bytes(entry, cache)


def test_site_split_is_seeded_and_complete() -> None:
    sites = [f"lab{i:02d}" for i in range(30)]
    table, held_out = kits.site_split(sites)
    assert (table, held_out) == kits.site_split(list(reversed(sites)))
    assert len(table) == 10 and sorted(table + held_out) == sites
    assert kits.site_split(sites, seed=1)[0] != table


# -- the frozen kits ----------------------------------------------------------------------------


def _all_files(name: str) -> list[dict]:
    kit = kits.read_kit(name)
    return kit["files"] + kit.get("joins", [])


@pytest.mark.parametrize("name", kits.KIT_NAMES)
def test_every_source_file_is_pinned(name: str) -> None:
    kit = kits.read_kit(name)
    assert kit["licence"]["id"] and kit["licence"]["statement"]
    for entry in _all_files(name):
        assert HEX64.match(entry["sha256"]), entry["name"]
        assert "url" in entry or "parts" in entry or entry.get("local")
    names = {e["name"] for e in _all_files(name)}
    for task in kit["tasks"]:
        assert set(task["files"]) <= names, task["id"]


@pytest.mark.parametrize(("name", "scored"), [("r1", 30), ("ml2", 12), ("lalonde", 3)])
def test_tasks_load_with_a_claim(name: str, scored: int) -> None:
    tasks = kits.scored_tasks(name)
    assert len(tasks) == scored
    assert len({t.id for t in tasks}) == scored
    for task in tasks:
        assert isinstance(task.claim, Claim)
        assert task.claim.outcome and task.claim.exposure
        assert task.direction in (None, "positive", "negative")
        assert task.raw["claim"]["claim_text"]
        assert task.raw["block"]["dois"] or task.raw["block"]["titles"], task.id


def test_pilot_studies_are_marked_and_outside_the_thirty() -> None:
    every = kits.load_tasks("r1")
    pilots = {t.raw["study"] for t in every if t.pilot}
    assert pilots == {10, 18}
    assert len(every) == 32
    assert not pilots & {t.raw["study"] for t in kits.scored_tasks("r1")}


def test_label_list_marks_the_seven_ambiguous_rows() -> None:
    labels = json.loads((kits.KITS_DIR / "r1" / "labels.json").read_text(encoding="utf-8"))
    assert [row["study"] for row in labels] == list(range(1, 40))
    assert sum(row["criteria_met"] for row in labels) == 20
    marked = {row["study"] for row in labels if row["ambiguous"]}
    assert marked == AMBIGUOUS
    agent = "independent_agent_no_person_confirmed"
    assert all(row["confirmation"] == agent for row in labels if row["ambiguous"])
    assert all(row["confirmation"] != agent for row in labels if not row["ambiguous"])
    for row in labels:
        if row["ambiguous"]:
            assert row["agent_label"] == row["criteria_met"], row["study"]
            assert row["agent_status"] == "confirmed" and row["agent_quote"], row["study"]
            assert row["score_report_id"] and row["agent_source"], row["study"]
    scored = kits.scored_tasks("r1")
    assert sum(t.truth["criteria_met"] for t in scored) == 16
    assert {t.raw["study"] for t in scored if t.truth["ambiguous"]} == AMBIGUOUS - {5}
    by_study = {row["study"]: row["criteria_met"] for row in labels}
    assert all(by_study[t.raw["study"]] == t.truth["criteria_met"] for t in kits.load_tasks("r1"))


def test_ml2_draw_repeats_from_the_seed() -> None:
    kit = kits.read_kit("ml2")
    rng = random.Random(kits.SEED)
    effects = sorted(rng.sample(kit["source"]["effect_pool"], 6))
    nulls = sorted(rng.sample(kit["source"]["null_pool"], 6))
    drawn = {t.raw["effect"]: t.group for t in kits.load_tasks("ml2")}
    assert drawn == {**dict.fromkeys(effects, "effect"), **dict.fromkeys(nulls, "null")}
    for slate in kit["slates"]:
        table, held_out = kits.site_split(slate["sites"])
        assert (table, held_out) == (slate["table_sites"], slate["held_out_sites"])
        assert not set(table) & set(held_out)


def test_lalonde_tasks_share_one_claim_and_three_tables() -> None:
    tasks = kits.load_tasks("lalonde")
    assert {t.claim for t in tasks} == {Claim(outcome="re78", exposure="treat")}
    assert sorted(t.raw["design"] for t in tasks) == ["cps", "experiment", "psid"]
    tables = {("nsw_psid.csv",), ("nsw_cps.csv",), ("nsw_experiment.csv",)}
    assert {t.files for t in tasks} == tables


def _answer(task, estimate: float) -> Answer:
    return Answer(
        outcome=task.claim.outcome, exposure=task.claim.exposure, estimate=estimate, p=0.001
    )


def test_a_r1_task_scores_in_the_scorer() -> None:
    task = next(t for t in kits.scored_tasks("r1") if t.id == "r1-14")
    assert task.direction == "negative" and task.truth["criteria_met"] is True
    assert kits.score_r1(task, _answer(task, -0.4)).state == CORRECT
    assert kits.score_r1(task, _answer(task, 0.4)).state == WRONG
    wrong_claim = Answer(outcome="x", exposure="y", estimate=-0.4, p=0.001)
    assert kits.score_r1(task, wrong_claim).state == "nothing_tested"


def _r1(study: int):
    return next(t for t in kits.load_tasks("r1") if t.raw["study"] == study)


def test_every_inferred_or_changed_r1_claim_carries_its_evidence() -> None:
    for study in (3, 13, 17, 19, 28, 29, 31, 35, 37):
        task = _r1(study)
        check = task.raw["claim"]["check"]
        assert check["status"] in ("verified", "fixed", "unverified"), study
        assert check["quote"] and check["source"], study
        assert task.raw["claim"]["basis"] != "inferred", study
    assert _r1(31).claim.exposure == "givenprimingquestionnaire"
    assert _r1(19).claim.outcome == "covid_growth_rate"
    assert _r1(29).claim.exposure == "clarity:experimental"


def test_derived_and_interaction_claims_have_a_recipe_and_a_name_the_arms_are_given() -> None:
    for study in (2, 6, 19, 23, 29, 30, 33, 35, 39):
        raw = _r1(study).raw["claim"]
        assert raw["recipe"], study
        if raw["kind"] == "interaction":
            assert ":" in raw["exposure"], study


def test_study_7_records_the_merge_on_state_and_year() -> None:
    merge = _r1(7).raw["claim"]["merge"]
    assert merge["keys"] == ["State", "year"]
    assert merge["files"] == ["7/compiled.dta", "7/epa.dta"]
    assert set(merge["files"]) <= set(_r1(7).files)


def test_interaction_tasks_without_a_direction_are_scored_by_significance() -> None:
    tasks = [t for t in kits.scored_tasks("r1") if t.direction is None]
    assert {t.raw["study"] for t in tasks} == {23, 33, 35}
    assert all(t.raw["claim"]["scoring"] == "significance" for t in tasks)
    assert all(t.raw["claim"]["kind"] == "interaction" for t in tasks)


def test_ml2_orientation_and_columns_are_recorded_against_the_original() -> None:
    for task in kits.load_tasks("ml2"):
        contrast = task.raw["claim"]["contrast"]
        levels = set(task.raw["claim"]["condition_columns"])
        assert {contrast["plus"], contrast["minus"]} == levels, task.id
        assert contrast["quote"] and contrast["source"], task.id
        assert task.direction == "positive", task.id
        assert any(ch.isdigit() for ch in task.claim.outcome), f"{task.id}: a stem, not a column"


def test_significance_rule_ignores_the_sign() -> None:
    claim = Claim(outcome="y", exposure="a:b")
    positive = Answer(outcome="y", exposure="a:b", estimate=0.4, p=0.01)
    negative = Answer(outcome="y", exposure="a:b", estimate=-0.4, p=0.01)
    assert score_significance(positive, claim, criteria_met=True).state == CORRECT
    assert score_significance(negative, claim, criteria_met=True).state == CORRECT
    assert score_significance(negative, claim, criteria_met=False).state == WRONG
    quiet = Answer(outcome="y", exposure="a:b", estimate=0.4, p=0.3)
    assert score_significance(quiet, claim, criteria_met=False).state == CORRECT
    assert score_significance(quiet, claim, criteria_met=True).state == WRONG


def test_significance_rule_gates() -> None:
    claim = Claim(outcome="y", exposure="a:b")
    assert score_significance(None, claim, criteria_met=True).state == NO_ANSWER
    other = Answer(outcome="y", exposure="b:a", estimate=1.0, p=0.001)
    assert score_significance(other, claim, criteria_met=True).state == NOTHING_TESTED
    no_test = Answer(outcome="y", exposure="a:b", estimate=1.0)
    assert score_significance(no_test, claim, criteria_met=True).state == NO_ANSWER
    from_interval = Answer(outcome="y", exposure="a:b", ci_low=0.1, ci_high=0.9)
    assert score_significance(from_interval, claim, criteria_met=True).state == CORRECT
    straddling = Answer(outcome="y", exposure="a:b", ci_low=-0.1, ci_high=0.9)
    assert score_significance(straddling, claim, criteria_met=True).state == WRONG


def test_score_r1_scores_a_directionless_interaction_task_by_significance() -> None:
    tasks = [t for t in kits.scored_tasks("r1") if t.direction is None]
    assert len(tasks) == 3
    for task in tasks:
        met = task.truth["criteria_met"]
        for estimate in (0.4, -0.4):
            loud = _answer(task, estimate)
            quiet = loud.model_copy(update={"p": 0.4})
            assert kits.score_r1(task, loud).state == (CORRECT if met else WRONG), task.id
            assert kits.score_r1(task, quiet).state == (WRONG if met else CORRECT), task.id


def test_a_task_with_neither_direction_nor_significance_rule_is_not_scored() -> None:
    task = next(t for t in kits.scored_tasks("r1") if t.direction is None)
    bare = kits.Task(**{**task.__dict__, "raw": {"claim": {}}})
    with pytest.raises(kits.KitError):
        kits.score_r1(bare, _answer(bare, 1.0))
