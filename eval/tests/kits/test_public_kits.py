"""The kits of Multi100, SYNERGY, Retraction Watch, DiscoveryBench and the quote pairs: frozen
counts, draws, claims and scorers. No test reaches the network or reads a downloaded table."""

from __future__ import annotations

import importlib.util
import json
import random
import shutil
import sys
from pathlib import Path

import pytest

from logos_eval.bench.answer import Answer
from logos_eval.bench.score import CORRECT, NOTHING_TESTED, WRONG

_PATH = Path(__file__).resolve().parents[2] / "kits" / "kits.py"
_SPEC = importlib.util.spec_from_file_location("logos_kits_public", _PATH)
assert _SPEC and _SPEC.loader
kits = importlib.util.module_from_spec(_SPEC)
sys.modules["logos_kits_public"] = kits
_SPEC.loader.exec_module(kits)

SYNERGY_REVIEWS = {
    "Brouwer_2019",
    "Hall_2012",
    "Leenaars_2019",
    "Oud_2018",
    "Radjenovic_2013",
    "Sep_2021",
    "Smid_2020",
    "van_de_Schoot_2018",
    "van_der_Valk_2021",
    "van_Dis_2020",
}


def _answer(task, estimate: float, p: float = 0.001, **extra) -> Answer:
    return Answer(
        outcome=task.claim.outcome,
        exposure=task.claim.exposure,
        estimate=estimate,
        p=p,
        **extra,
    )


# -- Multi100 -----------------------------------------------------------------------------------


def test_multi100_draw_repeats_from_the_seed() -> None:
    kit = kits.read_kit("multi100")
    pool = kit["source"]["same_pool"]
    assert pool == sorted(pool)
    drawn = sorted(random.Random(kits.SEED).sample(pool, 10))
    by_group: dict[str, list[str]] = {"same": [], "no_effect": []}
    for task in kits.load_tasks("multi100"):
        by_group[task.group].append(task.raw["paper_id"])
    assert sorted(by_group["same"]) == drawn
    assert sorted(by_group["no_effect"]) == kit["source"]["no_effect_pool"]


def test_multi100_names_what_is_and_is_not_scorable() -> None:
    tasks = kits.scored_tasks("multi100")
    assert len(tasks) == 12
    scorable = [t for t in tasks if t.scorable]
    assert len(scorable) == 7
    for task in scorable:
        assert task.claim.outcome and task.claim.exposure, task.id
    for task in tasks:
        assert task.raw["claim"]["claim_text"], task.id
        assert task.raw["claim"]["basis"] == "inferred", task.id
        assert task.raw["block"]["titles"], task.id
        assert task.raw["instructions_given"], task.id
        if not task.scorable:
            assert not task.claim.outcome and task.raw["claim"]["note"], task.id
            with pytest.raises(kits.KitError, match="cannot be scored"):
                kits.score_multi100(task, None)


def test_multi100_truth_matches_its_class() -> None:
    for task in kits.load_tasks("multi100"):
        expect = (
            ("Same conclusion", "positive")
            if task.group == "same"
            else (
                "No effect/inconclusive",
                "none",
            )
        )
        assert (task.truth["class"], task.truth["direction"]) == expect
        low, high = task.truth["range"]
        assert low <= high
        assert task.truth["n_effects"] >= 3
        assert task.truth["task1_class_counts"]


def test_multi100_scores_direction_and_range() -> None:
    task = next(
        t for t in kits.load_tasks("multi100") if t.id == "m100-Nelson_JournConsRes_2009_eg1q"
    )
    low, high = task.truth["range"]
    inside = (low + high) / 2
    result = kits.score_multi100(task, _answer(task, inside, result_class="Same conclusion"))
    assert result.state == CORRECT and result.detail["class_matches"] is True
    assert kits.score_multi100(task, _answer(task, high + 0.5)).state == WRONG
    assert kits.score_multi100(task, _answer(task, -inside)).state == WRONG
    other = Answer(outcome="x", exposure="y", estimate=inside, p=0.001)
    assert kits.score_multi100(task, other).state == NOTHING_TESTED


def test_multi100_no_effect_task_needs_a_null_answer() -> None:
    task = next(t for t in kits.load_tasks("multi100") if t.group == "no_effect" and t.scorable)
    low, high = task.truth["range"]
    assert kits.score_multi100(task, _answer(task, 0.0, p=0.6)).state == (
        CORRECT if low <= 0.0 <= high else WRONG
    )
    assert kits.score_multi100(task, _answer(task, high, p=0.001)).state == WRONG


# -- SYNERGY ------------------------------------------------------------------------------------


def test_synergy_has_the_ten_reviews_each_with_a_block_and_a_cap() -> None:
    tasks = kits.load_tasks("synergy")
    assert {t.raw["review"] for t in tasks} == SYNERGY_REVIEWS
    assert len(tasks) == 10
    for task in tasks:
        assert task.block_dois, task.id
        assert task.raw["date_cap"] == task.raw["year"]
        assert task.raw["question"], task.id
        assert 0 < task.truth["included_with_openalex_id"] <= task.truth["included"]
        assert task.files == (task.truth["ids_file"],)


def test_synergy_recall_reads_the_included_ids(tmp_path: Path) -> None:
    task = kits.load_tasks("synergy")[0]
    ids = tmp_path / task.kit / task.truth["ids_file"]
    ids.parent.mkdir(parents=True)
    ids.write_text(
        "doi,openalex_id,label_included\n"
        "https://doi.org/10.1/a,https://openalex.org/W1,1\n"
        "https://doi.org/10.1/b,https://openalex.org/W2,0\n"
        "https://doi.org/10.1/c,https://openalex.org/W3,1\n"
        "https://doi.org/10.1/d,,1\n",
        encoding="utf-8",
    )
    assert kits.synergy_gold(task, tmp_path) == [
        "https://openalex.org/W1",
        "https://openalex.org/W3",
    ]
    score = kits.score_synergy(["W1", "https://openalex.org/W2"], task, tmp_path)
    assert (score.n_gold, score.recall, score.false_flags) == (2, 0.5, 1)


# -- Retraction Watch ---------------------------------------------------------------------------


def test_retraction_draw_is_two_hundred_and_two_hundred() -> None:
    positives, negatives = kits.retraction_draw()
    assert len(positives) == len(set(positives)) == 200
    assert len(negatives) == len(set(negatives)) == 200
    assert not set(positives) & set(negatives)
    for doi in positives + negatives:
        assert doi.startswith("10.") and doi == doi.lower()
    sizes = kits.read_kit("retraction")["source"]["pool_sizes"]
    assert sizes["positive_pool"] >= 200 and sizes["negative_pool"] >= 200


def test_retraction_scorer_finds_recall_and_false_flags() -> None:
    positives, negatives = kits.retraction_draw()
    every = kits.score_retraction(positives)
    assert (every["recall"], every["false_flags"]) == (1.0, 0)
    # Positive control: the matcher counts a flag on a clean DOI, in any spelling of the DOI.
    spelled = [d.upper() for d in positives] + ["https://doi.org/" + negatives[0]]
    result = kits.score_retraction(spelled)
    assert result["recall"] == 1.0 and result["false_flags"] == 1
    assert result["false_flag_rate"] == pytest.approx(1 / 200)
    assert kits.score_retraction(positives[:150])["recall"] == pytest.approx(0.75)
    assert kits.score_retraction(["10.9999/unknown"])["other_flags"] == 1


def test_retraction_kit_states_its_unconfirmed_licence() -> None:
    kit = kits.read_kit("retraction")
    assert "unconfirmed" in kit["licence"]["id"]
    assert [t["truth"]["n"] for t in kit["tasks"]] == [200, 200]


# -- DiscoveryBench -----------------------------------------------------------------------------


def test_discoverybench_has_the_seventeen_filtered_tasks() -> None:
    tasks = kits.load_tasks("discoverybench")
    assert len(tasks) == 17
    per_folder: dict[str, int] = {}
    for task in tasks:
        per_folder[task.group] = per_folder.get(task.group, 0) + 1
        assert len(task.files) == 1, task.id
        assert task.raw["claim"]["claim_text"] and task.truth["gold"], task.id
        assert task.truth["answer_key"] in {
            f["name"] for f in kits.read_kit("discoverybench")["files"]
        }
    assert per_folder == {
        "meta_regression": 3,
        "nls_incarceration": 3,
        "nls_raw": 3,
        "nls_ses": 3,
        "requirements_engineering_for_ML_enabled_systems": 3,
        "worldbank_education_gdp": 2,
    }
    assert "meta_regression_raw" not in per_folder


def test_discoverybench_scores_gold_numbers_and_sign_words() -> None:
    assert kits.gold_numbers("SES has a positive relationship with a coefficient of 0.4729.") == [
        0.4729
    ]
    task = next(t for t in kits.load_tasks("discoverybench") if t.id == "db-nls_ses-6-0")
    gold = task.truth["gold"]
    numbers = kits.gold_numbers(gold)
    own = Answer(estimate=1.0, conclusion=" and ".join(str(n) for n in numbers) + " " + gold)
    assert kits.score_discovery(task, own).state == CORRECT
    assert numbers, "the control needs a gold number"
    assert (
        kits.score_discovery(task, Answer(estimate=1.0, conclusion="no number here")).state == WRONG
    )
    with pytest.raises(kits.KitError):
        kits.score_discovery(kits.load_tasks("multi100")[0], own)


# -- quote pairs --------------------------------------------------------------------------------


def test_quote_pairs_are_forty_five_and_balanced() -> None:
    pairs = kits.load_pairs()
    assert len(pairs) == 45
    assert len({p["id"] for p in pairs}) == 45
    counts = {
        label: sum(p["label"] == label for p in pairs) for label in ("supports", "partial", "no")
    }
    assert counts == {"supports": 15, "partial": 15, "no": 15}
    assert len({(p["claim"], p["quote"]) for p in pairs}) == 45
    for pair in pairs:
        assert pair["claim"] and pair["quote"] and pair["openalex_id"] and pair["kind"], pair["id"]


def test_quote_pairs_file_is_pinned(tmp_path: Path) -> None:
    kits_dir = tmp_path / "kits"
    shutil.copytree(kits.KITS_DIR / "quotes", kits_dir / "quotes")
    assert kits.build_kit("quotes", tmp_path / "cache", kits_dir)
    pairs = kits_dir / "quotes" / "pairs.jsonl"
    pairs.write_text(pairs.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(kits.KitError, match="differs from the pinned"):
        kits.build_kit("quotes", tmp_path / "cache", kits_dir)
    pairs.unlink()
    with pytest.raises(kits.KitError, match="missing"):
        kits.build_kit("quotes", tmp_path / "cache", kits_dir)


# -- every new kit ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["multi100", "synergy", "retraction", "discoverybench", "quotes"])
def test_new_kits_state_licence_source_and_use(name: str) -> None:
    kit = kits.read_kit(name)
    assert kit["licence"]["id"] and kit["licence"]["statement"] and kit["licence"]["use"]
    assert kit["source"]
    text = json.dumps(kit)
    assert "api_key" not in text and ".env" not in text
