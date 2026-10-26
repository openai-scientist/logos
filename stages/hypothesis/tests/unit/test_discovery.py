"""What the stage learns from the data and from earlier verdicts, and what code decides about the
final set: origin, tried claims, merging, ranking and the novelty log."""

from __future__ import annotations

from pathlib import Path

import pytest

from logos_hypothesis.dataset_inputs import DatasetContext, read_dataset
from logos_hypothesis.pipeline.contracts import Findings, check_hypotheses
from logos_hypothesis.science import hypothesis_set
from tests.fixtures.dataset import (
    DatasetFiles,
    pattern_dict,
    record_dict,
    records_bytes,
    run_with,
)
from tests.support import hypothesis

GAPS, REFS = {"G1", "G2"}, {"card-p-1"}
PATTERNS = [
    pattern_dict("P1", "remote", "satisfaction"),
    pattern_dict("P2", "tenure", "satisfaction"),
]


def context(tmp_path: Path, **kw) -> DatasetContext:
    found = read_dataset(run_with(tmp_path, DatasetFiles.make(), **kw))
    assert found is not None
    return found


def named(i: int, exposure: str, outcome: str = "satisfaction", **extra: object) -> dict:
    variables = {"outcome": [outcome], "exposure": [exposure], "covariates": []}
    return hypothesis(i, variables=variables, gap_id=f"G{i}", **extra)


def check(dataset: DatasetContext | None, *items: dict) -> Findings:
    return check_hypotheses({"hypotheses": list(items)}, GAPS, REFS, None, dataset)


def two(**first: object) -> tuple[dict, dict]:
    return named(1, "remote", **first), named(2, "tenure", prediction="< 0")


def fit(kind: str) -> list[dict]:
    variable = None if kind == "unmeasured" else "remote"
    return [{"concept": "x", "variable": variable, "fit": kind}]


# -- origin ---------------------------------------------------------------------------------


def test_a_data_hypothesis_needs_a_pattern_the_exploration_stored(tmp_path: Path) -> None:
    dataset = context(tmp_path, patterns=PATTERNS)
    assert check(dataset, *two(origin="data", pattern_ids=["P1"])).errors == []
    for ids in ([], ["P9"]):
        result = check(dataset, *two(origin="data", pattern_ids=ids))
        assert any("pattern" in e for e in result.errors), ids


def test_a_pattern_id_must_exist_whatever_the_origin(tmp_path: Path) -> None:
    dataset = context(tmp_path, patterns=PATTERNS)
    assert check(dataset, *two(pattern_ids=["P2"])).errors == []
    result = check(dataset, *two(pattern_ids=["P9"]))
    assert any("pattern_ids ['P9'] are not patterns of this run" in e for e in result.errors)
    assert check(None, hypothesis(1, pattern_ids=["P1"]), hypothesis(2)).errors
    assert check(dataset, *two(origin="made up")).errors


# -- learning from verdicts -----------------------------------------------------------------


@pytest.mark.parametrize(
    "verdict, flagged", [("not_supported", True), ("trivial", True), ("supported", False)]
)
def test_a_spent_claim_needs_a_new_reason(tmp_path: Path, verdict: str, flagged: bool) -> None:
    records = records_bytes(record_dict("remote|satisfaction|> 0", verdict))
    dataset = context(tmp_path, records=records)
    result = check(dataset, *two())
    assert result.errors == []
    assert any("new_reason" in s for s in result.soft) is flagged
    assert not check(dataset, *two(new_reason="a larger sample is now complete")).soft


def test_a_claim_with_another_direction_is_not_a_repeat(tmp_path: Path) -> None:
    records = records_bytes(record_dict("remote|satisfaction|< 0", "not_supported"))
    assert not check(context(tmp_path, records=records), *two()).soft


def test_the_model_sees_the_patterns_and_the_verdicts_as_tables(tmp_path: Path) -> None:
    records = records_bytes(record_dict("remote|satisfaction|> 0", "not_supported", grade="C"))
    block = context(tmp_path, patterns=PATTERNS, records=records).exploration_block
    assert (
        "not evidence" in block
        and "P1 | remote | satisfaction | linear_regression | 0.4 [0.1, 0.7]" in block
    )
    assert "remote|satisfaction|> 0 | not_supported | C |" in block


def test_the_patterns_shown_are_the_smallest_adjusted_p(tmp_path: Path) -> None:
    many = [pattern_dict(f"P{n}", "remote", "satisfaction", p_adjusted=n / 100) for n in range(20)]
    run = run_with(tmp_path, DatasetFiles.make(), patterns=many)
    run.settings.explore_shown = 3
    block = read_dataset(run).exploration_block
    assert [f"P{n} |" in block for n in (0, 1, 2, 3)] == [True, True, True, False]


# -- diversity ------------------------------------------------------------------------------


def test_the_set_covers_three_gaps_or_all_of_them() -> None:
    four = {"G1", "G2", "G3", "G4"}

    def soft(gaps: set[str], *ids: str) -> list[str]:
        items = [hypothesis(i, gap_id=g) for i, g in enumerate(ids, 1)]
        return check_hypotheses({"hypotheses": items}, gaps, REFS).soft

    assert any("covers 1 gaps" in s for s in soft(four, "G1", "G1"))
    assert any("covers 2 gaps" in s for s in soft(four, "G1", "G2"))
    assert not any("gaps" in s for s in soft(four, "G1", "G2", "G3"))
    assert not any("gaps" in s for s in soft({"G1"}, "G1", "G1"))
    assert not any("gaps" in s for s in soft({"G1", "G2"}, "G1", "G2"))


def test_hypotheses_with_the_same_claim_merge_into_the_first() -> None:
    hs = [named(1, "remote"), named(2, "remote"), named(3, "tenure", prediction="< 0")]
    kept, merges = hypothesis_set.merge_duplicates(hs)
    assert [h["id"] for h in kept] == ["H1", "H3"]
    assert merges == [{"kept": "H1", "merged": "H2"}]
    (finding,) = hypothesis_set.merge_findings(merges)
    assert finding["hypothesis_id"] == "H1" and finding["severity"] == "minor"


def test_a_merge_never_leaves_fewer_than_two_hypotheses() -> None:
    kept, merges = hypothesis_set.merge_duplicates([named(1, "remote"), named(2, "remote")])
    assert len(kept) == 2 and merges == []


def test_another_direction_or_exposure_is_not_a_duplicate() -> None:
    hs = [named(1, "remote"), named(2, "remote", prediction="< 0"), named(3, "tenure")]
    assert hypothesis_set.merge_duplicates(hs)[1] == []


# -- ranking --------------------------------------------------------------------------------


def ranks(hs: list[dict]) -> dict[str, int]:
    return {h["id"]: h["rank"] for h in hs}


def test_an_untested_claim_ranks_before_a_tested_one(tmp_path: Path) -> None:
    records = records_bytes(record_dict("remote|satisfaction|> 0", "supported"))
    hs = [named(1, "remote"), named(2, "tenure", prediction="< 0")]
    hypothesis_set.rank(hs, context(tmp_path, records=records))
    assert ranks(hs) == {"H1": 2, "H2": 1}
    assert hs[0]["rank_keys"]["tested"] is True and hs[1]["rank_keys"]["tested"] is False


def test_more_complete_rows_then_a_better_fit_then_the_models_order(tmp_path: Path) -> None:
    dataset = context(tmp_path)  # the brief gives 180 complete rows for its three variables
    outside = named(1, "role", constructs=fit("direct"))
    inside = named(2, "tenure", constructs=fit("proxy"))
    better = named(3, "remote", prediction="< 0", constructs=fit("direct"))
    hs = [outside, inside, better]
    hypothesis_set.rank(hs, dataset)
    # H2 and H3 use only variables of the chosen question; H3 fits better; H1 has no count
    assert ranks(hs) == {"H3": 1, "H2": 2, "H1": 3}
    assert better["rank_keys"] == {"n_complete": 180, "construct_fit": "direct", "model_order": 3}
    assert "n_complete" not in outside["rank_keys"] and "tested" not in outside["rank_keys"]


def test_equal_keys_keep_the_models_order() -> None:
    hs = [hypothesis(1), hypothesis(2, prediction="< 0")]
    hypothesis_set.rank(hs, None)
    assert ranks(hs) == {"H1": 1, "H2": 2}


# -- novelty --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "A novel link between work and sleep",
        "We report a new finding on sleep",
        "Be the first to test this link",
    ],
)
def test_a_novelty_claim_in_the_text_is_soft(text: str) -> None:
    result = check(None, hypothesis(1, statement=text), hypothesis(2, prediction="< 0"))
    assert result.errors == []
    assert any("novelty log" in s for s in result.soft)


def test_the_novelty_field_may_explain_the_gap() -> None:
    result = check(None, hypothesis(1, novelty="a novel gap"), hypothesis(2, prediction="< 0"))
    assert not any("novelty log" in s for s in result.soft)


def test_the_novelty_log_states_the_search() -> None:
    meta = {
        "queries_used": [{"text": "sleep exams", "origin": "plan"}, {"text": "memory"}],
        "per_source": {"openalex": {}, "arxiv": {}},
        "searched_at": "2026-10-26T10:00:00.000+00:00",
    }
    row = {"papers_read": ["p-1", "p-2", "p-3"]}
    log = hypothesis_set.novelty_log(meta, row, {"p-2": "card-p-2", "p-3": "card-p-3"})
    assert log == {
        "papers_checked": 3,
        "queries": ["sleep exams", "memory"],
        "sources": ["arxiv", "openalex"],
        "closest": ["card-p-2", "card-p-3"],
        "searched_at": "2026-10-26T10:00:00.000+00:00",
    }
