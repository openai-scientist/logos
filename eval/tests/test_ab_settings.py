"""``--set`` parsing and the scoring of a run from its workspace files; no network."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

import logos_eval.run as run
from logos_eval.cases import Case, Datasets, Target
from logos_eval.run import parse_settings, settings_suffix


def test_parse_settings_reads_bool_int_float_and_string() -> None:
    values = parse_settings(
        [
            "literature_max_results_per_query=5",
            "saturation_k=3",
            "conflict_minority_share=0.1",
            "openalex_email=a@b.c",
        ]
    )
    assert values == {
        "literature_max_results_per_query": 5,
        "saturation_k": 3,
        "conflict_minority_share": 0.1,
        "openalex_email": "a@b.c",
    }
    assert parse_settings([]) == {}


def test_settings_suffix_lowers_booleans() -> None:
    assert settings_suffix({"saturation_k": 3, "flag": True}) == "saturation_k=3,flag=true"


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ("saturation_k", "key=value"),
        ("=true", "key=value"),
        ("no_such_setting=1", "unknown setting"),
        ("novelty_probe=true", "unknown setting"),
        ("literature_published_before=2020-01-01", "fixed by the bench"),
        ("saturation_k=0", "invalid value for saturation_k"),
        ("conflict_minority_share=0.9", "invalid value for conflict_minority_share"),
    ],
)
def test_parse_settings_rejects_bad_pairs(item: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_settings([item])


def _case() -> Case:
    target = Target(
        openalex_id="W9",
        doi="10.1/abc",
        title="A long enough title of the target paper",
        date=date(2026, 7, 10),
    )
    return Case(
        id="ml-W9",
        area="ml",
        topic="A topic",
        published_before=date(2026, 7, 9),
        gold_references=[],
        target=target,
        novelty_claim="Method X improves accuracy on benchmark Y.",
        datasets=Datasets(names=[]),
    )


def test_case_settings_merge_extras_and_keep_the_bench_keys() -> None:
    case = _case()
    merged = run._case_settings(case, Path("c"), 1000, ("arxiv",), {"saturation_k": 3})
    assert merged["saturation_k"] == 3
    assert merged["literature_sources"] == ["arxiv"] and merged["stage_max_tokens"] == 1000
    assert merged["literature_published_before"] == "2026-07-09"
    assert "saturation_k" not in run._case_settings(case, Path("c"), 1000, ("arxiv",))


def test_latest_reads_the_newest_version_of_a_workspace_object(tmp_path: Path) -> None:
    step = tmp_path / "steps" / "01-review"
    step.mkdir(parents=True)
    for version, rows in ((2, ["two"]), (10, ["ten"]), (9, ["nine"])):
        (step / f"records.v{version}.json").write_text(json.dumps(rows), encoding="utf-8")
    assert run._latest(tmp_path, "records") == ["ten"]
    assert run._latest(tmp_path, "screening") is None
