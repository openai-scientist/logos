"""Scoring of the resource bench on synthetic data; no network."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract.artifacts import HypothesesArtifact
from logos_experiment_design.agents.resources.models import Resource, ResourcesDoc
from logos_experiment_design.packs import load_pack

from logos_eval.cases import Case, Datasets, Target
from logos_eval.resources import (
    dataset_matches,
    format_table,
    ground_window,
    hypotheses_document,
    profile_of,
    score_resources,
    summarise,
)


def _case(area: str = "ml", names: list[str] | None = None) -> Case:
    return Case(
        id=f"{area}-W1",
        area=area,
        topic="A topic",
        published_before="2026-01-01",  # type: ignore[arg-type] # pydantic parses the date
        gold_references=[],
        target=Target(
            openalex_id="W1",
            title="Target",
            date="2026-01-02",  # type: ignore[arg-type]
        ),
        novelty_claim="X beats Y on SWE-bench.",
        datasets=Datasets(names=names if names is not None else []),
    )


def _resource(rid: str, kind: str, status: str, name: str, **extra: Any) -> Resource:
    return Resource(
        resource_id=rid,
        kind=kind,  # type: ignore[arg-type]
        name=name,
        origin="hf_hub",
        status=status,  # type: ignore[arg-type]
        **extra,
    )


def _doc(*resources: Resource) -> ResourcesDoc:
    return ResourcesDoc(resources=list(resources), minimums={}, shortfalls=[])


@pytest.mark.parametrize(
    ("name", "texts", "found"),
    [
        ("SWE-bench", ["princeton-nlp/SWE-bench_Lite"], True),
        ("CIFAR-10", ["uoft-cs/cifar10"], True),
        ("CNN/DailyMail", ["abisee/cnn_dailymail"], True),
        ("MATH", ["hendrycks/competition_math"], True),
        ("ARC", ["allenai/search_arcade"], False),  # a token must match whole, not a substring
        ("GLUE", ["nyu-mll/superglue"], False),
        ("MNIST", [], False),
        ("", ["anything"], False),
    ],
)
def test_dataset_matches_is_a_normalised_token_match(
    name: str, texts: list[str], found: bool
) -> None:
    assert dataset_matches(name, texts) is found


def test_score_counts_verified_resources_by_kind_and_checks_the_minimums() -> None:
    case = _case("ml", ["SWE-bench", "MNIST"])
    doc = _doc(
        _resource("benchmark:a", "benchmark", "verified", "princeton-nlp/SWE-bench_Lite"),
        _resource("dataset:b", "dataset", "verified", "x/other"),
        _resource("baseline:c", "baseline", "cited", "o/code"),
        _resource("metric:d", "metric", "verified", "rouge"),
        _resource("benchmark:e", "benchmark", "unknown", "x/mnist"),
    )
    pack = load_pack(profile_of(case))
    scored = score_resources(doc, case, pack)
    assert scored["n_resources"] == 5 and scored["verified"] == 3 and scored["cited"] == 1
    assert scored["verified_benchmark"] == 2  # a verified public dataset is a benchmark too
    assert scored["verified_baseline"] == 0 and scored["verified_metric"] == 1
    assert scored["dataset_recall"] == 1.0  # SWE-bench and MNIST (unverified) are both named
    assert scored["dataset_recall_verified"] == 0.5  # only SWE-bench is verified
    expected_met = 0.0 if scored["shortfalls"] else 1.0
    assert scored["minimums_met"] == expected_met


def test_score_has_no_recall_when_the_case_names_no_dataset() -> None:
    case = _case("se", [])
    scored = score_resources(_doc(), case, load_pack(profile_of(case)))
    assert scored["dataset_recall"] is None and scored["dataset_recall_verified"] is None
    assert scored["verified"] == 0


def test_profile_comes_from_the_case_area_and_the_input_is_the_claim() -> None:
    assert profile_of(_case("se")).model_dump() == {
        "domain": "se",
        "research_type": "comparative_benchmark",
    }
    document = HypothesesArtifact.model_validate_json(hypotheses_document(_case()))
    (hypothesis,) = document.hypotheses
    assert (hypothesis.id, hypothesis.statement) == ("H1", "X beats Y on SWE-bench.")
    assert hypothesis.prediction == "!= 0" and hypothesis.falsify.zone == [0, 0]


def _cost(step: str, tokens: int, seconds: int) -> Any:
    when = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=seconds)
    usage = {"stage": {"input_tokens": tokens, "output_tokens": 0}}
    return SimpleNamespace(step_key=step, payload={"usage": usage}, occurred_at=when)


def test_ground_window_is_the_difference_between_the_last_two_flushes() -> None:
    costs = [_cost("understand", 1000, 10), _cost("ground", 1900, 40)]
    assert ground_window(costs) == (900, 30.0)
    assert ground_window(costs[:1]) == (None, None)


def test_summary_and_table_list_every_case() -> None:
    ok = {
        "id": "a",
        "resources": {
            "verified": 4, "verified_benchmark": 2, "verified_baseline": 1, "verified_metric": 1,
            "minimums_met": 1.0, "dataset_recall": 0.5, "dataset_recall_verified": None,
        },
        "tokens": 1000,
        "wall_sec": 12.0,
    }  # fmt: skip
    failed = {"id": "b", "resources": None, "tokens": 0, "wall_sec": 1.0, "error": "boom"}
    summary = summarise([ok, failed])
    assert summary["verified"]["n"] == 1 and summary["verified"]["mean"] == 4
    assert summary["tokens"]["n"] == 2 and summary["tokens"]["mean"] == 500
    assert "dataset_recall_verified" not in summary
    table = format_table([ok, failed], summary)
    assert "a " in table and "boom" in table and "95% CI" in table
