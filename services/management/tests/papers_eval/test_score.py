import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "papers_eval_score", Path(__file__).with_name("score.py")
)
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def test_span_matching_respects_source_page_and_chunk_boundaries():
    alternative = {"sha256": "a", "page": 2, "text": "the result is 10"}
    assert score.supports(
        {"sha256": "a", "page": 2, "content": "THE result\n is 10 percent"}, alternative
    )
    assert not score.supports(
        {"sha256": "b", "page": 2, "content": "the result is 10"}, alternative
    )
    assert not score.supports(
        {"sha256": "a", "page": 3, "content": "the result is 10"}, alternative
    )


def test_scores_only_adjudicated_claims_and_excludes_provider_errors_from_refusals():
    case = {
        "gold": {"requires_refusal": True},
        "observation": {
            "error": "timeout",
            "correct_refusal": True,
            "claims": [
                {
                    "supported": False,
                    "needs_citation": True,
                    "citation_complete": False,
                    "links": [{"supports_claim": False}, {"supports_claim": None}],
                }
            ],
        },
    }
    result = score.tally([case])
    assert result["faithfulness"] == {"numerator": 0, "denominator": 1, "rate": 0}
    assert result["citation_correctness"]["denominator"] == 1
    assert result["citation_completeness"]["numerator"] == 0
    assert "correct_refusal" not in result
    assert result["timeout"]["numerator"] == 1


def test_budget_requires_measured_token_counts():
    case = {"gold": {}, "observation": {"chunks": [{"content": "x"}]}}
    try:
        score.tally([case], token_budget=10)
    except ValueError as exc:
        assert "token_count" in str(exc)
    else:
        raise AssertionError("unmeasured tokens must not be estimated")


def test_recall_and_source_coverage_use_each_gold_idea_and_budget():
    first = {"sha256": "a", "page": 1, "text": "first fact"}
    second = {"sha256": "b", "page": 2, "text": "second fact"}
    case = {
        "gold": {
            "criteria": [{"alternatives": [first]}, {"alternatives": [second]}],
            "comparison_sources": [{"alternatives": [first]}, {"alternatives": [second]}],
        },
        "observation": {
            "chunks": [
                {"sha256": "a", "page": 1, "content": "first fact", "token_count": 5},
                {"sha256": "b", "page": 2, "content": "second fact", "token_count": 5},
            ]
        },
    }
    assert score.tally([case])["recall"]["numerator"] == 2
    assert score.tally([case], token_budget=5)["recall"]["numerator"] == 1
    assert score.tally([case], limit=1)["source_coverage"]["rate"] == 0.5
