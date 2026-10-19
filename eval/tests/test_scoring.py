from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from logos_eval.cases import Reference, Target
from logos_eval.env import EnvError, _model, parse_env
from logos_eval.scoring import paper_keys, score_novelty, score_search
from logos_eval.stats import mean_ci


def row(
    title: str, doi: str = "", oa: str = "", pid: str | None = None, provider: str = "openalex"
) -> dict[str, Any]:
    records = [{"provider": provider, "source_id": f"https://openalex.org/{oa}"}] if oa else []
    return {"paper_id": pid or title, "title": title, "doi": doi, "source_records": records}


GOLD = [
    Reference(openalex_id="W1", doi="10.1/a", title="Attention is all you need"),
    Reference(openalex_id="W2", doi="", title="Deep residual learning for image recognition"),
    Reference(openalex_id="W3", doi="10.1/c", title="Short"),
    Reference(openalex_id="W4", doi="", title="A fourth reference that is never found"),
]


def test_matches_by_doi_openalex_id_and_normalised_title() -> None:
    corpus = [
        row("Something else entirely", doi="https://doi.org/10.1/A"),
        row("Unrelated", oa="W3"),
        row("Deep Residual Learning for Image Recognition!"),
        row("Noise paper"),
    ]
    scores = score_search(GOLD, corpus, None)
    assert scores.n_gold == 4 and scores.n_corpus == 4
    assert scores.recall_corpus == pytest.approx(3 / 4)
    assert scores.recall_shortlist is None and scores.precision_shortlist is None


def test_short_titles_do_not_match() -> None:
    assert score_search(GOLD, [row("Short")], None).recall_corpus == 0.0


def test_a_non_openalex_record_id_is_not_an_openalex_match() -> None:
    assert paper_keys(row("Zzz", oa="W1", provider="arxiv")) == set()


def test_shortlist_recall_and_precision() -> None:
    corpus = [row("x", doi="10.1/a"), row("y", oa="W3"), row("z" * 12), row("w" * 12)]
    shortlist = [corpus[0], corpus[2]]
    scores = score_search(GOLD, corpus, shortlist)
    assert scores.recall_corpus == pytest.approx(2 / 4)
    assert scores.recall_shortlist == pytest.approx(1 / 4)
    assert scores.precision_shortlist == pytest.approx(1 / 2)


def test_empty_shortlist_has_zero_recall_and_no_precision() -> None:
    scores = score_search(GOLD, [row("x", doi="10.1/a")], [])
    assert scores.recall_shortlist == 0.0 and scores.precision_shortlist is None


def test_no_gold_gives_no_recall() -> None:
    scores = score_search([], [row("x")], [row("x")])
    assert scores.recall_corpus is None and scores.recall_shortlist is None


def test_duplicate_gold_hits_count_once() -> None:
    corpus = [row("a" * 12, doi="10.1/a"), row("b" * 12, oa="W1")]
    assert score_search(GOLD, corpus, None).recall_corpus == pytest.approx(1 / 4)


TARGET = Target(
    openalex_id="W77", doi="10.9/t", title="The target paper title", date=date(2026, 7, 1)
)


def test_novelty_needs_the_target_named_by_a_tested_verdict() -> None:
    retrieved = [row("The target paper title", pid="p-t"), row("Other", pid="p-o")]
    ok = score_novelty(TARGET, retrieved, "tested", ["p-t"])
    assert ok == {"target_found": True, "verdict": "tested", "tested_by_target": True, "score": 1.0}
    assert score_novelty(TARGET, retrieved, "tested", ["p-o"])["score"] == 0.0
    assert score_novelty(TARGET, retrieved, "related", ["p-t"])["score"] == 0.0
    missing = score_novelty(TARGET, [row("Other", pid="p-o")], "new", [])
    assert missing["target_found"] is False and missing["score"] == 0.0


def test_mean_ci_is_deterministic_and_skips_none() -> None:
    first = mean_ci([0.0, 1.0, None, 1.0, 0.5])
    assert first is not None and first.n == 4 and first.mean == pytest.approx(0.625)
    assert first.low <= first.mean <= first.high
    assert first == mean_ci([0.0, 1.0, None, 1.0, 0.5])
    one = mean_ci([0.4])
    assert one is not None and (one.low, one.high) == (0.4, 0.4)
    assert mean_ci([None]) is None


def test_env_parsing_and_errors_never_show_values() -> None:
    values = parse_env("# c\nLOGOS_STAGE_MODEL='m1'\nexport LOGOS_STAGE_API_KEY=sk-secret\nbad\n")
    assert values == {"LOGOS_STAGE_MODEL": "m1", "LOGOS_STAGE_API_KEY": "sk-secret"}
    with pytest.raises(EnvError) as info:
        _model(values, "STAGE")
    message = str(info.value)
    assert "LOGOS_STAGE_BASE_URL" in message and "sk-secret" not in message and "m1" not in message
