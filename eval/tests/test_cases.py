from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from logos_contract.case import ResearchCase

from logos_eval.build import eligible, pick, split_counts, write_cases
from logos_eval.cases import (
    build_case,
    claim_sentence,
    extract_datasets,
    make_topic,
    research_case,
    short_id,
    split_sentences,
)


def inverted(text: str) -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for position, word in enumerate(text.split()):
        index.setdefault(word, []).append(position)
    return index


ABSTRACT = (
    "Large language models write code. We study repair of failing tests. "
    "We show that a small verifier helps on HumanEval and SWE-bench. Code is released."
)


def work(wid: str = "W1", abstract: str = ABSTRACT, refs: int = 16, day: str = "2026-07-10") -> Any:
    return {
        "id": f"https://openalex.org/{wid}",
        "doi": "https://doi.org/10.1000/Target",
        "title": "Verifier-guided  repair",
        "publication_date": day,
        "abstract_inverted_index": inverted(abstract),
        "referenced_works": [f"https://openalex.org/W9{i}" for i in range(refs)],
    }


def test_split_sentences() -> None:
    assert split_sentences("A b. C d?  E f!") == ["A b.", "C d?", "E f!"]
    assert split_sentences("") == []


def test_claim_is_the_first_sentence_with_a_marker() -> None:
    sentences = split_sentences(ABSTRACT)
    assert claim_sentence(sentences) == (
        "We show that a small verifier helps on HumanEval and SWE-bench."
    )


def test_marker_match_ignores_case_and_takes_the_earliest_sentence() -> None:
    sentences = ["Intro.", "It can IMPROVE a lot.", "We find more."]
    assert claim_sentence(sentences) == "It can IMPROVE a lot."


def test_claim_without_a_marker_is_the_second_sentence() -> None:
    assert claim_sentence(["One.", "Two.", "Three."]) == "Two."
    assert claim_sentence(["Only one."]) == "Only one."


def test_datasets_match_known_names_on_word_boundaries() -> None:
    found = extract_datasets("Tested on HumanEval, SWE-bench and MATH-500 but not on ARCHIVE.")
    assert found == ["HumanEval", "SWE-bench"]
    assert extract_datasets("No benchmark here.") == []


def test_topic_is_title_plus_first_sentence_verbatim() -> None:
    assert make_topic("A title", "First one.") == "A title. First one."
    assert make_topic("Why?", "First one.") == "Why? First one."


def test_a_bench_case_becomes_a_settled_research_case() -> None:
    case = build_case(work(), [], "se")
    wire = research_case(case, ["software engineering"])
    parsed = ResearchCase.from_params({"case": wire})  # the form every stage reads (settled)
    assert parsed.status == "settled" and parsed.intent.kind == "compare"
    assert (
        parsed.intent.text
        == "Benchmark case: compare methods and generate testable hypotheses for this topic"
    )
    assert parsed.problem is not None and parsed.problem.text == case.topic
    assert parsed.domains == ["software engineering"]
    assert not (parsed.context or parsed.constraints or parsed.references or parsed.charter)


def test_a_topic_too_short_for_a_problem_is_refused() -> None:
    case = build_case(work(), [], "se").model_copy(update={"topic": "Too short"})
    with pytest.raises(ValueError):
        research_case(case, [])


def test_build_case_fields() -> None:
    refs = [
        {
            "id": "https://openalex.org/W90",
            "doi": "https://doi.org/10.1/A",
            "title": "Ref  A",
            "publication_year": 2020,
        },
        {"id": "https://openalex.org/W91", "doi": None, "title": None, "publication_year": None},
    ]
    case = build_case(work(), refs, "se")
    assert case.id == "se-W1" and case.area == "se"
    assert case.topic == "Verifier-guided repair. Large language models write code."
    assert case.published_before == date(2026, 7, 9)
    assert case.target.openalex_id == "W1" and case.target.doi == "10.1000/target"
    assert case.target.date == date(2026, 7, 10)
    assert [r.openalex_id for r in case.gold_references] == ["W90", "W91"]
    assert case.gold_references[0].doi == "10.1/a" and case.gold_references[0].title == "Ref A"
    assert case.gold_references[1].year == 0
    assert case.novelty_claim.startswith("We show")
    assert case.datasets.names == ["HumanEval", "SWE-bench"] and case.datasets.weak


def test_published_before_crosses_a_month_boundary() -> None:
    case = build_case(work(day="2026-08-01"), [], "ml")
    assert case.published_before == date(2026, 7, 31)


def test_build_case_rejects_a_work_without_two_sentences() -> None:
    with pytest.raises(ValueError):
        build_case(work(abstract="Only one sentence here."), [], "ml")


def test_eligible_needs_references_area_words_and_a_date_after_the_cut() -> None:
    after = date(2026, 6, 1)
    assert eligible(work(), "se", after)
    assert not eligible(work(refs=14), "se", after)
    assert not eligible(work(day="2026-05-30"), "se", after)
    assert not eligible(work(abstract="Plain words here. More plain words."), "se", after)
    assert eligible(work(), "ml", after)


def test_pick_is_deterministic_and_sorted() -> None:
    pool = [work(f"W{i}") for i in range(30, 0, -1)]
    first = pick(pool, 5, seed=7)
    assert [short_id(w["id"]) for w in first] == sorted(short_id(w["id"]) for w in first)
    assert first == pick(list(reversed(pool)), 5, seed=7)
    assert first != pick(pool, 5, seed=8)


def test_split_counts_is_balanced() -> None:
    assert split_counts(15) == {"ml": 8, "se": 7}
    assert split_counts(4) == {"ml": 2, "se": 2}


def test_write_cases_keeps_existing_files_unless_forced(tmp_path: Path) -> None:
    case = build_case(work(), [], "se")
    assert len(write_cases([case], tmp_path, force=False)) == 1
    path = tmp_path / "se-W1.json"
    path.write_text("kept", encoding="utf-8")
    assert write_cases([case], tmp_path, force=False) == []
    assert path.read_text(encoding="utf-8") == "kept"
    assert len(write_cases([case], tmp_path, force=True)) == 1
    assert '"published_before": "2026-07-09"' in path.read_text(encoding="utf-8")
