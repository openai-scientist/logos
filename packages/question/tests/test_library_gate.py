"""A project's own PDFs guide and gate the outside literature search."""

import pytest

from logos_data.record import MemoryRecord
from logos_question import phases, review
from logos_question.cards import current as current_cards
from logos_question.literature.models import Paper, SearchReport, SourceRecord
from logos_question.objects import Decision, SourceCard


def _card(file: str, *, included: bool = True) -> SourceCard:
    return SourceCard(
        title=f"Study {file}", included=included, reason="screened",
        criterion="relevant", proposed_by="agent:assistant", file=file,
    )


def test_empty_library_keeps_old_exit_and_outside_search_open():
    record = MemoryRecord()
    review.require_library_ready(record)
    row = next(p for p in phases.progress(record, None) if p["key"] == "literature")
    assert [item["key"] for item in row["exit"]] == [
        "protocol", "screened", "quotes", "appraised"
    ]


def test_every_pdf_and_guided_protocol_are_required_before_outside_search():
    record = MemoryRecord()
    record.library_files = ["pdf-a", "pdf-b"]
    review.write_protocol(record, include=["relevant"], by="agent:assistant")
    with pytest.raises(ValueError, match="pdf-a"):
        review.require_library_ready(record)
    a = review.screen(record, _card("pdf-a"))
    with pytest.raises(ValueError, match="pdf-b"):
        review.require_library_ready(record)
    review.exclude_unreadable(record, file="pdf-b", reason="no extractable text", by="person:p")
    assert review.library_screened(record)
    with pytest.raises(ValueError, match="approve"):
        review.require_library_ready(record)
    proposed = review.write_protocol(
        record, include=["relevant"], queries=["study"],
        library_sources={"relevant": [f"card:{a.id}"], "study": [f"card:{a.id}"]},
        reason="grounded in the kept project PDF", by="agent:assistant",
    )
    with pytest.raises(ValueError, match="approve"):
        review.require_library_ready(record)
    review.check_protocol_approval(record, proposed.id, "approve")
    record.append(Decision(
        stop=review.LIBRARY_PROTOCOL, subject=proposed.id, choice="approve",
        response="choose", by="person:p",
    ))
    review.require_library_ready(record)
    row = next(p for p in phases.progress(record, None) if p["key"] == "literature")
    assert {e["key"]: e["met"] for e in row["exit"]}["library_guided"] is True
    record.library_files.append("pdf-c")
    with pytest.raises(ValueError, match="pdf-c"):
        review.require_library_ready(record)


def test_grounding_rejects_uncitable_or_foreign_refs_and_fallback_needs_a_reason():
    record = MemoryRecord()
    record.library_files = ["a"]
    review.write_protocol(record, include=["relevant"], by="person:p")
    excluded = review.screen(record, _card("a", included=False))
    with pytest.raises(ValueError, match="kept library cards"):
        review.write_protocol(
            record, include=["relevant"], reason="new", by="agent:assistant",
            library_sources={"relevant": [f"card:{excluded.id}"]},
        )
    fallback = review.write_protocol(
        record, include=["relevant"], reason="new", by="agent:assistant",
        library_fallback="all project PDFs were excluded",
    )
    record.append(Decision(
        stop=review.LIBRARY_PROTOCOL, subject=fallback.id, choice="approve",
        response="choose", by="person:p",
    ))
    review.require_library_ready(record)
    review.write_protocol(
        record, include=["relevant"], reason="new evidence", by="agent:assistant",
    )
    with pytest.raises(ValueError, match="approve"):
        review.require_library_ready(record)


def test_related_paper_provenance_is_from_logged_seed_not_matching_title():
    record = MemoryRecord()
    review.write_protocol(record, include=["relevant"], by="person:p")
    card = review.screen(record, _card("a"))
    other = review.screen(record, _card("b"))
    review.log_search(
        record, queries=[f"references:{card.id}"], found=1, papers=["paper-1"],
        errors=[], by="agent:assistant", origin="related", seed_cards=[card.id, other.id],
        paper_seeds={"paper-1": [card.id]},
    )
    assert review.paper_library_sources(record, "paper-1") == [card.id]
    review.log_search(
        record, queries=["unrelated"], found=1, papers=["paper-1"],
        errors=[], by="agent:assistant",
    )
    assert review.paper_library_sources(record, "paper-1") == []


def test_rescreening_a_pdf_replaces_its_current_card_and_reopens_protocol_review():
    record = MemoryRecord()
    record.library_files = ["a"]
    review.write_protocol(record, include=["relevant"], by="person:p")
    kept = review.screen(record, _card("a"))
    guided = review.write_protocol(
        record, include=["relevant"], reason="from library", by="agent:assistant",
        library_sources={"relevant": [f"card:{kept.id}"]},
    )
    record.append(Decision(
        stop=review.LIBRARY_PROTOCOL, subject=guided.id, choice="approve",
        response="choose", by="person:p",
    ))
    assert review.library_protocol_ready(record)
    record.append(Decision(
        stop=review.LIBRARY_PROTOCOL, subject=guided.id, choice="request changes",
        response="answer", by="person:p",
    ))
    assert not review.library_protocol_ready(record)
    record.append(Decision(
        stop=review.LIBRARY_PROTOCOL, subject=guided.id, choice="approve",
        response="choose", by="person:p",
        own_reason="The revisions are acceptable.",
    ))
    assert review.library_protocol_ready(record)
    excluded = review.screen(record, _card("a", included=False))
    assert excluded.based_on == [kept.id]
    assert [c.id for c in current_cards(record) if c.file == "a"] == [excluded.id]
    assert not review.library_protocol_ready(record)
    fallback = review.write_protocol(
        record, include=["relevant"], reason="rescreened", by="agent:assistant",
        library_fallback="the project study was excluded",
    )
    record.append(Decision(
        stop=review.LIBRARY_PROTOCOL, subject=fallback.id, choice="approve",
        response="choose", by="person:p",
    ))
    assert review.library_protocol_ready(record)
    again = review.screen(record, _card("a"))
    assert again.based_on == [excluded.id]
    assert not review.library_protocol_ready(record)


def test_rescreen_supersedes_all_independent_legacy_heads_of_one_file():
    record = MemoryRecord()
    record.library_files = ["a"]
    review.write_protocol(record, include=["relevant"], by="person:p")
    first = record.append(_card("a"))
    second = record.append(SourceCard(
        title="Another", included=False, reason="screened", criterion="relevant",
        proposed_by="agent:assistant", file="a", version=3,
    ))
    assert len([c for c in current_cards(record) if c.file == "a"]) == 2
    latest = review.screen(record, _card("a"))
    assert set(latest.based_on) == {first.id, second.id}
    assert latest.version == 4
    assert [c.id for c in current_cards(record) if c.file == "a"] == [latest.id]


def test_chase_links_only_papers_with_their_own_provider_evidence():
    a = Paper(paper_id="", title="A", source_records=(SourceRecord("openalex", "A"),))
    b = Paper(paper_id="", title="B", source_records=(SourceRecord("openalex", "B"),))
    shared = Paper(paper_id="", title="Shared", source_records=(SourceRecord("openalex", "S"),))
    merged = Paper(
        paper_id="final-shared", title="Shared",
        source_records=(SourceRecord("openalex", "S"), SourceRecord("crossref", "S2")),
    )
    report = SearchReport(
        papers=[
            Paper(paper_id="final-a", title="A", source_records=a.source_records),
            Paper(paper_id="final-b", title="B", source_records=b.source_records),
            merged,
            Paper(paper_id="no-evidence", title="Unknown"),
        ],
        ranked={
            "references:seed-a": {"openalex": [a, shared]},
            "cited_by:seed-b": {"openalex": [b], "crossref": [
                Paper(paper_id="", title="Shared",
                      source_records=(SourceRecord("crossref", "S2"),))
            ]},
        },
    )
    assert review.chase_paper_seeds(report, ["seed-a", "seed-b"], ["references", "cited_by"]) == {
        "final-a": ["seed-a"],
        "final-b": ["seed-b"],
        "final-shared": ["seed-a", "seed-b"],
    }
