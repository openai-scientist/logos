from types import SimpleNamespace

from logos_data.record import MemoryRecord
from logos_question.objects import FoundPaper, Gap, Hypothesis, SearchRun, SourceCard

from management.workspace.question.studio_evidence import evidence_summary


def test_empty_evidence_summary():
    result = evidence_summary(MemoryRecord(), None)
    assert result["flow"]["identified"] == 0
    assert result["sources"] == result["verified_literature"] == []
    assert result["data_entries"] == result["hypothesis_links"] == result["gaps"] == []
    assert result["data_version"] is None


def test_recorded_evidence_preserves_provenance_and_checked_quotes():
    record = MemoryRecord()
    paper = FoundPaper(id="paper-1", title="A study", year=2020, doi="10.1/example")
    record.append(
        SearchRun(queries=["study"], found=1, papers=[paper.id], records=[paper], by="person")
    )
    card = record.append(
        SourceCard(
            title=paper.title,
            paper=paper.id,
            doi=paper.doi,
            included=True,
            reason="Relevant",
            quote="Exact words.",
            quote_checked=True,
            proposed_by="person",
        )
    )
    record.append(
        SourceCard(
            title="Legacy",
            included=False,
            reason="Out of scope",
            quote="Unverified",
            proposed_by="person",
        )
    )
    hypothesis = record.append(
        Hypothesis(
            question="q1",
            form="association",
            statement="May vary",
            refuted_if="No change",
            look="after",
            grounds=[card.id, "missing"],
            proposed_by="person",
        )
    )
    gap = record.append(
        Gap(
            kind="context",
            text="Unclear here",
            scope="Search scope",
            proposed_by="person",
            based_on=[card.id],
        )
    )
    record.facts = {"findings": [{"id": "finding-1", "secret": "do not expose"}]}
    result = evidence_summary(record, SimpleNamespace(version="v1"))
    assert result["sources"][0]["year"] == 2020
    assert result["verified_literature"][0]["quote"] == "Exact words."
    assert result["sources"][1]["card"]["quote"] is None
    assert result["hypothesis_links"] == [
        {
            "hypothesis_id": hypothesis.id,
            "version": hypothesis.version,
            "statement": "May vary",
            "refs": [card.id, "missing"],
            "verified_source_ids": [card.id],
        }
    ]
    assert result["gaps"][0]["id"] == gap.id
    assert result["data_entries"] == [{"id": "finding-1", "kind": "findings", "data_version": "v1"}]
