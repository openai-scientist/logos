import pytest
from pydantic import ValidationError

from logos_data.record import MemoryRecord
from logos_question import evidence_comparison as comparison
from logos_question.objects import EvidenceComparison, EvidenceFinding, SourceCard, StudyGroup


def _source(record, title, *, paper="", doi=None):
    return record.append(
        SourceCard(
            title=title,
            paper=paper,
            doi=doi,
            quote="Measured result",
            quote_checked=True,
            included=True,
            reason="Relevant study",
            proposed_by="person:test",
        )
    )


def _finding(record, source, claim="Costs predict hours", *, study_design="Survey", **extra):
    return record.append(
        EvidenceFinding(
            claim=claim,
            card=source.id,
            population="Students",
            study_design=study_design,
            measure="Work hours",
            direction="supports",
            locator="p. 3",
            by="person:test",
            **extra,
        )
    )


def _input(rows, **changes):
    return comparison.ComparisonInput(
        **{
            "focus": "Work hours and academic performance",
            "findings": [finding.id for finding in rows],
            "relationship": "different_designs",
            "differences": "Cross-sectional and longitudinal studies use different controls",
            "limits": "Their designs do not justify the same causal conclusion",
            "next_step": "Check whether population and outcome definitions overlap",
            **changes,
        }
    )


def test_different_claims_can_be_compared_with_design_limits_and_provenance():
    record = MemoryRecord()
    left = _source(record, "Cross-sectional survey", paper="paper:a")
    right = _source(record, "Longitudinal study", paper="paper:b")
    a = _finding(record, left, "Work and GPA are associated", study_design="Cross-sectional")
    b = _finding(record, right, "Changes in work precede GPA changes", study_design="Longitudinal")
    request = _input([a, b])
    made = comparison.record_comparison(record, request, by="person:test")
    assert made.focus == request.focus and made.limits == request.limits
    assert made.relationship == "different_designs"
    assert set(made.based_on) == {a.id, b.id, left.id, right.id}
    assert comparison.record_comparison(record, request, by="retry") == made
    labeled = _input([a, b], findings=[f"{a.id}: association", f"Result {b.id} at p. 3"])
    assert comparison.record_comparison(record, labeled, by="retry") == made
    ambiguous = _input([a, b], findings=[f"{a.id} or {b.id}", b.id])
    with pytest.raises(ValueError, match="current eligible"):
        comparison.record_comparison(record, ambiguous, by="retry")
    assert record.count(EvidenceComparison) == 1
    shown = comparison.view(record)
    assert shown["comparisons"] == [made.model_dump(mode="json")]
    assert shown["stale_comparisons"] == []
    restored = MemoryRecord()
    restored.lines = record.lines
    assert list(restored.items(EvidenceComparison)) == [made]


def test_duplicate_findings_and_reports_of_the_same_study_are_rejected():
    record = MemoryRecord()
    left = _source(record, "Report A", paper="paper:a")
    right = _source(record, "Report B", paper="paper:b")
    a = _finding(record, left)
    b = _finding(record, right, "Another measure")
    with pytest.raises(ValueError, match="distinct findings"):
        comparison.record_comparison(record, _input([a, a]), by="person:test")
    group = record.append(
        StudyGroup(reports=["paper:a", "paper:b"], reason="Same cohort", by="person:test")
    )
    with pytest.raises(ValueError, match="independent studies"):
        comparison.record_comparison(record, _input([a, b]), by="person:test")
    third = _source(record, "Independent study", paper="paper:c")
    c = _finding(record, third)
    made = comparison.record_comparison(record, _input([a, c]), by="person:test")
    assert group.id in made.based_on


def test_same_doi_is_one_study_even_with_different_report_ids():
    record = MemoryRecord()
    a = _finding(record, _source(record, "A", paper="a", doi="10.1/STUDY"))
    b = _finding(record, _source(record, "B", paper="b", doi="https://doi.org/10.1/study"))
    with pytest.raises(ValueError, match="independent studies"):
        comparison.record_comparison(record, _input([a, b]), by="person:test")


def test_superseded_findings_and_withdrawn_sources_make_comparisons_stale():
    record = MemoryRecord()
    left = _source(record, "A")
    right = _source(record, "B")
    a, b = _finding(record, left), _finding(record, right)
    made = comparison.record_comparison(record, _input([a, b]), by="person:test")
    revised = _finding(record, left, "Revised claim", version=2, based_on=[a.id])
    assert comparison.view(record) == {"comparisons": [], "stale_comparisons": [made.id]}
    with pytest.raises(ValueError, match="current eligible"):
        comparison.record_comparison(record, _input([a, b]), by="person:test")
    updated = comparison.record_comparison(record, _input([revised, b]), by="person:test")
    record.append(
        SourceCard(
            **right.model_dump(exclude={"id", "version", "based_on", "included"}),
            included=False,
            version=2,
            based_on=[right.id],
        )
    )
    assert comparison.view(record) == {
        "comparisons": [],
        "stale_comparisons": [made.id, updated.id],
    }
    assert record.count(EvidenceComparison) == 2


def test_missing_findings_and_empty_fields_are_rejected_without_writing():
    record = MemoryRecord()
    a = _finding(record, _source(record, "A"))
    with pytest.raises(ValueError, match="current eligible"):
        comparison.record_comparison(record, _input([a], findings=[a.id, "missing"]), by="p")
    with pytest.raises(ValidationError):
        _input([a])
    with pytest.raises(ValidationError):
        _input([a, a], limits="   ")
    assert record.count(EvidenceComparison) == 0
