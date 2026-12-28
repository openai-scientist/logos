import pytest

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
