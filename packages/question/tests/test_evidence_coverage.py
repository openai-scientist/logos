import pytest

from logos_data.record import MemoryRecord
from logos_question import review, synthesis
from logos_question.literature import screening, work
from logos_question.objects import FoundPaper, FullText, ScreeningDecision, SourceCard


def _record(*ids, staged=True, kind="scoping"):
    record = MemoryRecord()
    review.write_protocol(
        record,
        include=["students"],
        exclude=["no grades"],
        by="person:test",
        staged=staged,
        kind=kind,
    )
    review.log_search(
        record,
        queries=["students"],
        found=len(ids),
        errors=[],
        by="person:test",
        records=[FoundPaper(id=i, title=i, abstract="Working students") for i in ids],
    )
    return record


def _screen(record, paper, stage, outcome="pass", criterion="include_1"):
    result = screening.batch(
        record,
        round_name=stage,
        by="person:test",
        items=[
            {
                "paper_id": paper,
                "outcome": outcome,
                "criterion": criterion,
                "reason": "Checked the criterion",
            }
        ],
    )
    assert not result["refused"]


def _full_text(record, paper):
    record.append(
        FullText(paper=paper, url="https://example.org/paper", text="Results", by="person:test")
    )


def test_relevance_counts_are_unpaginated_exclusive_and_use_deepest_observed_basis():
    record = _record("abstract", "full", "excluded", "title", "unavailable", "retracted")
    # Repeated discovery of the same canonical report must not inflate counts.
    review.log_search(
        record,
        queries=["working"],
        found=1,
        errors=[],
        by="person:test",
        records=[FoundPaper(id="abstract", title="abstract", abstract="Working students")],
    )
    for paper in ("abstract", "full", "excluded", "title", "unavailable", "retracted"):
        _screen(record, paper, "title")
    for paper in ("abstract", "full", "excluded", "retracted"):
        _screen(record, paper, "abstract")
    _screen(record, "unavailable", "abstract", "unavailable")
    for paper in ("full", "excluded"):
        _full_text(record, paper)
    _screen(record, "full", "full_text")
    _screen(record, "excluded", "full_text", "exclude", "exclude_1")
    review.log_search(
        record,
        queries=["retraction"],
        found=1,
        errors=[],
        by="person:test",
        records=[FoundPaper(id="retracted", title="retracted", retracted=True)],
    )
    for claim in ("Work", "Grades"):
        synthesis.extract(
            record,
            paper_id="abstract",
            depth="abstract",
            quote="Working students",
            claim=claim,
            population="Students",
            study_design="cohort",
            measure=claim,
            direction="supports",
            locator="Abstract",
            by="person:test",
        )
    coverage = work.progress(record, limit=1)["coverage"]
    assert coverage["reports"] == 6
    assert coverage["relevance"] == {
        "judged_relevant": 2,
        "excluded_by_protocol": 1,
        "unresolved": 2,
        "retracted": 1,
        "relevant_by_basis": {
            "full_text_screened": 1,
            "abstract_screened": 1,
            "checked_card": 0,
        },
        "excluded_by_criterion": {"exclude_1": {"criterion": "no grades", "count": 1}},
        "full_text_retrieved": 2,
        "evidence_in_matrix": 1,
    }
    assert work.progress(record, offset=100)["coverage"] == coverage


def test_compatible_revisions_retain_assessments_but_criteria_changes_reopen_relevance():
    record = _record("paper", kind="systematic")
    _screen(record, "paper", "title")
    _screen(record, "paper", "abstract")
    # Relevance is observed at abstract depth even when systematic extraction needs full text.
    assert work.progress(record)["coverage"]["relevance"]["judged_relevant"] == 1
    review.write_protocol(
        record,
        include=["students"],
        exclude=["no grades"],
        queries=["new query"],
        by="person:test",
        reason="Expand search",
        staged=True,
        kind="systematic",
    )
    assert work.progress(record)["coverage"]["relevance"]["judged_relevant"] == 1
    review.write_protocol(
        record,
        include=["graduates"],
        by="person:test",
        reason="Change population",
        staged=True,
        kind="systematic",
    )
    assert work.progress(record)["coverage"]["relevance"]["unresolved"] == 1


def test_checked_card_fallback_requires_current_inclusion_criterion_and_checked_quote():
    record = _record("kept", "unchecked", "old", staged=False)
    for paper in ("kept", "unchecked", "old"):
        record.append(
            SourceCard(
                paper=paper,
                title=paper,
                included=True,
                quote="Working students",
                quote_checked=paper != "unchecked",
                criterion="students",
                reason="Relevant",
                protocol_id="obsolete" if paper == "old" else "",
                proposed_by="person:test",
            )
        )
    counts = work.progress(record)["coverage"]["relevance"]
    assert counts["relevant_by_basis"]["checked_card"] == 1
    assert counts["unresolved"] == 2


def test_unverifiable_exclusion_does_not_claim_protocol_exclusion_or_relevance():
    record = _record("paper")
    protocol = review.protocol(record)
    record.append(
        ScreeningDecision(
            paper_id="paper",
            protocol_id=protocol.id,
            round="title",
            outcome="exclude",
            criterion="missing_rule",
            reason="Imported decision",
            by="person:test",
        )
    )
    counts = work.progress(record)["coverage"]["relevance"]
    assert counts["excluded_by_protocol"] == 0
    assert counts["unresolved"] == 1


def test_retrieval_and_full_text_assessment_are_independent_observations():
    record = _record("retrieved", "missing_text", "abstract")
    _full_text(record, "retrieved")
    for paper in ("missing_text", "abstract"):
        _screen(record, paper, "title")
        _screen(record, paper, "abstract", "pending" if paper == "missing_text" else "pass")
        # Imported assessments without stored text cannot establish full-text depth.
        record.append(
            ScreeningDecision(
                paper_id=paper,
                protocol_id=review.protocol(record).id,
                round="full_text",
                outcome="pass",
                criterion="include_1",
                reason="Imported assessment",
                by="person:test",
            )
        )
    counts = work.progress(record)["coverage"]["relevance"]
    assert counts["full_text_retrieved"] == 1
    assert counts["relevant_by_basis"] == {
        "full_text_screened": 0,
        "abstract_screened": 1,
        "checked_card": 0,
    }
    assert counts["unresolved"] == 2


def test_reports_without_a_protocol_remain_unresolved_even_with_a_checked_card():
    record = MemoryRecord()
    review.log_search(
        record,
        queries=["students"],
        found=1,
        errors=[],
        by="person:test",
        records=[FoundPaper(id="paper", title="Paper", abstract="Working students")],
    )
    record.append(
        SourceCard(
            paper="paper",
            title="Paper",
            included=True,
            quote="Working students",
            quote_checked=True,
            criterion="students",
            reason="Relevant",
            proposed_by="person:test",
        )
    )
    counts = work.progress(record)["coverage"]["relevance"]
    assert counts["judged_relevant"] == 0
    assert counts["unresolved"] == 1


@pytest.mark.parametrize("pending_stage", ["title", "abstract"])
def test_pending_screening_is_surfaced_after_later_access_is_resolved(pending_stage):
    record = _record("paper")
    for stage in ("title", "abstract"):
        _screen(record, "paper", stage, "pending" if stage == pending_stage else "unavailable")
    _screen(record, "paper", "full_text", "unavailable")
    assert work.progress(record)["items"][0]["next_action"] == f"screen_{pending_stage}"


def test_pending_title_allows_abstract_review_to_proceed():
    record = _record("paper")
    _screen(record, "paper", "title", "pending")
    assert work.progress(record)["items"][0]["next_action"] == "screen_abstract"


def test_a_systematic_review_keeps_a_paper_on_its_abstract_once_its_full_text_is_unavailable():
    record = _record("paper", kind="systematic")
    _screen(record, "paper", "title")
    _screen(record, "paper", "abstract")
    protocol = review.protocol(record)
    assert (
        screening.eligible_depth(protocol, screening.decisions(record, protocol.id), "paper")
        is None
    )
    _screen(record, "paper", "full_text", outcome="unavailable")
    current = screening.decisions(record, protocol.id)
    assert screening.eligible_depth(protocol, current, "paper") == "abstract"


def test_the_handoff_says_which_kept_papers_rest_on_their_abstract():
    from logos_question.handoff import _unscreened

    record = _record("paper", staged=False)
    record.append(
        SourceCard(
            paper="paper", title="paper", included=True, quote="Working students",
            quote_checked=True, criterion="students", reason="Relevant",
            proposed_by="person:test", evidence_depth="abstract",
        )
    )  # fmt: skip
    (said,) = [line for line in _unscreened(record) if "abstract only" in line]
    assert "paper" in said
