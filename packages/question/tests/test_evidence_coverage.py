from logos_data.record import MemoryRecord
from logos_question import studies, synthesis
from logos_question.literature import screening, work
from logos_question.objects import FoundPaper, FullText, ScreeningDecision, SourceCard, UnreadText


def _record(*ids, staged=True, kind="scoping"):
    record = MemoryRecord()
    studies.write_protocol(
        record,
        include=["students"],
        exclude=["no grades"],
        by="person:test",
        staged=staged,
        kind=kind,
    )
    studies.log_search(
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
    studies.log_search(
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
    studies.log_search(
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
        "full_text_retrieved": 2,
        "evidence_in_matrix": 1,
    }
    assert work.progress(record, offset=100)["coverage"] == coverage


def test_a_revision_of_the_criteria_retains_the_assessments():
    record = _record("paper", kind="systematic")
    _screen(record, "paper", "title")
    _screen(record, "paper", "abstract")
    # Relevance is observed at abstract depth even when systematic extraction needs full text.
    assert work.progress(record)["coverage"]["relevance"]["judged_relevant"] == 1
    studies.write_protocol(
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
    studies.write_protocol(
        record,
        include=["graduates"],
        by="person:test",
        reason="Change population",
        staged=True,
        kind="systematic",
    )
    seen = work.progress(record)
    assert seen["coverage"]["relevance"]["judged_relevant"] == 1
    assert "students" in seen["items"][0]["decided_on"]


def test_checked_card_fallback_requires_a_checked_quote():
    record = _record("kept", "unchecked", staged=False)
    for paper in ("kept", "unchecked"):
        record.append(
            SourceCard(
                paper=paper,
                title=paper,
                included=True,
                quote="Working students",
                quote_checked=paper != "unchecked",
                criterion="students",
                reason="Relevant",
                proposed_by="person:test",
            )
        )
    counts = work.progress(record)["coverage"]["relevance"]
    assert counts["relevant_by_basis"]["checked_card"] == 1
    assert counts["unresolved"] == 1


def test_unverifiable_exclusion_does_not_claim_protocol_exclusion_or_relevance():
    record = _record("paper")
    protocol = studies.protocol(record)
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
                protocol_id=studies.protocol(record).id,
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
    studies.log_search(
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


def test_a_paper_nobody_read_asks_only_to_be_read():
    assert work.progress(_record("paper"))["items"][0]["next_action"] == "read"


def test_a_systematic_review_keeps_a_paper_on_its_abstract_once_its_full_text_is_unavailable():
    record = _record("paper", kind="systematic")
    _screen(record, "paper", "title")
    _screen(record, "paper", "abstract")
    protocol = studies.protocol(record)
    assert screening.eligible_depth(protocol, screening.decisions(record), "paper") is None
    _screen(record, "paper", "full_text", outcome="unavailable")
    current = screening.decisions(record)
    assert screening.eligible_depth(protocol, current, "paper") == "abstract"


def test_the_handoff_says_which_kept_papers_rest_on_their_abstract():
    from logos_question.handoff import _literature_limits

    record = _record("paper", staged=False)
    record.append(
        SourceCard(
            paper="paper", title="paper", included=True, quote="Working students",
            quote_checked=True, criterion="students", reason="Relevant",
            proposed_by="person:test", evidence_depth="abstract",
        )
    )  # fmt: skip
    record.append(UnreadText(paper="paper", why="a.org: HTTP 403", by="agent:a"))
    (said,) = [line for line in _literature_limits(record) if "abstract only" in line]
    assert "paper (a.org: HTTP 403)" in said
