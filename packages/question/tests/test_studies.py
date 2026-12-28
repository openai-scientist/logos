"""The review: criteria before screening, a search log and a PRISMA flow code counts, and an
appraisal of every kept study a person confirms."""

import pytest

from logos_data.record import MemoryRecord
from logos_question import cards, studies, synthesis
from logos_question.handoff import _evidence, handoff
from logos_question.literature import screening
from logos_question.objects import (
    Chain,
    EvidenceFinding,
    FoundPaper,
    Hypothesis,
    ProposedSources,
    Question,
    SourceCard,
)

AGENT, PERSON = "agent:question", "person:dat"


def _card(included=True, criterion="students in higher education", **extra):
    return SourceCard(
        title=extra.pop("title", "Work and grades"), quote="q", quote_checked=True,
        included=included, reason="screened", criterion=criterion, proposed_by=AGENT, **extra,
    )  # fmt: skip


def test_new_criteria_are_a_new_version():
    record = MemoryRecord()
    studies.write_protocol(
        record, include=["students in higher education"], exclude=["no outcome on grades"],
        queries=["student work grades"], by=PERSON,
    )  # fmt: skip
    studies.screen(record, _card())
    changed = studies.write_protocol(record, include=["any student"], by=PERSON, reason="too few")
    assert changed.version == 2 and studies.protocol(record) == changed


def test_the_prisma_flow_is_counted_from_the_record():
    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], exclude=["no grades"], by=PERSON)
    studies.log_search(
        record, queries=["a"], found=7, records=_found("p1", "p2", "p3"), errors=[], by=AGENT
    )
    studies.log_search(record, queries=["b"], found=4, records=_found("p3", "p4"),
                      errors=["crossref"], by=AGENT)  # fmt: skip
    studies.screen(record, _card(criterion="students", paper="p1"))
    studies.screen(record, _card(False, "no grades", title="Other", paper="p2"))
    flow = studies.prisma(record)
    assert flow["identified"] == 11 and flow["duplicates"] == 7
    assert flow["screened"] == 2 and flow["not_screened"] == 2
    assert flow["included"] == 1 and flow["citable"] == 1
    assert flow["excluded_by_reason"] == {"no grades": 1} and flow["excluded_by"] == {"agent": 1}
    assert flow["failed_sources"] == ["crossref"]


def _found(*ids):
    return [FoundPaper(id=i, title=f"Study {i}", abstract="Working students") for i in ids]


def _eligible(record, paper="p1"):
    for round_name in ("title", "abstract"):
        result = screening.batch(
            record, round_name=round_name, by=AGENT,
            items=[{"paper_id": paper, "outcome": "pass", "criterion": "include_1",
                    "reason": "Studies working students"}],
        )  # fmt: skip
        assert not result["refused"]


def test_a_change_of_criteria_keeps_the_studies_and_names_those_kept_on_the_old_words():
    record = MemoryRecord()
    original = studies.write_protocol(
        record, include=["students"], queries=["hours"], by=PERSON, staged=True, kind="scoping"
    )
    studies.log_search(
        record, queries=["hours"], found=1, records=_found("p1"), errors=[], by=AGENT
    )
    _eligible(record)
    source = studies.screen(record, _card(criterion="students", paper="p1"))
    finding = synthesis.extract(
        record, paper_id="p1", depth="abstract", quote="Working students",
        claim="Work and grades are related", population="Students", study_design="observational",
        measure="Grades", direction="supports", locator="Abstract", by=AGENT,
    )  # fmt: skip
    assert finding.card == source.id

    extended = studies.write_protocol(
        record, include=["students"], queries=["hours", "work"], by=AGENT, staged=True,
        kind="scoping", reason="Search for contrary evidence",
    )  # fmt: skip
    assert extended.id != original.id
    assert screening.progress(record)["stages"]["abstract"]["pass"] == 1
    assert cards.citable(record) == [source]
    assert [f["study_id"] for f in synthesis.matrix(record)["findings"]] == ["p1"]
    retry = studies.write_protocol(
        record, include=["students"], queries=["hours", "work"], by=AGENT, staged=True,
        kind="scoping", reason="Already included",
    )  # fmt: skip
    assert retry.id == extended.id

    revised = studies.write_protocol(
        record, include=["graded", "students in college"], exclude=["no grades"],
        queries=["hours", "work"],
        by=PERSON, staged=True, kind="scoping", reason="Require a grade outcome",
    )  # fmt: skip
    assert revised.version == 3 and cards.citable(record) == [source]
    assert synthesis.matrix(record)["stale_findings"] == []
    assert screening.progress(record)["reworded"] == {"p1": "students"}
    _eligible(record)  # decided again on the new words
    assert screening.reworded(record) == {} and cards.citable(record) == [source]
    turned = MemoryRecord()  # a line that kept papers and now sets them aside
    studies.log_search(turned, queries=["q"], found=1, records=_found("p1"), errors=[], by=AGENT)
    studies.write_protocol(turned, include=["lab studies"], by=AGENT, staged=True)
    screening.batch(turned, round_name="title", by=AGENT, items=[
        {"paper_id": "p1", "outcome": "pass", "criterion": "include_1", "reason": "r"},
    ])  # fmt: skip
    studies.write_protocol(turned, include=[], exclude=["lab studies"], by=PERSON, staged=True)
    assert screening.reworded(turned) == {"p1": "lab studies"}
    assert len(synthesis.matrix(record)["findings"]) == 1
    excluded = screening.batch(
        record, round_name="title", by=PERSON,
        items=[{"paper_id": "p1", "outcome": "exclude", "criterion": "exclude_1",
                "reason": "Grade measure not present"}],
    )  # fmt: skip
    assert not excluded["refused"]
    assert cards.citable(record) == []
    assert synthesis.matrix(record)["stale_findings"] == [finding.id]


def test_extracts_checked_passages_in_one_step_and_keeps_more_than_one_for_the_report():
    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], by=PERSON, staged=True, kind="scoping")
    search = studies.log_search(
        record, queries=["hours"], found=1, errors=[], by=AGENT, records=[
            FoundPaper(id="p1", title="Work", abstract="Grades fell. Attendance was unchanged.")
        ],
    )  # fmt: skip
    _eligible(record)
    fields = {
        "paper_id": "p1",
        "population": "Students",
        "study_design": "cohort",
        "direction": "supports",
        "locator": "Abstract",
        "by": AGENT,
        "depth": "abstract",
    }
    with pytest.raises(ValueError, match="word for word"):
        synthesis.extract(record, quote="Grades went up.", claim="Grades", measure="GPA", **fields)
    assert list(record.items(SourceCard)) == []
    first = synthesis.extract(record, quote="Grades fell.", claim="Grades", measure="GPA", **fields)
    assert (
        synthesis.extract(record, quote="Grades fell.", claim="Grades", measure="GPA", **fields).id
        == first.id
    )
    second = synthesis.extract(
        record, quote="Attendance was unchanged.", claim="Attendance", measure="Visits", **fields
    )
    assert first.card == second.card
    assert first.source_version == search.id
    assert first.based_on == [first.card, search.id]
    rows = synthesis.matrix(record)["findings"]
    assert [row["citation"]["quote"] for row in rows] == [
        "Grades fell.", "Attendance was unchanged.",
    ]  # fmt: skip
    assert all(row["citation"]["depth"] == "abstract" for row in rows)
    assert record.count(type(first)) == 2


def test_review_work_prioritizes_selected_reports_and_names_what_still_needs_extraction():
    from logos_question.literature import work

    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], by=PERSON, staged=True, kind="scoping")
    public, local = _found("public", "selected")
    local = local.model_copy(update={"providers": ["project_documents"]})
    studies.log_search(
        record, queries=["hours"], found=2, records=[public, local], errors=[], by=AGENT
    )
    for paper in ("public", "selected"):
        _eligible(record, paper)
    studies.scope_note(record, reason="The corpus is limited to the located abstracts.", by=AGENT)
    view = work.progress(record)
    assert [row["paper_id"] for row in view["items"]] == ["selected", "public"]
    assert [row["next_action"] for row in view["items"]] == ["assess_full_text", "extract"]
    assert [row["extract_at"] for row in view["items"]] == ["abstract", "abstract"]
    assert view["coverage"]["state"] == "pending"
    assert view["coverage"]["ready_for_extraction"] == 2
    assert work.progress(record, limit=1)["next"] == 1


def test_review_records_a_limited_outcome_when_no_report_can_support_extraction():
    from logos_question.literature import work

    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], by=PERSON, staged=True, kind="scoping")
    studies.log_search(record, queries=["students"], found=0, records=[], errors=[], by=AGENT)
    assert work.progress(record)["coverage"]["state"] == "pending"
    studies.scope_note(record, reason="No reports found in the selected sources.", by=AGENT)
    assert work.progress(record)["coverage"]["state"] == "limited"


def test_an_eligible_abstract_can_be_marked_insufficient_with_a_versioned_reason():
    from logos_question.literature import work

    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], by=PERSON, staged=True, kind="scoping")
    studies.log_search(
        record, queries=["hours"], found=1, records=_found("p1"), errors=[], by=AGENT
    )
    _eligible(record)
    saved = work.limit_extraction(
        record, paper_id="p1", reason="The abstract names no measure or results.", by=AGENT
    )
    assert (
        work.limit_extraction(
            record, paper_id="p1", reason="The abstract names no measure or results.", by=AGENT
        )
        == saved
    )
    studies.scope_note(
        record, reason="The eligible abstract contains no extractable result.", by=AGENT
    )
    result = work.progress(record)
    assert result["coverage"]["state"] == "limited"
    assert result["items"][0]["extraction_limit"]["id"] == saved.id
    assert result["coverage"]["ready_for_extraction"] == 0


def test_scope_note_cannot_bypass_a_readable_report_at_handoff():
    from logos_question.literature import work

    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], by=PERSON, staged=True, kind="scoping")
    asked = record.append(Question(text="What is known about working students?",
                                   source="researcher", kind="describe", family="describe",
                                   ceiling="describe", main=True, chosen_by=PERSON,
                                   proposed_by=AGENT))  # fmt: skip
    studies.log_search(
        record, queries=["hours"], found=1, records=_found("p1"), errors=[], by=AGENT
    )
    _eligible(record)
    screening.batch(
        record, round_name="full_text", by=AGENT,
        items=[{"paper_id": "p1", "outcome": "unavailable", "criterion": "include_1",
                "reason": "No open copy indexed"}],
    )  # fmt: skip
    note = "The review covers a single selected abstract. It does not establish a gap."
    studies.scope_note(record, reason=note, by=AGENT)
    coverage = work.progress(record)["coverage"]
    assert coverage["state"] == "pending" and coverage["ready_for_extraction"] == 1
    synthesis.extract(
        record, paper_id="p1", depth="abstract", quote="Working students",
        claim="The students' work was examined", population="Students", study_design="Unclear",
        measure="Work", direction="supports", locator="Abstract", by=AGENT,
    )  # fmt: skip
    studies.scope_note(record, reason=note, by=AGENT)
    # a describe question holds its main hypothesis and a rival before it is handed
    cited = record.append(_card(title="Working students"))
    for statement, rival in (("Most students work.", False), ("Few students work.", True)):
        record.append(Hypothesis(
            question=asked.id, form="structure", statement=statement,
            refuted_if="The share is on the other side of half.",
            chain=Chain(theory="Cost of study", theory_grounds=[cited.id],
                        mechanism="Fees push students to work"),
            rival=rival, rival_prediction="Under half work" if rival else "",
            look="before", proposed_by=AGENT,
        ))  # fmt: skip
    package = handoff(record)
    assert package["evidence"]["synthesis"]["state"] == "grounded"
    assert package["evidence"]["gaps"] == []


def test_findings_of_two_studies_stand_and_a_comparison_the_writer_made_is_shown():
    from logos_question import evidence_comparison
    from logos_question.literature import work

    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], by=PERSON, staged=True, kind="scoping")
    studies.log_search(
        record, queries=["hours"], found=2, records=_found("p1", "p2"), errors=[], by=AGENT
    )
    found = []
    for paper, direction in (("p1", "supports"), ("p2", "null")):
        _eligible(record, paper)
        found.append(synthesis.extract(
            record, paper_id=paper, depth="abstract", quote="Working students", claim=paper,
            population="Students", study_design="cohort", measure="GPA", direction=direction,
            locator="Abstract", by=AGENT,
        ))  # fmt: skip
    assert work.progress(record)["coverage"]["state"] == "grounded"
    item = evidence_comparison.record_comparison(record, evidence_comparison.ComparisonInput(
        focus="Work and GPA", findings=[f.id for f in found], relationship="different_results",
        differences="The first reports an association. The second reports a null result.",
        limits="The abstracts do not establish the reason for the difference.",
        next_step="Compare the workload and grading definitions before interpreting the estimates.",
    ), by=AGENT)  # fmt: skip
    comparison = synthesis.matrix(record)["comparisons"][0]
    assert comparison["id"] == item.id


def test_nobody_asked_may_rest_on_papers_set_aside_and_never_on_one_nobody_read():
    from logos_question.literature.note import PaperNote, note_paper
    from logos_question.objects import Gap

    record = MemoryRecord()
    studies.log_search(record, queries=["night shifts"], found=2, records=_found("p1", "p2"),
                      errors=[], by=AGENT)  # fmt: skip
    note_paper(record, PaperNote(paper_id="p1", keep=False, reason="day students only"), by=AGENT)
    fields = dict(kind="new", text="Nobody followed evening students", scope="openalex, 2026",
                  proposed_by=AGENT)  # fmt: skip
    assert synthesis.gap_issues(record, Gap(based_on=["p1"], **fields)) == []
    assert synthesis.gap_issues(record, Gap(based_on=["p1", "p2"], **fields))
    record.append(Gap(based_on=["p1"], **fields))
    (handed,) = _evidence(record).gaps
    assert handed.papers == ["Study p1 (decided on its abstract)"]
    gone = _found("p3")[0].model_copy(update={"retracted": True})
    studies.log_search(record, queries=["x"], found=1, records=[gone], errors=[], by=AGENT)
    note_paper(record, PaperNote(paper_id="p3", keep=False, reason="retracted"), by=AGENT)
    assert synthesis.gap_issues(record, Gap(based_on=["p3"], **fields))


def test_matrix_counts_linked_reports_once_and_gap_names_its_corpus():
    from logos_question.objects import Gap, GapJustification

    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], by=PERSON)
    studies.log_search(
        record, queries=["students"], found=3, records=_found("p1", "p2", "p3"),
        errors=[], by=AGENT,
    )  # fmt: skip
    synthesis.group_reports(record, reports=["p1", "p2"], reason="Same cohort ID", by=PERSON)
    evidence = []
    for paper, direction in (("p1", "supports"), ("p2", "supports"), ("p3", "against")):
        source = studies.screen(record, _card(criterion="students", paper=paper))
        finding = record.append(EvidenceFinding(
            claim="Work is related to grades", card=source.id, based_on=[source.id],
            population="Students", study_design="cohort", measure="Term grades",
            direction=direction, locator="Results", by=AGENT,
        ))  # fmt: skip
        evidence.append((source, finding))
    cohorts = [f["study_id"] for f in synthesis.matrix(record)["findings"]]
    assert cohorts[0] == cohorts[1] != cohorts[2]
    gap = Gap(
        kind="conflict",
        text="Different results",
        scope="Cohort reports",
        proposed_by=AGENT,
        based_on=[s.id for s, _ in evidence],
        corpus=studies.corpus_basis(record),
        justification=GapJustification(
            known="Two cohorts report different directions",
            established_by=[evidence[0][0].id],
            open_problem="Can setting explain the difference?",
            supporting_evidence=[f.id for _, f in evidence],
            contribution="Compare cohorts under the same definition",
        ),
    )
    assert synthesis.gap_issues(record, gap) == []
    studies.log_search(record, queries=["new scope"], found=0, records=[], errors=[], by=AGENT)
    assert synthesis.gap_issues(record, gap) == []  # a search that kept nothing changes nothing
    unseen = record.append(SourceCard(title="Third cohort", included=True, reason="on topic",
                                      proposed_by=AGENT))  # fmt: skip
    # a study kept since is said, for a judgement, and does not undo the gap
    assert synthesis.gap_issues(record, gap) == []
    assert unseen.id in synthesis.gap_news(record, gap)


def test_literature_progress_survives_a_partial_batch_and_a_missing_full_text():
    from logos_question.literature import screening

    record = MemoryRecord()
    protocol = studies.write_protocol(
        record,
        include=["working students"],
        by=PERSON,
        kind="systematic",
        stopping_rule="Screen every unique report in scope.",
        staged=True,
    )
    studies.log_search(
        record, queries=["students"], found=2, records=_found("p1", "p2"), errors=[], by=AGENT
    )
    choices = [
        {
            "paper_id": "p1",
            "outcome": "pending",
            "criterion": "include_1",
            "reason": "Title is too broad.",
        },
        {
            "paper_id": "missing",
            "outcome": "exclude",
            "criterion": "include_1",
            "reason": "Outside scope.",
        },
    ]
    first = screening.batch(record, round_name="title", items=choices, by=AGENT)
    retry = screening.batch(record, round_name="title", items=choices, by=AGENT)
    assert first == retry
    assert first["refused"][0]["paper_id"] == "missing"
    screening.batch(
        record,
        round_name="abstract",
        items=[
            {
                **choices[0],
                "outcome": "pass",
                "reason": "Abstract fits the criterion.",
            }
        ],
        by=AGENT,
    )
    screening.batch(
        record,
        round_name="full_text",
        items=[
            {
                **choices[0],
                "outcome": "unavailable",
                "reason": "No accessible copy.",
            }
        ],
        by=AGENT,
    )
    progress = screening.progress(record)
    assert progress["stages"]["title"]["pending"] == 1
    assert progress["stages"]["full_text"]["unavailable"] == 1
    assert progress["stages"]["title"]["not_started"] == 1
    # its full text unavailable, a systematic review keeps it on its abstract, as a limitation
    studies.screen(record, _card(criterion="working students", paper="p1"))
    changed = studies.write_protocol(
        record,
        include=["working students in year one"],
        by=PERSON,
        reason="Narrow the eligible population.",
        staged=True,
    )
    updated = screening.progress(record)
    assert updated["protocol_id"] == changed.id
    assert updated["reworded"] == {"p1": "working students"}
    assert {d["protocol_id"] for d in updated["history"]} == {protocol.id}
    # one reason for several papers: each paper keeps its own decision, a bad id its own refusal
    shared = screening.batch(
        record, round_name="title", items=[{**choices[0], "also": ["p2", "missing"]}], by=AGENT
    )
    assert [d["paper_id"] for d in shared["decisions"]] == ["p1", "p2"]
    assert [r["paper_id"] for r in shared["refused"]] == ["missing"]


def test_every_paper_found_keeps_a_status_on_the_record():
    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], exclude=["no grades"], by=PERSON)
    studies.log_search(record, queries=["a"], found=3, records=_found("p1", "p2", "p3"),
                      errors=[], by=AGENT)  # fmt: skip
    studies.screen(record, _card(criterion="students", paper="p1"))
    studies.screen(record, _card(False, "no grades", title="Other", paper="p2"))
    assert studies.found(record)["p3"].title == "Study p3"
    assert studies.statuses(record) == {
        "p1": studies.INCLUDED, "p2": studies.EXCLUDED, "p3": studies.NOT_SCREENED,
    }  # fmt: skip
    studies.screen(record, _card(False, "no grades", paper="p1"))  # screened again: set aside
    assert studies.statuses(record)["p1"] == studies.EXCLUDED


def test_a_kept_study_is_appraised_by_its_card():
    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], by=PERSON)
    kept = studies.screen(record, _card(criterion="students"))
    fields = dict(design="cross-sectional survey", risk_of_bias="some concerns", applies="partly",
                  why="US students, not Vietnamese")  # fmt: skip
    with pytest.raises(ValueError, match="no kept study"):
        studies.appraise(record, card="sourcecard-x", by=AGENT, **fields)
    assert studies.unappraised(record) == [kept.id]
    studies.appraise(record, card=kept.id, by=AGENT, **fields)
    assert studies.unappraised(record) == []


def test_a_study_screened_again_has_only_its_latest_card():
    # a kept card with no checked quote, then set aside: only the set-aside card counts
    from logos_question.cards import current

    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], exclude=["no grades"], by=PERSON)
    first = studies.screen(
        record, _card(criterion="students", doi="10.1/X").model_copy(update={"quote": ""})
    )
    again = studies.screen(record, _card(False, "no grades", doi="10.1/x"))
    other = studies.screen(record, _card(criterion="students", title="Other study"))
    assert again.based_on == [first.id]
    assert {c.id for c in current(record)} == {again.id, other.id}


def test_same_search_preserves_metadata_updates_and_never_erases_retraction():
    record = MemoryRecord()
    original = _found("p1")[0]
    updated = original.model_copy(update={"retracted": True, "abstract": "Updated abstract"})

    def search(paper, query="work"):
        return studies.log_search(
            record,
            queries=[query],
            found=1,
            records=[paper],
            errors=[],
            by=AGENT,
            trace={"purpose": "coverage"},
        )

    first = search(original)
    changed = search(updated)
    assert changed.id != first.id
    assert search(updated).id == changed.id
    assert studies.found(record)["p1"].abstract == "Updated abstract"
    search(original, query="different source omitted flag")
    assert studies.found(record)["p1"].retracted is True


def test_distinct_non_latin_selected_titles_are_preserved():
    from logos_question.literature.models import make_paper_id

    record = MemoryRecord()
    titles = ["睡眠と成績", "運動と成績"]
    papers = [FoundPaper(id=make_paper_id("", "", title), title=title) for title in titles]
    for paper in papers:
        studies.log_search(
            record,
            queries=[paper.title],
            found=1,
            records=[paper],
            errors=[],
            by=AGENT,
            trace={"purpose": "selected_document"},
        )
    assert {paper.title for paper in studies.found(record).values()} == set(titles)


def test_public_source_proposals_are_visible_without_counting_as_approved_evidence():
    record = MemoryRecord()
    papers = _found("p1")
    proposed = record.append(
        ProposedSources(
            queries=["null results"],
            records=papers,
            found=1,
            errors=["provider unavailable"],
            sources=["openalex"],
            trace={"purpose": "counterevidence"},
        )
    )
    (visible,) = studies.source_proposals(record)
    assert visible["queries"] == ["null results"]
    assert visible["trace"]["purpose"] == "counterevidence"
    assert visible["errors"] == ["provider unavailable"] and "records" not in visible
    assert visible["admitted_searches"] == []
    assert studies.found(record) == {} and studies.prisma(record)["identified"] == 0
    search = studies.log_search(
        record,
        queries=proposed.queries,
        found=1,
        records=papers,
        errors=[],
        by=AGENT,
        proposal=proposed.id,
    )
    assert studies.source_proposals(record)[0]["admitted_searches"] == [search.id]
    assert studies.prisma(record)["identified"] == 1


def test_a_paper_says_what_it_shows_for_the_candidates_it_speaks_to():
    from logos_question import hypothesis_candidates
    from logos_question.objects import Bearing, FullText

    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], by=PERSON, staged=True, kind="scoping")
    asked = record.append(Question(text="Does one code beat the other?", source="researcher",
                                   kind="describe", family="describe", ceiling="describe",
                                   proposed_by=AGENT))  # fmt: skip
    first, second = (
        hypothesis_candidates.propose(record, None, asked.id, hypothesis_candidates.CandidateInput(
            statement=statement, distinguishes="d"), by=AGENT)
        for statement in ("Code A wins.", "Code B wins.")
    )  # fmt: skip
    studies.log_search(
        record, queries=["codes"], found=1, records=_found("p1"), errors=[], by=AGENT
    )
    _eligible(record)
    text = "We define code A. Code A ranked first; code B ranked last."
    record.append(FullText(paper="p1", url="u", by=AGENT, text=text))
    screening.batch(record, round_name="full_text", by=AGENT, items=[
        {"paper_id": "p1", "outcome": "pass", "criterion": "include_1", "reason": "Compares",
         "locator": "Results"}])  # fmt: skip
    fields = dict(paper_id="p1", depth="full_text", population="p", study_design="benchmark",
                  measure="rank", locator="Results", by=AGENT, claim="A beats B")  # fmt: skip
    # a paper that speaks to no candidate owes none a verdict
    synthesis.extract(record, quote="We define code A.", direction="not_tested", **fields)
    said = [Bearing(candidate=first.id, direction="supports", quote="Code A ranked first"),
            Bearing(candidate=second.id, direction="against", quote="code B fell")]  # fmt: skip
    with pytest.raises(ValueError, match="word for word"):
        synthesis.extract(record, quote="Code A ranked first", direction="supports",
                          bears_on=said, **fields)  # fmt: skip
    said[1] = said[1].model_copy(update={"quote": "code B ranked last"})
    synthesis.extract(record, quote="Code A ranked first", direction="supports", bears_on=said,
                      **fields)  # fmt: skip
    shown = {c["id"]: c["literature"][0]["direction"] for c in hypothesis_candidates.view(record)}
    assert shown == {first.id: "supports", second.id: "against"}
    # said once, a second passage of the same paper needs no second round
    synthesis.extract(record, quote="code B ranked last", direction="supports", **fields)


def test_each_open_question_shows_its_kept_studies_and_those_none_takes_in():
    from types import SimpleNamespace

    record = MemoryRecord()
    taken = record.append(_card(title="Taken"))
    record.append(_card(title="Dropped", included=False))
    left = record.append(_card(title="Left"))
    asked = [SimpleNamespace(id="question-a", refs=[taken.id]),
             SimpleNamespace(id="question-b", refs=[])]  # fmt: skip
    by, untaken = synthesis.papers_of_questions(record, asked)
    assert by == {"question-a": [taken.id], "question-b": []}
    assert untaken == [left.id]


def test_a_paper_is_read_in_the_best_place_a_source_gave_it():
    record = MemoryRecord()
    for query, order in (("a", ("p1", "p2", "p3")), ("b", ("p3", "p1"))):
        studies.log_search(
            record, queries=[query], found=3, records=_found(*order), errors=[], by=AGENT,
            trace={"retrieved": [{"report_id": p, "rank": n} for n, p in enumerate(order, 1)]},
        )  # fmt: skip
    studies.log_search(
        record, queries=["doi:1"], found=1, records=_found("p2"), errors=[], by=AGENT
    )
    assert studies.source_ranks(record) == {"p1": 1, "p2": 0, "p3": 1}
