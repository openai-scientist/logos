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
    assert revised.version == 3 and studies.protocol(record) == revised
    assert cards.citable(record) == [source]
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
