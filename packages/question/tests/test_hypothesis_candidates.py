
from logos_data.record import MemoryRecord
from logos_question import data_view, proposals
from logos_question import hypothesis_candidates as candidates
from logos_question.objects import EvidenceFinding, Hypothesis, HypothesisCandidate, SourceCard
from tests.test_rules import _record


def _question(record):
    return proposals.new_question(
        record,
        None,
        text="Why do students work?",
        family="explore",
        kind="explore",
        source="agent",
        proposed_by="agent:test",
    )


def _input(statement="Financial need predicts work hours", **extra):
    return candidates.CandidateInput(
        statement=statement,
        distinguishes="Unlike career experience, predicts work outside the major",
        **extra,
    )


def test_citations_and_look_are_recorded_and_stale_sources_are_visible():
    record = _record(looked=[("work_hours",)])
    question = _question(record)
    source = record.append(
        SourceCard(
            title="Student employment",
            quote="Costs predict hours",
            quote_checked=True,
            included=True,
            reason="Relevant",
            proposed_by="person:test",
        )
    )
    finding = record.append(
        EvidenceFinding(
            claim="Costs predict hours",
            card=source.id,
            population="Students",
            study_design="Survey",
            measure="Hours",
            direction="supports",
            locator="p. 3",
            by="person:test",
            based_on=[source.id],
        )
    )
    made = candidates.propose(
        record,
        data_view.read(record),
        question.id,
        _input(refs=[finding.id], columns=[{"role": "exposure", "columns": ["work_hours"]}]),
        by="agent:test",
    )
    assert made.look == "after" and made.looked
    assert set(made.based_on) == {question.id, finding.id, source.id, *made.looked}
    shown = candidates.view(record)[0]
    assert shown["grounding"] == "cited" and "exploratory" in shown["assurance_note"]
    record.append(
        SourceCard(
            **source.model_dump(exclude={"id", "version", "based_on", "included"}),
            included=False,
            version=2,
            based_on=[source.id],
        )
    )
    assert candidates.view(record)[0]["stale_refs"] == [finding.id]


def test_new_evidence_revises_candidate_and_preserves_history_without_inflating_counts():
    record = MemoryRecord()
    question = _question(record)
    original = candidates.propose(record, None, question.id, _input(), by="a")
    source = record.append(
        SourceCard(
            title="Costs and work",
            quote="Costs predict hours",
            quote_checked=True,
            included=True,
            reason="Relevant",
            proposed_by="person:test",
        )
    )
    selected = proposals.choose(record, None, question.id, by="person:test", reason="useful")
    revised_input = _input(refs=[source.id], revises=original.id)
    revised = candidates.propose(record, None, selected.id, revised_input, by="a")
    assert revised.id != original.id and revised.version == original.version + 1
    assert set(revised.based_on) == {selected.id, source.id, original.id}
    assert revised.assurance == "exploratory" and record.count(Hypothesis) == 0
    assert candidates.propose(record, None, selected.id, revised_input, by="retry") == revised
    assert record.count(HypothesisCandidate) == 2
    current = candidates.view(record, selected.id)
    assert len(current) == 1 and current[0]["id"] == revised.id
    assert current[0]["ceiling"] == selected.ceiling
    assert current[0]["current"] and not current[0]["superseded"]
    history = candidates.view(record)
    assert history[0]["superseded"] and not history[0]["current"]
    assert history[1]["current"] and not history[1]["superseded"]
