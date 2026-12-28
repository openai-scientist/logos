import pytest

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


def test_four_early_candidates_need_no_literature_and_leave_formal_hypotheses_unchanged():
    record = MemoryRecord()
    question = _question(record)
    inputs = [_input(s) for s in ("Financial need", "Career experience", "Peer norms", "Autonomy")]
    made = [candidates.propose(record, None, question.id, i, by="agent:test") for i in inputs]
    assert len(made) == 4
    assert record.count(Hypothesis) == 0
    assert all(item.assurance == "exploratory" and item.refs == [] for item in made)
    assert all(item.based_on == [question.id] for item in made)
    restored = MemoryRecord()
    restored.lines = record.lines
    assert list(restored.items(HypothesisCandidate)) == made


def test_an_idea_no_hypothesis_grew_from_is_told_until_one_does():
    record = MemoryRecord()
    question = _question(record)
    first, second = (
        candidates.propose(record, None, question.id, _input(text), by="agent:test")
        for text in ("Financial need", "Peer norms")
    )
    record.append(
        proposals.new_hypothesis(
            record,
            None,
            question_id=question.id,
            candidate=first.id,
            form="effect",
            proposed_by="agent:test",
        )
    )
    assert [c["id"] for c in candidates.ungrown(record, question.id)] == [second.id]


def test_retries_and_normalized_statements_do_not_duplicate_candidates():
    record = MemoryRecord()
    question = _question(record)
    first = candidates.propose(record, None, question.id, _input(), by="agent:test")
    second = candidates.propose(record, None, question.id, _input(), by="agent:retry")
    normalized = candidates.propose(
        record,
        None,
        question.id,
        _input("  FINANCIAL need predicts work hours  "),
        by="agent:test",
    )
    assert first == second == normalized
    assert record.count(HypothesisCandidate) == 1


def test_the_ideas_stay_with_their_question_as_its_words_change():
    record = MemoryRecord()
    question = _question(record)
    first = candidates.propose(record, None, question.id, _input(), by="agent:test")
    selected = proposals.choose(record, None, question.id, by="person:test", reason="useful")
    updated = proposals.revise_question(record, None, selected.id, why_it_matters="Student support")
    assert candidates.view(record, updated.id)[0]["question"] == updated.id
    assert candidates.view(record, updated.id)[0]["original_question"] == question.id
    assert candidates.propose(record, None, updated.id, _input(), by="agent:test") == first
    # an id held from before a change that kept the meaning names the question as it is now
    new = candidates.propose(record, None, question.id, _input("New idea"), by="agent:test")
    assert new.question == updated.id == proposals.find(record, question.id).id
    changed = proposals.revise_question(record, None, updated.id, text="Why do students leave?")
    assert [c["id"] for c in candidates.view(record, changed.id)] == [first.id, new.id]
    with pytest.raises(ValueError, match="asked something else"):
        proposals.find(record, question.id)
    # what is added to an idea under the same words is its next version, never lost
    more = _input(mechanism="Rent", columns=[{"role": "x", "columns": ["a"]},
                                             {"role": "x", "columns": ["b"]}])  # fmt: skip
    richer = candidates.propose(record, None, changed.id, more, by="agent:test")
    assert richer.version == 2 and first.id in richer.based_on
    assert richer.mechanism == "Rent" and richer.columns == {"x": ["a", "b"]}
    assert candidates.propose(record, None, changed.id, _input(), by="agent:retry") == richer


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


def test_an_early_idea_needs_no_question_and_is_asked_what_would_refute_it_when_it_grows():
    record = _record()
    data = data_view.read(record)
    idea = candidates.propose(record, data, "", candidates.CandidateInput(
        statement="Rent drives hours", refs=["column:work_hours"]), by="a")  # fmt: skip
    assert idea.question == "" and idea.look == "before"
    (shown,) = candidates.view(record)
    assert shown["current"] and shown["stale_refs"] == [] and shown["grounding"] == "cited"
    question = _question(record)
    assert [c["id"] for c in candidates.ungrown(record, question.id)] == [idea.id]
    grow = dict(question_id=question.id, form="effect", candidate=idea.id, proposed_by="a")
    with pytest.raises(ValueError, match="refuted_if"):
        proposals.new_hypothesis(record, data, **grow)
    made = proposals.new_hypothesis(record, data, refuted_if="Hours do not move with rent.", **grow)
    assert idea.id in made.based_on and candidates.ungrown(record, question.id) == []


def test_an_unknown_source_or_column_is_refused_and_nothing_is_written():
    record = _record()
    question = _question(record)
    data = data_view.read(record)
    with pytest.raises(ValueError, match="are none"):
        candidates.propose(record, data, question.id, _input(refs=["missing"]), by="a")
    unknown = _input(columns=[{"role": "x", "columns": ["unknown"]}])
    with pytest.raises(ValueError, match="columns"):
        candidates.propose(record, data, question.id, unknown, by="a")
    assert record.count(HypothesisCandidate) == 0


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


def test_revisions_reject_other_questions_and_obsolete_predecessors():
    record = MemoryRecord()
    question = _question(record)
    original = candidates.propose(record, None, question.id, _input(), by="a")
    revised_input = _input("Financial strain predicts work", revises=original.id)
    revised = candidates.propose(record, None, question.id, revised_input, by="a")
    assert candidates.propose(record, None, question.id, _input(), by="retry") == original
    with pytest.raises(ValueError, match="current candidate"):
        candidates.propose(
            record, None, question.id, _input("Other", revises=original.id), by="a"
        )
    other = proposals.new_question(
        record,
        None,
        text="Why do students leave?",
        family="explore",
        kind="explore",
        source="agent",
        proposed_by="agent:test",
    )
    with pytest.raises(ValueError, match="current candidate"):
        candidates.propose(
            record, None, other.id, _input("Changed", revises=revised.id), by="a"
        )
    assert record.count(HypothesisCandidate) == 2


def _open_question(record):
    return proposals.new_question(
        record,
        None,
        text="Why do students work?",
        family="other",
        kind="other",
        source="agent",
        proposed_by="agent:test",
    )


def test_a_hypothesis_grows_from_a_candidate_and_says_what_the_candidate_cannot_give():
    record = MemoryRecord()
    question = _open_question(record)
    candidate = candidates.propose(record, None, question.id, _input(), by="agent:test")
    made = proposals.new_hypothesis(
        record, None, question_id=question.id, form="effect", candidate=candidate.id,
        proposed_by="agent:test",
    )  # fmt: skip
    assert made.statement == candidate.statement
    assert made.chain.mechanism == "" and made.chain.theory == ""
    assert candidate.distinguishes in made.refuted_if
    assert candidate.id in made.based_on
    assert any("no general theory" in limit for limit in made.limits)
    assert any("predicts no direction" in limit for limit in made.limits)


def test_an_idea_of_another_question_grows_under_the_chosen_one():
    record = MemoryRecord()
    main, other = _open_question(record), _question(record)
    idea = candidates.propose(record, None, other.id, _input(), by="agent:test")
    assert proposals.question_meant(record, candidate_id=idea.id).id == other.id
    main = proposals.choose(record, None, main.id, by="person:test", reason="useful")
    meant = proposals.question_meant(record, candidate_id=idea.id)
    made = proposals.new_hypothesis(
        record, None, question_id=meant.id, form="effect", candidate=idea.id, proposed_by="a"
    )
    assert made.question == main.id and idea.id in made.based_on


def test_a_hypothesis_names_a_current_candidate_when_it_grows_from_one():
    record = MemoryRecord()
    question = _open_question(record)
    with pytest.raises(ValueError, match="not a current draft"):
        proposals.new_hypothesis(
            record, None, question_id=question.id, form="effect", candidate="missing",
            proposed_by="agent:test",
        )  # fmt: skip
