"""The independent review as code checks it: the blind sample, the agreement of the screening,
the studies the reviewer expected and the review lacks, and the adjudication of each finding."""

from logos_data.record import MemoryRecord
from logos_question import independent, phases, studies
from logos_question.data_view import DataView
from logos_question.literature.note import PaperNote, note_paper
from logos_question.objects import (
    BlindReview,
    BlindScreen,
    ExpectedStudy,
    FoundPaper,
    Objection,
    Question,
    SourceCard,
)

AGENT, PERSON = "agent:question", "person:dat"


def _paper(i, **extra):
    return FoundPaper(id=i, title=f"Study {i}", abstract="Working students", **extra)


def _card(paper, included, criterion="students"):
    return SourceCard(
        title=paper.title, doi=paper.doi or None, quote="q", quote_checked=True,
        included=included, reason="screened", criterion=criterion, proposed_by=AGENT,
        paper=paper.id,
    )  # fmt: skip


def _review():
    """A review that found six papers, kept two, set two aside and left two unscreened."""
    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], exclude=["no grades"], by=PERSON)
    papers = [_paper(f"p{n}", doi=f"10.1/{n}") for n in range(1, 7)]
    studies.log_search(record, queries=["work and grades"], found=6, records=papers, errors=[],
                      by=AGENT)  # fmt: skip
    for paper, kept in zip(papers[:4], (True, True, False, False), strict=True):
        studies.screen(record, _card(paper, kept, "students" if kept else "no grades"))
    question = record.append(Question(
        text="Do working hours go with grades?", source="agent", kind="associate",
        family="associate", targets={"exposure": ["hours"], "outcome": ["gpa"]},
        ceiling="association", proposed_by=AGENT,
    ))  # fmt: skip
    return record, papers, question


def _blind(record, **fields):
    return BlindReview(model="critic", basis_sha256=phases.review_basis(record), **fields)


def test_the_blind_sample_holds_both_decisions_in_an_order_that_says_neither():
    record, _, _ = _review()
    picked = independent.sample(record, "seed")
    assert {p.id for p in picked} == {"p1", "p2", "p3", "p4"}  # never an unscreened paper
    assert independent.sample(record, "seed") == picked  # the same record, the same sample
    kept_first = 0
    for seed in range(20):
        order = [p.id in {"p1", "p2"} for p in independent.sample(record, str(seed))]
        kept_first += order == [True, True, False, False]
    assert kept_first < 10  # by chance one order in six


def test_kappa_is_agreement_beyond_chance_and_undefined_when_chance_is_complete():
    assert independent.cohen_kappa([(True, True), (False, False)]) == 1.0
    assert independent.cohen_kappa([(True, True)]) is None
    assert independent.cohen_kappa([(True, True), (True, True)]) is None
    assert round(independent.cohen_kappa([(True, True), (True, False), (False, False),
                                          (False, True)]), 3) == 0.0  # fmt: skip


def test_the_screening_agreement_and_each_disagreement_are_counted_by_code():
    record, papers, question = _review()
    blind = _blind(record, screened=[
        BlindScreen(paper="p1", included=True, criterion="students", reason="students"),
        BlindScreen(paper="p2", included=False, criterion="no grades", reason="no outcome"),
        BlindScreen(paper="p3", included=False, criterion="no grades", reason="no grades"),
        BlindScreen(paper="p4", included=False, criterion="no grades", reason="no grades"),
    ])  # fmt: skip
    agreed = independent.agreement(record, blind)
    assert (agreed.n, agreed.agreed, agreed.disagreed) == (4, 3, ["p2"])
    assert agreed.kappa == 0.5
    found = independent.counted(record, blind, [question.id])
    assert [(f.check, f.by, f.blocking, f.severity) for f in found] == [
        ("screening", "code", False, "low")
    ]
    assert "p2" in found[0].evidence and found[0].subject.startswith("sourcecard-")


def test_the_reviewers_word_on_a_paper_set_aside_with_no_card_is_told():
    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], exclude=["no grades"], by=PERSON,
                          staged=True)  # fmt: skip
    studies.log_search(record, queries=["work"], found=2, records=[_paper("p1"), _paper("p2")],
                      errors=[], by=AGENT)  # fmt: skip
    for paper in ("p1", "p2"):
        note_paper(record, PaperNote(paper_id=paper, keep=False, reason="it reports no grade",
                                     criterion="exclude_1"), by=AGENT)  # fmt: skip
    blind = _blind(record, screened=[
        BlindScreen(paper="p1", included=True, criterion="students", reason="table 2 has grades"),
        BlindScreen(paper="p2", included=False, criterion="no grades", reason="no grades"),
    ])  # fmt: skip
    agreed = independent.agreement(record, blind)
    assert (agreed.n, agreed.agreed, agreed.disagreed) == (2, 1, ["p1"])
    (said,) = independent.counted(record, blind, ["question-1"])
    assert said.check == "screening" and "p1" in said.evidence
    assert "table 2 has grades" in said.text and "set it aside by 'no grades'" in said.text


def test_a_study_the_reviewer_expected_and_the_review_lacks_is_a_finding_saying_where_it_was():
    record, papers, question = _review()
    elsewhere = FoundPaper(id="p-x", title="A landmark", doi="10.9/landmark")
    blind = _blind(record, expected=[
        ExpectedStudy(paper=papers[0], why="it is kept: no finding"),
        ExpectedStudy(paper=papers[4], why="closest population"),
        ExpectedStudy(paper=elsewhere, why="the landmark study"),
    ])  # fmt: skip
    found = independent.counted(record, blind, [question.id])
    assert [f.check for f in found] == ["missed_study", "missed_study"]
    assert "never screened" in found[0].text and "no search of the review" in found[1].text
    assert found[1].subject == studies.protocol(record).id
    assert not any(f.blocking for f in found)  # a fact: the reviewer says when it matters


def test_code_rejects_a_finding_that_cites_nothing_on_the_record_and_reads_the_ceiling():
    record, papers, question = _review()
    blind = _blind(record, expected=[ExpectedStudy(paper=_paper("p-x"), why="landmark")])
    data = DataView(version="v1", columns=frozenset({"hours", "gpa"}), roles={}, confirmed={},
                    domain=None, certainty=None, domain_by_person=False)  # fmt: skip
    kept = [c.id for c in record.items(SourceCard) if c.included][0]
    judged = independent.adjudicate(record, [
        Objection(subject=question.id, check="chain", text="no reason", evidence=[]),
        Objection(subject=question.id, check="measure", text="?", evidence=["column:nope"]),
        Objection(subject=question.id, check="support", text="the quote", evidence=[question.id]),
        Objection(subject=question.id, check="claim", text="causal words", evidence=[question.id],
                  rule="claim_above_evidence", clear_when="reword as an association"),
        Objection(subject=question.id, check="confounder", text="the landmark finds a rival",
                  evidence=["p-x", "column:hours"], rule="provenance"),
        Objection(subject=question.id, check="support", text="does not say", evidence=[kept]),
    ], blind=blind, data=data)  # fmt: skip
    assert [j.status for j in judged] == ["rejected", "rejected", "rejected", "open", "open",
                                          "open"]  # fmt: skip
    assert "cites no evidence" in judged[0].rejected_why
    assert "column:nope" in judged[1].rejected_why
    assert "card" in judged[2].rejected_why
    assert judged[3].blocking and judged[3].code.startswith("the ceiling rules")
    assert not judged[4].blocking  # a blocker says what clears it


def test_only_open_findings_block_the_handoff():
    record, _, question = _review()
    from logos_question.objects import Critique

    record.append(Critique(
        state="done", model="critic", on=phases.subjects(record),
        basis_sha256=phases.review_basis(record), objections=[
            Objection(subject=question.id, text="rejected", status="rejected",
                      rejected_why="cites nothing", clear_when="x"),
            Objection(subject=question.id, text="open", clear_when="reword it",
                      rule="claim_above_evidence"),
            # one of before the rule was named: a limitation of the handoff
            Objection(subject=question.id, text="no rule", clear_when="reword it"),
        ],
    ))  # fmt: skip
    assert [b["text"] for b in phases.open_blockers(record)] == ["open"]


def test_a_reference_code_cannot_find_is_set_aside_not_the_finding():
    record, _, question = _review()
    blind = _blind(record, expected=[])
    (judged,) = independent.adjudicate(record, [
        Objection(subject=question.id, check="claim", text="one study and no gap",
                  evidence=[question.id, "gap:none"]),
    ], blind=blind, data=None)  # fmt: skip
    assert judged.status == "open"
    assert judged.evidence == [question.id]
    assert "gap:none" in judged.code


INPUT = "input:6a7d3819-2d2a-4f71-aac1-57de0a2fcb17@1"


def test_a_support_finding_on_a_data_item_and_a_context_address_both_stand():
    record, _, question = _review()
    record.facts = {"patterns": [{"id": "pattern-1", "columns": ["hours", "gpa"]}]}
    blind = _blind(record, expected=[])
    on_data, on_context = independent.adjudicate(record, [
        Objection(subject=question.id, check="support", text="a raw contrast, not adjusted",
                  evidence=["pattern-1"]),
        Objection(subject=question.id, check="feasible", text="the unit is unknown",
                  evidence=[question.id, "record:28", INPUT]),
    ], blind=blind, data=None)  # fmt: skip
    assert on_data.status == "open" and not on_data.rejected_why
    # what the context tools hand out is read back by context_read: not set aside
    assert on_context.evidence[1:] == ["record:28", INPUT]
    assert "set aside" not in (on_context.code or "")
