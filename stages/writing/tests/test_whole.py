from collections import Counter
from types import SimpleNamespace

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing import craft
from logos_writing.argument import Statement
from logos_writing.evidence import build_evidence
from logos_writing.exhibits import shown
from logos_writing.journal import PROFILES
from logos_writing.paper import (
    DraftParagraph,
    Frame,
    Paper,
    Sentence,
    WrittenSection,
    bare_verdict,
    typed_numbers,
)
from logos_writing.steps import whole
from logos_writing.steps.whole import Finding, WholeRead, can_cut, read_problems, told
from logos_writing.verify import PassA, PassB, verify_paper

from .support.data import erp_bytes


def _frame():
    return SimpleNamespace(trusted=lambda s: s.origin == "code", ledger={}, labels=set())


def _paper(*sentences: Sentence) -> Paper:
    para = DraftParagraph(paragraph_id="results-1", sentences=list(sentences))
    return Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[WrittenSection(section_id="results", heading="Results", paragraphs=[para])],
    )


def _finding(sentence_id: str, words: str, action: str = "cut") -> Finding:
    return Finding(
        sentence_id=sentence_id, fault="restates", words=words, why="Said above.", action=action
    )


TOPIC = Sentence(text="The model found more dropouts.", role="topic", statements=["F1"])
SUMMARY = Sentence(text="The model found more dropouts overall.", role="summary")


def test_the_reader_may_only_report_model_sentences_in_their_own_words():
    code = Sentence(text="The file holds 37 columns.", role="method", origin="code")
    paper = _paper(TOPIC, SUMMARY, code)
    good = WholeRead(findings=[_finding("results-1.s2", "found  more dropouts")])
    assert read_problems(good, paper, _frame()) == []
    assert (
        "no such sentence"
        in read_problems(WholeRead(findings=[_finding("results-1.s9", "x")]), paper, _frame())[0]
    )
    assert (
        "written by code"
        in read_problems(
            WholeRead(findings=[_finding("results-1.s3", "37 columns")]), paper, _frame()
        )[0]
    )
    assert (
        "copy the words"
        in read_problems(
            WholeRead(findings=[_finding("results-1.s2", "fewer students")]), paper, _frame()
        )[0]
    )


def test_a_sentence_that_adds_nothing_can_be_cut_though_the_plan_gave_it_a_place():
    para = _paper(TOPIC, SUMMARY).sections[0].paragraphs[0]
    assert can_cut(para, 1, _frame())


def test_a_paragraph_keeps_its_opening_and_what_only_one_sentence_carries():
    frame = _frame()
    para = _paper(TOPIC, SUMMARY).sections[0].paragraphs[0]
    assert not can_cut(para, 0, frame)
    for only in (
        Sentence(text="It carries a statement.", role="summary", statements=["C1"]),
        Sentence(text="It prints {{A1}} here.", role="evidence"),
        Sentence(text="It cites a study [@kemper2020].", role="evidence"),
        Sentence(text="Prior studies compared it.", role="comparison"),
        Sentence(text="The answer matters to the team.", role="significance"),
    ):
        assert not can_cut(_paper(TOPIC, only).sections[0].paragraphs[0], 1, frame)


def test_a_value_another_sentence_also_prints_does_not_hold_a_sentence_back():
    both = Sentence(text="It prints {{A1}} first.", role="evidence")
    again = Sentence(text="It prints {{A1}} again.", role="summary")
    assert can_cut(_paper(TOPIC, both, again).sections[0].paragraphs[0], 2, _frame())


def test_a_sentence_the_next_one_points_back_to_is_not_cut():
    again = Sentence(text="How the models compare is not known.", role="summary")
    gap = Sentence(text="This gap is bounded by what we read.", role="evidence")
    own = Sentence(text="In this study, we compare them.", role="evidence")
    assert not can_cut(_paper(TOPIC, again, gap).sections[0].paragraphs[0], 1, _frame())
    assert can_cut(_paper(TOPIC, again, own).sections[0].paragraphs[0], 1, _frame())
    assert can_cut(_paper(TOPIC, own, again).sections[0].paragraphs[0], 2, _frame())


def test_the_writer_is_told_the_words_the_fault_and_what_to_do():
    said = told(_finding("results-1.s2", "the words", "rewrite"))
    assert said.startswith("results-1.s2 (restates): “the words”:")
    assert said.endswith("Rewrite it.")
    assert told(_finding("results-1.s2", "the words")).endswith("Cut this sentence.")


def _verify(
    paper, *, keep_topics, statements=None, passes=lambda sid: False, fixed="", faults=None
):
    """The verifier with every sentence failing, but those ``passes`` lets through, and no
    rewrite that helps: each fix is ``fixed`` (empty: the sentence is given up)."""

    def ask(ctx, name, *, role, system, task, schema, check):
        if schema is PassA:
            return schema(
                sentences=[
                    {
                        "sentence_id": s["sentence_id"],
                        "follows": passes(s["sentence_id"]),
                        "unsupported": "" if passes(s["sentence_id"]) else "x",
                    }
                    for s in task["sentences"]
                ]
            ), []
        if schema is PassB:
            return schema(
                sentences=[
                    {"sentence_id": s["sentence_id"], "claims": []} for s in task["sentences"]
                ]
            ), []
        return schema(
            sentences=[{"sentence_id": s["sentence_id"], "text": fixed} for s in task["sentences"]]
        ), []

    ctx = SimpleNamespace(
        run_id="r",
        checkpoint=lambda: None,
        settings=SimpleNamespace(
            verify_model_role="review", verify_canaries=2, verify_attempts=1, spelling="us"
        ),
    )
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    frame = Frame(
        evidence=evidence,
        profile=PROFILES["generic"],
        sources=[],
        labels=set(),
        allowed=typed_numbers(evidence),
        shown=shown(evidence),
        statements=statements or {},
    )
    return verify_paper(
        ctx,
        frame,
        paper,
        ask,
        rewrite=True,
        audit=False,
        keep_topics=keep_topics,
        faults=faults,
    )


def test_a_topic_sentence_that_fails_stays_and_any_other_is_dropped():
    paper = _paper(TOPIC, SUMMARY, Sentence(text="A third one.", role="evidence"))
    kept, report = _verify(paper, keep_topics=True)
    texts = [s.text for s in kept.sections[0].paragraphs[0].sentences]
    assert texts == [TOPIC.text]
    assert report.checks["results-1.s1"]["check"] == "pending"
    assert report.checks["results-1.s2"]["check"] == "dropped"


def test_a_fix_that_still_does_not_follow_is_not_taken_and_the_sentence_keeps_its_words():
    # A fix told to add no fact named four things the source never said; the check found it did
    # not follow, and it stayed, failed, as dropping it broke a rule.

    def one_sentence_paragraphs(p):
        return Counter(
            "a paragraph of one sentence" for x in p.sections[0].paragraphs if len(x.sentences) < 2
        )

    second = Sentence(text="A second one.", role="evidence")
    kept, report = _verify(
        _paper(TOPIC, second),
        keep_topics=False,
        passes=lambda sid: sid == "results-1.s1",
        fixed="A second one, which the source never reported anywhere.",
        faults=one_sentence_paragraphs,
    )
    texts = [s.text for s in kept.sections[0].paragraphs[0].sentences]
    assert texts == [TOPIC.text, second.text]
    assert any("keeps its words from before" in w for w in report.checks["results-1.s2"]["why"])


def test_a_body_read_before_its_title_is_written_keeps_it_empty():
    kept, report = _verify(_paper(TOPIC), keep_topics=True)
    assert kept.title == "" and "title" not in report.checks


def test_a_topic_sentence_that_fails_takes_the_wording_the_researcher_approved():
    locked = Statement(
        statement_id="F1",
        type="finding",
        status="established",
        text="The first draft of the finding.",
        approved_text="The finding as the researcher approved it.",
        origin="model",
    )
    paper = _paper(TOPIC, Sentence(text="A second one.", role="evidence", statements=["F1"]))
    kept, report = _verify(paper, keep_topics=True, statements={"F1": locked})
    assert kept.sections[0].paragraphs[0].sentences[0].text == locked.approved_text
    assert report.checks["results-1.s1"]["check"] == "template"


def test_a_topic_said_in_its_approved_words_takes_the_place_of_a_sentence_that_said_it_again():
    # The topic fails and takes the statement's approved words; a later sentence carrying only
    # that statement, which passed, would now say it a second time.
    locked = Statement(
        statement_id="F1",
        type="finding",
        status="established",
        text="The first draft of the finding.",
        approved_text="The finding as the researcher approved it.",
        origin="model",
    )
    again = Sentence(text="The finding, put another way.", role="qualification", statements=["F1"])
    paper = _paper(TOPIC, again)

    def passes(sid):
        return sid != "results-1.s1"

    kept, report = _verify(paper, keep_topics=True, statements={"F1": locked}, passes=passes)
    texts = [s.text for s in kept.sections[0].paragraphs[0].sentences]
    assert texts == [locked.approved_text]
    assert report.checks["results-1.s2"]["check"] == "dropped"


def test_a_verdict_mark_needs_a_verb_before_it():
    assert bare_verdict("The gain was {{A3}}; {{H4.verdict}}.")
    assert bare_verdict("{{H4.verdict}} for this comparison.")
    assert not bare_verdict("The gain was {{A3}}; H4 was {{H4.verdict}}.")
    assert not bare_verdict("H3, H5 and H6 were {{H3.verdict}}.")
    assert not bare_verdict("H2 and H4 were both {{H2.verdict}}.")
    assert bare_verdict("The gain met the minimum, with H1 {{H1.verdict}}.")
    assert not bare_verdict("The gain was {{A3}} over the splits.")


def test_a_fault_of_style_is_rewritten_too_and_only_a_note_is_left_to_the_authors():
    # v113: the reader found 14 faults and only 2 were mended, the rest of style only noted, so
    # the paper kept what its reader stopped at.
    paper = _paper(TOPIC, SUMMARY)
    style = WholeRead(findings=[_finding("results-1.s2", "found more", "rewrite")])
    assert read_problems(style, paper, _frame()) == []
    wrong = _finding("results-1.s2", "found more", "rewrite").model_copy(
        update={"fault": "misdescribes"}
    )
    assert read_problems(WholeRead(findings=[wrong]), paper, _frame()) == []
    noted = _finding("results-1.s2", "found more", "note")
    assert read_problems(WholeRead(findings=[noted]), paper, _frame()) == []


def test_a_comparison_that_says_again_what_one_with_the_same_source_says_can_be_cut():
    first = Sentence(text="Kemper found the same [@kemper2020].", role="comparison")
    again = Sentence(text="Kemper also reported it [@kemper2020].", role="comparison")
    other = Sentence(text="Berens reported less [@berens2019].", role="comparison")
    frame = _frame()
    assert can_cut(_paper(TOPIC, first, again).sections[0].paragraphs[0], 2, frame)
    # A comparison with a source no other sentence compares is the only one made with it.
    assert not can_cut(_paper(TOPIC, first, other).sections[0].paragraphs[0], 2, frame)
    uncited = Sentence(text="Prior studies compared it.", role="comparison")
    assert not can_cut(_paper(TOPIC, first, uncited).sections[0].paragraphs[0], 2, frame)


def test_a_sentence_approved_with_its_section_that_the_last_check_fails_is_dropped():
    # A sentence the check of its section passed, which the check of the whole paper finds does
    # not follow, is not kept for its approval: it is rewritten, else dropped like any other.
    approved = Sentence(text="The gain held when courses were resampled.", role="evidence")
    kept, report = _verify(
        _paper(TOPIC, approved), keep_topics=True, passes=lambda sid: sid == "results-1.s1"
    )
    assert approved.text not in [s.text for s in kept.sections[0].paragraphs[0].sentences]
    assert report.checks["results-1.s2"]["check"] == "dropped"
    assert not any("approved with its section" in w for w in report.checks["results-1.s2"]["why"])


def _mend(monkeypatch, paper, findings, *, cut_breaks=(), again=None):
    """mend with the writer and the rules of the paper stood in for: what the writer was told,
    and the record of what became of each paragraph."""

    asked: list[list[str]] = []

    def rewrite(ctx, para, contract, problems, frame, name, extra=None, paper=None, guard=None):
        asked.append(problems)
        merged = para.model_copy(update={"sentences": para.sentences[:1]})
        return merged, []

    def problems(para, contract, frame):
        return list(cut_breaks) if len(para.sentences) < 2 and cut_breaks else []

    monkeypatch.setattr(whole, "contracts_of", lambda ctx: {})
    monkeypatch.setattr(whole, "rewrite", rewrite)
    monkeypatch.setattr(whole, "paragraph_problems", problems)
    monkeypatch.setattr(whole, "broken_form", lambda *a: None)
    monkeypatch.setattr(whole, "draft_problems", lambda *a: [])
    ctx = SimpleNamespace(checkpoint=lambda: None)
    frame = SimpleNamespace(**vars(_frame()), synthesis=None)
    _, record = whole.mend(ctx, frame, paper, findings, lambda p: None, 1, again=again)
    return asked, record


def test_a_repeat_code_finds_is_mended_in_the_round_that_mends_the_reader_s_findings(monkeypatch):
    """COIL's run found the repeats once every reading was done, and three more rounds of
    rewrites took 82 seconds: the writer of a paragraph is told of them with the rest."""
    paper = _paper(TOPIC, SUMMARY)
    first = paper.sections[0].paragraphs[0]
    second = first.model_copy(update={"paragraph_id": "results-2"})
    paper = paper.model_copy(
        update={
            "sections": [
                paper.sections[0].model_copy(update={"paragraphs": [first, second]}),
            ]
        }
    )
    finding = _finding("results-1.s2", "overall")
    finding = finding.model_copy(update={"action": "rewrite"})
    asked, record = _mend(
        monkeypatch,
        paper,
        [finding],
        again={
            # named by the reader already, so told once; another sentence of the paragraph; and a
            # paragraph no reader named
            "results-1": [("results-1.s2", "R1S2 again"), ("results-1.s1", "R1S1 again")],
            "results-2": [("results-2.s1", "R2S1 again")],
        },
    )
    assert len(asked) == 2
    assert asked[0][-1] == "R1S1 again" and not any("R1S2 again" in x for x in asked[0])
    assert asked[1] == ["R2S1 again"]
    assert [(r["paragraph_id"], r["done"]) for r in record] == [
        ("results-1", "rewritten"),
        ("results-2", "rewritten"),
    ]


def test_a_paragraph_is_edited_for_its_reader_while_the_paper_is_first_read(monkeypatch):
    """The edits took 24 seconds of COIL's run after the readings: they run beside the first,
    and wait where a reader names the paragraph, whose words change first."""
    from logos_writing.steps.whole import WAITING, with_edits

    monkeypatch.setattr(whole, "contracts_of", lambda ctx: {})
    refused: dict[str, str] = {"results-3": "a rule it kept breaks"}
    monkeypatch.setattr(whole, "broken", lambda paper, placed, pid, *a, **k: refused.get(pid))

    def para(n, text):
        base = _paper(TOPIC, SUMMARY).sections[0].paragraphs[0]
        return base.model_copy(
            update={"paragraph_id": f"results-{n}", "sentences": [Sentence(text=text)]}
        )

    def paper(texts):
        base = _paper(TOPIC, SUMMARY)
        return base.model_copy(
            update={
                "sections": [
                    base.sections[0].model_copy(
                        update={"paragraphs": [para(n, t) for n, t in enumerate(texts, start=1)]}
                    )
                ]
            }
        )

    before = paper(["One.", "Two.", "Three.", "Four."])
    edit = paper(["One, edited.", "Two, edited.", "Three, edited.", "Four."])
    edits = [
        {"paragraph_id": f"results-{n}", "done": done, "was": []}
        for n, done in enumerate(["edited", "edited", "edited", "unchanged"], start=1)
    ]
    now, record, changed = with_edits(
        None, None, before, edit, edits, {"results-1"}, lambda p: Counter()
    )
    assert [p.text for p in now.sections[0].paragraphs] == [
        "One.",
        "Two, edited.",
        "Three.",
        "Four.",
    ]
    assert [r["done"] for r in record] == [WAITING, "edited", "kept", "unchanged"]
    assert record[2]["why"] == ["a rule it kept breaks"]
    assert changed == {"results-2"}


def test_a_sentence_that_says_again_what_only_it_carries_is_merged_not_kept(monkeypatch):
    from logos_writing.steps.whole import MERGE

    # v113: "…, and H2 was not shown" said again what the sentence before it said, but alone
    # carried the verdict, so it could not be cut and stayed, said twice.
    again = Sentence(
        text="The differences were not distinct, and H2 was not shown.",
        role="summary",
        statements=["C2"],
    )
    asked, record = _mend(
        monkeypatch, _paper(TOPIC, again), [_finding("results-1.s2", "not shown")]
    )
    assert record[0]["done"] == "rewritten"
    assert asked and asked[0][0].endswith(MERGE)
    # A sentence that says nothing of its own is still cut by code, with no writer.
    asked, record = _mend(
        monkeypatch, _paper(TOPIC, SUMMARY), [_finding("results-1.s2", "overall")]
    )
    assert record[0]["done"] == "cut" and asked == []


def test_a_writer_is_told_what_a_cut_alone_would_break(monkeypatch):
    # v113: cutting the repeats of an objection's answer left the objection unanswered, and the
    # writer, told only to cut, broke it the same way again.
    asked, _ = _mend(
        monkeypatch,
        _paper(TOPIC, SUMMARY),
        [_finding("results-1.s2", "overall")],
        cut_breaks=["slot acknowledgment: the paragraph raises the objection without its answer"],
    )
    assert any("breaks this" in p and "without its answer" in p for p in asked[0])


def test_a_sentence_the_reader_would_cut_that_cannot_go_loses_the_words_at_fault(monkeypatch):
    from logos_writing.steps.whole import WITHOUT

    topic = Sentence(
        text="For the H2 contrast, the comparison indicated no clear difference.",
        role="topic",
        statements=["F2"],
    )
    found = Finding(
        sentence_id="results-1.s1",
        fault="metadiscourse",
        words="the comparison indicated",
        why="It talks about the comparison, not the result.",
        action="cut",
    )
    asked, record = _mend(monkeypatch, _paper(topic, SUMMARY), [found])
    assert record[0]["done"] == "rewritten" and asked[0][0].endswith(WITHOUT)


def test_the_last_reading_only_cuts_so_no_rewrite_stands_unread(monkeypatch):

    # v115: the last reading rewrote a Results paragraph, and the rewrite said one thing twice
    # with no reading after it.
    topic = Sentence(text="The check kept the gain.", role="topic", statements=["F1"])
    found = Finding(
        sentence_id="results-1.s1",
        fault="undefined",
        words="the check",
        why="Say which check.",
        action="rewrite",
    )
    asked: list = []
    monkeypatch.setattr(whole, "contracts_of", lambda ctx: {})
    monkeypatch.setattr(whole, "rewrite", lambda *a, **k: (asked.append(a), (a[1], []))[1])
    monkeypatch.setattr(whole, "paragraph_problems", lambda *a: [])
    monkeypatch.setattr(whole, "broken_form", lambda *a: None)
    monkeypatch.setattr(whole, "draft_problems", lambda *a: [])
    ctx = SimpleNamespace(checkpoint=lambda: None)
    frame = SimpleNamespace(**vars(_frame()), synthesis=None)
    paper = _paper(topic, SUMMARY)
    _, record = whole.mend(ctx, frame, paper, [found], lambda p: None, 4, rewrite_ok=False)
    assert record[0]["done"] == "noted" and asked == []
    # What says what the study does not is still rewritten: the verifier reads it.
    wrong = found.model_copy(update={"fault": "misdescribes"})
    _, record = whole.mend(ctx, frame, paper, [wrong], lambda p: None, 4, rewrite_ok=False)
    assert record[0]["done"] == "rewritten" and len(asked) == 1


def _real_frame() -> Frame:
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    statements = {
        "F3": Statement(statement_id="F3", type="finding", status="inconclusive", keys=["A3"]),
        "R-A3": Statement(statement_id="R-A3", type="note", status="established"),
    }
    return Frame(
        evidence,
        PROFILES["generic"],
        [],
        {"tab:main"},
        typed_numbers(evidence),
        statements,
        shown=shown(evidence),
    )


def test_the_reader_s_cut_wins_over_the_sentence_the_plan_gave_and_the_contract_shrinks():
    from logos_writing.paper import ParagraphContract, SentencePlan, paragraph_problems
    from logos_writing.steps.whole import without_cut

    frame = _real_frame()
    # v118's results-4: the reader cut s2 ("The main comparison shows the interval includes
    # zero …") three times, and three times the cut was refused for leaving one sentence of the
    # two planned; the sentence was rewritten instead and stayed.
    contract = ParagraphContract(
        paragraph_id="results-4",
        job="H4.",
        moves=["hypotheses"],
        sentences=[
            SentencePlan(role="topic", statements=["F3"], keys=["A3", "A3.ci", "H4.verdict"]),
            SentencePlan(role="evidence", keys=["tab:main"]),
            SentencePlan(role="evidence", statements=["R-A3"], keys=["A3-course"]),
        ],
    )
    para = DraftParagraph(
        paragraph_id="results-4",
        sentences=[
            Sentence(
                text="GB-E − LR-E was {{A3}} {{A3.ci}}, and H4 was {{H4.verdict}}.",
                role="topic",
                statements=["F3"],
            ),
            Sentence(
                text="The main comparison shows the interval includes zero ({{tab:main}}).",
                role="evidence",
            ),
            Sentence(
                text="The course-level bootstrap gave {{A3-course}}.",
                role="evidence",
                statements=["R-A3"],
            ),
        ],
    )
    cut = para.model_copy(update={"sentences": [para.sentences[0], para.sentences[2]]})
    shrunk = without_cut(contract, para, {1})
    assert [x.role for x in shrunk.sentences] == ["topic", "evidence"]
    assert shrunk.sentences[1].statements == ["R-A3"]
    before = set(paragraph_problems(para, contract, frame))
    assert set(paragraph_problems(cut, shrunk, frame)) <= before
    # Written in fewer sentences than planned, the plan of the cut one is found by its kind.
    two = para.model_copy(update={"sentences": para.sentences[1:]})
    assert [x.statements for x in without_cut(contract, two, {0}).sentences] == [["F3"], ["R-A3"]]


def test_the_finished_text_is_read_for_what_it_says_twice_in_other_words(monkeypatch):

    frame = _real_frame()
    frame.statements["IMP1"] = Statement(statement_id="IMP1", type="implication", status="approved")
    # v118: the Conclusion ended on the sentence the Discussion ended on, reworded a little.
    said = (
        "As a candidate for human decision support within this institution, the tutoring team "
        "can use first-semester results alongside enrolment data to rank dropout risk."
    )
    again = (
        "Within this institution, as a candidate for human decision support, the tutoring team "
        "can use first-semester results with enrolment data to rank dropout risk."
    )
    paper = Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[
            WrittenSection(
                section_id="discussion",
                heading="Discussion",
                paragraphs=[
                    DraftParagraph(
                        paragraph_id="discussion-5",
                        sentences=[
                            Sentence(text="The ranking supports people.", role="topic"),
                            Sentence(text=said, role="summary", statements=["IMP1"]),
                        ],
                    )
                ],
            ),
            WrittenSection(
                section_id="conclusion",
                heading="Conclusion",
                paragraphs=[
                    DraftParagraph(
                        paragraph_id="conclusion-1",
                        sentences=[
                            Sentence(text="Adding first-semester results helped.", role="point"),
                            Sentence(text=again, role="summary"),
                        ],
                    )
                ],
            ),
        ],
    )
    monkeypatch.setattr(whole, "contracts_of", lambda ctx: {})
    kept, done, gaps = whole.said_twice(None, frame, paper, lambda p: Counter())
    assert [d["done"] for d in done] == ["cut"] and done[0]["sentence_id"] == "conclusion-1.s2"
    assert [s.text for s in kept.paragraph("conclusion-1").sentences] == [
        "Adding first-semester results helped."
    ]
    assert gaps == []
    # A repeat the paragraph cannot lose (its opening) goes back to its writer, told to keep only
    # what is new and refer back to the sentence it says again.
    first = paper.replace_paragraph(
        DraftParagraph(paragraph_id="conclusion-1", sentences=[Sentence(text=again, role="point")])
    )
    told: list[list[str]] = []
    short = Sentence(
        text="Adding first-semester results helped, as the Discussion says.", role="point"
    )

    def rewrite(ctx, para, contract, problems, frame, name, extra=None, paper=None, guard=None):
        told.append(problems)
        return para.model_copy(update={"sentences": [short]}), []

    monkeypatch.setattr(whole, "rewrite", rewrite)
    monkeypatch.setattr(whole, "broken_form", lambda *a: None)
    ctx = SimpleNamespace(checkpoint=lambda: None)
    kept, done, gaps = whole.said_twice(ctx, frame, first, lambda p: Counter())
    assert [d["done"] for d in done] == ["rewritten"] and gaps == []
    assert told[0][0].startswith("conclusion-1.s1:") and told[0][0].endswith(whole.REFER)
    assert "discussion-5.s2" in told[0][0]
    assert [s.text for s in kept.paragraph("conclusion-1").sentences] == [short.text]
    # A sentence on a source keeps only what the source adds: told to refer back, the writer
    # made the source build on itself (the stored run: "Building on their report that …").
    cited = paper.replace_paragraph(
        DraftParagraph(
            paragraph_id="conclusion-1",
            sentences=[Sentence(text=again.rstrip(".") + " [@x2020].", role="point")],
        )
    )
    told.clear()
    whole.said_twice(ctx, frame, cited, lambda p: Counter())
    assert told and told[0][0].endswith(whole.SOURCE_AGAIN)
    # When no reading follows, a rewrite would stand unread: the repeat is only cut, or open.
    told.clear()
    kept, done, gaps = whole.said_twice(ctx, frame, first, lambda p: Counter(), rewrite_ok=False)
    assert [d["done"] for d in done] == ["kept"] and told == []
    assert gaps and gaps[0].startswith("said twice: conclusion-1.s1")


def _body(*paragraphs: tuple[str, list[Sentence]]) -> Paper:
    sections: dict[str, list[DraftParagraph]] = {}
    for pid, sentences in paragraphs:
        sections.setdefault(pid.split("-", 1)[0], []).append(
            DraftParagraph(paragraph_id=pid, sentences=sentences)
        )
    return Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[
            WrittenSection(section_id=sid, heading=sid.title(), paragraphs=ps)
            for sid, ps in sections.items()
        ],
    )


#: A sentence of one result, in the form a second result is reported in too.
FORM = "Under the planned comparison the recall gain of the enrolment model for these students was "


def test_two_sentences_that_report_different_values_in_one_form_are_no_repeat_for_the_reader(
    monkeypatch,
):

    monkeypatch.setattr(whole, "contracts_of", lambda ctx: {})
    frame = _real_frame()
    opening = Sentence(text="Recall rose in both halves.", role="topic")
    below = Sentence(text=FORM + "{{A2-below}} in the splits.", role="evidence")
    above = Sentence(text=FORM + "{{A2-above}} in the splits.", role="evidence")
    paper = _body(("results-1", [opening, below, above]))
    assert whole.repeats(paper, frame) == []
    kept, done, gaps = whole.said_twice(None, frame, paper, lambda p: Counter())
    assert done == [] and gaps == [] and kept == paper
    # The same value in the same form is said twice, and goes.
    again = Sentence(text=FORM + "{{A2-below}} in the splits.", role="evidence")
    paper = _body(("results-1", [opening, below, again]))
    kept, done, gaps = whole.said_twice(None, frame, paper, lambda p: Counter())
    assert [d["done"] for d in done] == ["cut"]
    assert len(kept.paragraph("results-1").sentences) == 2


def test_a_finding_the_discussion_recalls_is_no_repeat_but_a_doubt_said_again_is(monkeypatch):

    monkeypatch.setattr(whole, "contracts_of", lambda ctx: {})
    frame = _real_frame()
    frame.statements["LIM1"] = Statement(statement_id="LIM1", type="limitation", status="approved")
    result = (
        "GB-E had no clearly higher recall than LR-E on the same inputs, a difference of {{A3}}."
    )
    doubt = (
        "The splits came from one university, so the recall gain may not hold for other intakes."
    )
    paper = _body(
        (
            "results-1",
            [
                Sentence(text="H3 compared the models.", role="topic"),
                Sentence(text=result, role="evidence", statements=["F3"]),
            ],
        ),
        (
            "limitations-1",
            [
                Sentence(text="One place limits the study.", role="topic"),
                Sentence(text=doubt, role="evidence", statements=["LIM1"]),
            ],
        ),
        (
            "discussion-1",
            [
                Sentence(text="The answer is mixed.", role="topic"),
                Sentence(text=result, role="evidence", statements=["F3"]),
            ],
        ),
        (
            "conclusion-1",
            [
                Sentence(text="The study learned where it holds.", role="topic"),
                Sentence(text=doubt, role="qualification", statements=["LIM1"]),
            ],
        ),
    )
    # The Discussion says the finding again where the story recalls it; the Conclusion says the
    # limitation again, which no plan recalls.
    assert [(i.sentence_id, t) for i, t in whole.repeats(paper, frame)] == [
        ("conclusion-1.s2", "limitations-1.s2")
    ]
    # It alone carries the limitation in its paragraph, so it cannot be cut; with no reading to
    # follow a rewrite, it is open. The recalled finding is left alone.
    kept, done, gaps = whole.said_twice(None, frame, paper, lambda p: Counter(), rewrite_ok=False)
    assert [(d["sentence_id"], d["done"]) for d in done] == [("conclusion-1.s2", "kept")]
    assert gaps == [f"said twice: conclusion-1.s2: {done[0]['why']}"]
    assert kept.paragraph("discussion-1") == paper.paragraph("discussion-1")


def test_a_sentence_is_a_repeat_of_any_earlier_one_not_only_the_first_the_check_finds():

    frame = _real_frame()
    hypothesis = Sentence(
        text="H3 states that GB-E has higher recall than LR-E on the same inputs and splits.",
        role="method",
        origin="code",
    )
    result = Sentence(
        text="GB-E had higher recall than LR-E on the same inputs and splits, by {{A3}}.",
        role="evidence",
        statements=["F3"],
    )
    again = Sentence(
        text="GB-E had higher recall than LR-E on the same inputs and splits, by {{A3}} again.",
        role="evidence",
        statements=["F3"],
    )
    opening = Sentence(text="The comparison is read.", role="topic")
    paper = _body(
        ("methods-1", [hypothesis]),
        ("results-1", [opening, result, again]),
    )
    # The result is no repeat of the hypothesis it tests: it prints the value. The second one
    # says again, in the same section, what the result said.
    found = [(i.sentence_id, t) for i, t in whole.repeats(paper, frame)]
    assert ("results-1.s2", "methods-1.s1") not in found
    assert ("results-1.s3", "results-1.s2") in found


def test_the_discussion_answering_the_question_with_the_main_point_recalls_it_by_plan():

    frame = _real_frame()
    frame.statements["C1"] = Statement(statement_id="C1", type="conclusion", status="proposed")
    frame.statements["Q1"] = Statement(statement_id="Q1", type="question", status="established")
    point = (
        "For the tested splits, the findings suggest that first-semester results add predictive "
        "value to enrolment data for identifying dropouts at a fixed contact capacity."
    )
    paper = _body(
        ("introduction-2", [Sentence(text=point, role="point", statements=["C1"])]),
        (
            "discussion-1",
            [Sentence(text=point.replace("For", "Within"), role="topic", statements=["Q1", "C1"])],
        ),
    )
    # v122: the opening that answers the question was taken for a repeat and rewritten into
    # "The earlier conclusion applies …", which points back to what the section never named.
    assert [i.sentence_id for i, _ in whole.repeats(paper, frame)] == []


def test_two_findings_stated_in_one_form_are_no_repeat(monkeypatch):

    frame = _real_frame()
    frame.statements["F1"] = Statement(statement_id="F1", type="finding", status="supported")
    first = (
        "For the tested splits, GB-ES1 had higher recall than GB-E on the same enrolment inputs."
    )
    second = "For the tested splits, GB-E had higher recall than LR-E on the same enrolment inputs."
    paper = _body(
        ("results-1", [Sentence(text=first, role="topic", statements=["F1"])]),
        ("results-2", [Sentence(text=second, role="topic", statements=["F3"])]),
    )
    assert whole.repeats(paper, frame) == []
    # The same finding stated twice is said twice.
    paper = _body(
        ("results-1", [Sentence(text=first, role="topic", statements=["F1"])]),
        ("results-2", [Sentence(text=second, role="topic", statements=["F1"])]),
    )
    assert [i.sentence_id for i, _ in whole.repeats(paper, frame)] == ["results-2.s1"]


def test_a_change_that_leaves_its_section_opening_on_a_reference_to_nothing_is_not_taken():

    # A rewrite of the whole read once left the paper's first sentence pointing back to nothing.
    frame = _real_frame()
    first = Sentence(text="GB-E had higher recall than LR-E on the same inputs.", role="topic")
    rest = Sentence(text="The gap held across the five splits.", role="evidence")
    paper = _body(("introduction-1", [first, rest]))
    dangling = Sentence(text="These models also differed on the same inputs.", role="topic")
    placed = paper.replace_paragraph(
        DraftParagraph(paragraph_id="introduction-1", sentences=[dangling, rest])
    )
    why = whole.broken(paper, placed, "introduction-1", {}, frame, lambda p: Counter())
    assert why and why.startswith("the section would have a fault it did not have")
    assert whole.broken(paper, paper, "introduction-1", {}, frame, lambda p: Counter()) is None


def test_the_limitations_keep_the_check_that_answers_a_threat_and_what_still_stands():
    from logos_writing.argument import Statement
    from logos_writing.steps.whole import owed_in_limits

    frame = SimpleNamespace(
        statements={
            "LIM-independence": Statement(
                statement_id="LIM-independence",
                type="limitation",
                status="bounded",
                text="Students share courses, although the course-level interval stayed above 0.",
                keys=["A1-course"],
            ),
            "LIM-x": Statement(
                statement_id="LIM-x", type="limitation", status="bounded", text="One site."
            ),
        },
        story=SimpleNamespace(message="C1"),
    )
    para = DraftParagraph(
        paragraph_id="limitations-2",
        sentences=[
            Sentence(text="Students share courses.", role="topic", statements=["LIM-x"]),
            Sentence(
                text="The course-level interval stayed above zero.",
                role="evidence",
                statements=["LIM-independence"],
            ),
            Sentence(text="The gain still stands.", role="summary", statements=["C1"]),
        ],
    )
    # The stored run: a reader took the answer and the claim that stands for the Results again.
    assert owed_in_limits(_finding("limitations-2.s2", "interval"), para, frame)
    assert owed_in_limits(_finding("limitations-2.s3", "stands"), para, frame)
    assert not owed_in_limits(_finding("limitations-2.s1", "share"), para, frame)
    assert not owed_in_limits(_finding("discussion-2.s2", "interval"), para, frame)


def test_the_last_check_finds_what_the_paper_still_breaks_by_its_paragraph():
    # v128 kept four faults the checks knew and four sentences the verifier found did not
    # follow: the last check sends each to its paragraph's writer, and keeps the rest apart.
    from types import SimpleNamespace

    from logos_writing.paper import DraftParagraph, Paper, Sentence, WrittenSection
    from logos_writing.steps.whole import FAILING, located

    paper = Paper(
        title="T",
        abstract="A.",
        keywords=[],
        sections=[
            WrittenSection(
                section_id="discussion",
                heading="Discussion",
                paragraphs=[
                    DraftParagraph(
                        paragraph_id=f"discussion-{n}",
                        sentences=[Sentence(text="One.", role="topic"), Sentence(text="Two.")],
                    )
                    for n in (1, 2)
                ],
            )
        ],
    )
    faults = lambda p: Counter(  # noqa: E731
        {
            "discussion-2: says the main point C1 again": 1,
            "discussion: slot prior studies: paragraph discussion-1 raises the objection": 1,
            "abstract: obligation report-H1 is not met": 1,
        }
    )
    report = SimpleNamespace(
        checks={
            "discussion-1.s2": {"check": "failed", "why": ["no premise says so"]},
            "discussion-2.s1": {"check": "entailed", "why": []},
            "abstract.s1": {"check": "failed", "why": ["x"]},
        }
    )
    found = located(paper, faults, report)
    assert sorted(found) == ["", "discussion-1", "discussion-2"]
    assert any("raises the objection" in p for p in found["discussion-1"])
    assert any("discussion-1.s2: the verifier finds" in p for p in found["discussion-1"])
    assert found[""] == ["abstract: obligation report-H1 is not met"]
    assert FAILING == "hard rule still failing"


def test_a_sentence_refused_at_one_look_and_passed_at_the_next_is_not_refused():
    # Measured on sentences whose answer is known: one look refuses about a fifth of the true
    # ones, a second look lets most through, and planted false ones are refused at both.
    looks: dict[str, int] = {}

    def passes(sid):
        looks[sid] = looks.get(sid, 0) + 1
        return sid == "results-1.s2" and looks[sid] > 1  # refused first, passed when asked again

    paper = _paper(TOPIC, SUMMARY, Sentence(text="A third one.", role="evidence"))
    kept, report = _verify(paper, keep_topics=False, passes=passes)
    assert report.checks["results-1.s2"]["check"] in ("entailed", "speculative")
    # Refused both times: still refused, with why.
    assert report.checks["results-1.s3"]["check"] == "dropped"
    assert report.checks["results-1.s3"]["why"]
    assert SUMMARY.text in [s.text for s in kept.sections[0].paragraphs[0].sentences]


def _repeating(*where: tuple[str, str]):
    """``repeats`` as a stub: each (sentence id, sentence it says again) whose words still hold
    "again"."""

    def repeats(paper, frame):
        sentences = dict(paper.sentences())
        return [
            (craft.Issue(sid, craft.CONSISTENCY, f"says again what {tid} said"), tid)
            for sid, tid in where
            if sid in sentences and "again" in sentences[sid].text
        ]

    return repeats


def _twice(monkeypatch, paper, where, refuse=lambda name, problems: False):
    """``said_twice`` with a writer that says each named thing once; what each call was told."""
    calls: list[tuple[str, list[str]]] = []

    def rewrite(ctx, para, contract, problems, frame, name, extra=None, paper=None, guard=None):
        calls.append((para.paragraph_id, problems))
        if refuse(para.paragraph_id, problems):
            return para, ["it breaks a rule"]
        named = {p.split(":", 1)[0] for p in problems}
        new = [
            s.model_copy(update={"text": s.text.replace("again", "once")})
            if f"{para.paragraph_id}.s{n}" in named
            else s
            for n, s in enumerate(para.sentences, start=1)
        ]
        return para.model_copy(update={"sentences": new}), []

    monkeypatch.setattr(whole, "repeats", _repeating(*where))
    monkeypatch.setattr(whole, "contracts_of", lambda ctx: {})
    monkeypatch.setattr(whole, "can_cut", lambda *a: False)
    monkeypatch.setattr(whole, "rewrite", rewrite)
    monkeypatch.setattr(whole, "broken", lambda *a, **k: None)
    ctx = SimpleNamespace(checkpoint=lambda: None)
    return (*whole.said_twice(ctx, _frame(), paper, lambda p: Counter()), calls)


def _two_results_told_twice() -> Paper:
    def said(*texts: str) -> list[Sentence]:
        return [Sentence(text=t, role="evidence") for t in texts]

    return _body(
        ("results-1", said("The gain was clear.", "The error fell.")),
        ("discussion-1", said("The gain, again.", "The error, again.")),
        ("conclusion-1", said("The gain, again.")),
    )


def test_a_paragraph_is_told_all_it_repeats_at_once_and_paragraphs_apart_are_mended_together(
    monkeypatch,
):
    where = [
        ("discussion-1.s1", "results-1.s1"),
        ("discussion-1.s2", "results-1.s2"),
        ("conclusion-1.s1", "results-1.s1"),
    ]
    paper, done, gaps, calls = _twice(monkeypatch, _two_results_told_twice(), where)
    assert [(pid, len(told)) for pid, told in calls] == [("discussion-1", 2), ("conclusion-1", 1)]
    assert [d["done"] for d in done] == ["rewritten"] * 3 and gaps == []
    assert not any("again" in s.text for _, s in paper.sentences())


def test_a_paragraph_waits_for_the_paragraph_it_repeats_to_be_mended_first(monkeypatch):
    where = [("discussion-1.s1", "results-1.s1"), ("conclusion-1.s1", "discussion-1.s1")]
    _, _, gaps, calls = _twice(monkeypatch, _two_results_told_twice(), where)
    # the Conclusion is told the Discussion's sentence as it stands after its own rewrite
    assert [pid for pid, _ in calls] == ["discussion-1", "conclusion-1"] and gaps == []
    assert "“The gain, once.”" in calls[1][1][0]


def test_repeats_refused_together_go_back_one_at_a_time_and_what_is_left_is_open(monkeypatch):
    where = [("discussion-1.s1", "results-1.s1"), ("discussion-1.s2", "results-1.s2")]
    _, done, gaps, calls = _twice(
        monkeypatch,
        _two_results_told_twice(),
        where,
        refuse=lambda pid, told: any(t.startswith("discussion-1.s2") for t in told),
    )
    assert [len(told) for _, told in calls] == [2, 1, 1]
    assert {d["sentence_id"]: d["done"] for d in done} == {
        "discussion-1.s1": "rewritten",
        "discussion-1.s2": "kept",
    }
    assert len(gaps) == 1 and gaps[0].startswith("said twice: discussion-1.s2")


def test_later_readings_read_only_what_changed_and_what_stands_is_told(monkeypatch):
    paper = _two_results_told_twice()
    frame = _frame()
    assert whole.to_read(paper, frame) == {
        "results": ["results-1"],
        "discussion": ["discussion-1"],
        "conclusion": ["conclusion-1"],
    }
    assert whole.to_read(paper, frame, {"discussion-1"}) == {"discussion": ["discussion-1"]}
    kept = {
        "conclusion-1": {
            "findings": [_finding("conclusion-1.s1", "The gain, again").model_dump()],
            "left": "it breaks a rule",
        },
        "discussion-1": {"findings": [_finding("discussion-1.s1", "words now gone").model_dump()]},
    }
    told_open = whole.standing(kept, paper, frame)
    assert len(told_open) == 1 and told_open[0].startswith("whole read: conclusion-1.s1 (restates)")
    assert told_open[0].endswith("(its rewrite was not taken: it breaks a rule)")
