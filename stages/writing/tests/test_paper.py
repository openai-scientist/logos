from types import SimpleNamespace

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing import craft
from logos_writing.argument import Statement
from logos_writing.edits import paper_faults
from logos_writing.evidence import build_evidence, required_verdicts
from logos_writing.journal import GENERIC, home
from logos_writing.paper import (
    DraftParagraph,
    Frame,
    Front,
    OutlineSection,
    Paper,
    ParagraphContract,
    SectionContracts,
    Sentence,
    SentencePlan,
    StoryNeeds,
    WrittenSection,
    abstract_gap_problems,
    abstract_id_problems,
    abstract_verdict_problems,
    arc_problems,
    argued_problems,
    contract_problems,
    front_problems,
    inference_problems,
    key_term_front_problems,
    met,
    obligation_text,
    one_sentence_problems,
    paper_said_once_problems,
    paragraph_problems,
    qualifier_problems,
    said_once_problems,
    shape_problems,
    stated_verdicts,
    subreason_issues,
    typed_numbers,
    unify_scales,
)
from logos_writing.steps.common import Best, _settle
from logos_writing.steps.journal_fit import _set, droppable
from logos_writing.steps.revision import new_problems, repeats_of
from logos_writing.style import split_sentences
from logos_writing.tokens import scale_problems

from .support.data import erp_above_ceiling_bytes, erp_bytes, erp_within_ceiling_bytes


def _frame(erp: bytes | None = None) -> Frame:
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp or erp_bytes()))
    statements = {
        "F1": Statement(statement_id="F1", type="finding", status="supported", keys=["A1"]),
        "C1": Statement(statement_id="C1", type="conclusion", status="supported"),
    }
    return Frame(evidence, GENERIC, [], set(), set(), statements)


def _paragraph(
    pid: str, moves: list[str], statements=(), needs=(), single_sentence=None
) -> ParagraphContract:
    return ParagraphContract(
        paragraph_id=pid,
        job="Describe it.",
        moves=moves,
        sentences=[SentencePlan(role="method", statements=list(statements))],
        needs=list(needs),
        single_sentence=single_sentence,
    )


def test_the_writer_is_told_of_a_planned_sentence_that_holds_more_values_than_one_prints():
    """COIL run 8e6e2995: two sentences planned with six and five values were written as planned,
    and the Results went back whole."""
    from logos_writing.steps.draft import with_core_text

    frame = _frame()
    shares = ["A4-171", "A4-8014", "A4-9070", "A4-9085", "A4-9147"]
    assert set(shares) <= set(frame.ledger)
    told = with_core_text(
        ParagraphContract(
            paragraph_id="results-9",
            job="j",
            moves=["robustness"],
            sentences=[
                SentencePlan(role="evidence", keys=[*shares[:4], "A4-171.n"]),  # a count is none
                SentencePlan(role="evidence", keys=[*shares, "tab:main"]),
            ],
        ),
        frame,
    )["sentences"]
    assert "too_many_values" not in told[0]
    assert told[1]["too_many_values"].startswith("5 values are planned here")
    assert "write 2 sentences" in told[1]["too_many_values"]


def test_every_move_of_a_section_needs_a_paragraph_that_can_be_written():
    data = OutlineSection(
        section_id="data", purpose="The data.", moves=["source", "exclusions"], statements=[]
    )
    # One method sentence that lists the sources: a paragraph of one sentence by plan.
    blocked = SectionContracts(
        paragraphs=[
            _paragraph("data-1", ["source"], single_sentence="enumeration"),
            _paragraph("data-2", ["exclusions"], needs=["no statement allocated"]),
        ]
    )
    problems = contract_problems(blocked, data, _frame(), [])
    assert len(problems) == 1 and problems[0].startswith("moves ['exclusions'] are made by no")
    whole = SectionContracts(
        paragraphs=[
            _paragraph("data-1", ["source"], single_sentence="enumeration"),
            _paragraph("data-2", ["exclusions"], single_sentence="enumeration"),
        ]
    )
    assert contract_problems(whole, data, _frame(), []) == []


def test_a_summary_restates_only_the_claims_it_recalls():
    conclusion = OutlineSection(
        section_id="conclusion", purpose="Close.", moves=["summary"], statements=[]
    )
    plan = SectionContracts(paragraphs=[_paragraph("conclusion-1", ["summary"], ["F1", "C1"])])
    assert contract_problems(plan, conclusion, _frame(), [], recalls=["F1", "C1"]) == []
    problems = contract_problems(plan, conclusion, _frame(), [], recalls=["F1"])
    assert problems == [
        "paragraph conclusion-1: statements ['C1'] are not allocated to this section"
    ]


def test_a_sentence_s_own_words_given_as_a_statement_are_told_apart_from_an_id_elsewhere():
    conclusion = OutlineSection(
        section_id="conclusion", purpose="Close.", moves=["summary"], statements=["F1"]
    )
    own = "The subgroup question remains open rather than showing equal gains."
    plan = SectionContracts(paragraphs=[_paragraph("conclusion-1", ["summary"], ["F1", own])])
    (problem,) = contract_problems(plan, conclusion, _frame(), [])
    assert "are not statement ids" in problem and own in problem
    assert "carries no statement" in problem


def _paper(*texts: str, origin: str = "model") -> Paper:
    paragraphs = [
        DraftParagraph(paragraph_id=f"results-{n}", sentences=[Sentence(text=x, origin=origin)])
        for n, x in enumerate(texts, start=1)
    ]
    return Paper(
        title="T",
        abstract="A.",
        keywords=[],
        sections=[WrittenSection(section_id="results", heading="Results", paragraphs=paragraphs)],
    )


def _texts(paper: Paper) -> list[str]:
    return [s.text for _, s in paper.sentences()]


def test_a_value_printed_on_two_scales_takes_the_scale_of_its_first_use():
    paper = _paper(
        "Recall ranged from {{A4-171}} in Course 171.",
        "Recall was {{A4-171|pct}} among its dropouts ({{A4-171.n}}).",
    )
    fixed = unify_scales(paper, _frame())
    assert _texts(fixed)[1] == "Recall was {{A4-171}} among its dropouts ({{A4-171.n}})."
    assert scale_problems(fixed.texts()) == []


def test_the_scale_of_a_table_wins_over_the_first_use():
    frame = _frame()
    frame.shown = {"tab:courses": {"A4-171"}}
    paper = _paper("Recall was {{A4-171|pct}}.", "It ranged from {{A4-171}}.")
    assert _texts(unify_scales(paper, frame)) == [
        "Recall was {{A4-171}}.",
        "It ranged from {{A4-171}}.",
    ]


def test_a_value_of_a_metric_prints_on_the_scale_its_means_print_in_the_tables():
    # Run v88: recall by course printed "0.0% to 69.0%" beside means of 0.507 in Table 1.
    frame = _frame()
    frame.shown = {"tab:main": {"mean-GB-ES1-recall_at_20"}}
    paper = _paper("Recall ranged from {{A4-171|pct}} to {{A4-9991|pct}}.")
    assert _texts(unify_scales(paper, frame)) == ["Recall ranged from {{A4-171}} to {{A4-9991}}."]


def test_a_code_written_sentence_keeps_its_scale_and_sets_it():
    frame = _frame()
    code = "In an exploratory analysis, {{A5|pct}} of the flagged dropouts sat no evaluation."
    frame.core = {code}
    paper = _paper(code, origin="code")
    model = DraftParagraph(
        paragraph_id="results-2", sentences=[Sentence(text="Of these, {{A5}} sat none.")]
    )
    paper.sections[0].paragraphs.append(model)
    assert _texts(unify_scales(paper, frame)) == [code, "Of these, {{A5|pct}} sat none."]


def test_one_scale_throughout_leaves_the_paper_as_it_was():
    paper = _paper("Recall was {{A4-171|pct}}.", "It was {{A4-171|pct}} again.")
    assert unify_scales(paper, _frame()) == paper


def test_an_exhibit_is_first_named_by_a_sentence_that_carries_a_claim():
    from logos_writing.paper import exhibit_claim_problems

    bare = _paper("{{tab:main}} reports the comparisons.", "GB-ES1 led ({{tab:main}}).")
    assert exhibit_claim_problems(bare) == [
        "results-1.s1: {{tab:main}} is first named without a claim; say what the reader should "
        "see in it, in a sentence that carries a statement, at or before the pointer"
    ]
    claimed = DraftParagraph(
        paragraph_id="results-1",
        sentences=[
            Sentence(text="GB-ES1 ranked dropouts higher than GB-E.", statements=["F1"]),
            Sentence(text="The gain was {{A1}} ({{tab:main}})."),
        ],
    )
    assert exhibit_claim_problems(bare.replace_paragraph(claimed)) == []


def _sections_paper(**texts: str) -> Paper:
    return Paper(
        title="T",
        abstract="A.",
        keywords=[],
        sections=[
            WrittenSection(
                section_id=sid,
                heading=sid,
                paragraphs=[
                    DraftParagraph(
                        paragraph_id=f"{sid}-1",
                        sentences=[Sentence(text=x) for x in split_sentences(text)],
                    )
                ],
            )
            for sid, text in texts.items()
        ],
    )


def test_the_abstract_and_conclusion_state_every_tested_verdict_but_not_the_deferred_ones():
    frame = _frame()
    assert required_verdicts(frame.evidence.judgements, frame.evidence.pkg) == ["H1", "H2", "H4"]
    verdicts = frame.obligations["verdicts"]
    assert verdicts.section == "conclusion"
    assert verdicts.requires == [["H1.verdict"], ["H2.verdict"], ["H4.verdict"]]


def test_hypotheses_named_together_with_one_verdict_mark_are_all_stated():
    frame = _frame()
    text = "H1 was {{H1.verdict}}. The gains were {{A2}} and {{A3}}; H2 and H4 were {{H2.verdict}}."
    assert stated_verdicts(text, frame.ledger) == {"H1.verdict", "H2.verdict", "H4.verdict"}
    assert met(frame.obligations["verdicts"], text, frame.ledger)
    # Naming a hypothesis beside a different verdict does not state its own.
    assert "H4.verdict" not in stated_verdicts("H1 and H4 were {{H1.verdict}}.", frame.ledger)


def test_an_abstract_that_leaves_out_a_verdict_that_was_not_shown_is_flagged():
    frame = _frame()
    told = abstract_verdict_problems("The gain was {{A1}}, and H1 was {{H1.verdict}}.", frame)
    assert told and "H2, H4" in told[0]
    full = "H1 was {{H1.verdict}}. H2 and H4 were {{H2.verdict}}."
    assert abstract_verdict_problems(full, frame) == []
    # A result said as the numbers code printed is reported too: the estimate with its interval
    # is the result itself, and a failed one is not left out by being said so.
    judged = {
        j.hypothesis_id: j.comparison_ids[0] for j in frame.evidence.judgements if j.comparison_ids
    }
    numbers = " ".join(
        f"The difference was {{{{{judged[h]}}}}} {{{{{judged[h]}.ci}}}}." for h in ("H2", "H4")
    )
    assert abstract_verdict_problems("H1 was {{H1.verdict}}. " + numbers, frame) == []
    # The estimate without its interval does not report it.
    bare = f"The difference was {{{{{judged['H2']}}}}}."
    assert "H2" in abstract_verdict_problems("H1 was {{H1.verdict}}. " + bare, frame)[0]


def test_verdicts_stated_in_results_do_not_put_them_in_the_conclusion():
    frame = _frame()
    ob = frame.obligations["verdicts"]
    stated = "H1 was {{H1.verdict}}. H2 and H4 were {{H2.verdict}}."
    paper = _sections_paper(results=stated, conclusion="The study answers its question.")
    body = "\n".join(t for _, t in paper.texts())
    assert met(ob, body, frame.ledger)
    assert not met(ob, obligation_text(paper, ob, body), frame.ledger)
    # Without a conclusion section, the discussion stands in for it.
    paper = _sections_paper(results="The gain was {{A1}}.", discussion=stated)
    assert met(ob, obligation_text(paper, ob, body), frame.ledger)
    assert home("conclusion", ["results"]) == "results"


def test_a_result_is_printed_once_a_section_and_never_in_the_introduction():
    frame = _frame()
    # The Discussion restates the main point with its values.
    frame.statements["C1"] = Statement(
        statement_id="C1", type="conclusion", status="supported", text="The gain was {{A1}}."
    )
    frame.story = StoryNeeds(message="C1")
    again = "The gain was {{A1}} ({{A1.ci}}). It reached {{A1}} again."
    for section in ("results", "discussion"):
        told = paper_said_once_problems(_sections_paper(**{section: again}), frame)
        assert len(told) == 1 and "printed already" in told[0]
    once = "The gain was {{A1}} ({{A1.ci}}), and H1 was {{H1.verdict}}."
    assert paper_said_once_problems(_sections_paper(results=once, discussion=once), frame) == []
    told = paper_said_once_problems(_sections_paper(introduction="The gain was {{A1}}."), frame)
    assert told and "names what was found" in told[0]
    # A count and a verdict are not results: they may be said where they are needed.
    fine = "We analysed {{UCI-697.analysed}}; H1 was {{H1.verdict}}. Of {{UCI-697.analysed}}, few."
    assert paper_said_once_problems(_sections_paper(discussion=fine), frame) == []


def test_an_item_holds_one_sentence():
    two = "We tested H1. We also tested H4 on the same inputs."
    assert one_sentence_problems("introduction-3.s3", two)
    cited = "Aulck et al. (2016) predicted dropout, e.g. from grades."
    assert one_sentence_problems("x", cited) == []
    assert one_sentence_problems("x", "The gain was {{A1}} (95% interval {{A1.ci}}).") == []


def test_a_split_style_edit_gives_each_sentence_its_own_item():
    para = DraftParagraph(
        paragraph_id="discussion-1",
        sentences=[
            Sentence(text="First.", statements=["F1"]),
            Sentence(text="A long one.", role="topic"),
        ],
    )
    paper = Paper(
        title="t",
        abstract="a",
        keywords=[],
        sections=[WrittenSection(section_id="discussion", heading="Discussion", paragraphs=[para])],
    )
    out = _set(paper, "discussion-1.s1", "The first half. The second half.")
    texts = [s.text for s in out.paragraph("discussion-1").sentences]
    assert texts == ["The first half.", "The second half.", "A long one."]
    assert out.paragraph("discussion-1").sentences[1].statements == ["F1"]


def test_a_revision_that_trades_one_broken_rule_for_another_is_not_taken():
    before = ["conclusion-1.s2: “indicated” is a claim verb the wording table does not allow"]
    after = [
        "conclusion-1.s4: a point sentence carrying C1 says what C1 says, in most of its words"
    ]
    assert new_problems(before, after) == after
    moved = ["conclusion-1.s3: “indicated” is a claim verb the wording table does not allow"]
    assert new_problems(before, moved) == []


def test_a_verdict_is_stated_once_a_section():
    frame = _frame()
    told = [
        ("conclusion-1.s3", Sentence(text="H2 and H4 were {{H2.verdict}}.")),
        (
            "conclusion-1.s4",
            Sentence(text="The gain difference was {{A2}}; H2 was {{H2.verdict}}."),
        ),
    ]
    assert any("verdict of H2" in p for p in said_once_problems("conclusion", told, frame))
    once = [told[0], ("conclusion-1.s4", Sentence(text="The gain did not differ clearly."))]
    assert said_once_problems("conclusion", once, frame) == []
    # A value the Results report is not printed again in the Conclusion, which says what the
    # findings show; in the Results the same sentence stands.
    again = ("conclusion-1.s4", Sentence(text="The gain difference was {{A2}}."))
    assert any(
        "is reported in another section" in p
        for p in said_once_problems("conclusion", [told[0], again], frame)
    )
    assert not any(
        "is reported in another section" in p for p in said_once_problems("results", [again], frame)
    )


def test_a_call_that_ends_without_an_answer_keeps_its_best_one():
    best = Best()
    best.offer({"answer": "first"}, ["a", "b"])
    best.offer({"answer": "second"}, ["a"])
    best.offer({"answer": "third"}, ["a", "b", "c"])
    ended = SimpleNamespace(error=None, output=None, reason="no accepted answer within 4 turns")
    assert _settle("section-results", ended, [], best) == ({"answer": "second"}, ["a"])


def test_a_last_answer_that_breaks_more_than_an_earlier_one_gives_way_to_it():
    best = Best()
    best.offer({"answer": "all, one badly worded"}, ["a"])
    best.offer({"answer": "only the one"}, ["missing x", "missing y"])
    last = SimpleNamespace(error=None, output={"answer": "only the one"}, reason="")
    assert _settle("reply-1", last, ["missing x", "missing y"], best) == (
        {"answer": "all, one badly worded"},
        ["a"],
    )
    assert _settle("reply-1", last, [], best) == ({"answer": "only the one"}, [])


def test_a_sentence_never_names_what_the_writer_was_given():
    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    gap = "The supplied record does not establish how much first-semester results add."
    assert any("never sees" in p for p in frame.text_problems("introduction-2.s1", gap))
    known = "It is not known how much first-semester academic records add."
    assert not any("never sees" in p for p in frame.text_problems("introduction-2.s1", known))


def test_a_verdict_is_said_in_a_sentence_never_as_a_label():
    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    for label in ("H3, H5 and H6: {{H3.verdict}}.", "The gain supports H1 ({{H1.verdict}})."):
        assert any("as a label" in p for p in frame.text_problems("abstract", label))
    said = "H3, H5 and H6 were {{H3.verdict}}."
    assert not any("as a label" in p for p in frame.text_problems("abstract", said))


def test_the_discussion_and_limitations_discuss_results_without_printing_them_again():
    frame = _frame()
    frame.statements["C1"] = Statement(
        statement_id="C1", type="conclusion", status="supported", text="The gain was {{A1}}."
    )
    frame.story = StoryNeeds(message="C1")
    frame.shown = {"tab:main": {"A1", "A1.ci", "A1-course", "A1-course.ci"}}
    assert {"A1", "A1-course"} <= frame.code_printed  # the table prints them
    told = paper_said_once_problems(
        _sections_paper(
            discussion="The gain was {{A1}}; the course-level check gave {{A1-course}}."
        ),
        frame,
    )
    assert len(told) == 1 and "{{A1-course}}" in told[0] and "another section" in told[0]
    told = paper_said_once_problems(_sections_paper(limitations="The gain was {{A1}}."), frame)
    assert told and "limitations discusses" in told[0]
    assert paper_said_once_problems(_sections_paper(results="The gain was {{A1}}."), frame) == []


def test_the_abstract_uses_an_abbreviation_only_three_times_or_more_and_defines_it():
    frame = _frame()
    told = abstract_id_problems(
        "The course-level interval for A1 stayed above zero; H1 was {{H1.verdict}}.", frame
    )
    assert [t.split("”")[0] for t in told] == ["abstract: “A1", "abstract: “H1"]
    plain = "The gain from first-semester results was {{H1.verdict}}."
    assert abstract_id_problems(plain, frame) == []
    thrice = (
        "Gradient boosting on enrolment data and first-semester results (GB-ES1) ranked first. "
        "GB-ES1 gained {{A1}}. GB-ES1 reached {{mean-GB-ES1-recall_at_20}}."
    )
    assert abstract_id_problems(thrice, frame) == []
    undefined = "GB-ES1 ranked first. GB-ES1 gained {{A1}}. GB-ES1 led."
    assert any("define “GB-ES1”" in t for t in abstract_id_problems(undefined, frame))
    pair = "The other two were {{H2.verdict}} and {{H4.verdict}}, respectively."
    assert any("its own sentence" in t for t in abstract_id_problems(pair, frame))


def test_the_ceiling_statements_are_written_by_code_in_reader_text():
    from logos_writing.steps.axis import ceiling_statements

    frame = _frame(erp_within_ceiling_bytes())
    frame.allowed = typed_numbers(frame.evidence)
    # A run passes the stated ceiling (the package as first built): no ceiling statement.
    assert ceiling_statements(_frame(erp_above_ceiling_bytes()).evidence) == []
    told = {st.statement_id: st for st in ceiling_statements(frame.evidence)}
    assert set(told) == {"N-ceiling", "LIM-ceiling", "LIM-near-ceiling"}
    assert told["LIM-ceiling"].analysis_ids == ["SA"]
    # A mean this near the ceiling, with no analysis of single inputs, says what is not shown.
    assert "what drives that result within its inputs is not shown" in told["LIM-near-ceiling"].text
    # And what would show it, as the next inquiry, never a mechanism the record does not hold.
    assert told["LIM-near-ceiling"].text.endswith("leaving out each input in turn would show it.")
    # An analysis the researcher left out of the paper is not named.
    assert [st.statement_id for st in ceiling_statements(frame.evidence, ["SA"])] == [
        "N-ceiling",
        "LIM-near-ceiling",
    ]
    for st in told.values():
        assert frame.text_problems(st.statement_id, st.text) == []


def test_a_claim_is_approved_only_at_its_strength_with_its_marks_and_qualifier():
    from logos_writing.steps.evaluate import Approved, approval_problems

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    c1 = Statement(
        statement_id="C1",
        type="conclusion",
        status="supported",
        text="First-semester results raised recall by {{A1}}.",
    )
    good = Approved(
        statement_id="C1",
        approved_text="These results suggest that first-semester results raised recall by "
        "{{A1}}, within the splits evaluated.",
        negation="First-semester results did not raise recall.",
    )
    q = "within the splits evaluated"
    assert approval_problems(good, c1, "suggest", q, frame) == []
    strong = good.model_copy(
        update={"approved_text": good.approved_text.replace("suggest", "show")}
    )
    assert any("stronger" in p for p in approval_problems(strong, c1, "suggest", q, frame))
    lost = good.model_copy(update={"approved_text": good.approved_text.replace(" by {{A1}}", "")})
    assert any("A1" in p for p in approval_problems(lost, c1, "suggest", q, frame))
    bare = good.model_copy(
        update={"approved_text": good.approved_text.replace(", within the splits evaluated", "")}
    )
    assert any("qualifier" in p for p in approval_problems(bare, c1, "suggest", q, frame))
    typed = good.model_copy(
        update={"approved_text": good.approved_text.rstrip(".") + ", and H1 was supported."}
    )
    told = approval_problems(typed, c1, "suggest", q, frame)
    assert any("printed by its mark {{H1.verdict}}" in p for p in told)
    same = good.model_copy(update={"negation": "First-semester results raised recall."})
    assert any("opposite" in p for p in approval_problems(same, c1, "suggest", q, frame))
    other = good.model_copy(update={"negation": "The weather was not mild."})
    assert any("most of its words" in p for p in approval_problems(other, c1, "suggest", q, frame))
    unturned = good.model_copy(update={"negation": ""})
    assert any("negation" in p for p in approval_problems(unturned, c1, "suggest", q, frame))
    twice = good.model_copy(
        update={
            "approved_text": "These results suggest that the analyses did not show a rise of "
            "{{A1}}, within the splits evaluated."
        }
    )
    assert any("strength once" in p for p in approval_problems(twice, c1, "suggest", q, frame))
    flat = good.model_copy(
        update={
            "approved_text": "First-semester results raised recall by {{A1}}; these results "
            "suggest a rise within the splits evaluated."
        }
    )
    told = approval_problems(flat, c1, "suggest", q, frame)
    assert any("“First-semester results raised recall by {{A1}}” is said flat" in p for p in told)
    # The record's verdict, printed by its mark, is said flat after the claim it follows.
    c1.text += " H1 was {{H1.verdict}}."
    for verdict in (
        "; H1 was {{H1.verdict}}.",
        "; H1 was {{H1.verdict}}, while H2 was {{H2.verdict}}.",
    ):
        decided = good.model_copy(
            update={"approved_text": good.approved_text.rstrip(".") + verdict}
        )
        assert approval_problems(decided, c1, "suggest", q, frame) == []
    # Run v91: a hypothesis A1 does not judge, named in one verdict with H1 beside A1's values.
    mixed = good.model_copy(
        update={
            "approved_text": good.approved_text.rstrip(".") + "; H1 and H2 were {{H1.verdict}}."
        }
    )
    assert any(
        "named in one verdict" in p for p in approval_problems(mixed, c1, "suggest", q, frame)
    )
    claimed = good.model_copy(
        update={
            "approved_text": good.approved_text.rstrip(".") + "; H1 was {{H1.verdict}} "
            "because recall rose."
        }
    )
    assert any("semicolon" in p for p in approval_problems(claimed, c1, "suggest", q, frame))
    # Run v82: two verdicts printed by their marks follow the claim.
    both = good.model_copy(
        update={
            "approved_text": good.approved_text.rstrip(".")
            + "; H1 was {{H1.verdict}}, while H2 and H4 were {{H2.verdict}}."
        }
    )
    assert approval_problems(both, c1, "suggest", q, frame) == []
    # A limit is said without a claim verb, never as a negated one under it (run v82, IMP1).
    for negated in (
        "it does not establish later cohorts",
        "neither later cohorts nor other sites was established",
    ):
        limited = good.model_copy(
            update={"approved_text": good.approved_text.rstrip(".") + f", but {negated}."}
        )
        told = approval_problems(limited, c1, "suggest", q, frame)
        assert any("a limit without a claim verb" in p for p in told), told
        assert not any("stronger" in p for p in told), told
    untested = good.model_copy(
        update={
            "approved_text": good.approved_text.rstrip(".")
            + ", although performance on later cohorts was not tested; H1 was {{H1.verdict}}.",
            "negation": "These results suggest that first-semester results did not raise recall "
            "by {{A1}}, although performance on later cohorts was not tested.",
        }
    )
    assert approval_problems(untested, c1, "suggest", q, frame) == []


def test_an_implication_is_approved_only_when_it_leaves_no_question_open():
    # The implication is the last thing the Discussion and the Conclusion say; worded with an
    # open question, no section that must end on what was learned could ever carry it.
    from logos_writing.steps.evaluate import Approved, approval_problems

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    imp = Statement(
        statement_id="IMP1",
        type="implication",
        status="proposed",
        text="Advisers could use first-semester results to plan outreach.",
        links_from=["C1"],
    )
    q = "within the splits evaluated"
    scoped = Approved(
        statement_id="IMP1",
        approved_text="The results suggest that advisers can use first-semester results to plan "
        "outreach within the splits evaluated.",
        negation="The results suggest that advisers cannot use first-semester results to plan "
        "outreach within the splits evaluated.",
    )
    assert approval_problems(scoped, imp, "suggest", q, frame) == []
    for tail in (
        ", but their value for later cohorts remains untested.",
        ", although more research is needed.",
    ):
        left = scoped.model_copy(update={"approved_text": scoped.approved_text.rstrip(".") + tail})
        told = approval_problems(left, imp, "suggest", q, frame)
        assert any("leaves a question open" in p for p in told), told
    # A conclusion is not said last: its limit may stay in it.
    c1 = imp.model_copy(update={"statement_id": "C1", "type": "conclusion", "links_from": []})
    kept = scoped.model_copy(
        update={
            "statement_id": "C1",
            "approved_text": scoped.approved_text.rstrip(".")
            + ", but their value for later cohorts remains untested.",
        }
    )
    assert not any(
        "leaves a question open" in p for p in approval_problems(kept, c1, "suggest", q, frame)
    )


def test_a_negation_turns_the_claim_even_when_its_qualifier_holds_a_not():
    from logos_writing.steps.evaluate import Approved, approval_problems

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    c2 = Statement(
        statement_id="C2",
        type="conclusion",
        status="supported",
        text="The comparison did not show higher recall for GB-E than LR-E.",
    )
    q = "for recall at 20% flagged, not counting later cohorts"
    worded = (
        "For recall at 20% flagged, not counting later cohorts, the comparison suggests that GB-E "
        "had no clearly higher recall than LR-E."
    )
    turned = Approved(
        statement_id="C2", approved_text=worded, negation=worded.replace("had no", "had")
    )
    assert approval_problems(turned, c2, "suggest", q, frame) == []
    kept = turned.model_copy(update={"negation": worded})
    assert any("opposite" in p for p in approval_problems(kept, c2, "suggest", q, frame))


def test_a_qualifier_is_words_the_claim_carries_not_an_instruction():
    assert qualifier_problems("F1", "within the evaluated non-temporal splits") == []
    assert (
        qualifier_problems("C1", "assuming the first-semester results are known in January") == []
    )
    told = qualifier_problems("C1", "Limit the conclusion to the evaluated splits.")
    assert told and "instruction" in told[0]
    assert qualifier_problems("F2", "Report the interval and do not infer equal gains.")
    told = qualifier_problems("F3", "This is only a comparison of GB-E with LR-E.")
    assert told and "describe the claim" in told[0]
    told = qualifier_problems("F3", "for these splits, the evidence is inconclusive")
    assert told and "describe the claim" in told[0]
    assert qualifier_problems("C1", "unless the result is an artefact of the splits") == []
    told = qualifier_problems("C1", "within the tested splits; at this institution")
    assert told and "semicolon" in told[0]
    told = qualifier_problems("GAP1", "as far as the cited sources establish")
    assert told and "claim verb" in told[0]
    assert qualifier_problems("C1", "within these splits, as the gain may vary by cohort") == []


def test_a_qualifier_names_the_rerun_only_with_the_reruns_own_values():
    from logos_writing.paper import rerun_scope_problems

    frame = _frame()
    claim = "GB-ES1 exceeded GB-E by {{A1}} {{A1.ci}}."
    told = rerun_scope_problems("F1", "for the one-hot rerun and the first run", claim, frame)
    assert told and "D1.A1" in told[0]
    both = "GB-ES1 exceeded GB-E by {{A1}} {{A1.ci}}, and by {{D1.A1}} {{D1.A1.ci}} as planned."
    assert rerun_scope_problems("F1", "for the one-hot rerun and the first run", both, frame) == []
    assert rerun_scope_problems("F1", "within the evaluated splits", claim, frame) == []


def test_the_claims_own_qualifier_is_a_condition_not_what_the_claim_does_not_show():
    plain = "as a proposal for evaluation, not an endorsement of a warning list"
    assert qualifier_problems("IMP1", plain) == []
    told = qualifier_problems("IMP1", plain, carried=True)
    assert told and "acknowledgment" in told[0]
    assert qualifier_problems("C1", "within the tested splits at this institution", True) == []


def test_a_paper_presents_its_results_in_balance():
    from logos_writing.paper import balance_problems

    frame = _frame()
    frame.statements |= {
        "F2": Statement(
            statement_id="F2", type="finding", status="inconclusive", hypothesis_id="H2"
        ),
        "LIM-1": Statement(statement_id="LIM-1", type="limitation", status="bounded"),
    }

    def paper(abstract: str, discussion: list[Sentence], limitations: list[Sentence]) -> Paper:
        return Paper(
            title="T",
            abstract=abstract,
            keywords=[],
            sections=[
                WrittenSection(
                    section_id="discussion",
                    heading="Discussion",
                    paragraphs=[DraftParagraph(paragraph_id="discussion-1", sentences=discussion)],
                ),
                WrittenSection(
                    section_id="limitations",
                    heading="Limitations",
                    paragraphs=[
                        DraftParagraph(paragraph_id="limitations-1", sentences=limitations)
                    ],
                ),
            ],
        )

    balanced = paper(
        "The gain was {{H1.verdict}}. The subgroup gain was {{H2.verdict}}. In an exploratory "
        "analysis, {{A5}} sat no evaluation.",
        [Sentence(text="The subgroup difference may be too small to see.", statements=["F2"])],
        [Sentence(text="The splits are not by time.", statements=["LIM-1"])],
    )
    assert balance_problems(balanced, frame) == []
    spun = paper(
        "In an analysis, {{A5}} sat no evaluation. The gain was {{H1.verdict}}. The subgroup gain "
        "was {{H2.verdict}}.",
        [Sentence(text="The gain held.", statements=["C1"])],
        [Sentence(text="The data hold one institution.")],
    )
    told = balance_problems(spun, frame)
    assert any("comes after every planned result" in t for t in told)
    assert any("label the exploratory result" in t for t in told)
    assert any("interpret H2" in t for t in told)
    assert any("LIM-1" in t and "F2" in t for t in told)


def test_a_revised_section_that_says_a_thing_twice_is_found_with_the_sentence_in_it():
    once = (
        "Adding first-semester results to enrolment inputs improved mean recall over "
        "gradient boosting."
    )
    twice = (
        "Adding first-semester results to enrolment inputs improved mean recall, as "
        "gradient boosting showed."
    )
    other = (
        "The deferred questions about earlier cohorts and calibration by sex remain open "
        "for later work."
    )
    paper = _sections_paper(results=once, discussion=f"{other} {twice}")
    assert repeats_of(paper, "discussion", _frame()) == [
        "discussion-1.s2: says again what results-1.s1 said: keep only what is new here, or refer "
        "back to it in a few words"
    ]
    assert repeats_of(paper, "results", _frame()) == ["results-1.s1: discussion-1.s2 says it again"]
    assert repeats_of(_sections_paper(results=once, discussion=other), "discussion", _frame()) == []


def test_without_cards_no_sentence_says_what_the_literature_holds():
    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    assert any("literature" in p for p in frame.text_problems("i", "Prior work has examined it."))
    assert any("literature" in p for p in frame.text_problems("i", "To our knowledge, none did."))
    held = frame.placeholder("introduction")
    assert held and frame.text_problems("i", held) == []
    assert frame.text_problems("i", "Earlier cohorts trained the model.") == []
    frame.cards = True
    assert frame.text_problems("i", "Prior work has examined it.") == []
    # A gap that does not say what is not known is refused, cards or not.
    assert any("not known" in p for p in frame.text_problems("i", "Little is known about it."))


def _arc(pid: str, *plans: tuple[str, list[str]]) -> ParagraphContract:
    return ParagraphContract(
        paragraph_id=pid,
        job="j",
        moves=["answer"],
        sentences=[SentencePlan(role=r, statements=list(x)) for r, x in plans],
    )


def test_a_limitations_paragraph_takes_one_threat_and_qualifies_without_a_new_one():
    frame = _frame()
    for sid in ("LIM-time", "LIM-site", "LIM-fair"):
        frame.statements[sid] = Statement(statement_id=sid, type="limitation", status="bounded")
    mixed = _arc(
        "limitations-1",
        ("topic", ["LIM-time"]),
        ("qualification", ["LIM-site"]),
        ("evidence", []),
        ("qualification", ["LIM-fair"]),
    )
    problems = shape_problems("limitations", [mixed], frame)
    assert [p.split(":")[0] for p in problems] == [
        "paragraph limitations-1",
        "paragraph limitations-1.s2",
        "paragraph limitations-1.s4",
    ]
    assert "end with" in problems[0]
    assert "LIM-site" in problems[1] and "a paragraph of its own" in problems[1]
    # A qualification that states the threat again does not end on the claim.
    again = _arc("limitations-1", ("topic", ["LIM-time"]), ("qualification", ["LIM-time"]))
    assert any("end with" in p for p in shape_problems("limitations", [again], frame))
    # One threat: its limits open the paragraph, and the qualification bounds the claim.
    one = _arc(
        "limitations-1",
        ("topic", ["LIM-time", "LIM-site"]),
        ("evidence", []),
        ("qualification", ["F1"]),
    )
    assert shape_problems("limitations", [one], frame) == []
    # The stored run's topic sentence carried four limits and said what none of them bounds:
    # a sentence states at most two; the others follow, one a sentence.
    frame.statements["LIM-split"] = Statement(
        statement_id="LIM-split", type="limitation", status="bounded"
    )
    crammed = _arc(
        "limitations-1",
        ("topic", ["LIM-time", "LIM-site", "LIM-fair", "LIM-split"]),
        ("qualification", ["F1"]),
    )
    told = shape_problems("limitations", [crammed], frame)
    assert any("carries 4 limits" in p for p in told)
    spread = _arc(
        "limitations-1",
        ("topic", ["LIM-time", "LIM-site"]),
        ("evidence", ["LIM-fair"]),
        ("evidence", ["LIM-split"]),
        ("qualification", ["F1"]),
    )
    assert shape_problems("limitations", [spread], frame) == []


def test_a_point_stands_first_or_where_the_story_resolves_last_never_in_the_middle():
    frame = _frame()
    middle = _arc("results-1", ("transition", []), ("topic", ["F1"]), ("evidence", []))
    assert any("in the middle" in p for p in arc_problems("results", [middle], frame))
    last = _arc("discussion-1", ("transition", []), ("summary", ["C1"]))
    first = _arc("discussion-2", ("topic", ["F1"]), ("summary", ["C1"]))
    # The Discussion's last paragraph may build to its point; a paragraph before it may not.
    assert arc_problems("discussion", [first, last], frame) == []
    assert any("open with" in p for p in arc_problems("discussion", [last, first], frame))
    # A paragraph that turns from one hypothesis's paragraph to the next may.
    turn = _arc("results-2", ("transition", []), ("summary", ["F1"]))
    slots = {"results-1": "hypothesis H1"}
    opened = _arc("results-1", ("topic", ["F1"]))
    assert arc_problems("results", [opened, turn], frame, slots) == []


def test_a_paragraph_that_makes_no_point_is_point_nowhere():
    frame = _frame()
    nowhere = _arc("results-1", ("topic", []), ("evidence", []))
    assert any("makes no point" in p for p in arc_problems("results", [nowhere], frame))
    # A paragraph on prior work makes its point in a topic sentence that cites them.
    cited = nowhere.model_copy(deep=True)
    cited.sentences[0].cites = ["smith2020"]
    assert arc_problems("results", [cited], frame) == []
    # A one-sentence paragraph by plan (a transition) and one the record cannot fill are not.
    linking = nowhere.model_copy(update={"single_sentence": "transition"})
    blocked = nowhere.model_copy(update={"needs": ["no statement allocated"]})
    assert arc_problems("results", [linking], frame) == []
    assert arc_problems("results", [blocked], frame) == []


def test_a_point_last_paragraph_may_set_limits_after_its_point():
    frame = _frame()
    ends = _arc("introduction-1", ("transition", []), ("summary", ["C1"]), ("qualification", []))
    assert arc_problems("introduction", [ends], frame) == []


def test_the_introduction_asks_before_it_aims_and_the_discussion_ends_on_what_was_learned():
    frame = _frame()
    frame.statements["Q1"] = Statement(statement_id="Q1", type="question", status="approved")
    frame.statements["O1"] = Statement(statement_id="O1", type="objective", status="approved")
    frame.statements["LIM1"] = Statement(statement_id="LIM1", type="limitation", status="proposed")
    aims_first = _arc("introduction-1", ("topic", ["O1"]), ("method", ["Q1"]))
    assert any("asks its question" in p for p in arc_problems("introduction", [aims_first], frame))
    ends_on_limit = _arc("discussion-1", ("topic", ["C1"]), ("evidence", ["LIM1"]))
    assert any(
        "ends on what was learned" in p for p in arc_problems("discussion", [ends_on_limit], frame)
    )


def test_an_interval_is_said_to_resample_the_unit_its_comparison_resampled():
    from logos_writing.paper import resample_unit_problems

    frame = _frame()
    wrong = "The gain was {{A1}} {{A1.ci}}, as a course-resampled aggregate contrast."
    assert resample_unit_problems(wrong, frame) == [
        "{{A1}} comes from an interval resampled by student, not by course; the course-level "
        "interval is {{A1-course.ci}}"
    ]
    assert resample_unit_problems("Course-resampled, it was {{A1-course.ci}}.", frame) == []
    assert resample_unit_problems("The student-level interval was {{A1.ci}}.", frame) == []
    both = (
        "The student-level estimate was {{A1}} with interval {{A1.ci}}; the course-level "
        "bootstrap estimate and interval were {{A1-course}} and {{A1-course.ci}}."
    )
    assert resample_unit_problems(both, frame) == []
    # Run v83: one clause names both units, each next to its own interval.
    paired = (
        "The observed A1 estimate is {{A1}}; its student-level interval is {{A1.ci}}, while its "
        "course-level bootstrap interval is {{A1-course.ci}}."
    )
    assert resample_unit_problems(paired, frame) == []
    swapped = (
        "Its course-level interval is {{A1.ci}}, while its student-level interval is "
        "{{A1-course.ci}}."
    )
    assert len(resample_unit_problems(swapped, frame)) == 2
    # A method that says "over the courses of each test set" resamples courses, not "the".
    from logos_writing.paper import UNIT_OF

    assert UNIT_OF.search("Bootstrap over the courses of each test set, 2,000 resamples")[1] == (
        "courses"
    )
    assert UNIT_OF.search("Paired bootstrap over test students, 10,000 resamples")[1] == "students"


def test_the_point_said_again_where_the_story_says_it_is_no_repeat_and_is_never_dropped():
    point = (
        "First-semester results added predictive value to enrolment-only gradient boosting "
        "for the tutoring team's early warning list."
    )
    paper = _sections_paper(introduction=point, conclusion=f"{point} The deferred tests remain.")
    frame = _frame()
    assert repeats_of(paper, "conclusion", frame)
    stated = paper.model_copy(deep=True)
    stated.sections[1].paragraphs[0].sentences[0].statements = ["C1"]
    assert repeats_of(stated, "conclusion", frame) == []
    assert droppable(stated, "conclusion-1.s1", frame) == (
        "it states the point where the story says it again"
    )
    assert droppable(paper, "conclusion-1.s1", frame) is None


def test_the_authors_placeholder_is_never_checked_as_a_claim_whoever_copied_it():
    frame = _frame()
    held = frame.placeholder("discussion")
    assert held and frame.trusted(Sentence(text=held, role="placeholder", origin="model"))
    assert not frame.trusted(Sentence(text=held, role="topic", origin="model"))


def test_the_abstract_is_written_with_its_exploratory_result_after_the_planned_ones():
    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    front = Front(
        title="First-semester results and early warning of dropout",
        abstract="An exploratory count found {{A5}} sat no evaluation. The gain was {{A1}}; H1 "
        "was {{H1.verdict}}.",
        keywords=["dropout", "recall", "early warning"],
    )
    assert "abstract: an exploratory result comes after every planned result" in front_problems(
        front, frame
    )


def test_without_a_gap_the_abstract_states_the_question_the_study_asks_early():
    frame = _frame()
    frame.statements["Q1"] = Statement(
        statement_id="Q1",
        type="question",
        status="approved",
        text="At the end of a student's first semester, how well can dropout be predicted, and "
        "does the first semester's record add to what is known at enrolment?",
    )
    frame.key_terms = ["first-semester results"]

    def front(abstract: str) -> Front:
        return Front(
            title="First-semester results and dropout", abstract=abstract, keywords=["a"] * 3
        )

    asks = "states the problem"
    result = front("Adding first-semester results improved recall in the evaluated splits.")
    assert any(asks in p for p in abstract_gap_problems(result, frame))
    # The abstract may open on its context and come to the question after it.
    context = front(
        "Universities rank first-year students by first-semester results to plan outreach. "
        "Whether first-semester results improve dropout prediction beyond enrolment information "
        "at the end of the first semester is unclear."
    )
    assert abstract_gap_problems(context, frame) == []
    assert key_term_front_problems(context, frame) == []
    # The key term in the first sentence stays a hard rule; the question is a soft one.
    late = front("Outreach is planned each January. Recall was measured.")
    assert any("first sentence carries" in p for p in key_term_front_problems(late, frame))
    assert not any(asks in p for p in key_term_front_problems(result, frame))


def test_a_claim_said_twice_within_one_section_is_a_repeat_like_any_other():
    first = (
        "The results suggest no clear indication that the gain was larger below the median or "
        "that GB-E had higher recall than LR-E on the same inputs."
    )
    again = (
        "They also suggest no clear indication that GB-E had higher recall than LR-E on the "
        "same inputs."
    )
    paper = _sections_paper(discussion=f"{first} {again}")
    for s in paper.sections[0].paragraphs[0].sentences:
        s.statements = ["C1"]
    assert repeats_of(paper, "discussion", _frame())
    reasons = ["says again what discussion-1.s1 said: keep only what is new here"]
    assert droppable(paper, "discussion-1.s2", _frame(), reasons) is None


def test_an_evidence_sentence_shows_its_evidence_or_is_a_reason():
    results = OutlineSection(
        section_id="results", purpose="p", moves=["hypotheses"], statements=["F1"]
    )

    def plan(*sentences: SentencePlan) -> SectionContracts:
        return SectionContracts(
            paragraphs=[
                ParagraphContract(
                    paragraph_id="results-1",
                    job="j",
                    moves=["hypotheses"],
                    sentences=list(sentences),
                )
            ]
        )

    bare = plan(SentencePlan(role="topic", statements=["F1"]), SentencePlan(role="evidence"))
    told = contract_problems(bare, results, _frame(), [])
    assert any("results-1.s2: an evidence sentence shows its evidence" in p for p in told)
    shown = plan(
        SentencePlan(role="topic", statements=["F1"]), SentencePlan(role="evidence", keys=["A1"])
    )
    assert not any(
        "evidence sentence" in p for p in contract_problems(shown, results, _frame(), [])
    )


def test_a_claim_comes_after_the_reasons_it_is_drawn_from():
    frame = _frame()
    frame.statements["C1"] = frame.statements["C1"].model_copy(update={"links_from": ["F1"]})
    early = Paper(
        title="t",
        abstract="a",
        keywords=["k"],
        sections=[
            WrittenSection(
                section_id="discussion",
                heading="Discussion",
                paragraphs=[
                    DraftParagraph(
                        paragraph_id="discussion-1",
                        sentences=[
                            Sentence(text="Context.", role="topic"),
                            Sentence(text="So the record improves the list.", statements=["C1"]),
                            Sentence(text="GB-ES1 gained recall.", statements=["F1"]),
                        ],
                    )
                ],
            )
        ],
    )
    [issue] = subreason_issues(early, frame)
    assert issue.sentence_id == "discussion-1.s2" and issue.pass_no == craft.REVERSE_OUTLINE
    assert "C1 is drawn from F1" in issue.why
    # The paragraph that states its point first is point-first, not a skipped reason.
    first = early.model_copy(deep=True)
    first.sections[0].paragraphs[0].sentences.pop(0)
    assert subreason_issues(first, frame) == []


def test_success_words_are_for_supported_confirmatory_results_only():
    assert craft.positive_wording_allowed(supported=True, exploratory=False)
    assert not craft.positive_wording_allowed(supported=True, exploratory=True)
    assert not craft.positive_wording_allowed(supported=False, exploratory=False)
    assert any("promising" in p for p in craft.hard_problems("A promising gain.", supported=False))


def test_a_conceded_objection_is_granted_and_an_unsourced_warrant_is_an_assumption():
    frame = _frame()
    frame.ack_levels = {"ACK-C1.scope": 5, "ACK-C1.alt": 2}
    frame.assumed = {"W-C1"}
    frame.sex_term = "gender"
    waved = Sentence(
        text="Although the splits shared courses, the gain held.", statements=["ACK-C1.scope"]
    )
    assert any("granted plainly" in p for p in argued_problems(waved, frame))
    answered = Sentence(
        text="Although the splits shared courses, the gain held.", statements=["ACK-C1.alt"]
    )
    assert argued_problems(answered, frame) == []
    fact = Sentence(text="Recall among flagged students measures the list.", statements=["W-C1"])
    assert any("own assumption" in p for p in argued_problems(fact, frame))
    assumed = Sentence(
        text="We assume that recall among flagged students measures the list.", statements=["W-C1"]
    )
    assert argued_problems(assumed, frame) == []
    sex = Sentence(text="Calibration was compared by sex.")
    assert any("“gender”" in p for p in argued_problems(sex, frame))


def test_therefore_stands_only_where_a_conclusion_follows_from_what_the_paragraph_said():
    frame = _frame()
    frame.statements["C1"] = frame.statements["C1"].model_copy(update={"links_from": ["F1"]})
    drawn = Sentence(text="Therefore, the record improves the list.", statements=["C1"])
    assert inference_problems(drawn, {"F1"}, frame) == []
    assert inference_problems(drawn, set(), frame)
    rerun = Sentence(text="We therefore repeated those runs as planned.")
    assert any("draws a conclusion" in p for p in inference_problems(rerun, {"F1"}, frame))
    assert (
        inference_problems(
            Sentence(text="The splits were stratified so that each held dropouts."), set(), frame
        )
        == []
    )
    # The premise as the clause before the word, in the same sentence.
    held = Sentence(text="The gain held when groups were resampled, so it does not rest on a few.")
    assert inference_problems(held, set(), frame) == []
    # A qualification draws the claim's bound from the limit an earlier sentence states.
    frame.statements["LIM-X"] = Statement(
        statement_id="LIM-X", type="limitation", status="supported", text="The splits are random."
    )
    bound = Sentence(text="The gain is therefore a within-period estimate.", role="qualification")
    assert inference_problems(bound, {"LIM-X"}, frame) == []
    assert inference_problems(bound, set(), frame)


def _reasoned_discussion() -> Paper:
    def para(pid: str, told: list[tuple[str, str]]) -> DraftParagraph:
        return DraftParagraph(
            paragraph_id=pid,
            sentences=[Sentence(text=t, statements=[x]) for x, t in told],
        )

    return Paper(
        title="T",
        abstract="A.",
        keywords=[],
        sections=[
            WrittenSection(
                section_id="results",
                heading="Results",
                paragraphs=[para("results-1", [("F1", "Recall rose with the semester record.")])],
            ),
            WrittenSection(
                section_id="discussion",
                heading="Discussion",
                paragraphs=[
                    para("discussion-1", [("C1", "The semester record helps advisers.")]),
                    para(
                        "discussion-2",
                        [
                            ("W-C1", "A gain within the splits supports a gain there."),
                            ("F1", "Recall rose once the semester record was added."),
                            ("C1", "So the semester record helps advisers in these splits."),
                        ],
                    ),
                ],
            ),
        ],
    )


def test_a_revision_pass_never_drops_a_sentence_the_section_s_frame_needs(monkeypatch):
    from logos_writing.blueprint import Skeleton, Slot
    from logos_writing.steps import journal_fit as jf

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    frame.statements["W-C1"] = Statement(statement_id="W-C1", type="warrant", status="supported")
    slot = Slot("reason H1", ["answer"], ["W-C1", "F1"], together=True, opens="W-C1", closes="C1")
    skeletons = [Skeleton("discussion", [Slot("answer", ["answer"], ["C1"]), slot])]
    faults = paper_faults(frame, tree=None, define=[], skeletons=skeletons, exhibits=[], core={})
    paper = _reasoned_discussion()
    assert droppable(paper, "discussion-2.s2", frame) is None
    drop = jf.EditsOut(edits=[jf.Edit(sentence_id="discussion-2.s2", text="")])
    monkeypatch.setattr(jf, "ask", lambda *a, **k: (drop, []))
    monkeypatch.setattr(jf, "stage_event", lambda *a, **k: None)
    issue = craft.Issue("discussion-2.s2", craft.CONSISTENCY, "says again what results-1.s1 said")
    kept, edits, _ = jf.revise_pass(None, craft.CONSISTENCY, paper, frame, [issue], faults)
    assert kept == paper
    why = edits[0]["reverted_because"]
    assert why.startswith("the change broke what the paper kept: discussion")
    loose, _, _ = jf.revise_pass(None, craft.CONSISTENCY, paper, frame, [issue])
    assert len(loose.paragraph("discussion-2").sentences) == 2


def test_a_fault_is_counted_by_paragraph_so_renumbered_sentences_add_none():
    from logos_writing.edits import SENTENCE_NO

    assert SENTENCE_NO.sub("", "limitations-3.s5: {{A1-course.ci}} is reported") == (
        "limitations-3: {{A1-course.ci}} is reported"
    )
    assert SENTENCE_NO.sub("", "discussion-12.s10: x") == "discussion-12: x"


def test_a_predictive_study_s_title_says_a_prediction_model_is_studied():
    from logos_writing.paper import model_title_problems

    frame = _frame()
    assert frame.evidence.pkg.protocol.specification.claim_kind == "predictive"
    assert model_title_problems(
        "First-Semester Results Increase Recall at 20% Flagged in a Portuguese Polytechnic", frame
    ) == ["title: say that a prediction model is studied (a prediction, a risk or a model)"]
    assert model_title_problems("First-Semester Results and Dropout Prediction", frame) == []


def test_a_figure_planned_as_a_citation_is_told_to_go_in_the_keys():
    frame = _frame()
    frame.labels = {"fig:fig1"}
    results = OutlineSection(
        section_id="results", purpose="p", moves=["overview"], statements=[], exhibits=["fig:fig1"]
    )
    plan = SectionContracts(
        paragraphs=[
            ParagraphContract(
                paragraph_id="results-1",
                job="Describe it.",
                moves=["overview"],
                sentences=[SentencePlan(role="evidence", cites=["fig:fig1"])],
            )
        ]
    )
    problems = contract_problems(plan, results, frame, [])
    assert any("are figures or tables, not sources" in p for p in problems)
    assert not any("are not verified sources" in p for p in problems)
    assert "no paragraph names fig:fig1: put fig:fig1 in the keys of the sentence" in " ".join(
        problems
    )


def test_a_sentence_planned_with_more_sources_than_one_bracket_prints_is_scored():
    from logos_writing.paper import crowded_cite_problems

    keys = ["martins2023", "andikaputra2025", "feng2026", "elmasry2026", "kaufman2012"]
    # v89 planned all the reviewed studies on one sentence, three times: the writer cites as
    # planned, so the plan is where the bracket over the journal's limit is caught.
    found = crowded_cite_problems([("introduction-2.s1", keys)], 4)
    assert found and found[0].startswith("introduction-2.s1: cites 5 sources")
    assert crowded_cite_problems([("introduction-2.s1", keys[:4])], 4) == []


def test_a_point_planned_after_its_values_is_told_which_statement_opens_the_paragraph():
    paragraph = ParagraphContract(
        paragraph_id="results-2",
        job="Report the checks.",
        moves=["exploratory"],
        sentences=[
            SentencePlan(role="topic", keys=["A1-course"]),
            SentencePlan(role="evidence", statements=["C1"], keys=["SA"]),
        ],
    )
    opener = _paragraph("results-1", ["overview"], ["F1"])
    problems = arc_problems("results", [opener, paragraph], _frame())
    assert any("give the first sentence C1" in p for p in problems), problems


def test_a_read_back_rewrite_that_prints_a_result_in_the_introduction_is_sent_back(monkeypatch):
    from logos_writing.steps import readback as rb

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    paper = _sections_paper(introduction="We tested the gain.", results="The gain was {{A1}}.")
    para = paper.paragraph("introduction-1")
    seen = {}

    def fake_ask(*a, check, **k):
        out = rb.Rewritten(
            paragraph=para.model_copy(
                update={"sentences": [Sentence(text="We tested the gain, which was {{A1}}.")]}
            )
        )
        seen["problems"] = check(out, True)
        return out, seen["problems"]

    monkeypatch.setattr(rb, "ask", fake_ask)
    monkeypatch.setattr(rb, "case_of", lambda ctx: None)
    monkeypatch.setattr(rb, "brief", lambda *a: {})
    rb.rewrite(None, para, None, ["a problem"], frame, "readback-introduction-1", paper=paper)
    assert any("names what was found" in p for p in seen["problems"]), seen


def test_the_read_back_reads_again_only_the_sections_changed_since_it_was_read_ahead(monkeypatch):
    """The body is read back while the title gets its last look; the read-back's own step then
    reads again only what a later step changed, and keeps what the reading left open."""
    from logos_writing.steps import readback as rb

    frame = _frame()
    paper = _sections_paper(introduction="We tested the gain.", discussion="The gain may hold.")
    asked = []

    def fake_ask(ctx, name, *, task, check, **k):
        asked.append(name)
        sid = f"{task['read_section']}-1.s1"
        claim = rb.ReadClaim(
            sentence_id=sid, claim=name, strength="none", scope="same", match="record"
        )
        return rb.ReadbackOut(claims=[claim]), [f"{task['read_section']} left open"]

    monkeypatch.setattr(rb, "ask", fake_ask)
    monkeypatch.setattr(rb, "side_by_side", lambda ctx, jobs: [job() for job in jobs])
    monkeypatch.setattr(rb, "qualifiers_of", lambda ctx, frame: {})
    claims, left = rb.read_claims(None, frame, paper)
    assert asked == ["readback-introduction", "readback-discussion"]
    ahead = {
        "said": rb.said_in(paper),
        "claims": [c.model_dump(mode="json") for c in claims],
        "left": left,
    }
    asked.clear()
    again, still = rb.read_claims(None, frame, paper, "later", ahead)
    assert asked == [] and again == claims and still == left
    # one section said another way since: that section is read, the other's reading stands
    changed = _sections_paper(introduction="We tested the gain.", discussion="The gain holds.")
    again, still = rb.read_claims(None, frame, changed, "later", ahead)
    assert asked == ["later-discussion"]
    assert {c.claim for c in again} == {"readback-introduction", "later-discussion"}
    # what the reading left open is kept with the section it was left open on
    assert still == ["introduction: introduction left open", "discussion: discussion left open"]


def test_a_long_section_is_read_back_in_parts_at_once(monkeypatch):
    """COIL's Results took 48 seconds to read back in one answer, twice every other section."""
    from logos_writing.steps import readback as rb

    def section(sid, paragraphs, sentences):
        return WrittenSection(
            section_id=sid,
            heading=sid.title(),
            paragraphs=[
                DraftParagraph(
                    paragraph_id=f"{sid}-{n}",
                    sentences=[Sentence(text=f"Said {sid} {n} {k}.") for k in range(sentences)],
                )
                for n in range(1, paragraphs + 1)
            ],
        )

    paper = Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[section("results", 6, 4), section("discussion", 2, 4)],
    )
    asked = []

    def fake_ask(ctx, name, *, task, check, **k):
        asked.append((name, task["read_section"], task.get("read_paragraphs")))
        pids = task.get("read_paragraphs") or ["discussion-1", "discussion-2"]
        claims = [
            rb.ReadClaim(
                sentence_id=f"{pid}.s1", claim=name, strength="none", scope="same", match="record"
            )
            for pid in reversed(pids)
        ]
        # a sentence of another part is not this reader's
        other = claims[0].model_copy(update={"sentence_id": "results-9.s1"})
        assert check(rb.ReadbackOut(claims=claims), True) == []
        assert check(rb.ReadbackOut(claims=[other]), True)
        return rb.ReadbackOut(claims=claims), []

    monkeypatch.setattr(rb, "ask", fake_ask)
    monkeypatch.setattr(rb, "side_by_side", lambda ctx, jobs: [job() for job in jobs])
    monkeypatch.setattr(rb, "qualifiers_of", lambda ctx, frame: {})
    claims, left = rb.read_claims(None, _frame(), paper)
    assert left == []
    # the long section in parts that hold each paragraph once, the short one whole
    assert [name for name, _, _ in asked] == [
        "readback-results-1",
        "readback-results-2",
        "readback-results-3",
        "readback-discussion",
    ]
    assert sorted(pid for _, sid, pids in asked if sid == "results" for pid in pids) == [
        f"results-{n}" for n in range(1, 7)
    ]
    assert asked[-1][2] is None
    # the claims come in the paper's order, whoever read them
    place = [sid for sid, _ in paper.sentences()]
    assert [c.sentence_id for c in claims] == sorted(
        (c.sentence_id for c in claims), key=place.index
    )


def test_an_exploratory_value_is_marked_exploratory_where_its_paragraph_first_prints_it():
    from logos_writing.paper import exploratory_label_problems

    frame = _frame()

    def para(*texts: str) -> DraftParagraph:
        return DraftParagraph(paragraph_id="results-6", sentences=[Sentence(text=t) for t in texts])

    told = exploratory_label_problems(para("Adding the columns changed recall by {{SA}}."), frame)
    assert told and "exploratory analysis" in told[0]
    marked = para("In an exploratory analysis, adding the columns changed recall by {{SA}}.")
    assert exploratory_label_problems(marked, frame) == []
    assert exploratory_label_problems(para("The gain was {{A1}}."), frame) == []


def test_a_gap_is_open_among_the_studies_the_paper_read_and_says_how_many():
    from logos_writing.paper import scoped_gap

    assert scoped_gap("No study tested first-semester records.", 5) == (
        "No study tested first-semester records, among the five studies reviewed."
    )
    assert scoped_gap("No study tested it.", 1).endswith(", in the one study reviewed.")
    said = "No study tested it, among the five studies reviewed."
    assert scoped_gap(said, 5) == said and scoped_gap("No study tested it.", 0).endswith("it.")


def test_a_gap_says_its_scope_among_the_sources_once():
    from logos_writing.paper import gap_qualifier, scoped_gap

    # The qualifiers the debate gave gaps: the scope among the sources is code's to print.
    assert gap_qualifier("within the cited sources") == ""
    assert gap_qualifier("within the cited sources reviewed") == ""
    assert gap_qualifier("within the cited studies, for this exact setup") == "for this exact setup"
    assert gap_qualifier("within the cited sources and for the specified model") == (
        "for the specified model"
    )
    assert gap_qualifier("within the cited sources and the study's exact comparison") == (
        "within the study's exact comparison"
    )
    assert gap_qualifier("for this dataset's test") == "for this dataset's test"
    # A gap that still says it in its own words says it once.
    assert scoped_gap("Within the cited sources, it is not known whether X improves Y.", 6) == (
        "It is not known whether X improves Y, among the six studies reviewed."
    )
    assert scoped_gap("It is not known, within the reviewed studies, whether X helps.", 2) == (
        "It is not known whether X helps, among the two studies reviewed."
    )


def test_a_deferred_hypothesis_is_seeded_with_its_verdict_mark_said_once():
    from logos_writing.paper import hypothesis_label_problems, typed_verdict_problems
    from logos_writing.steps.axis import deferred_text

    ledger = _frame().ledger
    statement = "The gain of H1 holds when later cohorts test."
    for reason, said in (
        (
            "The data has no entry year",
            "The hypothesis that the gain of H1 holds when later cohorts test was "
            "{{H3.verdict}}: The data has no entry year",
        ),
        (
            "Deferred in the plan",
            "The hypothesis that the gain of H1 holds when later cohorts test was "
            "{{H3.verdict}} in the plan",
        ),
    ):
        assert deferred_text("H3", reason, statement) == said
        assert typed_verdict_problems(said, ledger) == []
        # The labels it names are the protocol's, which the Methods introduce.
        assert hypothesis_label_problems(said, {"H1", "H3"}) == []
    # An acronym that opens the statement keeps its case.
    assert deferred_text("H3", "", "GB-ES1 is calibrated.") == (
        "The hypothesis that GB-ES1 is calibrated was {{H3.verdict}}"
    )


def test_every_hypothesis_of_the_protocol_is_called_by_its_label_and_no_other_label_is():
    from logos_writing.paper import typed_numbers

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    # v118's Limitations named H3, H5 and H6 "the test of whether …" three times: the Methods
    # now introduce every hypothesis of the protocol, the deferred ones with why, so their
    # labels may stand anywhere.
    grouped = Sentence(
        text="H3, H5 and H6 were {{H3.verdict}}, so the gain is shown only within these splits.",
        role="topic",
        statements=["LIM-H3", "LIM-H5", "LIM-H6"],
    )
    assert not [p for p in frame.sentence_problems("limitations-5.s1", grouped) if "“H" in p]
    # A label the protocol does not hold names nothing the reader was told of.
    stray = grouped.model_copy(update={"text": "H7 was {{H3.verdict}}."})
    told = [p for p in frame.sentence_problems("limitations-5.s1", stray) if "“H7”" in p]
    assert told and "no hypothesis of the protocol" in told[0]
    # A longer name that holds a label is not one.
    named = grouped.model_copy(update={"text": "GB-H7 was not run, and H1 was {{H1.verdict}}."})
    assert not [p for p in frame.sentence_problems("discussion-1.s2", named) if "“H" in p]


def test_a_typed_verdict_names_the_hypotheses_whose_verdict_it_is():
    from logos_writing.paper import typed_verdict_problems

    ledger = _frame().ledger
    (told,) = typed_verdict_problems(
        "H1 requires a gain of at least 0.05; the secondary hypotheses were deferred.", ledger
    )
    assert "H3, H5 and H6" in told and "{{H3.verdict}}" in told and "H1" not in told
    # A wrong verdict said of a named hypothesis is that hypothesis's to print.
    assert typed_verdict_problems("H2 was supported.", ledger) == [
        "the verdict of H2 is printed by its mark {{H2.verdict}}, never typed"
    ]


def test_a_value_another_section_reports_is_shown_as_evidence_by_the_table_that_holds_it():
    from logos_writing.exhibits import shown
    from logos_writing.paper import recap_problems

    frame = _frame()
    frame.shown = shown(frame.evidence)
    (told,) = recap_problems("limitations-2.s2", "limitations", ["A1-course.ci"], set(), frame)
    assert "({{tab:main}} in its keys)" in told
    # Planned that way, the sentence shows its evidence and prints no value again.
    limitations = OutlineSection(
        section_id="limitations", purpose="Bound the claims.", moves=["threats"], statements=[]
    )
    plan = SectionContracts(
        paragraphs=[
            ParagraphContract(
                paragraph_id="limitations-1",
                job="Say how far the gain holds when courses are resampled.",
                moves=["threats"],
                sentences=[
                    SentencePlan(role="topic"),
                    SentencePlan(role="evidence", keys=["tab:main"]),
                ],
            )
        ]
    )
    problems = contract_problems(plan, limitations, frame, [])
    assert not [p for p in problems if "shows its evidence" in p or "another section" in p]


def test_a_gap_leaves_its_scope_among_the_sources_out_of_what_its_sentence_carries():
    from logos_writing.argument import Statement, ToulminCard
    from logos_writing.steps.evaluate import carried_qualifier as carried

    def card(q):
        return ToulminCard(
            claim_id="X", claim="X", data=[], warrant="w", qualifier="q", main_qualifier=q
        )

    gap = Statement(statement_id="GAP1", type="gap", status="established", text="Not known.")
    finding = Statement(statement_id="F1", type="finding", status="supported", text="It rose.")
    assert carried(gap, card("within the cited sources")) == ""
    assert carried(finding, card("within the cited sources")) == "within the cited sources"


def test_a_qualifier_names_the_claim_verb_it_carries():
    from logos_writing.paper import qualifier_problems

    for text, verb in (
        ("as a possible decision aid, not a demonstrated superior intervention", "demonstrated"),
        ("for human decision support, without established intervention benefit", "established"),
    ):
        assert any(f"“{verb}” is a claim verb" in p for p in qualifier_problems("IMP1.x", text))
    assert qualifier_problems("IMP1.x", "for human decision support") == []


# The sentences of three sources as run v79 had them, by span id.
V79_SPANS = {
    "andikaputra2025#abstract.8": {
        "source": "andikaputra2025",
        "text": "After incorporating first-semester features, performance improves (recall = "
        "0.792; F1score = 0.779).",
    },
    "feng2026#abstract.7": {
        "source": "feng2026",
        "text": "The receiver operating characteristic curve (ROC-AUC) values were 0.836, 0.917 "
        "and 0.935, respectively.",
    },
    "realinho2022#abstract.3": {
        "source": "realinho2022",
        "text": "The dataset described here results from the aggregation of information from "
        "different disjointed data sources and includes demographic, socioeconomic, "
        "macroeconomic, and academic data on enrollment and academic performance at the end of "
        "the first and second semesters.",
    },
}


def _grounding(kind, text, sources, spans, unreadable=()):
    from logos_writing.paper import source_statement_problems

    return source_statement_problems(kind, text, sources, spans, V79_SPANS, set(unreadable))


def test_a_gap_opens_on_what_the_studies_it_cites_found():
    # The gap of run v79: it cites studies that found what it calls unknown, and says none of it.
    v79 = (
        "It is not known whether adding first-semester academic records to enrolment information "
        "improves the share of dropouts found among the 20% of students flagged at greatest risk."
    )
    cited = ["andikaputra2025", "feng2026"]
    spans = ["andikaputra2025#abstract.8", "feng2026#abstract.7"]
    assert any(
        "without what the cited studies found" in p for p in _grounding("gap", v79, cited, spans)
    )
    grounded = (
        "Prior studies found that recall rose to 0.792 and ROC-AUC to 0.917 after "
        "first-semester features were added; it is not known whether they raise the share of "
        "dropouts found when only 20% of students can be flagged."
    )
    assert _grounding("gap", grounded, cited, spans) == []
    # A gap that cites only studies the run could not read lists them, with no finding.
    assert _grounding("gap", v79, ["kaufman2012"], [], unreadable=["kaufman2012"]) == []


def test_a_statement_rests_on_sentences_of_each_source_it_cites_and_of_no_other():
    text = "Prior studies found that performance improves after first-semester features are added"
    assert any(
        "rests on none of its sentences" in p
        for p in _grounding("background", text, ["andikaputra2025"], [])
    )
    assert any(
        "which it does not cite" in p
        for p in _grounding("background", text, [], ["andikaputra2025#abstract.8"])
    )
    assert any(
        "are not source sentences" in p
        for p in _grounding(
            "background", text, ["andikaputra2025"], ["andikaputra2025#abstract.99"]
        )
    )


def test_what_a_statement_says_of_a_source_keeps_its_numbers_names_and_strength():
    cited, spans = ["andikaputra2025"], ["andikaputra2025#abstract.8"]
    number = "Prior studies found that recall rose to 0.80 with first-semester features"
    assert any("0.80" in p for p in _grounding("background", number, cited, spans))
    firmer = "Prior studies showed that first-semester features improve dropout prediction"
    assert any("more firmly" in p for p in _grounding("background", firmer, cited, spans))
    # The background of run v79 that gave the study's own case as what the dataset paper says.
    case = (
        "Advisers at one Portuguese polytechnic contact about one fifth of first-year students "
        "each January."
    )
    named = _grounding("background", case, ["realinho2022"], ["realinho2022#abstract.3"])
    assert any("“Portuguese”" in p for p in named)


def test_a_fact_of_the_study_s_own_case_cites_nothing_and_a_report_of_prior_work_cites():
    case = "Advisers at one polytechnic contact about a fifth of first-year students each January."
    assert _grounding("background", case, [], []) == []
    # The background of run v80 that names this paper's own study.
    own = (
        "The study uses open data before adoption to compare models for advisers at one "
        "Portuguese polytechnic, who contact about a fifth of first-year students each January."
    )
    assert _grounding("background", own, [], []) == []
    prior = "Studies of dropout report that the first semester matters."
    assert any("without its sources" in p for p in _grounding("background", prior, [], []))
    other = "The study by Kemper et al. used first-semester grades."
    assert any("without its sources" in p for p in _grounding("background", other, [], []))


def test_a_card_paper_is_cited_for_the_sentences_of_its_own_the_card_rests_on():
    from logos_writing.paper import source_spans
    from logos_writing.sources import Source

    card = Source(
        key="kemper2020",
        citation="x",
        note="",
        status="verified",
        abstract="A. B.",
        quotes=["Predictions from the first semester alone were less accurate."],
    )
    plain = Source(key="feng2026", citation="y", note="", status="verified", abstract="One. Two.")
    shut = Source(key="q", citation="z", note="", status="quarantined", abstract="Never.")
    ids = [x["span_id"] for x in source_spans([card, plain, shut])]
    assert ids == ["kemper2020#states.1", "feng2026#abstract.1", "feng2026#abstract.2"]


def test_an_approved_gap_keeps_what_the_cited_studies_found():
    from logos_writing.steps.evaluate import Approved, approval_problems

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    gap = Statement(
        statement_id="GAP1",
        type="gap",
        status="established",
        text="Prior studies found that first-semester features improved dropout recall; it is "
        "not known whether they raise recall when only a fifth of students can be flagged.",
    )
    dropped = Approved(
        statement_id="GAP1",
        approved_text="It is not known whether first-semester features raise recall when only a "
        "fifth of students can be flagged.",
    )
    kept = Approved(
        statement_id="GAP1",
        approved_text="Prior studies found that first-semester features improved dropout recall; "
        "it is not known whether they raise recall when only a fifth of students can be flagged.",
    )
    assert any(
        "keep what the cited studies found" in p
        for p in approval_problems(dropped, gap, "indicate", "", frame)
    )
    assert not any(
        "keep what the cited studies found" in p
        for p in approval_problems(kept, gap, "indicate", "", frame)
    )


def test_a_planned_sentence_that_cites_rests_on_sentences_of_its_sources():
    from logos_writing.paper import SentencePlan, cited_span_problems
    from logos_writing.sources import Source

    frame = _frame()
    frame.sources = [
        Source(
            key="feng2026",
            citation="x",
            note="",
            status="verified",
            abstract="Model E included all enrolment variables. ROC-AUC rose to 0.917.",
        )
    ]
    bare = SentencePlan(role="evidence", cites=["feng2026"])
    assert any("rests on none of its sentences" in p for p in cited_span_problems(bare, frame))
    named = SentencePlan(role="evidence", cites=["feng2026"], spans=["feng2026#abstract.2"])
    assert cited_span_problems(named, frame) == []
    frame.statements["BG9"] = Statement(
        statement_id="BG9",
        type="background",
        status="established",
        text="x",
        sources=["feng2026"],
        spans=["feng2026#abstract.1"],
    )
    carried = SentencePlan(role="topic", statements=["BG9"], cites=["feng2026"])
    assert cited_span_problems(carried, frame) == []
    stray = SentencePlan(role="evidence", cites=[], spans=["feng2026#abstract.1"])
    assert any("which it does not cite" in p for p in cited_span_problems(stray, frame))
    # v141: a sentence that said a background resting on three studies cited three others beside
    # them, one for the opposite of what it reports. A source the statement does not rest on is
    # not cited where the statement is said.
    frame.sources.append(
        Source(key="wiji2026", citation="y", note="", status="verified", abstract="Bands help.")
    )
    beside = SentencePlan(
        role="qualification",
        statements=["BG9"],
        cites=["feng2026", "wiji2026"],
        spans=["wiji2026#abstract.1"],
    )
    (told,) = cited_span_problems(beside, frame)
    assert "it says BG9, which rests on feng2026, and cites wiji2026 beside them" in told
    # A sentence that carries no statement of prior work cites on its own spans, as before.
    own = SentencePlan(role="evidence", cites=["wiji2026"], spans=["wiji2026#abstract.1"])
    assert cited_span_problems(own, frame) == []


def test_a_source_sentence_is_the_evidence_of_one_sentence_of_a_section():
    from logos_writing.paper import contract_said_once_problems

    frame = _frame()
    frame.statements["BG9"] = Statement(
        statement_id="BG9",
        type="background",
        status="established",
        text="x",
        sources=["martins2023"],
        spans=["martins2023#states.1", "martins2023#states.3"],
    )

    def plans(*later: SentencePlan) -> list[ParagraphContract]:
        return [
            ParagraphContract(
                paragraph_id="introduction-1",
                job="x",
                moves=[],
                sentences=[
                    SentencePlan(role="evidence", statements=["BG9"], cites=["martins2023"])
                ],
            ),
            ParagraphContract(paragraph_id="introduction-2", job="x", moves=[], sentences=later),
        ]

    # Run v80: the background and a later sentence both reported the best moment Martins found.
    again = SentencePlan(
        role="evidence",
        cites=["martins2023"],
        spans=["martins2023#states.1", "martins2023#states.2"],
    )
    told = contract_said_once_problems("introduction", plans(again), frame)
    assert any("introduction-2.s1 reports martins2023#states.1" in p for p in told)
    other = SentencePlan(role="evidence", cites=["martins2023"], spans=["martins2023#states.2"])
    assert contract_said_once_problems("introduction", plans(other), frame) == []
    # A topic or a gap that names it again to turn from it is not a second report of it.
    turn = SentencePlan(role="topic", cites=["martins2023"], spans=["martins2023#states.1"])
    assert contract_said_once_problems("introduction", plans(turn), frame) == []


def test_an_obligation_whose_values_a_table_prints_is_met_by_naming_them():
    from logos_writing.paper import met, obligation_brief, printable

    frame = _frame()
    # Run v81: the deviation's rerun values are in code's table, and the Limitations was told to
    # use one of their keys, which it may not print there.
    frame.shown = {"tab:deviations": ["D1.A1", "D1.A2", "D1.A3"]}
    deviation = frame.obligations["deviation-D1"]
    told = obligation_brief(deviation, frame)
    assert told["requires"] == [] and told["named_only"] == deviation.requires
    assert met(
        deviation,
        "The rerun as planned left every verdict unchanged.",
        frame.ledger,
        frame.code_printed,
    )
    assert not printable("limitations", ["LIM-D1"], ["deviation-D1"], frame) & {"D1.A1"}
    report = obligation_brief(frame.obligations["report-H1"], frame)
    assert report["requires"] == frame.obligations["report-H1"].requires
    assert report["named_only"] == []


def test_what_the_record_asks_a_section_to_print_no_check_refuses():
    """COIL run fef1934e: the record asked the Limitations to print one of three scores, which
    its outline carried and its sentence's statement did not; the check of the whole paper,
    reading the statements alone, refused each of them, 27 answers running."""
    from logos_writing.evidence import Obligation
    from logos_writing.paper import printable, said_once_problems, values_to_print

    frame = _frame()
    asked = Obligation(
        obligation_id="flag-L1",
        kind="flag",
        section="limitations",
        what="the gap to the constant",
        requires=[["A2"]],
    )
    said = [("limitations-1.s1", Sentence(text="The gap was {{A2}}.", role="evidence"))]
    assert any("another section" in p for p in said_once_problems("limitations", said, frame))
    frame.evidence.obligations.append(asked)
    assert values_to_print("limitations", frame)[-1]["print_one_of_each"] == [["{{A2}}"]]
    assert "A2" in printable("limitations", [], [], frame)
    assert said_once_problems("limitations", said, frame) == []
    # Only there, and not where a table code writes prints it.
    assert "A2" not in printable("discussion", [], [], frame)
    frame.shown = {"tab:main": ["A2"]}
    assert "A2" not in printable("limitations", [], [], frame)


def test_the_abstract_is_not_asked_to_open_on_the_measure_another_rule_forbids():
    frame = _frame()
    measure = frame.evidence.pkg.protocol.specification.metrics[0].name
    frame.key_terms = [measure, "early warning"]
    front = Front(title=measure, abstract="Nobody knows this.", keywords=["a", "b", "c"])
    told = [p for p in key_term_front_problems(front, frame) if "first sentence" in p]
    assert len(told) == 1
    assert told[0].startswith(
        "abstract: the first sentence carries at least one key term (early warning)"
    )
    # Named as the problem's own subject, not hung on the sentence to satisfy the rule.
    assert "not in a clause added to hold it" in told[0]


def test_a_written_paragraph_keeps_two_sentences_unless_its_plan_declares_one():
    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    planned = _arc("results-2", ("topic", []), ("evidence", []), ("qualification", []))
    cut = DraftParagraph(
        paragraph_id="results-2", sentences=[Sentence(text="Recall rose.", origin="model")]
    )
    assert any(
        "one sentence does not develop" in p for p in paragraph_problems(cut, planned, frame)
    )
    single = _arc("results-2", ("transition", []))
    assert not any(
        "one sentence does not develop" in p for p in paragraph_problems(cut, single, frame)
    )


def test_a_comparison_named_in_words_keeps_no_direction_its_interval_does_not_show():
    from logos_writing.paper import carried_direction_problems

    frame = _frame()
    st = Statement(statement_id="R-A2", type="note", status="supported", keys=["A2"])
    said = "Recall remained positive in the course-level check of the subgroup comparison."
    assert carried_direction_problems(said, [st], frame.ledger)
    told = "The gain was positive for one check and showed no clear difference for the subgroups."
    assert carried_direction_problems(told, [st], frame.ledger) == []
    # Printed, the estimate is held by the rule on the clause that prints it.
    assert carried_direction_problems("It remained positive at {{A2}}.", [st], frame.ledger) == []


def test_a_comparative_without_than_gives_a_direction_too():
    """I05 v3: "ROC AUC was lower with balanced class weights" of an interval holding 0."""
    from logos_writing.paper import carried_direction_problems, direction_problems

    frame = _frame()
    st = Statement(statement_id="R-A2", type="note", status="supported", keys=["A2"])
    assert carried_direction_problems("Recall was lower with weights.", [st], frame.ledger)
    printed = "Recall was lower on the test rows, {{A2}} (95% interval {{A2.ci}})."
    assert direction_problems(printed, frame.ledger)
    plain = "Recall showed no clear difference, {{A2}} (95% interval {{A2.ci}})."
    assert direction_problems(plain, frame.ledger) == []


def test_a_pointer_in_a_sentence_without_values_shows_what_the_sentence_says():
    from logos_writing.tokens import carried_pointer_problems

    shown = {"tab:main": {"A1", "A1.ci", "A3"}}
    assert carried_pointer_problems("The reruns are reported ({{tab:main}}).", [["D1.A1"]], shown)
    assert not carried_pointer_problems("The gain is reported ({{tab:main}}).", [["A1"]], shown)


def test_a_warrant_is_a_general_principle_not_the_study_said_again():
    from logos_writing.steps.toulmin import warrant_problems

    frame = _frame()
    circular = "A positive gain with an interval above zero and a supported H1 verdict supports it."
    assert "(H1)" in warrant_problems("C1", circular, frame)[0]
    general = (
        "When a model ranks more of the students who later drop out among those it flags, its "
        "list serves outreach better."
    )
    assert warrant_problems("C1", general, frame) == []


def test_a_planned_result_is_reported_in_codes_core_sentence_and_printed_once():
    from logos_writing.paper import with_core

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    contract = ParagraphContract(
        paragraph_id="results-2",
        job="j",
        moves=["hypotheses"],
        sentences=[
            SentencePlan(role="topic", statements=["F1"]),
            SentencePlan(role="evidence", keys=["A1", "A1.ci", "H1.verdict"], statements=["F1"]),
            SentencePlan(role="summary", statements=["F1"]),
        ],
    )
    core = frame.core_of(contract.sentences[1])
    assert core == (
        "The mean gain in recall at 20% flagged of GB-ES1 over GB-E was {{A1}} (95% interval "
        "{{A1.ci}}); H1 was {{H1.verdict}}; the whole interval lies beyond the smallest effect "
        "of interest, 0.05."
    )
    written = DraftParagraph(
        paragraph_id="results-2",
        sentences=[
            Sentence(text="First-semester records raised recall.", role="topic"),
            Sentence(text="The gain was {{A1}} (95% CI {{A1.ci}}).", role="evidence"),
            Sentence(text="The gain of {{A1}} holds.", role="summary"),
        ],
    )
    para = with_core(written, contract, frame)
    assert para.sentences[1].text == core and frame.trusted(para.sentences[1])
    problems = paragraph_problems(written, contract, frame)
    # The writer's "CI" left with the sentence code replaced; the value printed again did not.
    assert not any("CI" in p for p in problems)
    from logos_writing.paper import said_once_problems

    again = said_once_problems(
        "results", [(f"results-2.s{n}", s) for n, s in enumerate(para.sentences, 1)], frame
    )
    assert any("results-2.s3" in p and "printed already" in p for p in again)


def test_an_interval_is_called_by_the_papers_one_label():
    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    assert any(
        "95% interval" in p
        for p in frame.text_problems("x", "The gain was {{A1}} (95% CI {{A1.ci}}).")
    )
    assert not any("95% interval" in p for p in frame.text_problems("x", "The {{A1.ci}} holds."))


def test_a_key_term_is_written_word_for_word():
    from logos_writing.paper import key_term_variant_problems

    frame = _frame()
    frame.key_terms = ["recall at 20% flagged", "first-semester results", "enrolment data"]
    # Run v88: three variants of the locked terms in one sentence.
    text = "Adding first-semester records to enrollment information raised the recall-at-20% gain."
    found = key_term_variant_problems("x", text, frame)
    assert len(found) == 3 and all("variant of the key term" in p for p in found)
    assert (
        key_term_variant_problems("x", "First-semester results added to enrolment data.", frame)
        == []
    )
    assert key_term_variant_problems("x", "The enrolment-data models ranked students.", frame) == []


def test_an_abbreviation_is_defined_before_the_reader_meets_it():
    from logos_writing.paper import abbreviation_problems
    from logos_writing.verbalize import code_sections

    frame = _frame()
    frame.core = {
        s.text
        for sec in code_sections(frame.evidence, [], {}).values()
        for p in sec.paragraphs
        for s in p.sentences
    }
    used = [("results-1.s1", Sentence(text="GB-ES1 reached an AUROC of {{A1}}."))]
    # Methods, which the reader has passed, defines AUROC and names GB-ES1.
    assert abbreviation_problems("results", used, frame) == []
    # The Introduction comes first: it defines what it uses.
    found = abbreviation_problems("introduction", used, frame)
    assert {p.split("“")[1].split("”")[0] for p in found} == {"GB-ES1", "AUROC"}
    defined = [
        (
            "introduction-1.s1",
            Sentence(text="Models are judged by the area under the curve (AUC) on held-out data."),
        )
    ]
    assert abbreviation_problems("introduction", defined, frame) == []
    # A long form that itself holds an undefined abbreviation is caught.
    roc = [("results-1.s1", Sentence(text="The area under the ROC curve (AUC) was higher."))]
    assert ["ROC" in p for p in abbreviation_problems("results", roc, frame)] == [True]
    # An F-score is named by its own name, never defined as an abbreviation.
    scores = [
        ("discussion-3.s5", Sentence(text="One study reported the macro-averaged F1 score.")),
        ("discussion-3.s6", Sentence(text="Another reported macro-F1 and weighted F1 by seed.")),
    ]
    assert abbreviation_problems("introduction", scores, frame) == []
    # The number of a supplementary table the paper itself gives is its label, not an
    # abbreviation (v138: "S7" was flagged in the sentence another rule asks to name the table);
    # a true abbreviation beside it, and a number no table of the paper has, are still held.
    exhibits = [("limitations-8.s4", Sentence(text="Supplementary Table S7 lists the limits."))]
    assert abbreviation_problems("introduction", exhibits, frame) == []
    other = [("limitations-8.s4", Sentence(text="Supplementary Table S9 lists the limits."))]
    assert ["S9" in p for p in abbreviation_problems("introduction", other, frame)] == [True]
    beside = [("limitations-8.s4", Sentence(text="Supplementary Table S7 gives the ECE values."))]
    assert ["ECE" in p for p in abbreviation_problems("introduction", beside, frame)] == [True]


def test_by_its_gap_the_section_cites_every_study_the_count_means():
    from logos_writing.paper import gap_cite_problems
    from logos_writing.sources import Source

    frame = _frame()
    frame.cards = True
    frame.sources = [
        Source(key=k, citation=k, note="", status="verified", card_id=f"card-{k}")
        for k in ("martins2023", "andikaputra2025", "feng2026")
    ] + [Source(key="kaufman2012", citation="k", note="", status="verified")]
    frame.statements["GAP1"] = Statement(statement_id="GAP1", type="gap", status="approved")
    # "Among the three studies reviewed" when the section has cited two of them by then: the
    # reader cannot tell which.
    two = {"martins2023", "andikaputra2025"}
    found = gap_cite_problems("introduction-3.s1", ["GAP1"], two, frame)
    assert found and "three studies" in found[0] and "feng2026" in found[0]
    # All three cited by the gap, in it or in the paragraph before (a study without a card need
    # not be): one bracket need not hold them all.
    every = {"martins2023", "andikaputra2025", "feng2026"}
    assert gap_cite_problems("introduction-3.s1", ["GAP1"], every, frame) == []
    # A sentence that carries no gap, or a run without cards, is not held to it.
    assert gap_cite_problems("introduction-3.s1", ["F1"], set(), frame) == []
    frame.cards = False
    assert gap_cite_problems("introduction-3.s1", ["GAP1"], set(), frame) == []


def test_a_gap_keeps_the_scope_it_was_approved_with():
    from logos_writing.paper import gap_scope_problems
    from logos_writing.sources import Source

    frame = _frame()
    frame.cards = True
    frame.sources = [
        Source(key=k, citation=k, note="", status="verified", card_id=f"card-{k}")
        for k in ("martins2023", "andikaputra2025", "feng2026")
    ]
    frame.statements["GAP1"] = Statement(statement_id="GAP1", type="gap", status="approved")

    def said(*texts):
        return [
            (f"introduction-3.s{i}", Sentence(text=t, statements=["GAP1"]))
            for i, t in enumerate(texts, 1)
        ]

    # v89's kept writing: the approved "among the six studies reviewed" left out.
    bare = said("Whether first-semester results improve recall remains untested [@martins2023].")
    found = gap_scope_problems(bare, frame)
    assert (
        found and "three studies reviewed" in found[0] and found[0].startswith("introduction-3.s1")
    )
    # Said in one of the sentences that carry the gap, in words or numerals, it holds.
    assert (
        gap_scope_problems(
            said(
                "Prior studies found X.",
                "Whether Y holds remains unknown among the three studies reviewed.",
            ),
            frame,
        )
        == []
    )
    assert gap_scope_problems(said("Y is untested among the 3 reviewed studies."), frame) == []
    # v113: three gaps in one paragraph, each made to say the scope again. The scope is said
    # once, in the first sentence that states a gap; the gaps after it go on in it.
    for x in ("GAP2", "GAP3"):
        frame.statements[x] = Statement(statement_id=x, type="gap", status="approved")
    gaps = [
        (
            "introduction-3.s1",
            Sentence(text="Among the three studies reviewed, X is unclear.", statements=["GAP1"]),
        ),
        ("introduction-3.s2", Sentence(text="Nor do they establish Y.", statements=["GAP2"])),
        ("introduction-3.s3", Sentence(text="Nor do they establish Z.", statements=["GAP3"])),
    ]
    assert gap_scope_problems(gaps, frame) == []
    # A gap stated before the scope is said, or in another paragraph, is not in it.
    found = gap_scope_problems([gaps[1], gaps[0]], frame)
    assert len(found) == 1 and found[0].startswith("introduction-3.s2: GAP2")
    moved = [gaps[0], ("introduction-4.s1", gaps[1][1])]
    assert gap_scope_problems(moved, frame)[0].startswith("introduction-4.s1: GAP2")
    # A sentence that carries no gap, or a run without cards, is not held to it.
    other = [("introduction-3.s1", Sentence(text="Recall rose.", statements=["F1"]))]
    assert gap_scope_problems(other, frame) == []
    frame.cards = False
    assert gap_scope_problems(bare, frame) == []


def test_a_results_paragraph_opens_on_what_it_found_not_on_what_was_asked():
    from logos_writing.paper import DraftParagraph, finding_first_problems

    frame = _frame()
    contract = _arc("results-3", ("topic", ["F1"]), ("evidence", []))
    # v88's opening: the finding's id on a sentence that says what the comparison asked.
    asked = DraftParagraph(
        paragraph_id="results-3",
        sentences=[
            Sentence(
                text="The admission-grade comparison assessed whether the gain differed below "
                "versus above the median.",
                role="topic",
                statements=["F1"],
            )
        ],
    )
    found = finding_first_problems(asked, contract, frame)
    assert found and "not what it found" in found[0] and "F1" in found[0]
    told = asked.model_copy(deep=True)
    told.sentences[0].text = "The gain did not differ clearly below and above the median."
    assert finding_first_problems(told, contract, frame) == []
    # v89's openings: a sentence that only sets the comparison up, or says what a check asked.
    for text in (
        "LR-E provided the baseline for comparing gradient boosting on enrollment data.",
        "The course-level bootstrap checked whether dependence among students within courses "
        "altered the planned comparisons.",
        # v91's: the hypothesis worded as a prediction.
        "First-semester results would improve Recall at 20% flagged over enrolment-only "
        "gradient boosting.",
        # v90's, with no article before what asked.
        "Course-level bootstrap checks assessed whether the student-level intervals were "
        "sensitive to students sharing courses.",
    ):
        told.sentences[0].text = text
        found = finding_first_problems(told, contract, frame)
        assert found and "F1" in found[0], text
    for text in (
        "For GB-ES1, the planned comparison indicated a gain in recall over GB-E.",
        "Recall at 20% flagged averaged {{mean-LR-E-recall_at_20}} for LR-E.",
        "In an exploratory sensitivity analysis, adding the undated columns changed mean recall.",
        "GB-ES1 improved recall over GB-E, as the planned comparison tested.",
    ):
        told.sentences[0].text = text
        assert finding_first_problems(told, contract, frame) == [], text
    # Outside the Results, or on a paragraph planned to open on no finding, it does not apply.
    note = _arc("results-3", ("topic", []), ("evidence", []))
    assert finding_first_problems(asked, note, frame) == []


def test_a_sentence_leaves_a_tables_values_to_the_table_and_never_makes_it_the_subject():
    from logos_writing.paper import DraftParagraph, table_subject_problems
    from logos_writing.tokens import table_count_problems

    shown = {"tab:main": {"m1", "m2", "m3", "m4", "A1", "A1.ci"}}
    # v88's results-1.s1: four means of Table 1 in one sentence.
    four = "Recall was {{m1}} for LR-E, {{m2}} for GB-E, {{m3}} and {{m4}} ({{tab:main}})."
    assert table_count_problems(four, shown)
    # An estimate with its interval, and the verdict that words it, is the claim's own.
    one = "GB-ES1 exceeded GB-E by {{A1}} {{A1.ci}}; H1 was {{H1.verdict}} ({{tab:main}})."
    assert table_count_problems(one, shown) == []
    frame = _frame()
    subject = DraftParagraph(
        paragraph_id="results-3",
        sentences=[Sentence(text="The table gives the comparison estimate (Table 2).")],
    )
    hypothesis = _arc("results-3", ("topic", []))
    hypothesis.moves = ["hypotheses"]
    assert table_subject_problems(subject, hypothesis, frame)
    overview = hypothesis.model_copy(update={"moves": ["overview"]})
    assert table_subject_problems(subject, overview, frame) == []


def test_each_keyword_is_a_phrase_the_paper_uses_and_none_is_the_title():
    from logos_writing.paper import keyword_problems

    frame = _frame()
    frame.terms = ["gradient boosting on enrolment data"]
    frame.key_terms = ["first-semester results"]
    body = ["We study student dropout from first-semester records.", "Prediction was early."]
    title = "Early warning of student dropout"
    ok = ["student dropout", "first-semester results", "gradient boosting on enrolment data"]
    assert keyword_problems(ok, title, body, frame) == []
    # v88's "student dropout prediction": its words never stand together in a sentence.
    found = keyword_problems(["student dropout prediction"], title, body, frame)
    assert found and "not a phrase the paper uses" in found[0]
    assert any("is the title" in p for p in keyword_problems([title], title, [title], frame))


def test_a_study_named_as_subject_is_given_its_year_and_reported_in_the_past():
    from logos_writing.paper import attribution_problems
    from logos_writing.sources import Source, short_authors

    def src(key, authors, year):
        return Source(key=key, citation=key, note="", status="verified", authors=authors, year=year)

    martins = src("martins2023", ["Martins, A.", "Brito, C.", "Dias, E."], 2023)
    feng = src("feng2026", ["Feng, Y."], 2026)
    # v88's Introduction: no year, so the bracket prints the names again, and the present tense.
    found = attribution_problems(
        "Martins et al. report that their best results came late.", [martins]
    )
    assert any("give the year" in p for p in found) and any("past tense" in p for p in found)
    assert any("past tense" in p for p in attribution_problems("Feng (2026) evaluates it.", [feng]))
    assert attribution_problems("Martins et al. (2023) reported a gain.", [martins]) == []
    assert attribution_problems("Early records predict dropout [@martins2023].", [martins]) == []
    # A free writer's "(Martins et al., 2023 [@martins2023])" prints the bracket inside itself.
    typed = attribution_problems(
        "Gradient boosting performed better (Martins et al., 2023 [@martins2023]).", [martins]
    )
    assert any("typed beside the mark" in p for p in typed)
    # "et al." from three authors; two are both named.
    pair = src("ab", ["Realinho, V.", "Machado, J."], 2022)
    assert (short_authors(martins), short_authors(pair)) == (
        "Martins et al.",
        "Realinho and Machado",
    )


def test_a_sentence_that_only_says_where_something_is_shown_says_nothing():
    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    # v88's results-3.s3, carrying F2 and saying none of it.
    found = frame.text_problems(
        "results-3.s3", "The comparison interval is reported ({{tab:main}})."
    )
    assert any("says only where something is shown" in p for p in found)
    said = frame.text_problems("results-3.s3", "The gain held in both halves ({{tab:main}}).")
    assert not any("says only where" in p for p in said)


def test_a_verdict_never_sits_beside_another_hypothesis_s_numbers():
    from logos_writing.paper import foreign_verdict_problems

    frame = _frame()
    tests = {a: j.hypothesis_id for j in frame.evidence.judgements for a in j.analysis_ids}
    h4 = tests["A3"]
    other = next(h for a, h in tests.items() if h != h4)
    # v91's Conclusion: the GB-E against LR-E values, and the admission-grade verdict beside them.
    text = (
        "The evidence does not clearly distinguish GB-E from LR-E, with an estimated difference of "
        f"{{{{A3}}}} (95% interval {{{{A3.ci}}}}); {other} and {h4} were {{{{{other}.verdict}}}}."
    )
    found = foreign_verdict_problems(text, frame)
    assert found and found[0].startswith(f"{other}:"), found
    # The other hypotheses in a clause of their own (run v82) are not read as decided by A3.
    apart = text.replace(
        f"; {other} and {h4} were", f"; {h4} was {{{{{h4}.verdict}}}}, while {other} was"
    )
    assert foreign_verdict_problems(apart, frame) == []
    # Its own verdict, or verdicts said with no values, are not held to it.
    own = (
        f"The difference was {{{{A3}}}} (95% interval {{{{A3.ci}}}}); {h4} was "
        f"{{{{{h4}.verdict}}}}."
    )
    assert foreign_verdict_problems(own, frame) == []
    words = (
        f"Neither comparison showed a clear difference; {other} and {h4} were "
        f"{{{{{other}.verdict}}}}."
    )
    assert foreign_verdict_problems(words, frame) == []


def test_a_verdict_mark_prints_its_own_hypothesis_s_verdict_only():
    from logos_writing.paper import shared_verdict_problems, typed_numbers

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    verdicts = {
        k.removesuffix(".verdict"): e.value
        for k, e in frame.ledger.items()
        if k.endswith(".verdict")
    }
    assert verdicts["H1"] != verdicts["H2"] and verdicts["H2"] == verdicts["H4"]
    # One mark for two hypotheses whose verdicts differ says the wrong verdict of one of them.
    wrong = "H1 and H2 were {{H1.verdict}}."
    found = shared_verdict_problems(wrong, frame.ledger)
    assert found and "not that of H2" in found[0], found
    said = frame.sentence_problems("conclusion-1.s1", Sentence(text=wrong, statements=[]))
    assert any("share one verdict mark" in p for p in said)
    for right in (
        # v92's statement: H2 and H4 agree, so the shared mark says what each was.
        "H1 was {{H1.verdict}}, while H2 and H4 were {{H2.verdict}}.",
        "H2 and H4 were {{H2.verdict}} and {{H4.verdict}}, respectively.",
        "Unlike H2, H1 was {{H1.verdict}}.",
    ):
        assert shared_verdict_problems(right, frame.ledger) == [], right


def test_a_verdict_code_states_in_its_sentence_of_the_result_is_not_stated_again():
    from logos_writing.paper import said_once_problems, typed_numbers

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    core = "The mean gain was {{A1}} (95% interval {{A1.ci}}); H1 was {{H1.verdict}}."
    frame.core = {core}
    # v92's Conclusion: the point stated H1's verdict, then code's sentence of the result did.
    sentences = [
        ("conclusion-1.s1", Sentence(text="Recall rose; H1 was {{H1.verdict}}.", statements=[])),
        ("conclusion-1.s2", Sentence(text=core, origin="code", statements=[])),
    ]
    found = said_once_problems("conclusion", sentences, frame)
    assert any(
        p.startswith("conclusion-1.s1: the verdict of H1 is stated at conclusion-1.s2")
        for p in found
    ), found
    alone = [
        (
            "conclusion-1.s1",
            Sentence(text="Recall rose with first-semester results.", statements=[]),
        ),
        sentences[1],
    ]
    assert not any("verdict of H1" in p for p in said_once_problems("conclusion", alone, frame))


def test_the_introduction_says_what_prior_studies_leave_open_once_where_the_gap_is():
    from logos_writing.paper import unknown_once_problems

    frame = _frame()
    frame.cards = True
    frame.statements["GAP1"] = Statement(statement_id="GAP1", type="gap", status="approved")

    def at(where, text, statements=()):
        return (where, Sentence(text=text, statements=list(statements)))

    gap = at(
        "introduction-3.s1",
        "Among the six studies reviewed, it remains unclear whether X improves Y.",
        ["GAP1"],
    )
    # v92: the paragraph on prior studies ended on the gap, and the gap paragraph said it twice.
    stray = at(
        "introduction-2.s5",
        "Their designs leave unresolved how X compares with Y at a fixed capacity.",
    )
    again = at(
        "introduction-3.s2",
        "In addition, the comparison remains unresolved within those findings.",
        ["GAP1"],
    )
    found = unknown_once_problems([stray, gap, again], frame)
    assert len(found) == 2
    # Each of several gaps is its own thing left open: each carrying sentence may say so.
    frame.statements["GAP2"] = Statement(statement_id="GAP2", type="gap", status="approved")
    second = at("introduction-3.s2", "It also remains unclear whether Z holds.", ["GAP2"])
    assert unknown_once_problems([gap, second], frame) == []
    assert found[0].startswith("introduction-2.s5: it says what prior studies leave open")
    assert found[1].startswith("introduction-3.s2: it says again")
    # The main point carries a conclusion that says what its own evidence leaves open (the
    # stored run's C1, "…, while evidence does not resolve whether …"): it says what C1 says.
    frame.statements["C1"] = Statement(
        statement_id="C1",
        type="conclusion",
        status="approved",
        text="X improves Y, while evidence does not resolve whether the gain varies by group.",
    )
    point = at(
        "introduction-3.s6",
        "The findings suggest that X improves Y, while evidence does not resolve whether the "
        "gain varies by group.",
        ["C1"],
    )
    assert unknown_once_problems([gap, point], frame) == []
    # Said once, where the gap is, with what the studies found before it, it holds.
    found_before = at("introduction-3.s1", "Prior studies found X at the end of term.", ["GAP1"])
    assert unknown_once_problems([found_before, gap], frame) == []
    # Outside the Introduction, or without cards, it is not held to it.
    later = at("discussion-8.s3", "The result leaves open whether gains vary across groups.")
    assert unknown_once_problems([gap, later], frame) == []
    frame.cards = False
    assert unknown_once_problems([stray, gap, again], frame) == []


def test_a_sentence_the_verifier_finds_does_not_follow_is_shown_on_the_section_card():
    from logos_writing.paper import typed_numbers
    from logos_writing.steps.draft import section_card

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    paragraph = DraftParagraph(
        paragraph_id="discussion-5",
        sentences=[
            Sentence(text="Recall at 20% flagged is the outcome at issue in prior studies.")
        ],
    )
    section = WrittenSection(section_id="discussion", heading="Discussion", paragraphs=[paragraph])
    # v92: the verifier found this sentence does not follow, yet the section was kept with it.
    told = ["discussion-5.s1: does not follow: Recall at 20% flagged is the outcome at issue"]
    card = section_card("S:discussion", section, frame, [], None, told)
    row = next(r for r in card.rows if r.rule == "verifier")
    assert (row.kind, row.passed, row.locator) == ("M", False, "discussion-5.s1")
    clean = section_card("S:discussion", section, frame, [], None, [])
    assert next(r for r in clean.rows if r.rule == "verifier").passed


def test_the_paper_s_gap_names_the_hypothesis_stage_gap_it_states_and_cites_only_its_sources():
    from logos_writing.paper import ResearchGap
    from logos_writing.steps.axis import StatementOut, from_gap_problems

    research = {
        "G2": ResearchGap("G2", "None compared the two settings.", ["martins2023", "feng2026"]),
        "G3": ResearchGap("G3", "None compared them at a fixed capacity.", ["kemper2020"]),
    }

    def gap(from_gaps, sources):
        return StatementOut(
            statement_id="GAP1",
            type="gap",
            status="established",
            text="Prior studies found X; it is not known whether Y.",
            sources=sources,
            from_gaps=from_gaps,
        )

    assert "name in from_gaps" in from_gap_problems(gap([], ["martins2023"]), research)[0]
    assert "not research gaps" in from_gap_problems(gap(["G9"], ["martins2023"]), research)[0]
    outside = from_gap_problems(gap(["G2"], ["martins2023", "kemper2020"]), research)
    assert outside and "['kemper2020']" in outside[0]
    assert from_gap_problems(gap(["G2", "G3"], ["feng2026", "kemper2020"]), research) == []


def test_a_gap_said_again_in_other_words_is_still_said_twice():
    from logos_writing.paper import unknown_once_problems

    frame = _frame()
    frame.cards = True
    frame.statements["GAP1"] = Statement(statement_id="GAP1", type="gap", status="approved")
    gap = (
        "introduction-3.s1",
        Sentence(
            text="Among the five studies reviewed, whether X improves Y remains unknown.",
            statements=["GAP1"],
        ),
    )
    # v93: the sentence after the gap said it again as "does not resolve this question".
    again = (
        "introduction-3.s2",
        Sentence(text="Feng's comparison does not resolve this fixed-capacity question."),
    )
    found = unknown_once_problems([gap, again], frame)
    assert len(found) == 1 and found[0].startswith("introduction-3.s2")


def test_a_gap_is_open_among_the_studies_of_the_hypothesis_stage_gaps_it_is_worded_from():
    from logos_writing.paper import ResearchGap, reviewed_keys

    frame = _frame()
    frame.sources = [
        SimpleNamespace(key=k, card_id=f"card-{k}") for k in ("martins", "feng", "kaufman")
    ]
    frame.statements["GAP1"] = Statement(
        statement_id="GAP1", type="gap", status="approved", from_gaps=["G2"]
    )
    frame.research_gaps = [
        ResearchGap("G2", "None compared the two.", ["feng", "martins"]),
        ResearchGap("G4", "Leakage is not reported.", ["kaufman"]),
    ]
    # v93: the gap was "open among the seven studies reviewed", so the paragraph before it cited
    # a leakage paper and a calibration paper the gap had nothing to do with.
    assert reviewed_keys(frame) == ["martins", "feng"]
    frame.research_gaps = []
    assert reviewed_keys(frame) == ["martins", "feng", "kaufman"]


def test_after_but_an_acknowledgment_gives_the_paper_s_answer_not_the_objection_s_reason():
    from logos_writing.paper import response_problems

    ack = Statement(
        statement_id="ACK-F1.independence",
        type="acknowledgment",
        status="approved",
        text="A reader may object: Are the units independent, or does the interval account for "
        "their groups? The paper's answer: Units are not independent, but the interval that "
        "resamples by group gives the same verdict.",
    )
    # v93: the words after "but" were the objection's own reason.
    wrong = (
        "It is easy to think that treating students as independent makes the primary comparison "
        "unreliable, but students share courses and cohorts."
    )
    assert response_problems(wrong, ack)
    right = (
        "It is easy to think that the comparison is unreliable because students share courses, "
        "but the interval that resamples by course gives the same verdict."
    )
    assert response_problems(right, ack) == []
    # A sentence that does not open the acknowledgment may bound the answer with "but".
    later = "The check addresses courses, but the finding remains bounded to these splits."
    assert response_problems(later, ack) == []


def test_a_keyword_another_keyword_holds_is_flagged():
    from logos_writing.paper import keyword_problems

    frame = _frame()
    body = ["Student dropout prediction uses first-semester results."]
    found = keyword_problems(
        ["student dropout prediction", "dropout prediction"], "A title", body, frame
    )
    assert any("is held in" in p and "“dropout prediction”" in p for p in found)
    assert not any("is held in" in p for p in keyword_problems(["dropout"], "A title", body, frame))


def test_a_sentence_that_only_says_where_a_result_is_reported_is_flagged():
    from logos_writing.paper import pointer_only_problems

    # v94: three Discussion paragraphs gave as evidence "… are reported together (Table 2)".
    assert pointer_only_problems(
        "The admission-grade comparison and its interval are reported together ({{tab:main}})."
    )
    assert pointer_only_problems(
        "The baseline comparison is included with the planned results ({{tab:main}})."
    )
    said = "The admission-grade gain difference had an interval that included zero ({{tab:main}})."
    assert pointer_only_problems(said) == []
    assert (
        pointer_only_problems("A1 was included in the protocol locked before the first run.") == []
    )
    # v101 and v102: an exploratory figure said in the active, or as a spread with no direction.
    assert pointer_only_problems(
        "An exploratory month-specific analysis reported individual monthly reductions "
        "({{fig:fig3}})."
    )
    assert pointer_only_problems(
        "Exploratory course-level recall at 20% flagged varied across courses ({{fig:fig3}})."
    )
    # v103: a noun that names the values ("differences") says nothing of what they were.
    assert pointer_only_problems(
        "The exploratory monthly GB-CW-minus-GB-C MAE differences for the test months are shown "
        "in {{fig:fig3}}."
    )
    # Said which way and where, the same figure is evidence.
    assert (
        pointer_only_problems(
            "The reduction was largest in October and smallest in July ({{fig:fig3}})."
        )
        == []
    )
    assert (
        pointer_only_problems("Recall varied, lowest in the smallest courses ({{fig:fig3}}).") == []
    )


def test_a_limitation_the_model_adds_never_restates_one_the_record_states():
    from logos_writing.steps.axis import restated_limit_problems

    record = Statement(
        statement_id="LIM-time-split",
        type="limitation",
        status="approved",
        text="The data span several years, but the test set is not later than the training set: "
        "the findings hold within these splits and do not show performance on later cohorts.",
    )
    seeds = {"LIM-time-split": record}
    # v90, v94: the model added LIM1 on the same splits and later cohorts.
    again = (
        "The estimates come from five stratified random train/test splits rather than a "
        "later-cohort test; they therefore do not establish transport to later cohorts."
    )
    assert "LIM-time-split" in restated_limit_problems(again, seeds)[0]
    other = "The outcome was coded from one registry, which may misclassify transfers."
    assert restated_limit_problems(other, seeds) == []


def test_a_gap_may_count_the_studies_it_is_open_among_and_no_other_number():
    from logos_writing.paper import typed_numbers
    from logos_writing.sources import Source

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    frame.cards = True
    frame.sources = [
        Source(key=k, citation=k, note="", status="verified", card_id=f"card-{k}")
        for k in ("martins2023", "andikaputra2025", "feng2026")
    ] + [Source(key="kaufman2012", citation="k", note="", status="verified")]

    def typed(text: str) -> bool:
        return any("typed numbers" in p for p in frame.text_problems("introduction-3.s1", text))

    # The count the gap's scope gives is the one a writer may type; a count of every source the
    # paper cites, or any other, is a typed number.
    assert not typed("Whether X helps is unknown among the three studies reviewed.")
    assert typed("Whether X helps is unknown among the four studies reviewed.")


def test_three_paragraphs_of_a_section_opening_alike_read_as_a_list():
    from logos_writing.paper import DraftParagraph, alike_opening_problems

    frame = _frame()

    def para(pid: str, first: str) -> DraftParagraph:
        return DraftParagraph(
            paragraph_id=pid,
            sentences=[Sentence(text=first), Sentence(text="It bears on the main claim.")],
        )

    openers = [
        "Recall at 20% flagged depends on independence.",
        "Recall at 20% flagged leaves little room.",
        "Recall at 20% flagged may come late.",
    ]
    alike = [para(f"limitations-{n}", t) for n, t in enumerate(openers, start=1)]
    found = alike_opening_problems(alike, frame)
    assert len(found) == 1 and found[0].startswith("limitations-3.s1: paragraphs limitations-1")
    # Two in a row already read as a list (v114's Discussion); paragraphs that open on their own
    # subjects pass.
    two = alike_opening_problems(alike[:2], frame)
    assert len(two) == 1 and two[0].startswith("limitations-2.s1: it opens with")
    own = [
        para("limitations-1", "Students share courses, so they are not independent."),
        para("limitations-2", "The ceiling leaves little room for the sensitivity check."),
        para("limitations-3", "Some flags may come after a student stopped attending."),
    ]
    assert alike_opening_problems(own, frame) == []


def test_a_conclusion_point_followed_by_the_evidence_that_prints_its_result_is_specific():
    frame = _frame()
    shows = Sentence(
        text="The mean gain was {{A1}} (95% interval {{A1.ci}}); H1 was {{H1.verdict}}.",
        role="evidence",
        statements=["F1"],
    )
    assert frame.shows_value(shows)
    assert not frame.shows_value(shows.model_copy(update={"role": "topic"}))
    assert not frame.shows_value(shows.model_copy(update={"text": "See {{tab:main}}."}))


def test_a_negative_value_after_a_word_that_gives_its_direction_is_said_as_a_difference():
    from dataclasses import replace

    from logos_writing.paper import signed_by_problems

    frame = _frame()
    ledger = {
        **frame.ledger,
        "A1": replace(frame.ledger["A1"], value=-12.973, label="GB-CW − GB-C"),
    }
    told = signed_by_problems("GB-CW had a lower MAE than GB-C by {{A1}} rentals per hour.", ledger)
    assert told and "a difference of {{A1}}" in told[0]
    # Words between "by" and the value, and a noun that gives the direction, read the same way.
    assert signed_by_problems(
        "Adding weather was associated with a lower mean MAE than the calendar-only model by an "
        "estimated {{A1}} rentals per hour.",
        ledger,
    )
    assert signed_by_problems("Weather gave a reduction in MAE of {{A1}} rentals per hour.", ledger)
    assert signed_by_problems(
        "The estimated peak-hours advantage over other hours was {{A1}} rentals per hour.", ledger
    )
    # The direction said in words and the value given as the signed difference is how to say it.
    assert (
        signed_by_problems(
            "GB-CW had a lower MAE than GB-C, a difference of {{A1}} rentals per hour (GB-CW − "
            "GB-C).",
            ledger,
        )
        == []
    )
    assert (
        signed_by_problems("The mean difference in MAE was {{A1}} rentals per hour.", ledger) == []
    )
    # A positive value after the word is its size, as written.
    assert signed_by_problems("GB-ES1 raised recall by {{A1}}.", frame.ledger) == []


def test_an_abbreviation_the_body_defined_is_written_alone_after():
    from logos_writing.steps.journal_fit import abbreviation_issues

    paper = _paper(
        "Mean absolute error (MAE) was lower for GB-ES1.",
        "The model with lower mean absolute error (MAE) was GB-ES1.",
        "MAE was {{A1}}.",
    )
    told = [i.why for i in abbreviation_issues(paper, _frame(), set())]
    assert told == ["“MAE” is defined again: results-1.s1 defined it; write MAE alone"]


def test_the_word_that_says_which_way_agrees_with_the_sign_of_the_difference():
    from dataclasses import replace

    from logos_writing.paper import sign_agreement_problems

    frame = _frame()
    ledger = {
        **frame.ledger,
        "A1": replace(frame.ledger["A1"], value=-12.973, label="GB-CW − GB-C"),
    }
    right = "GB-CW had lower MAE than GB-C, a difference of {{A1}} (GB-CW − GB-C)."
    assert sign_agreement_problems(right, ledger) == []
    # Turning the word to dodge the rule on "lower … by" says the opposite of the value.
    wrong = "GB-CW had higher MAE than GB-C, a difference of {{A1}} (GB-CW − GB-C)."
    told = sign_agreement_problems(wrong, ledger)
    assert told and "“lower”, not “higher”" in told[0]
    # The other side first turns the word with it.
    assert sign_agreement_problems("GB-C had higher MAE than GB-CW ({{A1}}).", ledger) == []
    assert sign_agreement_problems("GB-C had lower MAE than GB-CW ({{A1}}).", ledger)
    # A positive difference goes with "higher".
    positive = "GB-ES1 had higher recall than GB-E ({{A1}})."
    assert sign_agreement_problems(positive, frame.ledger) == []


def test_a_span_a_carried_statement_brings_again_names_that_statement():
    from logos_writing.paper import ParagraphContract, SentencePlan, contract_said_once_problems

    frame = _frame()
    frame.statements["GAP9"] = Statement(
        statement_id="GAP9",
        type="gap",
        status="established",
        text="Not known.",
        spans=["src#states.1"],
    )
    paragraphs = [
        ParagraphContract(
            paragraph_id="introduction-1",
            job="j",
            moves=["context"],
            sentences=[
                SentencePlan(role="topic"),
                SentencePlan(role="evidence", spans=["src#states.1"], cites=["src"]),
            ],
        ),
        ParagraphContract(
            paragraph_id="introduction-3",
            job="j",
            moves=["condition"],
            sentences=[
                SentencePlan(role="topic"),
                SentencePlan(role="evidence", statements=["GAP9"]),
            ],
        ),
    ]
    told = [
        p for p in contract_said_once_problems("introduction", paragraphs, frame) if "src#" in p
    ]
    # The fix is to carry the gap in a sentence that refers back, not to drop a span of its own.
    assert told and "it comes with GAP9, which rests on it" in told[0]


def test_the_discussion_may_print_the_values_its_main_point_is_drawn_from():
    # The main point said in words prints no value; the finding it is drawn from does, and the
    # Discussion argues the point from it rather than pointing at a table.
    from types import SimpleNamespace

    from logos_writing.paper import printable

    frame = _frame()
    frame.statements = {
        **frame.statements,
        "F1": Statement(
            statement_id="F1",
            type="finding",
            status="supported",
            text="The gain was {{A1}} {{A1.ci}}.",
            keys=["A1", "A1.ci"],
        ),
        "C1": Statement(
            statement_id="C1",
            type="conclusion",
            status="proposed",
            text="Adding the record improved the ranking; H1 was {{H1.verdict}}.",
            keys=["H1.verdict"],
            links_from=["F1"],
        ),
    }
    frame.story = SimpleNamespace(message="C1")
    allowed = printable("discussion", ["C1"], [], frame)
    assert "A1" in allowed


def test_a_bound_no_analysis_estimated_is_said_as_the_authors_reasoning():
    from logos_writing.paper import bound_claim_problems

    for said in (
        "The observed-weather comparison is an upper bound on the benefit of forecasts.",
        "Its difference is the most a perfect forecast could bring.",
        "The gain is at most what a perfect input could provide.",
        # v113: the record's bound reworded past the words the check knew.
        "The difference is an upper benchmark for the possible benefit of a perfect forecast.",
        "Observed weather sets an optimistic ceiling on the gain.",
        # The writer's input is no voice of the paper (the paper never speaks of "the record").
        "The record treats the observed-weather comparison as an upper bound on that benefit.",
    ):
        assert bound_claim_problems(said), said
    for fine in (
        # The paper never speaks of "the record": the bound is the authors' stated assumption.
        "We treat the observed-weather comparison as an upper bound on that benefit, assuming "
        "forecasts are no better than observed weather.",
        "The measured difference may overstate what a forecast would bring.",
        "The upper bound of the interval {{A1.ci}} stayed below zero.",
        "The interval's upper bound stayed below zero.",
    ):
        assert bound_claim_problems(fine) == [], fine


def test_what_a_flag_reads_into_a_measurement_is_said_as_possible_never_as_found():
    from logos_writing.evidence import flag_readings
    from logos_writing.paper import reading_problems

    flag = SimpleNamespace(
        flag_id="F-late",
        rationale="18% of flagged units had no reading in the first month, so some flags come "
        "after the unit stopped reporting",
    )
    pkg = SimpleNamespace(results=SimpleNamespace(flags=[flag]))
    assert flag_readings(pkg) == {
        "F-late": (
            "18% of flagged units had no reading in the first month",
            "some flags come after the unit stopped reporting",
        )
    }
    for said in (
        "In a flag check, {{A5|pct}} of flagged units had no reading, so some flags came after "
        "units stopped reporting.",
        "Some flagged units had already stopped reporting.",
    ):
        assert reading_problems(said, pkg), said
    for fine in (
        "In a flag check, {{A5|pct}} of flagged units had no reading in the first month.",
        "Some flags may have come after units stopped reporting.",
        "Whether those units had stopped reporting cannot be told from the data.",
    ):
        assert reading_problems(fine, pkg) == [], fine
    # A reading that says its claim as possible and then what the data cannot tell: saying the
    # second part ("the records do not date …") says no claim as found.
    hedged = SimpleNamespace(
        flag_id="F-early",
        rationale="23% of flagged dropouts sat no first-semester evaluation, so some flags may "
        "come after the student stopped attending; the data has no date to tell",
    )
    pkg = SimpleNamespace(results=SimpleNamespace(flags=[hedged]))
    for fine in (
        "The records do not date when students stopped attending, so they cannot show that a "
        "flag preceded departure.",
        "Some flags may have come after students stopped attending.",
    ):
        assert reading_problems(fine, pkg) == [], fine
    assert reading_problems(
        "The check indicates that some flags came after students stopped attending.", pkg
    )
    # A rationale that reads nothing into what it measured holds no reading.
    plain = SimpleNamespace(flag_id="F-x", rationale="Its difference is the most it could bring")
    assert flag_readings(SimpleNamespace(results=SimpleNamespace(flags=[plain]))) == {}
    # Nor does one that says why a preparation step was chosen, whatever its reason says.
    choice = SimpleNamespace(
        flag_id="F-y",
        rationale="code on grade_code rests on an assumption, not on evidence: the column repeats "
        "grade, so only one form of the grade enters the models. Alternative: keep both. Not "
        "chosen because: the analyses use the grade.",
    )
    ethics = SimpleNamespace(
        flag_id="F-z",
        rationale="The researcher's answers to the ethics check of the question: Could it harm a "
        "group? Yes, so the paper must limit its use to a comparison of methods.",
    )
    pkg = SimpleNamespace(results=SimpleNamespace(flags=[choice, ethics]))
    assert flag_readings(pkg) == {}
    assert reading_problems("Only one form enters the models in the analyses.", pkg) == []


def test_a_claim_is_hedged_once_by_its_claim_verb():
    from logos_writing.paper import stacked_hedge_problems

    # v113's abstract: "suggest" and "may" hedge one claim twice.
    found = stacked_hedge_problems(
        "The findings suggest that weather inputs may improve next-day predictions in this "
        "setting, but the measured difference does not establish forecast-input performance."
    )
    assert found and "twice" in found[0]
    for fine in (
        "The results suggest that weather inputs improved next-day predictions.",
        # A modal in another clause, or a negated ability, is no second hedge.
        "The results suggest that the gain held, but forecasts may differ.",
        "The results suggest that the model could not separate the groups.",
        "Weather inputs may help planners.",
    ):
        assert stacked_hedge_problems(fine) == [], fine


def test_the_paragraph_that_carries_an_obligations_statement_meets_it_unlisted():
    frame = _frame()
    frame.statements["LIM-F-early"] = Statement(
        statement_id="LIM-F-early",
        type="limitation",
        status="established",
        obligations=["flag-F-early"],
    )
    discussion = OutlineSection(
        section_id="discussion",
        purpose="Bound the use.",
        moves=["implications"],
        statements=["LIM-F-early"],
    )
    plan = SectionContracts(
        paragraphs=[_paragraph("discussion-1", ["implications"], ["LIM-F-early"])]
    )
    problems = contract_problems(plan, discussion, frame, ["flag-F-early"])
    assert not any("no paragraph meets" in p for p in problems), problems
    # Carried by no paragraph, the obligation is still unmet.
    empty = SectionContracts(paragraphs=[_paragraph("discussion-1", ["implications"], [])])
    problems = contract_problems(empty, discussion, frame, ["flag-F-early"])
    assert any("no paragraph meets: ['flag-F-early']" in p for p in problems)


def test_a_word_the_qualifier_and_the_claim_share_is_said_once():
    from logos_writing.steps.evaluate import Approved, approval_problems

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    imp = Statement(
        statement_id="IMP1",
        type="implication",
        status="proposed",
        text="The results support using the model as a benchmark for early warning.",
    )
    q = "as a retrospective benchmark for this cohort"
    # v113: the qualifier and the claim joined said "benchmark" twice.
    twice = Approved(
        statement_id="IMP1",
        approved_text=(
            "As a retrospective benchmark for this cohort, the results suggest using the model as "
            "a benchmark for early warning."
        ),
        negation="The results do not suggest using the model for early warning.",
    )
    assert any("said by both" in p for p in approval_problems(twice, imp, "suggest", q, frame))
    once = twice.model_copy(
        update={
            "approved_text": "As a retrospective benchmark for this cohort, the results suggest "
            "using the model for early warning."
        }
    )
    assert not any("said by both" in p for p in approval_problems(once, imp, "suggest", q, frame))


def test_an_objection_is_said_then_answered_once():
    from logos_writing.paper import answered_once_problems

    frame = _frame()
    frame.statements["ACK-F1.prespecified"] = Statement(
        statement_id="ACK-F1.prespecified", type="acknowledgment", status="approved"
    )

    def para(*sentences):
        return DraftParagraph(paragraph_id="discussion-5", sentences=list(sentences))

    ack = ["ACK-F1.prespecified"]
    # v114: the answer in the objection's sentence and again in the next one.
    twice = para(
        Sentence(
            text="It is easy to imagine that the primary analysis was chosen after the data were "
            "seen, but its place in the protocol predates the first run.",
            role="topic",
            statements=ack,
        ),
        Sentence(
            text="The primary analysis was locked before the first run began.",
            role="summary",
            statements=ack,
        ),
    )
    found = answered_once_problems(twice, frame)
    assert found and found[0].startswith("discussion-5.s1")
    once = para(
        Sentence(
            text="It is easy to imagine that the primary analysis was chosen after the data were "
            "seen.",
            role="topic",
            statements=ack,
        ),
        Sentence(
            text="But the protocol locked it before the first run began.",
            role="summary",
            statements=ack,
        ),
    )
    assert answered_once_problems(once, frame) == []


def test_two_paragraphs_in_a_row_never_open_on_the_same_words():
    from logos_writing.paper import alike_opening_problems

    frame = _frame()

    def para(pid, text):
        return DraftParagraph(paragraph_id=pid, sentences=[Sentence(text=text, role="topic")])

    # v114: two Discussion paragraphs in a row opened on the primary metric.
    found = alike_opening_problems(
        [
            para("discussion-1", "The central answer concerns the gain."),
            para("discussion-2", "Recall at 20% flagged also informs the choice of model."),
            para("discussion-3", "Recall at 20% flagged places the gain beside prior work."),
        ],
        frame,
    )
    assert len(found) == 1 and found[0].startswith("discussion-3.s1")
    apart = alike_opening_problems(
        [
            para("discussion-2", "Recall at 20% flagged also informs the choice of model."),
            para("discussion-3", "Prior studies place the gain in context."),
            para("discussion-4", "Recall at 20% flagged was capped by the data."),
        ],
        frame,
    )
    assert apart == []


def test_hypotheses_with_one_verdict_are_named_together_not_in_sentences_of_one_shape():
    from logos_writing.paper import verdict_list_problems

    frame = _frame()
    deferred = next(
        k.removesuffix(".verdict")
        for k, e in frame.ledger.items()
        if k.endswith(".verdict") and e.value == "deferred"
    )
    others = [
        k.removesuffix(".verdict")
        for k, e in frame.ledger.items()
        if k.endswith(".verdict") and e.value == "deferred" and k != f"{deferred}.verdict"
    ]
    second = others[0] if others else deferred
    # v114's Conclusion: "The planned hypothesis that … was deferred." in sentences in a row.
    para = DraftParagraph(
        paragraph_id="conclusion-1",
        sentences=[
            Sentence(text="First-semester results add to early warning.", role="point"),
            Sentence(
                text=f"The planned hypothesis that it holds was {{{{{deferred}.verdict}}}}.",
                role="further_research",
            ),
            Sentence(
                text=f"The planned hypothesis that it is fair was {{{{{second}.verdict}}}}.",
                role="further_research",
            ),
        ],
    )
    found = verdict_list_problems([para], frame)
    assert found and "together" in found[0] and found[0].startswith("conclusion-1.s3")
    together = para.model_copy(update={"sentences": para.sentences[:2]})
    assert verdict_list_problems([together], frame) == []


def test_a_limitation_closes_on_what_stands_never_on_the_claim_again():
    from logos_writing.paper import standing_claim_problems

    frame = _frame()
    frame.statements["C1"] = Statement(
        statement_id="C1",
        type="conclusion",
        status="supported",
        text="Adding first-semester results to enrollment data improved recall at 20% flagged.",
    )

    def para(text):
        return DraftParagraph(
            paragraph_id="limitations-3",
            sentences=[
                Sentence(text="Students share courses.", role="topic"),
                Sentence(text=text, role="qualification", statements=["C1"]),
            ],
        )

    # v115: the closing said the conclusion whole, with its verdict.
    whole = para(
        "Adding first-semester results to enrollment data improved recall at 20% flagged within "
        "these splits, and H1 was {{H1.verdict}}."
    )
    assert standing_claim_problems(whole, frame)
    brief = para("The gain therefore holds under course-level resampling.")
    assert standing_claim_problems(brief, frame) == []


def test_a_limitation_saying_the_locked_claim_again_is_found_whatever_its_approval_adds():
    from logos_writing.paper import standing_claim_problems

    frame = _frame()
    # The approved wording adds the claim's scope, its hedge and its value to the locked one.
    frame.statements["C1"] = Statement(
        statement_id="C1",
        type="conclusion",
        status="supported",
        text=(
            "For the evaluated months, model B predicted hourly counts with lower MAE than model "
            "A, a difference of {{A1}} counts per hour (B − A), and H1 was {{H1.verdict}}."
        ),
        approved_text=(
            "For observed inputs in the evaluated months, the results suggest that model B "
            "predicted hourly counts with lower MAE than model A, a difference of {{A1}} counts "
            "per hour (B − A), and H1 was {{H1.verdict}}."
        ),
    )

    def para(text):
        return DraftParagraph(
            paragraph_id="limitations-2",
            sentences=[
                Sentence(text="The test days were not independent.", role="topic"),
                Sentence(text=text, role="qualification", statements=["C1"]),
            ],
        )

    # The closing carries the claim whole, in the locked words, though not the approved ones.
    again = para(
        "These checks are consistent with the conclusion that, for the evaluated months, model B "
        "predicted hourly counts with lower MAE than model A; they do not validate that result."
    )
    assert standing_claim_problems(again, frame)
    brief = para("The lower error of model B therefore holds within the evaluated months.")
    assert standing_claim_problems(brief, frame) == []


def test_a_sentence_the_contract_does_not_plan_carries_a_statement_or_a_planned_value():
    from logos_writing.paper import unplanned_bare_problems

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    frame.statements |= {
        x: Statement(statement_id=x, type="note", status="established") for x in ("R-A1", "R-A3")
    }
    contract = ParagraphContract(
        paragraph_id="results-5",
        job="The checks.",
        moves=["robustness"],
        sentences=[
            SentencePlan(role="topic", statements=["R-A1"], keys=["A1-course", "A1-course.ci"]),
            SentencePlan(role="evidence", statements=["R-A3"], keys=["A3-course", "A3-course.ci"]),
        ],
    )
    # v118's results-5.s3: a third sentence the plan left out, the deviation the Methods report.
    written = DraftParagraph(
        paragraph_id="results-5",
        sentences=[
            Sentence(text="It gave {{A1-course}} ({{A1-course.ci}}).", statements=["R-A1"]),
            Sentence(text="It gave {{A3-course}} ({{A3-course.ci}}).", statements=["R-A3"]),
            Sentence(
                text="At code review after the first full run, we found that gradient boosting "
                "had used native categorical handling; the verdicts were unchanged.",
                role="qualification",
            ),
        ],
    )
    (told,) = unplanned_bare_problems(written, contract, frame)
    assert told.startswith("results-5.s3: the contract plans no such sentence")
    assert any(told in p for p in paragraph_problems(written, contract, frame))
    # A planned sentence split because it prints more than four values is no padding.
    split = written.model_copy(
        update={
            "sentences": [
                *written.sentences[:1],
                Sentence(text="It gave {{A3-course}}.", statements=["R-A3"]),
                Sentence(text="Its interval was {{A3-course.ci}}."),
            ]
        }
    )
    assert unplanned_bare_problems(split, contract, frame) == []


def test_the_sentence_that_names_the_table_of_limits_set_aside_is_no_padding():
    """v140: the Limitations had to name the supplementary table of the limits weighed as
    changing no claim, and the plan held no sentence for it, so every writing of the section
    broke one rule or the other."""
    from logos_writing.limit_weighing import ASIDE_TABLE
    from logos_writing.paper import unplanned_bare_problems

    frame = _frame()
    frame.statements |= {
        "LIM-1": Statement(statement_id="LIM-1", type="limitation", status="bounded")
    }
    contract = ParagraphContract(
        paragraph_id="limitations-2",
        job="The last limit.",
        moves=["scope"],
        sentences=[SentencePlan(role="topic", statements=["LIM-1"])],
    )
    written = DraftParagraph(
        paragraph_id="limitations-2",
        sentences=[
            Sentence(text="The data come from one site.", role="topic", statements=["LIM-1"]),
            Sentence(text=f"{ASIDE_TABLE} lists the limits weighed as changing no claim."),
        ],
    )
    # With no limit set aside the sentence is one the plan does not hold.
    assert len(unplanned_bare_problems(written, contract, frame)) == 1
    frame.aside = [{"statement_id": "LIM-2"}]
    assert unplanned_bare_problems(written, contract, frame) == []
    # Any other unplanned sentence is still padding.
    other = written.model_copy(
        update={"sentences": [*written.sentences, Sentence(text="The site is large.")]}
    )
    assert len(unplanned_bare_problems(other, contract, frame)) == 1


def test_no_more_than_two_sentences_of_a_section_open_with_the_same_three_words():
    from logos_writing.paper import same_opening_problems

    frame = _frame()
    # v118: seven sentences opened "For recall at 20% flagged", the approved claims' scope.
    texts = [
        "For recall at 20% flagged, GB-ES1 had higher recall than GB-E.",
        "For recall at 20% flagged, there was no clear difference by admission grade.",
        "For recall at 20% flagged, GB-E's difference from LR-E was {{A3}}.",
        "Whether the gain holds for later cohorts remains open.",
    ]
    sentences = [(f"conclusion-1.s{n}", Sentence(text=t)) for n, t in enumerate(texts, 1)]
    (told,) = same_opening_problems(sentences, frame)
    assert told.startswith("conclusion-1.s3: it opens with “for recall at”")
    assert same_opening_problems(sentences[:2] + sentences[3:], frame) == []
    # The paper's check holds every section to it, after every edit.
    paper = Paper(
        title="T",
        abstract="A.",
        keywords=[],
        sections=[
            WrittenSection(
                section_id="conclusion",
                heading="Conclusion",
                paragraphs=[
                    DraftParagraph(paragraph_id="conclusion-1", sentences=[s for _, s in sentences])
                ],
            )
        ],
    )
    assert told in paper_said_once_problems(paper, frame)


def test_hypotheses_of_one_verdict_are_planned_in_one_sentence_each_alone_giving_its_reason():
    from logos_writing.paper import grouped_verdict_problems, verdict_list_problems

    frame = _frame()
    # v118's limitations-5, as written: a sentence for each deferred hypothesis, each with its
    # verdict, though the plan named them together in its topic sentence.
    written = DraftParagraph(
        paragraph_id="limitations-5",
        sentences=[
            Sentence(text="The deferred tests leave questions unresolved.", role="topic"),
            Sentence(
                text="The test of whether the gain holds when earlier cohorts train and later "
                "cohorts test was {{H3.verdict}}, because entry year is absent."
            ),
            Sentence(
                text="The planned test of whether GB-ES1 is equally well calibrated for women "
                "and men was {{H5.verdict}}."
            ),
            Sentence(
                text="The test of whether second-semester results add to GB-ES1 was "
                "{{H6.verdict}} because those results arrive after the decision point."
            ),
        ],
    )
    (told,) = verdict_list_problems([written], frame)
    assert told.startswith("limitations-5.s4: sentences s2, s3, s4 each give one hypothesis")
    plan = ParagraphContract(
        paragraph_id="limitations-5",
        job="The deferred tests.",
        moves=["deferred"],
        sentences=[
            SentencePlan(role="topic", statements=["LIM-H3", "LIM-H5", "LIM-H6"]),
            *(
                SentencePlan(role="evidence", statements=[f"LIM-{h}"], keys=[f"{h}.verdict"])
                for h in ("H3", "H5", "H6")
            ),
        ],
    )
    (told,) = grouped_verdict_problems([plan], frame)
    assert "s2, s3, s4 each plan one hypothesis's verdict, all deferred" in told
    grouped = plan.model_copy(
        update={
            "sentences": [
                SentencePlan(
                    role="topic",
                    statements=["LIM-H3", "LIM-H5", "LIM-H6"],
                    keys=["H3.verdict", "H5.verdict", "H6.verdict"],
                ),
                *(
                    SentencePlan(role="evidence", statements=[f"LIM-{h}"])
                    for h in ("H3", "H5", "H6")
                ),
            ]
        }
    )
    assert grouped_verdict_problems([grouped], frame) == []
    # Each result with its own value and verdict is no list.
    results = ParagraphContract(
        paragraph_id="conclusion-1",
        job="Sum up.",
        moves=["summary"],
        sentences=[
            SentencePlan(role="summary", statements=["F2"], keys=["A2", "A2.ci", "H2.verdict"]),
            SentencePlan(role="summary", statements=["F3"], keys=["A3", "A3.ci", "H4.verdict"]),
        ],
    )
    assert grouped_verdict_problems([results], frame) == []


def test_a_comparison_with_prior_work_rests_on_this_study_s_side_too():
    from logos_writing.paper import this_side

    frame = _frame()
    # v118's discussion-3: "…; this study adds a comparison of risk ranking …" carried no
    # statement, so this study's side had no premise and the verifier failed it.
    bare = SentencePlan(role="comparison", cites=["chow2024"])
    sided = SentencePlan(role="comparison", statements=["C1"], cites=["chow2024"])
    assert this_side(bare, frame) == [] and this_side(sided, frame) == ["C1"]
    frame.statements["CMP1"] = Statement(statement_id="CMP1", type="comparison", status="approved")
    assert this_side(sided.model_copy(update={"statements": ["CMP1"]}), frame) == ["CMP1"]


def _written(*texts: str, origin: str = "model") -> list[tuple[str, Sentence]]:
    return [
        (f"introduction-1.s{n}", Sentence(text=t, origin=origin)) for n, t in enumerate(texts, 1)
    ]


def test_a_section_s_first_sentence_points_back_to_nothing():
    from logos_writing.paper import back_reference_problems

    frame = _frame()
    # v120 opened its Introduction "Bike-rental records have also been used …": "also" with
    # nothing before it. The first sentence opens on what the reader needs first.
    told = back_reference_problems(
        _written("Rental records have also been used to study prediction methods."), frame
    )
    assert told and "first sentence" in told[0] and "“also”" in told[0]
    assert back_reference_problems(_written("These studies compare models on one record."), frame)
    # The study itself needs nothing before it; nor does an "also" past the first clause.
    assert back_reference_problems(_written("In this study, we compare two models."), frame) == []
    assert (
        back_reference_problems(
            _written("The added inputs lowered the error and also the spread."), frame
        )
        == []
    )
    # Code's own sentences are not the writer's to mend.
    assert back_reference_problems(_written("This left 300 records.", origin="code"), frame) == []


def test_a_scope_opened_on_this_names_what_the_section_named_before_it():
    from logos_writing.paper import back_reference_problems

    frame = _frame()
    # v120's results-5 opened "In this exploratory month-by-month analysis" after a paragraph
    # on another comparison: nothing before it named an exploratory analysis.
    dangling = _written(
        "The calendar model had a lower error than the baseline in every test month.",
        "In this exploratory month-by-month analysis, the added inputs lowered the error.",
    )
    told = back_reference_problems(dangling, frame)
    assert len(told) == 1 and told[0].startswith("introduction-1.s2") and "exploratory" in told[0]
    named = _written(
        "An exploratory analysis compared the models month by month.",
        "In this exploratory analysis, the added inputs lowered the error in every month.",
    )
    assert back_reference_problems(named, frame) == []
    # A sentence that sums up the one before it ("These studies …") is left to the reader.
    summing = _written("Two studies compared the models.", "These studies used other inputs.")
    assert back_reference_problems(summing, frame) == []


def test_a_hypothesis_is_stated_with_its_label_before_the_label_is_used():
    from logos_writing.paper import hypothesis_order_problems

    frame = _frame()
    frame.statements.update(
        {h: Statement(statement_id=h, type="hypothesis", status="tested") for h in ("H1", "H2")}
    )

    def said(*plans: tuple[str, list[str]]) -> list[tuple[str, Sentence]]:
        return [
            (f"introduction-2.s{n}", Sentence(text=t, statements=st))
            for n, (t, st) in enumerate(plans, 1)
        ]

    # v120's introduction-2: H2 and H3 had their labels, H1 none, and the point sentence then
    # said "H1 was supported".
    unlabelled = said(
        (
            "We tested whether the added inputs lowered the error by at least five units, and "
            "whether the gain was larger below the median (H2).",
            ["H1", "H2"],
        ),
        ("The added inputs lowered the error; H1 was {{H1.verdict}}.", ["C1"]),
    )
    told = hypothesis_order_problems("introduction", unlabelled, frame)
    assert len(told) == 1 and "states H1 without its label" in told[0]
    early = said(
        ("H1 was {{H1.verdict}}.", ["C1"]),
        ("We tested whether the added inputs lowered the error (H1).", ["H1"]),
    )
    assert any(
        "no sentence before it has given" in p
        for p in hypothesis_order_problems("introduction", early, frame)
    )
    labelled = said(
        (
            "We tested whether the added inputs lowered the error (H1), and whether the gain was "
            "larger below the median (H2).",
            ["H1", "H2"],
        ),
        ("The added inputs lowered the error; H1 was {{H1.verdict}}.", ["C1"]),
    )
    assert hypothesis_order_problems("introduction", labelled, frame) == []
    # After the Methods, which introduce every label, a label needs no sentence of its section.
    assert hypothesis_order_problems("discussion", early, frame) == []


def test_a_crowded_gap_sentence_keeps_the_sources_its_gaps_rest_on_most():
    from logos_writing.paper import uncrowded

    frame = _frame()
    frame.statements["GAP1"] = Statement(
        statement_id="GAP1", type="gap", status="established", sources=["a", "b", "c"]
    )
    frame.statements["GAP2"] = Statement(
        statement_id="GAP2", type="gap", status="established", sources=["b", "d"]
    )
    # v120's introduction-2.s1 cited all eight studies reviewed in one bracket; the journal
    # prints four. The paragraph before had cited each of them where its point was made.
    review = ParagraphContract(
        paragraph_id="introduction-1",
        job="What prior studies report.",
        moves=["niche"],
        sentences=[
            SentencePlan(role="topic", cites=["a", "b", "c", "d"]),
            SentencePlan(role="evidence", cites=["e", "f"]),
        ],
    )
    gap = ParagraphContract(
        paragraph_id="introduction-2",
        job="The gap.",
        moves=["niche"],
        sentences=[
            SentencePlan(
                role="topic",
                statements=["GAP1", "GAP2"],
                cites=["e", "a", "b", "c", "d", "f"],
                spans=["e#states.1", "f#states.1"],
            )
        ],
    )
    out = uncrowded([review, gap], 4, frame)
    kept = out[1].sentences[0]
    assert kept.cites == ["a", "b", "c", "d"] and kept.spans == []
    assert out[0] == review
    # A source no sentence before it cites stays: the reader must meet it somewhere.
    alone = uncrowded([gap], 4, frame)[0].sentences[0]
    assert alone.cites == gap.sentences[0].cites


def test_a_claim_is_approved_with_its_qualifier_after_what_it_bounds():
    from logos_writing.steps.evaluate import Approved, approval_problems, qualifier_first

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    f3 = Statement(
        statement_id="F3",
        type="finding",
        status="supported",
        text="B had a lower error than A, a difference of {{A3}}.",
    )
    q = "for the evaluated B and A implementations"
    # v120's F3 and v118's F1 were approved opening on their qualifier ("For the evaluated …,
    # the results indicate …"), and the writers then opened on one side ("For A, the results
    # indicate that B …").
    first = Approved(
        statement_id="F3",
        approved_text="For the evaluated B and A implementations, the results indicate that B "
        "had a lower error than A, a difference of {{A3}}.",
    )
    assert qualifier_first(first.approved_text, q)
    assert any(
        "qualifier opens the sentence" in p
        for p in approval_problems(first, f3, "indicate", q, frame)
    )
    after = first.model_copy(
        update={
            "approved_text": "The results indicate that B had a lower error than A, a difference "
            "of {{A3}}, for the evaluated B and A implementations."
        }
    )
    assert not any(
        "qualifier opens" in p for p in approval_problems(after, f3, "indicate", q, frame)
    )


def test_the_study_s_own_setting_from_its_case_opens_the_plan():
    from logos_writing.steps.axis import CASE_BACKGROUND, case_background, case_background_problems

    case = SimpleNamespace(
        context="The planning team sets each evening how many staff work the next day. The study "
        "compares candidate models on open records before the team adopts any.",
        intent=SimpleNamespace(text="Decide whether the team should add the new inputs."),
    )
    # v120's plan had no background, so the opening was empty and the paper opened on a
    # sentence that pointed back to nothing; the case states the setting in both runs.
    seeded = case_background(case)
    assert seeded.statement_id == CASE_BACKGROUND and seeded.type == "background"
    assert "planning team" in seeded.text and "Decide whether" in seeded.text
    assert case_background(SimpleNamespace(context="", intent=SimpleNamespace(text=""))) is None
    worded = (
        "Each evening the planning team sets how many staff work the next day, and the study "
        "compares candidate models before the team decides whether to add the new inputs."
    )
    assert case_background_problems(worded, seeded.text, {}) == []
    two = "The planning team sets staff each evening. It compares candidate models."
    assert any("one sentence" in p for p in case_background_problems(two, seeded.text, {}))
    prior = worded.rstrip(".") + ", as earlier studies reported."
    assert any("prior work" in p for p in case_background_problems(prior, seeded.text, {}))
    again = {"BG1": "Each evening the planning team sets how many staff work the next day."}
    assert any("BG1" in p for p in case_background_problems(worded, seeded.text, again))


def test_code_writes_the_answer_to_the_objection_that_an_unsettled_result_shows_no_effect():
    from logos_writing.paper import with_core

    frame = _frame()
    answer = (
        "The estimate {{A2}} went against the direction H2 predicted; its interval includes zero "
        "but reaches {{A2.hi}}: a difference that large in the predicted direction cannot be "
        "ruled out, so the result is no clear difference, not evidence of none."
    )
    frame.statements["F2"] = Statement(
        statement_id="F2", type="finding", status="inconclusive", keys=["A2"]
    )
    frame.statements["ACK-F2.framing"] = Statement(
        statement_id="ACK-F2.framing",
        type="acknowledgment",
        status="approved",
        links_from=["F2"],
    )
    frame.answers = {"ACK-F2.framing": answer}
    contract = ParagraphContract(
        paragraph_id="discussion-1",
        job="j",
        moves=["answer"],
        sentences=[
            SentencePlan(role="topic", statements=["C1"]),
            SentencePlan(role="qualification", statements=["ACK-F2.framing"]),
            SentencePlan(role="qualification", statements=["ACK-F2.framing", "F2"]),
        ],
    )
    # The objection is the writer's; the answer, which carries the result too, is code's.
    assert frame.core_of(contract.sentences[1]) is None
    assert frame.core_of(contract.sentences[2]) == answer
    # v120: the writer answered with the premise again ("The interval includes zero."): code's
    # answer takes that sentence's place, and no writer can drop it.
    written = DraftParagraph(
        paragraph_id="discussion-1",
        sentences=[
            Sentence(text="Adding the record helps.", role="topic", statements=["C1"]),
            Sentence(
                text="A natural first reading is that no clear difference means no effect.",
                role="qualification",
                statements=["ACK-F2.framing"],
            ),
            Sentence(
                text="The interval for the difference includes zero.",
                role="qualification",
                statements=["ACK-F2.framing", "F2"],
            ),
        ],
    )
    para = with_core(written, contract, frame)
    assert [s.text for s in para.sentences][1:] == [written.sentences[1].text, answer]
    assert para.sentences[2].role == "qualification" and frame.trusted(para.sentences[2])
    # Left out by the writer, it follows the objection.
    dropped = written.model_copy(update={"sentences": written.sentences[:2]})
    assert with_core(dropped, contract, frame).sentences[2].text == answer
    # v123: the writer copied code's answer word for word: the sentence is code's, so no check
    # takes it for the writer's and asks for a mend no writer can make.
    copied = written.model_copy(
        update={
            "sentences": [
                *written.sentences[:2],
                written.sentences[2].model_copy(update={"text": answer}),
            ]
        }
    )
    kept = with_core(copied, contract, frame)
    assert kept.sentences[2].origin == "code" and frame.trusted(kept.sentences[2])


def _limits_frame() -> Frame:
    frame = _frame()

    def st(sid, kind, text):
        return Statement(statement_id=sid, type=kind, status="approved", text=text)

    frame.statements = {
        "C1": st("C1", "conclusion", "First-semester results add information to enrolment data."),
        "LIM-time": st(
            "LIM-time",
            "limitation",
            "The test set is not later than the training set, so the splits do not show "
            "performance in later periods.",
        ),
        "LIM-courses": st(
            "LIM-courses",
            "limitation",
            "Students share courses and cohorts, which violates the independence assumption.",
        ),
        "N-late": st("N-late", "note", "A fifth of flagged dropouts sat no exam before the flag."),
    }
    return frame


def test_a_limitations_closing_bounds_the_claim_by_its_own_limit_not_another_paragraphs():
    from logos_writing.paper import closing_limit_problems

    frame = _limits_frame()

    def para(pid, limit, closing):
        return DraftParagraph(
            paragraph_id=pid,
            sentences=[
                Sentence(text=frame.statements[limit].text, statements=[limit]),
                Sentence(text=closing, statements=["C1"]),
            ],
        )

    first = para("limitations-1", "LIM-time", "The gain therefore holds only within these splits.")
    second = para(
        "limitations-2",
        "LIM-courses",
        "The gain therefore holds within these splits, not for later periods.",
    )
    told = closing_limit_problems([first, second], frame)
    assert len(told) == 1 and told[0].startswith("limitations-2.s2")
    own = para(
        "limitations-2",
        "LIM-courses",
        "The gain therefore holds where courses are resampled as a whole.",
    )
    assert closing_limit_problems([first, own], frame) == []


def test_a_point_another_paragraph_makes_is_found_when_a_discussion_sentence_says_it_again():
    from logos_writing.paper import said_elsewhere

    frame = _limits_frame()
    sentences = [
        (
            "limitations-1.s1",
            Sentence(text=frame.statements["LIM-time"].text, statements=["LIM-time"]),
        ),
        (
            "discussion-2.s1",
            Sentence(
                text="The test set was not later than the training set, so performance in later "
                "periods is not shown.",
                statements=["C1"],
            ),
        ),
        (
            "discussion-2.s2",
            Sentence(text="Smith (2020) reported performance in later periods.", statements=[]),
        ),
    ]
    found = said_elsewhere(sentences, frame)
    assert [(s, x) for s, x, _ in found] == [("discussion-2.s1", "LIM-time")]


def test_an_implication_for_later_use_is_conditional_when_test_sets_were_not_later():
    from logos_writing.paper import untested_use_problems

    timed = {"LIM-time-split": object()}
    use = "Within this setting, the team can use the ranking to plan next year's outreach."
    assert untested_use_problems(use, timed)
    for fine in (
        "If the gain holds on later data, the team could use the ranking to plan outreach.",
        "The ranking is worth testing on later cohorts before the team relies on it.",
        "The team could use the ranking for outreach once a prospective check confirms it.",
    ):
        assert untested_use_problems(fine, timed) == [], fine
    # Test sets later than the training sets tested later use: no condition is asked.
    assert untested_use_problems(use, {}) == []


def test_an_exhibit_is_named_bare_or_pointed_to_in_brackets_never_both():
    from logos_writing.paper import bracketed_object_problems

    assert bracketed_object_problems("The models' values are shown in ({{tab:models}}).")
    for fine in (
        "GB-ES1 had the highest recall ({{tab:models}}).",
        "As {{tab:models}} shows, GB-ES1 had the highest recall.",
        "The values are shown in {{tab:models}}.",
    ):
        assert bracketed_object_problems(fine) == [], fine


def test_the_introduction_says_what_was_tested_in_codes_sentence_with_each_prediction():
    from logos_writing.paper import with_core

    frame = _frame()
    planned = [
        h.hypothesis_id
        for h in frame.evidence.pkg.protocol.specification.hypotheses
        if h.status == "planned"
    ]
    for h in planned:
        frame.statements[h] = Statement(statement_id=h, type="hypothesis", status="tested")
    plan = SentencePlan(role="method", statements=planned)
    contract = ParagraphContract(
        paragraph_id="introduction-3",
        job="j",
        moves=["question"],
        sentences=[SentencePlan(role="topic", statements=["C1"]), plan],
    )
    core = frame.core_of(plan, "introduction-3")
    # Each prediction keeps its direction and threshold, under its label, and the models are
    # named in words (the stored run: "We planned comparisons of … (H1)").
    assert core.startswith("We tested whether ") and all(f"({h})" in core for h in planned)
    assert "higher" in core and "GB-ES1" not in core
    written = DraftParagraph(
        paragraph_id="introduction-3",
        sentences=[
            Sentence(text="The point.", role="topic", statements=["C1"]),
            Sentence(text="We planned comparisons (H1).", role="method", statements=planned[:1]),
            Sentence(text="We also tested H2.", role="method", statements=planned[1:]),
        ],
    )
    para = with_core(written, contract, frame)
    assert [s.text for s in para.sentences] == ["The point.", core]
    assert frame.trusted(para.sentences[1])
    # Outside the Introduction a sentence on the hypotheses is the writer's.
    assert frame.core_of(plan, "discussion-1") is None


def test_the_conclusion_names_what_it_leaves_open_in_codes_sentence_without_reasons():
    from logos_writing.paper import with_core

    frame = _frame()
    deferred = [
        h.hypothesis_id
        for h in frame.evidence.pkg.protocol.specification.hypotheses
        if h.status != "planned"
    ]
    assert deferred
    for h in deferred:
        frame.statements[h] = Statement(statement_id=h, type="hypothesis", status="deferred")
    plan = SentencePlan(role="further_research", statements=deferred)
    contract = ParagraphContract(
        paragraph_id="conclusion-1", job="j", moves=["open"], sentences=[plan]
    )
    core = frame.core_of(plan, "conclusion-1")
    # Each by its label; why each was put off is Methods' (the stored run gave H3's reason
    # for all three).
    assert all(f"({h})" in core for h in deferred) and "because" not in core
    written = DraftParagraph(
        paragraph_id="conclusion-1",
        sentences=[
            Sentence(
                text="These remain open because the data lack entry year.",
                role="further_research",
                statements=deferred,
            )
        ],
    )
    para = with_core(written, contract, frame)
    assert [s.text for s in para.sentences] == [core] and frame.trusted(para.sentences[0])


def test_a_term_is_measured_by_a_metric_not_defined_as_it():
    from logos_writing.paper import term_as_metric_problems

    frame = _frame()
    frame.key_terms = ["risk ranking", "recall at 20% flagged"]
    # The stored run: a ranking defined as a share of students.
    said = "Here, risk ranking means recall among the top fifth of students flagged."
    assert any("measured by" in p for p in term_as_metric_problems(said, frame))
    fine = (
        "Here, the risk ranking is the order of students by risk, measured by recall at 20% "
        "flagged."
    )
    assert term_as_metric_problems(fine, frame) == []


def test_a_verdict_typed_without_a_verb_is_still_typed():
    from logos_writing.paper import typed_verdict_problems

    frame = _frame()
    said = (
        "First-semester results suggest improved recall, with H1 supported and H2 and H4 not "
        "shown within the tested splits."
    )
    assert typed_verdict_problems(said, frame.ledger)
    # A model's name that ends in a digit is no label.
    assert not typed_verdict_problems("GB-ES1 supported the ranking task for H1.", frame.ledger)


def test_the_results_topic_that_reports_a_planned_result_is_codes_sentence():
    from logos_writing.paper import DraftParagraph, ParagraphContract, Sentence, with_core

    frame = _frame()
    plan = SentencePlan(role="topic", statements=["F1"], keys=["H1.verdict", "A1", "A1.ci"])
    code = frame.core_of(plan, "results-2")
    assert code and "{{A1}}" in code and "{{A1.ci}}" in code and "{{H1.verdict}}" in code
    # Only in the Results: elsewhere a topic says what the paragraph argues.
    assert frame.core_of(plan, "discussion-1") is None
    # The writer's topic gave the interval without the estimate: code's sentence takes its place,
    # as the topic, so the result is printed once and whole.
    partial = Sentence(
        text="The gain had a 95% interval of {{A1.ci}}; H1 was {{H1.verdict}}.",
        role="topic",
        statements=["F1"],
    )
    after = Sentence(text="The gain held under the course-level check.", role="qualification")
    contract = ParagraphContract(
        paragraph_id="results-2",
        job="Report H1.",
        moves=["report"],
        sentences=[plan, SentencePlan(role="qualification")],
    )
    out = with_core(
        DraftParagraph(paragraph_id="results-2", sentences=[partial, after]), contract, frame
    )
    assert [(s.text, s.role, s.origin) for s in out.sentences] == [
        (code, "topic", "code"),
        (after.text, "qualification", "model"),
    ]


def test_the_plan_says_the_main_point_only_where_the_story_places_it():
    # v128 planned the main point seven times: the Discussion's answer, the close of its first
    # reason and its comparison, and every Limitations paragraph.
    from logos_writing.paper import shape_problems

    frame = _frame()
    frame.story = StoryNeeds(message="C1")
    frame.statements["LIM1"] = Statement(statement_id="LIM1", type="limitation", status="bounded")
    frame.statements["LIM2"] = Statement(statement_id="LIM2", type="limitation", status="bounded")

    def para(pid, *plans):
        return ParagraphContract(
            paragraph_id=pid,
            job="j",
            moves=["m"],
            sentences=[SentencePlan(role=r, statements=list(x)) for r, x in plans],
        )

    discussion = [
        para("discussion-1", ("topic", ["C1"]), ("evidence", ["F1"])),
        para("discussion-2", ("topic", ["F1"]), ("summary", ["C1"])),
    ]
    (told,) = [p for p in shape_problems("discussion", discussion, frame) if "main point" in p]
    assert told.startswith("paragraph discussion-2.s2: carries the main point C1")
    twice = [para("introduction-1", ("topic", ["C1"]), ("point", ["C1"]))]
    assert any("introduction-1.s2" in p for p in shape_problems("introduction", twice, frame))
    # The Limitations: only the last paragraph closes on what of the claim still stands, and
    # every other ends on what its own threat bounds, carrying no claim.
    limits = [
        para("limitations-1", ("topic", ["LIM1"]), ("qualification", ["C1"])),
        para("limitations-2", ("topic", ["LIM2"]), ("evidence", ["LIM2"])),
    ]
    found = shape_problems("limitations", limits, frame)
    assert any(p.startswith("paragraph limitations-1.s2: carries the claim C1") for p in found)
    assert any(p.startswith("paragraph limitations-2: end with the sentence") for p in found)
    fixed = [
        para("limitations-1", ("topic", ["LIM1"]), ("qualification", ["LIM1"])),
        para("limitations-2", ("topic", ["LIM2"]), ("qualification", ["C1"])),
    ]
    assert not [
        p for p in shape_problems("limitations", fixed, frame) if "claim" in p or "main point" in p
    ]


def test_two_answers_code_words_alike_are_one_sentence_however_often_the_paragraph_is_placed():
    # v126 and v128 said code's answer to "no clear difference means no effect" twice in a row,
    # one per unsettled result, in one form: the two are one sentence.
    from logos_writing.paper import joined_answers

    frame = _frame()
    tail = (
        ", but its interval includes zero, so a difference as large as its upper end, in the "
        "predicted direction, cannot be ruled out: the result is no clear difference, not "
        "evidence of none."
    )
    frame.answers = {
        "ACK-F2.framing": "The estimate of the gain below − above the median went against the "
        "direction H2 predicted" + tail,
        "ACK-F3.framing": "The estimate of GB-E − LR-E went in the direction H4 predicted" + tail,
    }
    objection = Sentence(
        text="A reader may take no clear difference to mean no effect.",
        role="topic",
        statements=["ACK-F2.framing", "ACK-F3.framing"],
    )
    answers = [
        Sentence(text=frame.answers[a], role="qualification", origin="code", statements=[a, f])
        for a, f in (("ACK-F2.framing", "F2"), ("ACK-F3.framing", "F3"))
    ]
    (said, joint) = joined_answers([objection, *answers], frame)
    assert joint.text.startswith(
        "The estimate of the gain below − above the median went against the direction H2 "
        "predicted, and the estimate of GB-E − LR-E went in the direction H4 predicted, but each "
        "interval includes zero, so a difference as large as either upper end"
    )
    assert joint.text.endswith("each result is no clear difference, not evidence of none.")
    assert joint.statements == ["ACK-F2.framing", "F2", "ACK-F3.framing", "F3"]
    assert frame.trusted(joint)
    # Placed again, the joint sentence stays as it is; answers that end otherwise stay two.
    assert joined_answers([said, joint], frame) == [said, joint]
    frame.answers["ACK-F3.framing"] = "The estimate of GB-E − LR-E was exactly zero; because its "
    frame.answers["ACK-F3.framing"] += "interval includes zero, the result is no clear difference."
    other = answers[1].model_copy(update={"text": frame.answers["ACK-F3.framing"]})
    assert len(joined_answers([objection, answers[0], other], frame)) == 3


def test_a_paragraph_placed_again_keeps_codes_joint_answer_as_it_was():
    from logos_writing.paper import with_core

    frame = _frame()
    tail = (
        ", but its interval includes zero, so a difference as large as its upper end, in the "
        "predicted direction, cannot be ruled out: the result is no clear difference, not "
        "evidence of none."
    )
    for h, f in (("H2", "F2"), ("H4", "F3")):
        frame.statements[f] = Statement(statement_id=f, type="finding", status="inconclusive")
        frame.statements[f"ACK-{f}.framing"] = Statement(
            statement_id=f"ACK-{f}.framing",
            type="acknowledgment",
            status="approved",
            links_from=[f],
        )
        frame.answers[f"ACK-{f}.framing"] = f"The estimate for {h} went one way" + tail
    contract = ParagraphContract(
        paragraph_id="discussion-3",
        job="j",
        moves=["answer"],
        sentences=[
            SentencePlan(role="topic", statements=["ACK-F2.framing", "ACK-F3.framing"]),
            SentencePlan(role="qualification", statements=["ACK-F2.framing", "F2"]),
            SentencePlan(role="qualification", statements=["ACK-F3.framing", "F3"]),
        ],
    )
    written = DraftParagraph(
        paragraph_id="discussion-3",
        sentences=[
            Sentence(
                text="A reader may take no clear difference for no effect.",
                role="topic",
                statements=["ACK-F2.framing", "ACK-F3.framing"],
            ),
            Sentence(
                text="Both went one way.", role="qualification", statements=["ACK-F2.framing", "F2"]
            ),
            Sentence(
                text="Both stayed open.", role="qualification", statements=["ACK-F3.framing", "F3"]
            ),
        ],
    )
    once = with_core(written, contract, frame)
    assert len(once.sentences) == 2 and frame.trusted(once.sentences[1])
    assert with_core(once, contract, frame) == once


def test_a_claim_carried_to_other_settings_of_the_kind_the_record_names_is_caught():
    """The places a claim may not be carried to include the setting the record states, in the
    record's own noun, not only the nouns of a fixed list."""
    from logos_writing.paper import scope_problems
    from logos_writing.steps.axis import wider as axis_wider
    from logos_writing.style import setting_nouns
    from logos_writing.verify import wide

    settings = tuple(
        setting_nouns(
            "Students who entered one of 17 degrees at one Portuguese polytechnic, 2008/09"
        )
    )
    assert settings == ("polytechnic(?:e?s)?",)
    said = "The first-semester record flags dropout in other polytechnics."
    assert scope_problems(said, [], ()) == []
    assert scope_problems(said, [], settings)
    assert axis_wider(settings).search(said) and not axis_wider().search(said)
    assert wide(settings).search(said) and not wide().search(said)
    # a record that states no setting adds nothing; the places of every field still count
    assert setting_nouns("all rows") == []
    assert scope_problems("It holds in other institutions.", [], ())


def test_the_introduction_and_related_work_read_only_the_values_their_statements_carry():
    """They report none of the study's results, so their writers are not given the whole ledger;
    the rule on what each section prints is unchanged."""
    from logos_writing.paper import printable, reading_little, recalling
    from logos_writing.steps.common import ledger_lines

    frame = _frame()
    for section in ("introduction", "related_work"):
        allowed = printable(section, [], [], frame, reading_little(frame))
        assert allowed is not None and not allowed & set(frame.ledger)
        assert len(ledger_lines(frame.evidence, allowed)) < len(ledger_lines(frame.evidence))
        assert section not in recalling(frame) and printable(section, [], [], frame) is None
    assert printable("results", [], [], frame, reading_little(frame)) is None


def test_the_venue_s_profile_says_which_sections_discuss_the_results_without_reporting_them():
    """The Discussion, the Limitations and the Conclusion: each names a result in words and
    prints no value another section reports. The profile marks them; no list in code does."""
    from logos_writing.paper import printable, recalling

    frame = _frame()
    marked = [s.section_id for s in frame.profile.sections if s.recalls_results]
    assert recalling(frame) == tuple(marked)
    assert set(marked) == {"discussion", "limitations", "conclusion"}
    assert printable("conclusion", [], [], frame) is not None
    assert (
        printable("results", [], [], frame) is None and printable("methods", [], [], frame) is None
    )


def test_a_comparison_may_state_its_source_s_figures_and_no_other_sentence_may():
    """A comparison with prior work states what the source reported with the figures the
    source's own sentence gives. Only a sentence that carries the comparison may type them, and
    only as that sentence gives them."""
    from logos_writing.cards import CardAtom
    from logos_writing.tokens import TypedNumbers

    frame = _frame()
    frame.allowed = TypedNumbers()
    quote = "The ROC-AUC values were 0.836, 0.917 and 0.935, respectively."
    frame.atoms = [CardAtom("CARD:c1.finding1", "c1", "feng2026", "finding", quote, quote)]
    frame.statements["CMP1"] = Statement(
        statement_id="CMP1", type="comparison", status="supported", sources=["feng2026"]
    )

    def typed(text: str, **kw) -> list[str]:
        return [p for p in frame.text_problems("s", text, **kw) if "typed numbers" in p]

    said = "Feng (2026) reported ROC-AUC values of 0.836 and 0.917."
    assert "0.836" in typed(said)[0]
    assert typed(said, statements=["CMP1"]) == []
    assert typed(said, sources=["feng2026"]) == []
    # A figure the source's sentence does not give is typed by no one: not rounded, not derived.
    (told,) = typed("Feng (2026) reported a rise of 0.081, from 0.84.", statements=["CMP1"])
    assert "0.081" in told and "0.84" in told
    # A sentence that carries no comparison types none of them, though it cites the source.
    assert frame.source_figures(["F1"]) == set()


def test_a_comparison_keeps_its_source_s_figures_when_its_wording_is_approved():
    """v140: the comparisons were worded with their sources' figures and the approval took them
    out ("reporting an AUC;"), since it held a comparison to the rule of every other claim."""
    from logos_writing.cards import CardAtom
    from logos_writing.steps.evaluate import Approved, approval_problems
    from logos_writing.tokens import TypedNumbers

    frame = _frame()
    frame.allowed = TypedNumbers()
    quote = "We observe a substantial increase, reaching an AUC of 0.86."
    frame.atoms = [CardAtom("CARD:c1.finding1", "c1", "behr2020", "finding", quote, quote)]
    text = (
        "Behr et al. (2020) reported an AUC of 0.86; this study found a difference in recall of "
        "{{A1}}."
    )
    cmp1 = Statement(
        statement_id="CMP1", type="comparison", status="proposed", text=text, sources=["behr2020"]
    )
    frame.statements["CMP1"] = cmp1
    worded = Approved(statement_id="CMP1", approved_text=text, negation="")
    assert not [p for p in approval_problems(worded, cmp1, "indicate", "", frame) if "typed" in p]
    # A figure its source does not give is still typed by no one.
    other = Approved(statement_id="CMP1", approved_text=text.replace("0.86", "0.91"), negation="")
    assert [p for p in approval_problems(other, cmp1, "indicate", "", frame) if "typed" in p]


def test_a_section_written_free_is_planned_for_what_it_carries_not_where_each_sentence_stands():
    frame = _frame()
    discussion = OutlineSection(
        section_id="discussion", purpose="p", moves=["answer"], statements=["F1", "C1"]
    )
    # An evidence sentence with nothing to show breaks a placement rule of the planned path.
    loose = SectionContracts(
        paragraphs=[
            ParagraphContract(
                paragraph_id="discussion-1",
                job="Answer it.",
                moves=["answer"],
                sentences=[SentencePlan(role="evidence", statements=["F1", "C1"])],
            )
        ]
    )
    assert any(
        "an evidence sentence shows" in p for p in contract_problems(loose, discussion, frame, [])
    )
    # Written free, the writer places its own sentences: only what the section carries counts.
    assert contract_problems(loose, discussion, frame, [], placement=False) == []
    short = loose.model_copy(
        update={
            "paragraphs": [
                loose.paragraphs[0].model_copy(
                    update={"sentences": [SentencePlan(role="evidence", statements=["F1"])]}
                )
            ]
        }
    )
    left = contract_problems(short, discussion, frame, [], placement=False)
    assert left == ["statements allocated here but carried by no paragraph: ['C1']"]


def test_a_reworded_claim_is_negated_in_its_own_words_not_the_statements_first_ones():
    """I16: the researcher reworded C1 at the lock and its negation, turning the new words, was
    refused until it kept the words of the statement's first wording."""
    from logos_writing.steps.evaluate import Approved, approval_problems

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    c1 = Statement(
        statement_id="C1",
        type="conclusion",
        status="proposed",
        text="Cohort features and grades can matter differently for recall on this benchmark.",
    )
    worded = (
        "The findings suggest that early grades carried most of the recall gain of GB-E over LR-E "
        "because the cohort features added little."
    )
    turned = Approved(
        statement_id="C1",
        approved_text=worded,
        negation=worded.replace("carried most of", "did not carry most of"),
    )
    told = approval_problems(turned, c1, "suggest", "on this benchmark", frame)
    assert not any("negation turns this claim" in p for p in told), told


def test_the_abstract_names_no_number_of_studies_the_paper_cites_more_than():
    """Read alone, "the five studies reviewed did not report …" gives the reader five as all the
    paper read, where COIL's cites seventeen."""
    from types import SimpleNamespace

    from logos_writing.paper import abstract_scope

    def frame(carded: int, cited: int):
        return SimpleNamespace(
            cards=["card"] if carded else [],
            sources=[
                SimpleNamespace(key=f"s{n}", card_id=f"c{n}" if n < carded else None)
                for n in range(cited)
            ],
            statements={},
            research_gaps=[],
        )

    said = "It is not known whether it helps, among the five studies reviewed."
    assert abstract_scope(said, frame(5, 17)) == (
        "It is not known whether it helps, among the studies reviewed."
    )
    assert abstract_scope("The 5 reviewed studies differ.", frame(5, 17)) == (
        "The reviewed studies differ."
    )
    # five that are all it cites are said as five, and another number is no scope
    assert abstract_scope(said, frame(5, 5)) == said
    assert abstract_scope("Five models were fitted.", frame(5, 17)) == "Five models were fitted."


def test_a_value_takes_the_scale_of_codes_own_sentence_before_that_of_a_table():
    """COIL run 7: the Methods code writes said 6.0% and Table 1 held the share as a fraction, so
    code left the Results' 0.060 as it was, and the paper's last check sent the paragraph back for
    printing one value two ways."""
    from logos_writing.paper import code_scales

    frame = _frame()
    code = "Of the flagged dropouts, {{A5|pct}} sat no evaluation."
    frame.core, frame.shown = {code}, {"tab:main": {"A5"}}
    paper = _paper(code, origin="code")
    paper.sections[0].paragraphs.append(
        DraftParagraph(
            paragraph_id="results-2",
            sentences=[Sentence(text="The share was {{A5}} (95% interval {{A5.ci}}).")],
        )
    )
    fixed = unify_scales(paper, frame)
    # its interval goes with it
    assert _texts(fixed)[1] == "The share was {{A5|pct}} (95% interval {{A5.ci|pct}})."
    assert scale_problems(fixed.texts(), code_scales(fixed, frame)) == []


def test_the_abstract_is_told_the_names_and_the_setting_its_first_sentence_is_held_to():
    """COIL run 7: told every key term, the writer opened on the measure the check refuses; not
    told the approved setting, it made up a need of its own, refused in three abstracts."""
    from logos_writing.paper import opens_the_abstract

    frame = _frame()
    metric = frame.evidence.pkg.protocol.specification.metrics[0].name
    frame.key_terms = [metric, "student dropout"]
    assert opens_the_abstract(frame) == {"first_sentence_names": ["student dropout"]}
    frame.statements["BG1"] = Statement(
        statement_id="BG1", type="background", status="established", text="x", sources=["k"]
    )
    frame.statements["BG-case"] = Statement(
        statement_id="BG-case",
        type="background",
        status="established",
        text="Advisers choose whom to call.",
        approved_text="Advisers choose whom to call each term.",
    )
    assert opens_the_abstract(frame)["setting"] == "Advisers choose whom to call each term."
    # a study whose only key terms are its measures may open on one
    frame.key_terms = [metric]
    assert opens_the_abstract(frame)["first_sentence_names"] == [metric]


def test_a_keyword_the_paper_does_not_use_is_left_out_while_enough_remain():
    """COIL run 7: "insurance prediction", one keyword of five, was the only fault of a title and
    abstract written again whole."""
    from logos_writing.paper import keywords_that_stand

    frame = _frame()
    body = ["Student dropout was ranked by gradient boosting on admission grades."]
    good = ["student dropout", "gradient boosting", "admission grades"]
    assert keywords_that_stand([*good, "retention policy"], "T", body, frame) == good
    # Never fewer than a paper gives: what is left goes back to its writer.
    short = ["student dropout", "gradient boosting", "retention policy"]
    assert keywords_that_stand(short, "T", body, frame) == short


def test_code_puts_a_locked_statement_in_the_section_it_belongs_in():
    """COIL run 52a0fa62: the outline was written again whole to add two ids to Related work."""
    from logos_writing.paper import Outline, in_their_homes, out_of_place

    frame = _frame()
    frame.statements["GAP1"] = Statement(statement_id="GAP1", type="gap", status="established")
    frame.statements["Q1"] = Statement(statement_id="Q1", type="question", status="established")
    outline = Outline(
        working_title="First-semester results and dropout",
        storyline=["Q1", "F1"],
        contributions=["c"],
        sections=[
            OutlineSection(section_id="introduction", purpose="p", moves=[], statements=["Q1"]),
            OutlineSection(section_id="results", purpose="p", moves=[], statements=[]),
        ],
    )
    frozen = ["GAP1", "Q1", "F1"]
    assert dict(out_of_place(outline, frame, frozen)) == {"GAP1": "introduction", "F1": "results"}
    placed = in_their_homes(outline, frame, frozen)
    assert placed.section("introduction").statements == ["Q1", "GAP1"]
    assert placed.section("results").statements == ["F1"]
    assert out_of_place(placed, frame, frozen) == []


def test_a_sentence_that_reads_one_result_as_equivalent_has_told_the_two_apart():
    """COIL run 52a0fa62: "… a worse Brier score than …, while ROC AUC remained practically
    equivalent" went back twice for a direction it gives only the first."""
    from logos_writing.paper import TOLD_APART

    for said in (
        "It scored worse, while ranking stayed practically equivalent.",
        "It scored worse, and the ranking difference lay within the prespecified margin.",
        "It scored worse; the other interval included zero.",
    ):
        assert TOLD_APART.search(said)
    assert not TOLD_APART.search("It scored worse and ranked worse.")


def test_what_a_cited_study_found_is_said_in_its_own_terms():
    """COIL run 7: "self-organizing maps outperformed k-means [@…]" was refused by this study's
    hypotheses."""
    from logos_writing.paper import reports_a_source

    prior = Statement(statement_id="BG1", type="background", status="established", sources=["k"])
    finding = Statement(statement_id="F1", type="finding", status="supported")
    assert reports_a_source("Self-organizing maps outperformed k-means [@k].", [prior])
    assert not reports_a_source("Self-organizing maps outperformed k-means.", [prior])
    assert not reports_a_source("Our model outperformed theirs [@k].", [prior])
    assert not reports_a_source("It outperformed theirs by {{A1}} [@k].", [prior])
    assert not reports_a_source("It outperformed theirs [@k].", [prior, finding])


def test_a_data_sets_own_name_and_a_compound_that_opens_a_sentence_are_no_abbreviations():
    from logos_writing.paper import abbreviation_problems, data_names

    frame = _frame()
    (data, *rest) = frame.evidence.pkg.provenance.data
    named = data.model_copy(update={"name": "COIL 2000"})
    provenance = frame.evidence.pkg.provenance.model_copy(update={"data": [named, *rest]})
    frame.evidence.pkg = frame.evidence.pkg.model_copy(update={"provenance": provenance})
    assert data_names(frame) == {"COIL"}
    said = [("results-1.s1", Sentence(text="On COIL 2000 the ranking held."))]
    assert abbreviation_problems("results", said, frame) == []
