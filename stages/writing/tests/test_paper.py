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

from .support.data import erp_bytes, erp_within_ceiling_bytes


def _frame(erp: bytes | None = None) -> Frame:
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp or erp_bytes()))
    statements = {
        "F1": Statement(statement_id="F1", type="finding", status="supported", keys=["A1"]),
        "C1": Statement(statement_id="C1", type="conclusion", status="supported"),
    }
    return Frame(evidence, GENERIC, [], set(), set(), statements)


def _paragraph(pid: str, moves: list[str], statements=(), needs=()) -> ParagraphContract:
    return ParagraphContract(
        paragraph_id=pid,
        job="Describe it.",
        moves=moves,
        sentences=[SentencePlan(role="method", statements=list(statements))],
        needs=list(needs),
    )


def test_every_move_of_a_section_needs_a_paragraph_that_can_be_written():
    data = OutlineSection(
        section_id="data", purpose="The data.", moves=["source", "exclusions"], statements=[]
    )
    blocked = SectionContracts(
        paragraphs=[
            _paragraph("data-1", ["source"]),
            _paragraph("data-2", ["exclusions"], needs=["no statement allocated"]),
        ]
    )
    problems = contract_problems(blocked, data, _frame(), [])
    assert len(problems) == 1 and problems[0].startswith("moves ['exclusions'] are made by no")
    whole = SectionContracts(
        paragraphs=[_paragraph("data-1", ["source"]), _paragraph("data-2", ["exclusions"])]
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
    assert required_verdicts(frame.evidence.judgements) == ["H1", "H2", "H4"]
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
    once = [told[0], ("conclusion-1.s4", Sentence(text="The gain difference was {{A2}}."))]
    assert said_once_problems("conclusion", once, frame) == []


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
    assert ceiling_statements(_frame().evidence) == []  # a run passes the stated ceiling
    told = {st.statement_id: st for st in ceiling_statements(frame.evidence)}
    assert set(told) == {"N-ceiling", "LIM-ceiling"}
    assert told["LIM-ceiling"].analysis_ids == ["SA"]
    # An analysis the researcher left out of the paper is not named.
    assert [st.statement_id for st in ceiling_statements(frame.evidence, ["SA"])] == ["N-ceiling"]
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
    assert any("semicolon" in p for p in approval_problems(flat, c1, "suggest", q, frame))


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
        "paragraph limitations-1.s2",
        "paragraph limitations-1.s4",
    ]
    assert "LIM-site" in problems[0] and "a paragraph of its own" in problems[0]
    # One threat: its limits open the paragraph, and the qualification bounds the claim.
    one = _arc(
        "limitations-1",
        ("topic", ["LIM-time", "LIM-site"]),
        ("evidence", []),
        ("qualification", ["F1"]),
    )
    assert shape_problems("limitations", [one], frame) == []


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
    assert scoped_gap("No study tested it.", 1).endswith("among the one study reviewed.")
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
    from logos_writing.paper import typed_verdict_problems
    from logos_writing.steps.axis import deferred_text

    ledger = _frame().ledger
    for reason, said in (
        ("The data has no entry year", "H3 was {{H3.verdict}}: The data has no entry year"),
        ("Deferred in the plan", "H3 was {{H3.verdict}} in the plan"),
    ):
        assert deferred_text("H3", reason) == said
        assert typed_verdict_problems(said, ledger) == []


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
