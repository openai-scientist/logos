import dataclasses
import re
from types import SimpleNamespace

from logos_contract import ResearchCase
from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.argument import (
    WARRANT_QUESTIONS,
    Edge,
    Exchange,
    Graph,
    Node,
    Statement,
    ToulminCard,
    questions_of,
)
from logos_writing.evidence import build_evidence
from logos_writing.journal import GENERIC
from logos_writing.paper import (
    DraftParagraph,
    Frame,
    ParagraphContract,
    Sentence,
    SentencePlan,
    StoryNeeds,
    paragraph_problems,
    role_count_problems,
    story_contract_problems,
    story_sentence_problems,
    typed_numbers,
)
from logos_writing.story import (
    Ack,
    ProblemFrame,
    Reason,
    StoryChoice,
    StoryPlan,
    WarrantUse,
    acknowledgments,
    argued,
    build_story,
    choice_problems,
    claim_candidates,
    claim_kind,
    consequence_premises,
    deferred_gap,
    key_term_problems,
    reader_of,
    soft_reasons,
    term_candidates,
    topic_terms,
)

from .support.data import case_dict, erp_bytes

CASE = ResearchCase.model_validate(case_dict())


def _st(sid: str, type_: str, text: str = "", **kw) -> Statement:
    return Statement(
        statement_id=sid, type=type_, status=kw.pop("status", "supported"), text=text, **kw
    )


def _frame() -> Frame:
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    statements = {
        "Q1": _st("Q1", "question", "Does the first-semester record add to enrolment information?"),
        "GAP1": _st("GAP1", "gap", "How much first-semester results add remains open."),
        "BG1": _st("BG1", "background", "Dropout has been predicted from early records."),
        "H1": _st("H1", "hypothesis", "GB-ES1 beats GB-E.", hypothesis_id="H1"),
        "H3": _st("H3", "hypothesis", "The gain holds over time.", status="deferred"),
        "F1": _st(
            "F1", "finding", "GB-ES1 improved recall by {{A1}}.", keys=["A1"], hypothesis_id="H1"
        ),
        "F2": _st("F2", "finding", "H2 was not shown.", status="inconclusive", hypothesis_id="H2"),
        "C1": _st(
            "C1",
            "conclusion",
            "Adding the first-semester record improves the ranking.",
            links_from=["F1"],
        ),
        "IMP1": _st("IMP1", "implication", "The team could consider first-semester inputs."),
    }
    return Frame(evidence, GENERIC, [], set(), set(), statements)


def _graph() -> Graph:
    nodes = [Node(node_id=x, kind="I") for x in ("C1", "F1", "D:A1")]
    nodes += [Node(node_id="RA:C1", kind="RA"), Node(node_id="RA:F1", kind="RA")]
    edges = [
        Edge(source="F1", target="RA:C1"),
        Edge(source="RA:C1", target="C1"),
        Edge(source="D:A1", target="RA:F1"),
        Edge(source="RA:F1", target="F1"),
    ]
    return Graph(nodes=nodes, edges=edges, context=[])


def _x(claim: str, cq: str, outcome: str, **kw) -> Exchange:
    return Exchange(
        exchange_id=f"{claim}.{cq}",
        claim_id=claim,
        cq_id=cq,
        critic="scope",
        question="?",
        outcome=outcome,
        **kw,
    )


def _choice(**kw) -> StoryChoice:
    base = dict(
        consequence_source="R:case.intent",
        consequence_span="Decide whether the tutoring team can rely on a first-semester early "
        "warning list",
        key_terms=["Recall at 20% flagged"],
        topic="We studied early warning of dropout,",
        question="to find out whether the first-semester record adds to enrolment information,",
        significance="so that the tutoring team can decide whether to rely on a first-semester "
        "early warning list.",
    )
    return StoryChoice(**{**base, **kw})


def test_a_claim_past_the_record_is_argued_on_its_warrant_and_a_finding_on_its_definition():
    frame = _frame()
    conclusion = [q.cq_id for q in questions_of(frame.statements["C1"])]
    assert set(q.cq_id for q in WARRANT_QUESTIONS) <= set(conclusion)
    assert "definition" in conclusion
    finding = [q.cq_id for q in questions_of(frame.statements["F1"])]
    assert "definition" in finding and "warrant_field" not in finding


def test_the_story_reads_the_main_point_and_its_reasons_off_the_locked_argument():
    frame = _frame()
    story = build_story(frame, CASE, _graph(), [], [], _choice())
    assert story.message == "C1"
    assert [(r.statement_id, r.supports, r.evidence) for r in story.reasons] == [
        ("F1", "C1", ["A1"])
    ]
    assert story.problem.condition == "GAP1" and story.problem.context == ["BG1"]
    assert story.significance == "IMP1" and story.further_research == ["H3"]
    # The intent asks for a decision: the reader expects something to act on.
    assert story.reader.expects == "practical" and story.three_step.kind == "applied"
    assert story.reader.field == "education"


def test_why_the_study_expected_its_hypotheses_is_no_common_ground():
    from logos_writing.journal import REASONS_BACKGROUND

    frame = _frame()
    frame.statements[REASONS_BACKGROUND] = Statement(
        statement_id=REASONS_BACKGROUND,
        type="background",
        text="We expected the first-semester record to help.",
        status="established",
    )
    story = build_story(frame, CASE, _graph(), [], [], _choice())
    assert story.problem.context == ["BG1"] and story.ocar.opening == ["BG1"]


def test_a_consequence_is_copied_from_a_premise_or_left_out_never_invented():
    frame = _frame()
    premises = consequence_premises(frame, CASE)
    candidates = ["Recall at 20% flagged"]
    question = frame.statements["Q1"].text
    assert choice_problems(_choice(), premises, candidates, question) == []
    made_up = _choice(consequence_span="society loses trust in universities")
    assert choice_problems(made_up, premises, candidates, question)
    none = _choice(consequence_source="", consequence_span="", significance="so that readers know")
    # The intent says what the researchers will decide: the consequence is there to be copied.
    assert any("R:case.intent" in p for p in choice_problems(none, premises, candidates, question))
    quiet = {k: v for k, v in premises.items() if k != "R:case.intent"}
    assert choice_problems(none, quiet, candidates, question) == []
    story = build_story(frame, CASE, _graph(), [], [], none)
    assert story.problem.consequence is None
    assert "the paper does not yet say why a reader should care" in story.warnings


def test_key_terms_come_from_the_candidates_code_offers():
    frame = _frame()
    candidates = term_candidates(frame, frame.statements, "C1")
    # A metric is offered as it reads inside a sentence.
    assert "recall at 20% flagged" in candidates
    assert not {"students", "model", "prediction"} & {c.lower() for c in candidates}
    told = choice_problems(
        _choice(key_terms=["a great new idea"]),
        consequence_premises(frame, CASE),
        candidates,
        frame.statements["Q1"].text,
    )
    assert any("not among the candidates" in p for p in told)


def test_each_concept_of_the_problem_and_the_main_point_is_offered_under_one_name():
    frame = _frame()
    frame.statements["Q1"] = _st(
        "Q1",
        "question",
        "At the end of a student's first semester, does the first-semester record add to "
        "enrolment information?",
    )
    frame.statements["C1"] = _st(
        "C1",
        "conclusion",
        "First-semester inputs indicate an improvement over enrolment-only inputs in recall among "
        "the 20% flagged, although this does not establish performance on later cohorts.",
    )
    frame.statements["H1"] = _st(
        "H1",
        "hypothesis",
        "GB-ES1 was hypothesised to exceed GB-E in recall among the 20% flagged on later cohorts.",
        hypothesis_id="H1",
    )
    candidates = term_candidates(frame, frame.statements, "C1")
    # The record names the first-semester data and the enrolment data; the parts name each
    # several ways, and each is offered once, as the record names it.
    assert "first-semester results" in candidates and "enrolment data" in candidates
    assert "later cohorts" in candidates
    pieces = ["among the 20% flagged", "recall among the 20%", "gb-e in recall"]
    assert not set(pieces) & set(candidates)
    assert not [c for c in candidates if "record" in c or "inputs" in c]
    # Metrics the problem and the main point do not speak of are reported, not followed.
    assert candidates[0] == "recall at 20% flagged"
    assert not {"AUROC", "Brier score"} & set(candidates)


def test_a_verdict_or_a_comparison_in_the_main_point_is_never_offered_as_a_key_term():
    frame = _frame()
    frame.statements["C1"] = _st(
        "C1",
        "conclusion",
        "In the evaluated splits, adding first-semester results to enrolment information "
        "indicated an increase in recall at 20% flagged of {{A1}} over GB-E, while the "
        "hypothesized larger gain below the median admission grade was not shown.",
    )
    candidates = term_candidates(frame, frame.statements, "C1")
    assert "first-semester results" in candidates
    assert not [c for c in candidates if {"larger", "shown"} & set(c.lower().split())]


def test_a_piece_of_a_key_metric_s_name_is_never_offered_as_a_key_term():
    frame = _frame()
    frame.statements["C1"] = _st(
        "C1",
        "conclusion",
        "Adding first-semester results to enrolment inputs indicates a recall-at-20%-flagged "
        "gain over GB-E of {{A1}}; H1 was {{H1.verdict}}.",
    )
    frame.statements["F1"] = _st(
        "F1",
        "finding",
        "Recall at 20% flagged for GB-ES1 exceeded GB-E by {{A1}}.",
        keys=["A1"],
        hypothesis_id="H1",
    )
    candidates = term_candidates(frame, frame.statements, "C1")
    assert "recall at 20% flagged" in candidates and "first-semester results" in candidates
    assert [c for c in candidates if "flagged" in c.lower()] == ["recall at 20% flagged"]
    # A phrase naming a model by its id is about that model; its concept has its own name.
    assert not [c for c in candidates if re.search(r"\bgb-e", c.lower())]


def test_a_concept_said_with_a_topic_word_is_still_offered_once():
    frame = _frame()
    frame.statements["Q1"] = _st(
        "Q1",
        "question",
        "At the end of a student's first semester, how well can dropout be predicted, and does "
        "the first semester's record add information beyond what is known at enrolment?",
    )
    frame.statements["C1"] = _st(
        "C1",
        "conclusion",
        "On five stratified splits, the first-semester-input model's mean gain over the "
        "enrolment-only boosting model was {{A1}} in recall at 20% flagged.",
    )
    candidates = term_candidates(frame, frame.statements, "C1")
    # "Enrolment" runs through the question, the main point and the treatments; "data" and
    # "inputs" only name what every table has, and the record's name is offered once.
    assert "enrolment data" in candidates
    assert not [c for c in candidates if "enrolment" in c and c != "enrolment data"]


def test_the_key_terms_are_four_to_six_concepts_each_named_once():
    candidates = [
        "Recall at 20% flagged",
        "first-semester results",
        "enrolment data",
        "later cohorts",
    ]
    candidates += ["first-semester record", "AUROC"]
    assert key_term_problems(candidates[:4], candidates) == []
    assert any("at least 4" in p for p in key_term_problems(candidates[:2], candidates))
    assert key_term_problems(candidates[:2], candidates[:2]) == []
    twice = key_term_problems([*candidates[:4], "first-semester record"], candidates)
    assert any("name one concept" in p for p in twice)


def test_every_concession_is_acknowledged_and_the_discussion_takes_three_at_most():
    frame = _frame()
    exchanges = [
        _x("C1", "alternative", "answered", reply_grounds=["A1"]),
        _x("C1", "definition", "answered"),
        _x("C1", "subgroups", "answered"),
        _x("C1", "risks", "answered"),
        _x("F2", "power", "conceded", qualifier="differences up to {{A2.hi}} cannot be ruled out"),
    ]
    story = build_story(frame, CASE, _graph(), [], exchanges, _choice())
    placed = {a.exchange_id: (a.place, a.level) for a in story.acknowledgments}
    assert sum(p == "discussion" for p, _ in placed.values()) <= 3
    assert placed["F2.power"] == ("limitations", 5)  # a concession is granted in full
    assert placed["C1.alternative"][0] == "discussion"
    assert {o.item for o in story.omissions} >= {"C1.risks"}


def test_an_answer_the_researcher_gave_at_the_lock_takes_a_place_in_the_discussion():
    frame = _frame()
    exchanges = [
        _x("C1", cq, "answered", reply=cq) for cq in ("alternative", "definition", "subgroups")
    ]
    mine = _x("F2", "size", "answered", reply="mine", reply_grounds=["A2"], reworded=True)
    story = build_story(frame, CASE, _graph(), [], [*exchanges, mine], _choice())
    said = {a.exchange_id: a for a in story.acknowledgments}
    assert (said["F2.size"].place, said["F2.size"].answer) == ("discussion", "mine")
    made = argued(story, frame.ledger)
    assert made["ACK-F2.size"].approved_by == "researcher"
    assert made["ACK-C1.alternative"].approved_by is None
    # the same answer from the model gives way to the three on the main point
    theirs = mine.model_copy(update={"reworded": False})
    story = build_story(frame, CASE, _graph(), [], [*exchanges, theirs], _choice())
    assert "F2.size" not in {a.exchange_id for a in story.acknowledgments}


def test_an_objection_a_limitation_answers_with_its_own_check_is_said_there_once():
    frame = _frame()
    check = next(k for k in frame.ledger if k.endswith("-course"))
    frame.statements["LIM-independence"] = Statement(
        statement_id="LIM-independence",
        type="limitation",
        status="approved",
        text="Students share courses; the course-level interval stayed above zero.",
        keys=[check],
    )
    # v115: the course-level check answered a Discussion objection and was the Limitations'
    # own paragraph too, so the paper said it twice.
    exchanges = [
        _x("C1", "independence", "closed_from_record", reply_grounds=["independence", check]),
        _x("C1", "prespecified", "closed_from_record", reply_grounds=["lock"]),
    ]
    story = build_story(frame, CASE, _graph(), [], exchanges, _choice())
    placed = {a.exchange_id for a in story.acknowledgments}
    assert "C1.independence" not in placed
    assert any(
        o.item == "C1.independence" and o.reason == "said-elsewhere" for o in story.omissions
    )
    assert "C1.prespecified" in placed


def test_the_warrant_of_the_main_point_is_stated_for_a_reader_from_another_field():
    frame = _frame()
    card = ToulminCard(
        claim_id="C1",
        claim="",
        data=["F1"],
        warrant="Held-out recall measures the list.",
        qualifier="here",
    )
    story = build_story(frame, CASE, _graph(), [card], [], _choice())
    assert [(w.claim_id, w.why) for w in story.warrants] == [("C1", "outside_field")]


def test_a_claim_is_typed_by_what_it_needs_to_be_granted():
    assert claim_kind(_st("F", "finding", "GB-ES1 improved recall.")) == "fact"
    assert (
        claim_kind(_st("C", "conclusion", "First-semester results improve the ranking."))
        == "evaluation"
    )
    assert claim_kind(_st("I", "implication", "The team should adopt the list.")) == "policy"


def _plan(pid: str, *plans: SentencePlan) -> ParagraphContract:
    return ParagraphContract(paragraph_id=pid, job="j", moves=["m"], sentences=list(plans))


def test_the_introduction_poses_the_problem_and_ends_on_the_main_point():
    story = StoryNeeds(message="C1", consequence="decide whether to rely on the list")
    bad = [_plan("introduction-1", SentencePlan(role="topic", statements=["GAP1"]))]
    told = story_contract_problems("introduction", bad, story)
    assert len(told) == 2
    good = [
        _plan(
            "introduction-1",
            SentencePlan(role="topic", statements=["GAP1"]),
            SentencePlan(role="consequence"),
        ),
        _plan("introduction-2", SentencePlan(role="point", statements=["C1"])),
    ]
    assert story_contract_problems("introduction", good, story) == []


def test_the_role_point_is_the_main_point_alone():
    story = StoryNeeds(message="C1")
    response = [
        _plan(
            "introduction-3",
            SentencePlan(role="topic", statements=["Q1", "O1"]),
            SentencePlan(role="point", statements=["H1"]),
            SentencePlan(role="point", statements=["C1"]),
        )
    ]
    told = story_contract_problems("introduction", response, story)
    assert any("the role point carries the main point C1 alone; H1" in p for p in told)
    response[0].sentences[1] = SentencePlan(role="method", statements=["H1", "H2"])
    assert story_contract_problems("introduction", response, story) == []


def test_the_conclusion_ends_on_what_the_study_learned_and_never_says_the_implication_again():
    # v118's Conclusion closed on the implication, which the Discussion had just said: the
    # implication is said once, in the Discussion with its conditions. v120 and v121 opened the
    # Conclusion on the main point and ended on it again, so its last sentence could only repeat
    # the first: the Conclusion gives the claims with their verdicts, the research it leaves
    # open, then, once and last, what the study learned for its question.
    story = StoryNeeds(message="C1", significance="IMP1", further=["H3"])
    types = {
        "C1": "conclusion",
        "F1": "finding",
        "IMP1": "implication",
        "H3": "hypothesis",
        "Q1": "question",
    }
    good = [
        _plan(
            "conclusion-1",
            SentencePlan(role="topic", statements=["F1"]),
            SentencePlan(role="further_research", statements=["H3"]),
            SentencePlan(role="summary", statements=["C1", "Q1"]),
        )
    ]
    assert story_contract_problems("conclusion", good, story, types) == []
    twice = [
        _plan(
            "conclusion-1",
            SentencePlan(role="point", statements=["C1"]),
            *good[0].sentences[1:],
        )
    ]
    told = story_contract_problems("conclusion", twice, story, types)
    assert any("says the main point once, in its last sentence" in p for p in told)
    v118 = [
        _plan(
            "conclusion-1",
            SentencePlan(role="topic", statements=["F1"]),
            SentencePlan(role="further_research", statements=["H3"]),
            SentencePlan(role="significance", statements=["IMP1"]),
        )
    ]
    told = story_contract_problems("conclusion", v118, story, types)
    assert any("no significance sentence" in p for p in told)
    assert any("carries no implication (IMP1)" in p for p in told)
    assert any("last sentence says what the study learned" in p for p in told)
    # Ending on a limit or on the research left open is ending on a question.
    for last in (
        SentencePlan(role="qualification", statements=[]),
        SentencePlan(role="further_research", statements=["H3"]),
    ):
        ends = [_plan("conclusion-1", *good[0].sentences[:1], last)]
        assert any(
            "never on a limit" in p for p in story_contract_problems("conclusion", ends, story)
        )
    # With nothing left open, the point and what was learned make the paragraph's two ends.
    closed = StoryNeeds(message="C1", significance="IMP1")
    two_ends = [_plan("conclusion-1", good[0].sentences[0], good[0].sentences[2])]
    assert story_contract_problems("conclusion", two_ends, closed, types) == []


def test_a_consequence_sentence_keeps_its_span_and_names_no_one_else():
    story = StoryNeeds(
        consequence="the tutoring team can rely on a first-semester early warning list"
    )
    ok = Sentence(
        text="Without this answer, the tutoring team cannot tell whether to rely on a "
        "first-semester early warning list.",
        role="consequence",
    )
    assert story_sentence_problems("introduction-1.s3", ok, story) == []
    wide = Sentence(
        text="Without this answer, society cannot rely on a first-semester early warning list.",
        role="consequence",
    )
    assert any("society" in p for p in story_sentence_problems("introduction-1.s3", wide, story))
    own = Sentence(
        text="This study does not establish whether the tutoring team can rely on a "
        "first-semester early warning list.",
        role="consequence",
    )
    assert any("this study" in p for p in story_sentence_problems("introduction-1.s3", own, story))
    # The condition says what is not known; a condition that is the decision again says one
    # thing twice (the stored run: "Without knowing whether a first-semester early warning list
    # can support that decision, the tutoring team cannot decide whether it can rely on such a
    # list").
    gapped = StoryNeeds(
        condition="GAP1",
        consequence="the tutoring team can rely on a first-semester early warning list",
    )
    gap = {
        "GAP1": _st(
            "GAP1",
            "gap",
            "Prior work reported that first-semester features improve dropout prediction; it is "
            "not known whether the first-semester record adds to enrolment information for a "
            "risk ranking at the team's contact capacity.",
        )
    }
    twice = Sentence(
        text="Without knowing whether a first-semester early warning list can support that "
        "decision, the tutoring team cannot decide whether it can rely on such a list.",
        role="consequence",
    )
    told = story_sentence_problems("introduction-3.s2", twice, gapped, gap)
    assert any("says again" in p for p in told)
    named = Sentence(
        text="Without a test of whether the first-semester record adds to enrolment information "
        "at that capacity, the tutoring team cannot decide whether to rely on a first-semester "
        "early warning list.",
        role="consequence",
    )
    assert story_sentence_problems("introduction-3.s2", named, gapped, gap) == []


def test_a_story_sentence_says_the_statement_it_carries_not_something_else():
    story = StoryNeeds(message="C1", significance="IMP1", further=["H3"])
    statements = {
        "C1": _st(
            "C1",
            "conclusion",
            "In these data and splits, first-semester results were associated with a "
            "substantial predictive improvement over enrolment-only gradient boosting.",
        ),
        "H3": _st(
            "H3",
            "hypothesis",
            "The hypothesis that the gain holds when earlier cohorts train and later cohorts "
            "test was deferred.",
        ),
    }
    point = Sentence(
        text="In these data and splits, first-semester results gave a substantial predictive "
        "improvement of {{A1}} over enrolment-only gradient boosting.",
        role="point",
        statements=["C1"],
    )
    assert story_sentence_problems("conclusion-1.s3", point, story, statements) == []
    # The Conclusion's point is more specific than the Introduction's: it gives the result.
    vague = point.model_copy(update={"text": point.text.replace(" of {{A1}}", "")})
    told = story_sentence_problems("conclusion-1.s3", vague, story, statements)
    assert any("more specific" in p for p in told)
    # Printed once in the section: the evidence sentence right after the point gives the mark,
    # and the point names the result in words.
    assert (
        story_sentence_problems("conclusion-1.s3", vague, story, statements, shown_next=True) == []
    )
    # The Introduction's point holds two key terms; a vague one does not.
    terms = ["first-semester results", "enrolment-only gradient boosting", "recall"]
    assert story_sentence_problems("introduction-5.s3", vague, story, statements, terms) == []
    told = story_sentence_problems(
        "introduction-5.s3",
        vague.model_copy(update={"text": "In these data, the gain was substantial."}),
        story,
        statements,
        terms,
    )
    assert any("two of the key terms" in p for p in told)
    caveat = point.model_copy(
        update={
            "text": "This finding is limited to the tested splits and does not establish that "
            "performance will hold at another institution."
        }
    )
    assert any("C1" in p for p in story_sentence_problems("c-1.s3", caveat, story, statements))
    announced = point.model_copy(
        update={"text": "Our main point is that " + point.text[:1].lower() + point.text[1:]}
    )
    assert any("never that" in p for p in story_sentence_problems("i-5.s2", announced, story))
    bare = Sentence(text="H3 was {{H3.verdict}}.", role="further_research", statements=["H3"])
    assert any("H3" in p for p in story_sentence_problems("c-1.s5", bare, story, statements))
    # An open question is named by the label the Methods introduced it by.
    open_q = Sentence(
        text="Whether the gain holds when earlier cohorts train and later cohorts test was "
        "deferred and remains open (H3).",
        role="further_research",
        statements=["H3"],
    )
    assert story_sentence_problems("c-1.s5", open_q, story, statements) == []
    unnamed = open_q.model_copy(update={"text": open_q.text.replace(" (H3)", "")})
    told = story_sentence_problems("c-1.s5", unnamed, story, statements)
    assert any("by its label" in p for p in told)


def test_the_introduction_states_one_problem():
    story = StoryNeeds(message="C1", condition="GAP1")
    second = Sentence(text="It is not known whether later cohorts behave alike.", role="topic")
    told = story_sentence_problems("introduction-2.s2", second, story)
    assert any("one problem, GAP1" in p for p in told)
    carried = second.model_copy(update={"statements": ["GAP1"]})
    assert story_sentence_problems("introduction-2.s2", carried, story) == []
    assert story_sentence_problems("limitations-2.s2", second, story) == []


def test_nothing_is_added_after_the_point_a_paragraph_ends_on():
    frame = _frame()
    frame.story = StoryNeeds(message="C1")
    frame.allowed = typed_numbers(frame.evidence)
    contract = _plan(
        "introduction-3",
        SentencePlan(role="topic", statements=["Q1"]),
        SentencePlan(role="point", statements=["C1"]),
    )
    question = Sentence(text="We asked whether the record adds to enrolment.", statements=["Q1"])
    point = Sentence(text=frame.statements["C1"].text, role="point", statements=["C1"])
    after = Sentence(text="The study tests the value of the first-semester record.", role="summary")
    ends = DraftParagraph(paragraph_id="introduction-3", sentences=[question, point])
    trails = DraftParagraph(paragraph_id="introduction-3", sentences=[question, point, after])
    assert not any("end the paragraph" in p for p in paragraph_problems(ends, contract, frame))
    assert any("end the paragraph" in p for p in paragraph_problems(trails, contract, frame))


def test_step_two_of_the_three_step_sentence_is_an_indirect_question():
    frame = _frame()
    premises = consequence_premises(frame, CASE)
    pasted = _choice(
        question="to find out Does the first-semester record add to enrolment information?"
    )
    told = choice_problems(pasted, premises, ["Recall at 20% flagged"], frame.statements["Q1"].text)
    assert any("indirect question" in p for p in told)


def test_a_concession_the_claim_already_states_needs_no_sentence_of_its_own():
    frame = _frame()
    card = ToulminCard(
        claim_id="C1",
        claim="",
        data=["F1"],
        warrant="w",
        qualifier="on these splits; within one polytechnic",
    )
    exchanges = [
        _x("C1", "representative", "conceded", qualifier="within one polytechnic"),
        _x("C1", "size", "conceded", qualifier="for the larger courses"),
    ]
    story = build_story(frame, CASE, _graph(), [card], exchanges, _choice())
    assert [a.exchange_id for a in story.acknowledgments] == ["C1.size"]
    assert ("C1.representative", "said-elsewhere") in {(o.item, o.reason) for o in story.omissions}


def test_a_consequence_states_a_cost_and_only_the_introduction_has_one():
    story = StoryNeeds(
        consequence="the tutoring team can rely on a first-semester early warning list"
    )
    moved = Sentence(
        text="Distinguishing these properties helps judge whether the tutoring team can rely on "
        "a first-semester early warning list.",
        role="consequence",
    )
    assert any("a cost" in p for p in story_sentence_problems("introduction-2.s6", moved, story))
    frame = _frame()
    frame.story = story
    frame.allowed = typed_numbers(frame.evidence)
    cost = Sentence(
        text="Without this answer, the tutoring team cannot rely on a first-semester early "
        "warning list.",
        role="consequence",
    )
    results = DraftParagraph(paragraph_id="results-4", sentences=[cost])
    assert any("only the Introduction" in p for p in paragraph_problems(results, None, frame))


def test_no_section_but_the_introduction_plans_a_consequence():
    story = StoryNeeds(message="C1")
    conclusion = [
        _plan(
            "conclusion-1",
            SentencePlan(role="point", statements=["C1"]),
            SentencePlan(role="consequence"),
        )
    ]
    told = story_contract_problems("conclusion", conclusion, story)
    assert any("only the Introduction" in p for p in told)


def test_a_story_sentence_carries_the_story_statement_of_its_role():
    story = StoryNeeds(message="C1", significance="IMP1", further=["H3"])
    objective = Sentence(
        text="Our objective was to give the tutoring team a ranked list.",
        role="point",
        statements=["O1"],
    )
    assert any("carries C1" in p for p in story_sentence_problems("i-3.s2", objective, story))
    open_question = Sentence(text="Calibration by sex remains open.", role="further_research")
    told = story_sentence_problems("c-1.s5", open_question, story)
    assert any("carries H3" in p for p in told)


def test_only_the_conclusion_adds_significance_and_calls_for_more_research():
    story = StoryNeeds(message="C1", significance="IMP1", further=["H3"])
    discussion = [
        _plan(
            "discussion-2",
            SentencePlan(role="topic", statements=["IMP1"]),
            SentencePlan(role="significance", statements=["IMP1"]),
            SentencePlan(role="further_research", statements=["H3"]),
        )
    ]
    told = story_contract_problems("discussion", discussion, story)
    assert any("only the Conclusion adds" in p for p in told)
    assert any("only the Conclusion calls" in p for p in told)
    frame = _frame()
    frame.story = story
    frame.allowed = typed_numbers(frame.evidence)
    later = Sentence(
        text="Whether the gain holds over time remains open.",
        role="further_research",
        statements=["H3"],
    )
    written = DraftParagraph(paragraph_id="discussion-2", sentences=[later])
    assert any("only the Conclusion" in p for p in paragraph_problems(written, None, frame))


def test_the_introduction_gives_the_approach_in_one_sentence_and_no_summary():
    frame = _frame()
    assert role_count_problems("introduction", ["topic", "method", "point"], frame) == []
    told = role_count_problems("introduction", ["method", "method", "summary", "point"], frame)
    assert any("at most 1" in p and "method" in p for p in told)
    assert any("at most 0" in p and "summary" in p for p in told)
    assert role_count_problems("methods", ["method"] * 9, frame) == []


def test_the_objections_and_warrants_the_paper_argues_with_are_statements_its_sentences_carry():
    story = StoryPlan(
        message="C1",
        message_statements=["C1"],
        problem=ProblemFrame(),
        acknowledgments=[
            Ack(
                exchange_id="F1.independence",
                target="F1",
                kind="method",
                outcome="closed_from_record",
                level=3,
                grounds=["A1-course"],
                place="discussion",
                text="The course-level interval, {{A1-course.ci}}, gives the same verdict.",
                objection="Students share courses, so the interval may be too narrow.",
            )
        ],
        warrants=[
            WarrantUse(
                claim_id="C1", text="Recall at a fixed share measures it.", why="outside_field"
            )
        ],
    )
    told = argued(story, ["A1-course"])
    ack = told["ACK-F1.independence"]
    assert ack.type == "acknowledgment" and ack.keys == ["A1-course"] and ack.links_from == ["F1"]
    assert ack.text == (
        "A reader may object: Students share courses, so the interval may be too narrow. The "
        "paper's answer: The course-level interval, {{A1-course.ci}}, gives the same verdict."
    )
    assert told["W-C1"].type == "warrant" and told["W-C1"].links_from == ["C1"]


def test_a_main_point_drawn_from_the_data_directly_rests_on_the_findings_that_report_them():
    frame = _frame()
    nodes = [Node(node_id=x, kind="I") for x in ("C1", "F1", "D:A1")]
    nodes += [Node(node_id="RA:C1", kind="RA"), Node(node_id="RA:F1", kind="RA")]
    edges = [
        Edge(source="D:A1", target="RA:C1"),
        Edge(source="RA:C1", target="C1"),
        Edge(source="D:A1", target="RA:F1"),
        Edge(source="RA:F1", target="F1"),
    ]
    story = build_story(frame, CASE, Graph(nodes=nodes, edges=edges, context=[]), [], [], None)
    assert [(r.statement_id, r.supports, r.evidence) for r in story.reasons] == [
        ("F1", "C1", ["A1"])
    ]


def test_what_the_journal_says_of_its_readers_overrides_what_the_case_implies():
    journal = GENERIC.model_copy(update={"reader": {"knows_problem": "recognized", "field": ""}})
    reader = reader_of(CASE, journal)
    assert reader.knows_problem == "recognized" and reader.field == ""
    assert reader.expects == "practical"  # still what the case's intent implies
    assert reader_of(CASE).field == "education"


def test_a_reader_who_knows_the_problem_is_given_neither_its_context_nor_its_cost():
    frame = _frame()
    frame.profile = GENERIC.model_copy(update={"reader": {"knows_problem": "recognized"}})
    story = build_story(frame, CASE, _graph(), [], [], _choice())
    assert story.problem.context == [] and story.problem.consequence is None
    assert {(o.item, o.reason) for o in story.omissions} >= {
        ("context", "known-to-reader"),
        ("consequence", "known-to-reader"),
    }
    assert "the paper does not yet say why a reader should care" not in story.warnings


def test_a_point_last_journal_has_the_introduction_launch_the_paper():
    # By default the full Introduction then telegraphs the conclusions (Schimel, 7.3).
    told = build_story(_frame(), CASE, _graph(), [], [], _choice())
    assert (told.structure, told.problem.response) == ("telegraphed OCAR", "point")
    # Straight OCAR frames the challenge at the end of the Introduction (Schimel, p. 31).
    frame = _frame()
    frame.profile = GENERIC.model_copy(update={"structure": "OCAR"})
    story = build_story(frame, CASE, _graph(), [], [], _choice())
    assert (story.structure, story.problem.response) == ("OCAR", "launch")
    needs = StoryNeeds(message="C1", response="launch")
    told = story_contract_problems(
        "introduction",
        [_plan("introduction-1", SentencePlan(role="point", statements=["C1"]))],
        needs,
    )
    assert any("launching point" in p for p in told)
    assert any("leaves C1 to the Conclusion" in p for p in told)
    good = [
        _plan(
            "introduction-1",
            SentencePlan(role="topic", statements=["GAP1"]),
            SentencePlan(role="launch"),
        )
    ]
    assert story_contract_problems("introduction", good, needs) == []
    terms = ["first-semester results", "recall at 20% flagged"]
    weak = Sentence(
        text="This study investigates first-semester results and recall at 20% flagged.",
        role="launch",
    )
    assert any(
        "weakest promise" in p
        for p in story_sentence_problems("introduction-1.s2", weak, needs, key_terms=terms)
    )
    plan = Sentence(
        text="We compare models with and without first-semester results to determine which gives "
        "the higher recall at 20% flagged.",
        role="launch",
    )
    assert story_sentence_problems("introduction-1.s2", plan, needs, key_terms=terms) == []


def test_a_warrant_is_stated_before_a_claim_the_reader_does_not_want_to_be_true():
    frame = _frame()
    frame.statements["F1"] = frame.statements["F1"].model_copy(update={"hypothesis_id": "H2"})
    case = CASE.model_copy(update={"domains": ["machine learning"]})
    card = ToulminCard(
        claim_id="C1",
        claim="",
        data=["F1"],
        warrant="Held-out recall measures the list.",
        warrant_source="Realinho2022",
        reconstructed=False,
        qualifier="here",
    )
    frame.evidence.judgements = [
        dataclasses.replace(j, verdict="contradicted") if j.hypothesis_id == "H2" else j
        for j in frame.evidence.judgements
    ]
    story = build_story(frame, case, _graph(), [card], [], _choice())
    assert story.reader.contradicts_beliefs.startswith("H2: ")
    assert [(w.claim_id, w.why) for w in story.warrants] == [("C1", "resisted")]


def test_the_conclusions_point_is_offered_with_what_it_grants_and_why_it_holds():
    frame = _frame()
    frame.statements["L1"] = _st("L1", "limitation", "The data come from one institution.")
    reasons = [Reason(statement_id="F1", supports="C1", evidence=["A1"])]
    acks = [
        Ack(
            exchange_id="C1.scope",
            target="C1",
            kind="evidence",
            outcome="conceded",
            level=4,
            place="discussion",
        ),
        Ack(
            exchange_id="C1.alt",
            target="C1",
            kind="other_cause",
            outcome="answered",
            level=2,
            place="discussion",
        ),
    ]
    got = [
        (c.although, c.claim, c.because)
        for c in claim_candidates("C1", reasons, acks, frame.statements)
    ]
    assert got == [("ACK-C1.scope", "C1", "F1"), ("L1", "C1", "F1")]
    assert claim_candidates(None, reasons, acks, frame.statements) == []


def test_a_reason_must_reach_the_data_itself_or_through_a_reason_under_it():
    reasons = [
        Reason(statement_id="C2", supports="C1"),
        Reason(statement_id="F1", supports="C2", evidence=["A1"]),
        Reason(statement_id="N1", supports="C1"),
    ]
    assert soft_reasons(reasons) == ["N1"]


def test_an_objection_readers_of_the_field_raise_first_is_acknowledged_first():
    frame = _frame()
    frame.profile = GENERIC.model_copy(update={"reader": {"standard_objections": ["F1.subgroups"]}})
    exchanges = [
        _x("C1", "alternative", "answered", reply="Checked.", reply_grounds=["A1"]),
        _x("F1", "subgroups", "answered", reply="Checked.", reply_grounds=["A1"]),
        _x("F1", "measure", "answered", reply="Checked.", reply_grounds=["A1"]),
    ]
    story = build_story(frame, CASE, _graph(), [], exchanges, _choice())
    ids = [a.exchange_id for a in story.acknowledgments]
    assert ids.index("F1.subgroups") < ids.index("F1.measure")


def test_a_note_of_the_record_under_the_main_point_has_its_own_values_as_evidence():
    from logos_writing.story import reasons_of

    frame = _frame()
    frame.statements["N-models"] = _st(
        "N-models", "note", "Mean recall was {{mean-GB-E}}.", keys=["mean-GB-E"]
    )
    frame.statements["N-bare"] = _st("N-bare", "note", "The models were compared.")
    graph = _graph()
    graph.nodes += [Node(node_id="N-models", kind="I"), Node(node_id="N-bare", kind="I")]
    graph.edges += [
        Edge(source="N-models", target="RA:C1"),
        Edge(source="N-bare", target="RA:C1"),
    ]
    reasons = reasons_of("C1", graph, frame.statements)
    by_id = {r.statement_id: r.evidence for r in reasons}
    assert by_id["N-models"] == ["mean-GB-E"] and by_id["F1"] == ["A1"]
    assert soft_reasons(reasons) == ["N-bare"]


def test_a_gap_worded_from_a_deferred_hypothesis_is_that_hypothesis_s():
    # The run's own question, tested hypotheses and deferred ones, with two gaps the model wrote.
    asked = (
        "At the end of a student's first semester, how well can dropout be predicted, and does "
        "the first semester's record add to what is known at enrolment? Give the tutoring team "
        "a ranked list each January. GB-ES1 has higher recall at 20% flagged than GB-E by at "
        "least 0.05. The gain of H1 is larger below the median admission grade than above it. "
        "GB-E has higher recall at 20% flagged than LR-E on the same inputs."
    )
    deferred = {
        "H3": "The gain of H1 holds when earlier cohorts train and later cohorts test. The data "
        "has no entry year, only the yearly macro values that stand for it",
        "H6": "Second semester results add to GB-ES1. They arrive after the decision point",
    }
    untested = (
        "It is not known whether first-semester information improves dropout detection in this "
        "case under a test on later cohorts, because entry year is unavailable."
    )
    asked_gap = (
        "It is not known whether first-semester academic records improve dropout ranking over "
        "enrolment information when only students still sitting evaluations at the decision "
        "point are considered."
    )
    assert deferred_gap(untested, asked, deferred) == {
        "H3": ["cohorts", "entry", "later", "test", "year"]
    }
    assert deferred_gap(asked_gap, asked, deferred) == {}


def test_acknowledgments_in_a_row_open_with_different_words_of_their_level():
    from logos_writing.story import ACK_OPENERS, ack_openers

    levels = {"ACK-1": 3, "ACK-2": 3, "ACK-3": 5}
    paragraphs = [
        ("discussion-4", ["F1"]),
        ("discussion-5", ["ACK-1"]),
        ("discussion-6", ["ACK-2"]),
        ("discussion-7", ["ACK-3", "F1"]),
    ]
    opens = ack_openers(paragraphs, levels)
    # v91: two level-3 objections in a row both opened "Some evidence may suggest that".
    assert set(opens) == {"discussion-5", "discussion-6", "discussion-7"}
    assert opens["discussion-5"] != opens["discussion-6"]
    assert {opens["discussion-5"], opens["discussion-6"]} <= set(ACK_OPENERS[3])
    # A conceded objection opens with words of the full concession.
    assert opens["discussion-7"] in ACK_OPENERS[5]


def test_an_objection_with_no_evidence_behind_it_never_opens_on_some_evidence():
    from logos_writing.story import ACK_OPENERS, EVIDENCE_OPENER, ack_openers

    levels = {"ACK-1": 3, "ACK-2": 3}
    paragraphs = [("discussion-5", ["ACK-1"]), ("discussion-6", ["ACK-2"])]
    # v93: "Some evidence may suggest that the analysis was chosen after seeing the outcomes",
    # for a reader's question no evidence pointed to.
    opens = ack_openers(paragraphs, levels)
    assert EVIDENCE_OPENER not in opens.values()
    assert set(opens.values()) <= set(ACK_OPENERS[3])
    assert ack_openers(paragraphs, levels, evidenced=["ACK-1"])["discussion-5"] == EVIDENCE_OPENER


def test_the_warrant_of_a_claim_that_states_a_verdict_is_the_decision_rule_and_is_not_stated():
    from logos_writing.argument import Statement, ToulminCard
    from logos_writing.story import ReaderProfile, warrants

    def claim(keys):
        return Statement(
            statement_id="C1", type="conclusion", status="approved", text="X.", keys=keys
        )

    card = ToulminCard(
        claim_id="C1",
        claim="X.",
        data=["A1"],
        warrant="When a positive difference holds across matched splits, the model performs "
        "better within those splits.",
        qualifier="here",
    )
    reader = ReaderProfile(field="education")
    # v93, v94: a Discussion paragraph opened on the decision rule in other words; the Methods
    # print it for each hypothesis, so the reader has it.
    assert warrants([card], {"C1": claim(["A1", "H1.verdict"])}, {"C1"}, reader) == []
    stated = warrants([card], {"C1": claim(["A1"])}, {"C1"}, reader)
    assert [w.why for w in stated] == ["outside_field"]


def test_an_objection_the_record_answers_is_said_as_the_doubt_behind_its_question():
    from logos_writing.argument import DOUBTS, SCHEMES, WARRANT_QUESTIONS

    asked = {q.cq_id for _, qs in SCHEMES.values() for q in qs} | {
        q.cq_id for q in WARRANT_QUESTIONS
    }
    # v94: "Was the analysis fixed before the outcome data were seen?" came out as "It is easy
    # to imagine that the analysis was fixed before outcomes were examined": its opposite.
    assert asked <= set(DOUBTS)
    assert DOUBTS["prespecified"] == "the analysis was chosen after the outcome data were seen"


def test_the_words_that_only_name_the_topic_come_from_the_study_not_from_a_list():
    spec = SimpleNamespace(
        units=[SimpleNamespace(unit_id="rental", name="Rental")],
        metrics=[SimpleNamespace(unit="share of trips"), SimpleNamespace(unit="score")],
    )
    assert topic_terms(spec) == {"rental", "rentals", "trip", "trips"}


def test_objections_answered_by_the_same_limitation_are_one_threat_acknowledged_once():
    # Three objections to the main point, each answered by the same limitation statement, are one
    # threat: the paper acknowledges it once and keeps the others in that acknowledgment.
    frame = _frame()
    frame.statements["LIM-1"] = _st(
        "LIM-1", "limitation", "The weather was observed, not forecast."
    )
    exchanges = [
        _x("C1", "warrant_limited", "answered", reply="r1", reply_grounds=["LIM-1", "F1"]),
        _x("C1", "warrant_competing", "answered", reply="r2", reply_grounds=["LIM-1"]),
        _x("C1", "warrant_covers", "answered", reply="r3", reply_grounds=["LIM-1", "IMP1"]),
    ]
    acks, omitted = acknowledgments(exchanges, frame.statements, "C1", [], set())
    kept = [a for a in acks if a.target == "C1"]
    assert len(kept) == 1
    assert sorted(kept[0].merged) == sorted(
        x.exchange_id for x in exchanges if x.exchange_id != kept[0].exchange_id
    )
    assert {o.item for o in omitted if o.reason == "same-threat"} == set(kept[0].merged)


def test_a_conceded_objection_is_never_merged_away():
    frame = _frame()
    frame.statements["LIM-1"] = _st(
        "LIM-1", "limitation", "The weather was observed, not forecast."
    )
    exchanges = [
        _x("C1", "warrant_limited", "answered", reply="r1", reply_grounds=["LIM-1"]),
        _x(
            "C1",
            "warrant_covers",
            "conceded",
            qualifier="for observed weather",
            reply_grounds=["LIM-1"],
        ),
    ]
    acks, _ = acknowledgments(exchanges, frame.statements, "C1", [], set())
    assert {a.exchange_id for a in acks} == {"C1.warrant_limited", "C1.warrant_covers"}


def test_a_concession_the_methods_or_the_gap_s_own_scope_say_is_not_acknowledged_again():
    from logos_writing.journal import settled_deviations

    frame = _frame()
    frame.statements["AS-same-split"] = _st("AS-same-split", "assumption", "Same split.")
    frame.statements["GAP2"] = _st("GAP2", "gap", "Whether peaks differ remains open.")
    settled = settled_deviations(frame.evidence.pkg)
    assert settled == {"LIM-D1"}  # the rerun as planned left every verdict as it was
    exchanges = [
        # v118's F1.measure: answered by the one-hot rerun alone, which the Methods report once
        # with "the verdicts did not change".
        _x(
            "F1",
            "measure",
            "conceded",
            qualifier="across the reported implementations, including the one-hot rerun",
            reply_grounds=["same-split", "D1", "D1.A1", "D1.A1.ci"],
        ),
        # v117's GAP2.counter: "within the selected sources reviewed", the scope code gives
        # every gap.
        _x("GAP2", "counter", "conceded", qualifier="within the selected sources reviewed"),
        # An objection that also rests on another limit is the paper's to grant.
        _x(
            "F1",
            "alternative",
            "conceded",
            qualifier="subject to the flagged-timing limitation",
            reply_grounds=["F-early", "D1", "D1.A1"],
        ),
    ]
    acks, omitted = acknowledgments(exchanges, frame.statements, "C1", [], set(), settled=settled)
    said = {o.item: o.reason for o in omitted}
    assert said == {"F1.measure": "said-elsewhere", "GAP2.counter": "said-elsewhere"}
    (kept,) = acks
    assert kept.exchange_id == "F1.alternative"
    assert kept.rests_on == ["F-early", "D1", "D1.A1"]


def test_an_acknowledgment_never_opens_with_it_is():
    from logos_writing.craft import IT_THERE
    from logos_writing.story import ACK_OPENERS, EVIDENCE_OPENER

    # The paper's own style rule rejects a sentence that opens with "It is" or "There are": the
    # opener the story picks for an objection may not be one the next check sends back.

    for words in [*(w for level in ACK_OPENERS.values() for w in level), EVIDENCE_OPENER]:
        assert not IT_THERE.match(words), words


def test_the_conclusion_recalls_its_point_and_question_and_never_the_implication():
    from logos_writing.paper import OutlineSection
    from logos_writing.steps.contracts import recalls, story_recalls

    frame = _frame()
    frame.story = StoryNeeds(message="C1", significance="IMP1", further=["H3"])
    # v118's Conclusion recalled IMP1 and ended on it, the Discussion's last sentence again.
    assert story_recalls("conclusion", frame) == ["C1", "Q1", "H3"]
    conclusion = OutlineSection(
        section_id="conclusion", purpose="p", moves=["summary"], statements=[]
    )
    sections = [{"section_id": "discussion", "statements": ["C1", "F1", "IMP1"]}]
    assert recalls(conclusion, sections, frame) == ["C1", "F1"]
    # The Limitations close each paragraph on the claim it bounds, a granted objection's too.
    frame.statements["ACK-F2.power"] = _st("ACK-F2.power", "acknowledgment", links_from=["F2"])
    limitations = OutlineSection(
        section_id="limitations", purpose="p", moves=["scope"], statements=["ACK-F2.power"]
    )
    assert recalls(limitations, sections, frame) == ["C1", "F2"]
    # v117's Discussion planned its second claim in two sentences, the claim and its finding:
    # the finding's robustness check, reported in the Results, may be said there in words.
    frame.statements["F3"] = _st("F3", "finding", analysis_ids=["A3"])
    frame.statements["R-A3"] = _st("R-A3", "note", analysis_ids=["A3"])
    frame.statements["R-A9"] = _st("R-A9", "note", analysis_ids=["A9"])
    discussion = OutlineSection(
        section_id="discussion", purpose="p", moves=["answer"], statements=["C1"]
    )
    assert recalls(discussion, sections, frame) == []
    assert recalls(discussion, sections, frame, ["C2", "F3"]) == ["R-A3"]
    assert story_recalls("discussion", frame) == ["Q1"]


def test_concessions_in_the_discussion_and_the_limitations_open_with_different_words():
    from logos_writing.story import ACK_OPENERS, ack_openers

    # v120: a Discussion paragraph and a Limitations paragraph both opened "It must be
    # acknowledged that …": the openers were chosen section by section. Chosen over the paper
    # in its order, the second concession takes the next words of its level.
    levels = {"ACK-1": 5, "ACK-2": 5}
    paragraphs = [
        ("discussion-3", ["ACK-1"]),
        ("discussion-4", ["F1"]),
        ("limitations-1", ["LIM-1"]),
        ("limitations-2", ["ACK-2"]),
    ]
    opens = ack_openers(paragraphs, levels)
    assert opens["discussion-3"] != opens["limitations-2"]
    assert {opens["discussion-3"], opens["limitations-2"]} <= set(ACK_OPENERS[5])


def test_every_opener_code_chooses_is_read_as_an_acknowledgment():
    from logos_writing.paper import ACKNOWLEDGES
    from logos_writing.story import ACK_OPENERS, EVIDENCE_OPENER

    # The rules on an objection's sentence (its answer said once, after "but") hold for every
    # opener code hands the writer, not only some of them.
    for words in [*(w for level in ACK_OPENERS.values() for w in level), EVIDENCE_OPENER]:
        assert ACKNOWLEDGES.match(words.replace("…", "the model fails")), words


def test_concessions_on_comparisons_with_one_source_raise_one_doubt_said_with_the_comparison():
    # v120: CMP1, CMP2 and CMP3 all set results beside one source; each was conceded on its
    # population in the same words, and the paper said it in the comparison paragraph, then in
    # two Limitations paragraphs again.
    frame = _frame()
    for n, f in enumerate(("F1", "F2"), start=1):
        frame.statements[f"CMP{n}"] = _st(
            f"CMP{n}",
            "comparison",
            "Andika reported a gain, while this study found one.",
            links_from=[f],
            sources=["andika2025"],
        )
    frame.statements["LIM-condition-1"] = _st(
        "LIM-condition-1",
        "limitation",
        "The study evaluates data from one institution and has no external dataset.",
        obligations=["condition-1"],
    )
    q = "as contextual findings rather than population-matched results"
    exchanges = [
        _x(c, cq, "conceded", qualifier=q, reply_grounds=["LIM-condition-1", c])
        for c in ("CMP1", "CMP2")
        for cq in ("same_population", "same_setting")
    ]
    exchanges.append(
        _x("C1", "subgroups", "conceded", qualifier="as an aggregate", reply_grounds=["F1"])
    )
    acks, omitted = acknowledgments(exchanges, frame.statements, "C1", [], set())
    on = {a.exchange_id: a for a in acks if a.target.startswith("CMP")}
    # One doubt about one source is one acknowledgment, whatever comparisons it is raised on.
    assert set(on) == {"CMP1.same_population", "CMP1.same_setting"}
    assert on["CMP1.same_population"].merged == ["CMP2.same_population"]
    assert on["CMP1.same_setting"].merged == ["CMP2.same_setting"]
    assert {o.item for o in omitted if o.reason == "same-threat"} == {
        "CMP2.same_population",
        "CMP2.same_setting",
    }
    # Said with the comparison, never as a limitation of its own, and outside the count of the
    # Discussion's acknowledgment paragraphs.
    assert {a.place for a in on.values()} == {"discussion"}
    assert [a.exchange_id for a in acks if a.place == "discussion" and a.target == "C1"] == [
        "C1.subgroups"
    ]


def test_an_objection_a_stated_limitation_answers_is_said_with_that_limitation_once():
    # v120: "observed weather, not a forecast" and "one system" were answered by limitations the
    # Limitations state, yet raised and answered again in a Discussion paragraph of their own.
    frame = _frame()
    frame.statements["LIM-condition-1"] = _st(
        "LIM-condition-1",
        "limitation",
        "The study evaluates data from one institution and has no external dataset.",
        obligations=["condition-1"],
    )
    exchanges = [
        _x("C1", "subgroups", "conceded", qualifier="as an aggregate", reply_grounds=["F1"]),
        _x(
            "C1",
            "representative",
            "answered",
            reply="One institution.",
            reply_grounds=["LIM-condition-1", "C1"],
        ),
        _x("IMP1", "risks", "conceded", qualifier="unless", reply_grounds=["LIM-condition-1"]),
    ]
    acks, _ = acknowledgments(exchanges, frame.statements, "C1", [], set())
    placed = {a.exchange_id: a.place for a in acks}
    assert placed == {
        "C1.subgroups": "discussion",
        "C1.representative": "limitations",
        "IMP1.risks": "limitations",
    }
    # It keeps its place among the Discussion's: the objections the paper would not answer
    # anyway are not raised in its stead.
    rep = next(a for a in acks if a.exchange_id == "C1.representative")
    assert rep.rests_on == ["LIM-condition-1", "C1"]
    # With every objection it would take answered by a stated limitation, the Discussion still
    # acknowledges one (10.3), the first of them.
    alone, _ = acknowledgments(exchanges[1:], frame.statements, "C1", [], set())
    assert {a.exchange_id: a.place for a in alone} == {
        "C1.representative": "discussion",
        "IMP1.risks": "limitations",
    }


def test_a_key_term_candidate_is_one_noun_phrase_never_a_run_across_two():
    from logos_writing.story import _grams

    runs = _grams(
        ["the", "gain", "gives", "students", "a", "gain", "at", "the", "end", "of", "term"]
    )
    assert "students a gain" not in runs and "gives students" in runs
    assert "recall at 20%" in _grams(["recall", "at", "20%", "flagged"])
    assert "can dropout" not in _grams(["how", "well", "can", "dropout", "be", "predicted"])


def test_the_conclusion_ends_on_what_was_learned_not_on_what_someone_should_do():
    story = StoryNeeds(message="C1")
    # The stored run: the main point turned into advice at the end of the paper.
    advice = Sentence(
        text="These findings suggest that first-semester results improve the risk ranking, but "
        "the team should assess performance on later data before relying on a warning list.",
        role="summary",
        statements=["C1", "Q1"],
    )
    told = story_sentence_problems("conclusion-1.s6", advice, story)
    assert any("never on what someone" in p for p in told)
    learned = Sentence(
        text="First-semester results add to what enrolment data tell about which students "
        "drop out.",
        role="summary",
        statements=["C1", "Q1"],
    )
    assert not any(
        "never on what someone" in p
        for p in story_sentence_problems("conclusion-1.s6", learned, story)
    )


def test_a_supported_gain_from_added_inputs_gets_a_possible_reason_worded_from_the_record():
    from logos_writing.story import explanations, known_when

    frame = _frame()
    out = explanations(frame.evidence, frame.statements)
    assert list(out) == ["EXP-A1"]
    reason = out["EXP-A1"]
    assert reason.type == "note" and reason.links_from == ["F1"] and reason.hypothesis_id is None
    assert reason.text == (
        "One possible reason for the difference GB-ES1 − GB-E is that GB-ES1 also uses "
        "curricular units 1st sem (credited, enrolled, evaluations, approved, grade and without "
        "evaluations), known at the end of semester 1, which no column known at enrolment holds; "
        "the study did not test this reason."
    )
    # The finding the reason follows says which way it went; the reason claims no direction.
    assert "better" not in reason.text and "higher" not in reason.text
    assert known_when("in advance") == "known in advance"
    assert known_when("during the hour") == "known during the hour"


def test_no_possible_reason_is_given_where_the_models_differ_or_the_gain_is_not_shown():
    from logos_writing.story import explanations

    frame = _frame()
    judgements = [
        dataclasses.replace(j, verdict="not_shown") if j.hypothesis_id == "H1" else j
        for j in frame.evidence.judgements
    ]
    evidence = dataclasses.replace(frame.evidence, judgements=judgements)
    assert explanations(evidence, frame.statements) == {}


def test_a_rewrite_keeps_the_sentence_code_writes_on_the_questions_left_open():
    from logos_writing.paper import DraftParagraph, ParagraphContract, Sentence, SentencePlan
    from logos_writing.steps.readback import as_code_wrote

    frame = _frame()
    plan = SentencePlan(role="further_research", statements=["H3"])
    contract = ParagraphContract(
        paragraph_id="conclusion-1", job="close", moves=["summary"], sentences=[plan]
    )
    code = frame.core_of(plan, "conclusion-1")
    assert code and code.endswith("remains open.")
    before = DraftParagraph(
        paragraph_id="conclusion-1",
        sentences=[
            Sentence(text=code, role="further_research", origin="code", statements=["H3"]),
        ],
    )
    # The writer, told the sentence says Methods again, gave the reason with it.
    written = DraftParagraph(
        paragraph_id="conclusion-1",
        sentences=[
            Sentence(
                text="H3 was deferred because the data lack an entry year.",
                role="further_research",
                statements=["H3"],
            )
        ],
    )
    out = as_code_wrote(written, before, contract, frame)
    assert [(s.text, s.origin) for s in out.sentences] == [(code, "code")]
    assert frame.trusted(out.sentences[0])
    # Given back word for word, code's sentence stays code's.
    again = as_code_wrote(before, before, contract, frame)
    assert again.sentences[0].origin == "code"


def test_a_written_conclusion_that_opens_on_the_main_point_as_well_is_sent_back():
    from logos_writing.paper import (
        DraftParagraph,
        ParagraphContract,
        SectionDraft,
        Sentence,
        SentencePlan,
        draft_problems,
    )
    from logos_writing.tokens import TypedNumbers

    frame = dataclasses.replace(_frame(), allowed=TypedNumbers())
    frame.story = StoryNeeds(message="C1", further=["H3"])
    contract = ParagraphContract(
        paragraph_id="conclusion-1",
        job="close",
        moves=["summary"],
        sentences=[
            SentencePlan(role="topic", statements=["F1"]),
            SentencePlan(role="summary", statements=["C1"]),
        ],
    )
    verdict = Sentence(text="GB-ES1 improved recall.", role="topic", statements=["F1"])
    point = Sentence(text="The record improves the ranking.", role="summary", statements=["C1"])
    rule = "says the main point once, in its last sentence"

    def told(*sentences):
        para = DraftParagraph(paragraph_id="conclusion-1", sentences=list(sentences))
        return [p for p in draft_problems(SectionDraft(paragraphs=[para]), [contract], frame)]

    assert not [p for p in told(verdict, point) if rule in p]
    # Rewritten to open on the point and end on it again, as the whole-paper reading once did.
    opened = point.model_copy(update={"role": "topic", "statements": ["C1", "Q1"]})
    assert [p for p in told(opened, verdict, point) if rule in p]


def test_a_rewrite_that_moves_the_sentence_code_writes_keeps_it_once_where_it_now_stands():
    from logos_writing.paper import DraftParagraph, ParagraphContract, Sentence, SentencePlan
    from logos_writing.steps.readback import as_code_wrote

    frame = _frame()
    topic = SentencePlan(role="topic", statements=["C1"])
    open_ = SentencePlan(role="further_research", statements=["H3"])
    contract = ParagraphContract(
        paragraph_id="conclusion-1", job="close", moves=["summary"], sentences=[topic, open_]
    )
    code = frame.core_of(open_, "conclusion-1")
    lead = "Code is what the study learned first."
    close = "The study learned it within the tested splits."
    before = DraftParagraph(
        paragraph_id="conclusion-1",
        sentences=[
            Sentence(text=lead, role="topic", statements=["C1"]),
            Sentence(text=code, role="further_research", origin="code", statements=["H3"]),
            Sentence(text=close, role="summary", statements=["C1"]),
        ],
    )
    # The writer, cutting a sentence elsewhere, gave code's sentence back word for word, later.
    written = DraftParagraph(
        paragraph_id="conclusion-1",
        sentences=[
            Sentence(text=lead, role="topic", statements=["C1"]),
            Sentence(text=close, role="summary", statements=["C1"]),
            Sentence(text=code, role="further_research", statements=["H3"]),
        ],
    )
    out = as_code_wrote(written, before, contract, frame)
    assert [s.text for s in out.sentences] == [lead, close, code]
    assert out.sentences[2].origin == "code"
    # A second sentence of the writer's on the same question goes, as when code places its own.
    twice = written.model_copy(
        update={
            "sentences": [
                *written.sentences,
                Sentence(text="H3 is still open.", role="further_research", statements=["H3"]),
            ]
        }
    )
    assert [s.text for s in as_code_wrote(twice, before, contract, frame).sentences] == [
        lead,
        close,
        code,
    ]


def test_the_role_point_is_planned_only_for_the_main_point_in_every_section():
    story = StoryNeeds(message="C1")
    answer = [
        _plan(
            "discussion-2",
            SentencePlan(role="topic", statements=["ACK-F2.framing"]),
            SentencePlan(role="point", statements=["ACK-F3.framing"]),
        )
    ]
    told = story_contract_problems("discussion", answer, story)
    assert told == [
        "paragraph discussion-2: the role point is the paper's main point C1; plan this sentence, "
        "which carries ACK-F3.framing, with the role of what it does here (topic, evidence, "
        "qualification, summary)"
    ]
    main = [_plan("discussion-1", SentencePlan(role="point", statements=["C1"]))]
    assert story_contract_problems("discussion", main, story) == []


def test_what_an_analysis_added_on_the_explained_model_found_is_read_beside_the_reason():
    from logos_writing.blueprint import Skeleton, Slot, bearing_on, explain
    from logos_writing.story import explanations

    frame = _frame()
    frame.statements |= {
        "LIM-F-early": _st(
            "LIM-F-early",
            "limitation",
            "Some flagged dropouts sat no evaluation, so some flags may come late.",
            keys=["A1", "A5"],
        ),
        "N-A4": _st("N-A4", "note", "Recall by course ranged widely.", keys=["A4-171"]),
    }
    frame.statements |= explanations(frame.evidence, frame.statements)
    # The analysis added after the lock on the proposed model's flags bears on why its result
    # came out so; a result by group the plan foresaw does not.
    assert bearing_on("EXP-A1", frame) == ["LIM-F-early"]
    out = Skeleton(
        "discussion",
        [
            Slot("reason H1", ["reason"], ["F1"]),
            Slot("implications", ["significance"], ["IMP1", "LIM-F-early"]),
        ],
    )
    explain(out, [frame.statements["EXP-A1"]], frame)
    assert [s.statements for s in out.slots] == [["F1", "EXP-A1", "LIM-F-early"], ["IMP1"]]


def test_a_limitations_closing_made_of_its_openings_words_is_sent_back():
    from logos_writing.paper import DraftParagraph, Sentence, closing_again_problems

    frame = _frame()
    frame.story = StoryNeeds(message="C1")
    opening = Sentence(
        text="The recall is limited to retained records from one institution, with no external "
        "dataset.",
        role="topic",
        statements=["L1"],
    )
    again = Sentence(
        text="That improvement in recall applies only to retained records at this institution.",
        role="summary",
        statements=["C1"],
    )
    own = Sentence(
        text="The gain therefore speaks to students like those studied, not to other colleges.",
        role="summary",
        statements=["C1"],
    )

    def told(*sentences):
        return closing_again_problems(
            [DraftParagraph(paragraph_id="limitations-1", sentences=list(sentences))], frame
        )

    assert told(opening, again)
    assert told(opening, own) == []


def test_the_background_on_the_reviewed_studies_together_goes_to_the_literature_paragraph():
    from logos_writing.blueprint import skeleton
    from logos_writing.paper import OutlineSection
    from logos_writing.sources import Source

    frame = _frame()
    keys = ["a2020", "b2021", "c2022"]
    frame.sources = [
        Source(key=k, citation=k, note="A prior study.", status="verified", card_id=f"card-{k}")
        for k in keys
    ]
    frame.cards = [{"card_id": f"card-{k}"} for k in keys]
    frame.statements |= {
        "BG2": _st("BG2", "background", "The studies measured other things.", sources=keys[:2]),
    }
    section = OutlineSection(
        section_id="introduction",
        purpose="Pose the problem.",
        moves=["territory", "niche", "occupy"],
        statements=["BG2", "GAP1", "Q1"],
    )
    sk = skeleton(section, frame)
    literature = next(s for s in sk.slots if s.name == "literature")
    assert "BG2" in literature.statements
    assert all("BG2" not in s.statements for s in sk.slots if s is not literature)


def test_a_conceded_objection_whose_reply_only_says_it_again_is_answered_by_what_the_claim_grants():
    # v128: "The record does not establish that Andika's estimate used this study's 3,630 resolved
    # records. Andika reports the public dataset size; this analysis excludes still-enrolled
    # students" answered an objection that said all of it, and the paper said the objection twice.
    from types import SimpleNamespace as NS

    from logos_writing.argument import Exchange
    from logos_writing.story import answer_of

    def ex(**more):
        base = dict(
            exchange_id="CMP1.same_population",
            claim_id="CMP1",
            cq_id="same_population",
            critic="sources",
            question="q",
            challenge="Andika reports the public dataset of 4,424 students, whereas this "
            "analysis excludes still-enrolled students and analyses 3,630 resolved records.",
            reply="Andika reports the public dataset size; this analysis excludes still-enrolled "
            "students and analyses 3,630 resolved records.",
            outcome="conceded",
            qualifier="without assuming identical retained populations",
        )
        return Exchange(**(base | more))

    comparison = NS(type="comparison")
    assert answer_of(ex(), comparison) == (
        "The comparison is therefore read without assuming identical retained populations."
    )
    # A reply that argues from its own grounds stays; so does an answered one, and one whose
    # qualifier prints a value.
    argued = (
        "The course-level bootstrap kept the interval above zero, so shared courses do not carry "
        "the gain."
    )
    assert answer_of(ex(reply=argued), comparison) == argued
    assert answer_of(ex(outcome="answered"), comparison) == ex().reply
    assert answer_of(ex(qualifier="with differences up to {{A3.hi}}"), comparison) == ex().reply
    assert answer_of(ex(), NS(type="gap")).startswith("The gap is therefore read")
