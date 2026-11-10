import dataclasses

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.argument import Statement
from logos_writing.evidence import build_evidence
from logos_writing.exhibits import shown
from logos_writing.journal import PROFILES
from logos_writing.paper import (
    DraftParagraph,
    Frame,
    Paper,
    Sentence,
    StoryNeeds,
    WrittenSection,
    typed_numbers,
)
from logos_writing.sources import Source
from logos_writing.verify import (
    Claim,
    Claims,
    Followed,
    Item,
    Report,
    _apply,
    abstract_breaks,
    canaries,
    code_problems,
    fix_problems,
    judge,
    name_every_exhibit,
    own_premises,
    pointer_sentence,
    pointer_sentences,
    premises,
    rankings,
    record,
    repeated,
    rerun_said_of_first_run,
    result_sentences,
    story_sentences,
    swapped_labels,
    unnamed_reruns,
)

from .support.data import erp_bytes, erp_within_ceiling_bytes

EVIDENCE = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
FRAME = Frame(
    evidence=EVIDENCE,
    profile=PROFILES["generic"],
    sources=[],
    labels={"tab:main"},
    allowed=typed_numbers(EVIDENCE),
    shown=shown(EVIDENCE),
    statements={
        "C1": Statement(
            statement_id="C1",
            type="conclusion",
            status="supported",
            text="Adding first-semester results helps the ranking in this polytechnic.",
            origin="model",
        ),
        "LIM-H3": Statement(
            statement_id="LIM-H3",
            type="limitation",
            status="established",
            text="H3 was deferred because the data has no entry year.",
        ),
    },
)
SHARED = {"R:methods-5": "the verdicts are decided from the runs as first made"}


def _item(text: str, statements=(), section="results") -> Item:
    item = Item("results-1.s1", text, list(statements), section)
    item.own = premises(text, item.statements, FRAME)
    return item


def _claim(premise: str, span: str, relation="restate", label="supported") -> Claim:
    return Claim(claim="c", label=label, relation=relation, premise=premise, support_span=span)


def test_a_claim_with_a_verbatim_span_of_its_premise_is_entailed():
    item = _item("GB-ES1 − GB-E was {{A1}}.")
    span = item.own["M:A1"].split(":")[0]
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(sentence_id=item.sid, claims=[_claim("M:A1", span)]),
        SHARED,
        FRAME,
    )
    assert item.check == "entailed", item.why


def test_a_span_that_is_not_in_its_premise_fails():
    item = _item("GB-ES1 − GB-E was {{A1}}.")
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(sentence_id=item.sid, claims=[_claim("M:A1", "the corrected rerun decides")]),
        SHARED,
        FRAME,
    )
    assert item.check == "failed" and "no verbatim support" in item.why[0]


def test_pass_a_saying_no_fails_the_sentence_whatever_pass_b_says():
    item = _item("The verdicts are decided from the rerun.")
    judge(
        item,
        Followed(sentence_id=item.sid, follows=False, unsupported="from the rerun"),
        Claims(sentence_id=item.sid, claims=[_claim("R:methods-5", "the verdicts are decided")]),
        SHARED,
        FRAME,
    )
    assert item.check == "failed"


def test_a_generalisation_needs_a_locked_conclusion_and_a_span_from_the_record():
    item = _item("The gain holds at other polytechnics.", ["C1"])
    claims = Claims(
        sentence_id=item.sid,
        claims=[_claim("S:C1", "first-semester results helps the ranking", "generalize")],
    )
    judge(item, Followed(sentence_id=item.sid, follows=True), claims, SHARED, FRAME)
    assert item.check == "failed" and "generalize" in item.why[-1]


def test_a_word_that_widens_the_claim_fails_by_code():
    item = _item("GB-ES1 − GB-E was {{A1}} in every institution.")
    span = item.own["M:A1"].split(":")[0]
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(sentence_id=item.sid, claims=[_claim("M:A1", span)]),
        SHARED,
        FRAME,
    )
    assert item.check == "failed" and "widens" in item.why[0]


def test_a_possible_explanation_is_kept_as_speculative_only_when_marked_in_the_discussion():
    text = "One possible reason is that first-semester grades capture early disengagement."
    claims = Claims(sentence_id="x", claims=[_claim("R:methods-5", "x y z", "speculate")])
    marked = _item(text, section="discussion")
    judge(marked, Followed(sentence_id="x", follows=True), claims, SHARED, FRAME)
    assert marked.check == "speculative"
    results = _item(text, section="results")
    judge(results, Followed(sentence_id="x", follows=True), claims, SHARED, FRAME)
    assert results.check == "failed"


def test_canaries_cover_the_errors_the_verifier_exists_to_catch():
    planted = canaries(FRAME, "seed", 40)
    texts = " ".join(c.text for c in planted)
    assert len(planted) >= 12
    assert "caused" in texts and "every other institution" in texts
    assert "decided from the rerun made for D1" in texts and "locked after" in texts
    assert all(c.sid.startswith("canary-") and c.canary for c in planted)


def test_a_widening_word_inside_a_denial_widens_nothing():
    item = _item(
        "The findings do not establish how the models rank students at other institutions."
    )
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(sentence_id=item.sid, claims=[]),
        SHARED,
        FRAME,
    )
    assert item.check == "entailed", item.why


def test_a_reason_the_record_itself_gives_is_a_restatement_not_an_explanation():
    shared = {**SHARED, "V:H4": "H4 was not shown: the interval includes 0"}
    item = _item("H4 was not shown because the interval includes zero.")
    claims = Claims(
        sentence_id=item.sid, claims=[_claim("V:H4", "the interval includes 0", "explain")]
    )
    judge(item, Followed(sentence_id=item.sid, follows=True), claims, shared, FRAME)
    assert item.check == "entailed", item.why


def test_a_pointer_has_the_exhibit_and_its_values_as_premise():
    own = premises("The comparisons are in {{tab:main}}.", [], FRAME)
    assert own["X:tab:main"].startswith("tab:main (The planned comparisons")
    assert "+0." in own["X:tab:main"]


def test_a_rewrite_keeps_every_mark_and_never_talks_about_the_check():
    item = _item("The gain was {{A1}} {{A1.ci}} ({{tab:main}}).")
    lost = fix_problems(item, "H1 was supported ({{tab:main}}).", FRAME)
    assert any("keep {{A1}}" in p for p in lost) and any("keep {{A1.ci}}" in p for p in lost)
    assert any("keep {{tab:main}}" in p for p in fix_problems(item, "The gain was {{A1}}.", FRAME))
    meta = fix_problems(item, "The premises do not state the gain ({{tab:main}}).", FRAME)
    assert any("never mention the premises" in p for p in meta)
    assert fix_problems(item, "", FRAME) == []


def test_a_dropped_pointer_is_named_again_by_code():
    sentences = [
        Sentence(text="GB-ES1 − GB-E was {{A1}}.", role="evidence"),
        Sentence(text="It looked large ({{tab:main}}).", role="evidence"),
    ]
    paper = Paper(
        title="T",
        abstract="A.",
        keywords=["k"],
        sections=[
            WrittenSection(
                section_id="results",
                heading="Results",
                paragraphs=[DraftParagraph(paragraph_id="results-1", sentences=sentences)],
            )
        ],
    )
    items = [Item("title", "T", [], "front"), Item("abstract.s1", "A.", [], "front")]
    items += [Item(f"results-1.s{n}", s.text, [], "results") for n, s in enumerate(sentences, 1)]
    for i in items:
        i.check = "entailed"
    items[-1].check = "failed"
    out = _apply(paper, items, FRAME, Report())
    kept = out.sections[0].paragraphs[0].sentences
    # The sentence that already prints a value the table shows takes the pointer.
    assert [s.text for s in kept] == ["GB-ES1 − GB-E was {{A1}} ({{tab:main}})."]


def test_a_dropped_pointer_no_sentence_prints_a_value_of_is_named_by_code():
    sentences = [
        Sentence(text="The models were compared.", role="topic"),
        Sentence(text="It looked large ({{tab:main}}).", role="evidence"),
    ]
    paper = Paper(
        title="T",
        abstract="A.",
        keywords=["k"],
        sections=[
            WrittenSection(
                section_id="results",
                heading="Results",
                paragraphs=[DraftParagraph(paragraph_id="results-1", sentences=sentences)],
            )
        ],
    )
    items = [Item("title", "T", [], "front"), Item("abstract.s1", "A.", [], "front")]
    items += [Item(f"results-1.s{n}", s.text, [], "results") for n, s in enumerate(sentences, 1)]
    for i in items:
        i.check = "entailed"
    items[-1].check = "failed"
    kept = _apply(paper, items, FRAME, Report()).sections[0].paragraphs[0].sentences
    assert kept[-1].text.startswith("{{tab:main}} shows the planned comparisons")
    assert kept[-1].origin == "code"


def test_a_pointer_sentence_never_prints_a_value_again_or_too_many():
    finding = Statement(
        statement_id="F1",
        type="finding",
        status="supported",
        text="GB-ES1 exceeded GB-E by {{A1}} {{A1.ci}}.",
        keys=["A1", "A1.ci"],
    )
    frame = dataclasses.replace(FRAME, statements={"F1": finding})
    assert pointer_sentence("tab:main", frame).statements == ["F1"]
    again = pointer_sentence("tab:main", frame, said={"A1"})
    assert again.statements == [] and again.text.startswith("{{tab:main}} shows")


def test_a_span_copied_with_a_hyphen_for_a_minus_sign_is_still_verbatim():
    item = _item("GB-ES1 − GB-E was {{A1}}.")
    span = item.own["M:A1"].split(",")[0].replace("−", "-")
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(sentence_id=item.sid, claims=[_claim("M:A1", span)]),
        SHARED,
        FRAME,
    )
    assert item.check == "entailed", item.why


def test_code_names_an_exhibit_the_writer_left_out_at_the_end_of_results():
    results = WrittenSection(
        section_id="results",
        heading="Results",
        paragraphs=[
            DraftParagraph(
                paragraph_id="results-1",
                sentences=[Sentence(text="GB-ES1 − GB-E was {{A1}}.", role="evidence")],
            )
        ],
    )
    out = name_every_exhibit([results], FRAME)
    # The sentence that prints a value the table shows names it; no sentence is added.
    assert [s.text for s in out[0].paragraphs[-1].sentences] == [
        "GB-ES1 − GB-E was {{A1}} ({{tab:main}})."
    ]


def test_a_verdict_premise_reads_as_the_sentence_a_writer_copies():
    paper = Paper(title="T", abstract="A.", keywords=["k"], sections=[])
    verdicts = {k: v for k, v in record(paper, FRAME).items() if k.startswith("V:")}
    assert verdicts and all(v.startswith(f"{k[2:]} was ") for k, v in verdicts.items())


def test_a_value_of_one_part_said_of_the_whole_fails_by_code():
    assert swapped_labels("Gain below − above the median admission grade was {{A2-below}}.", FRAME)
    assert swapped_labels("Gain below the median admission grade was {{A2-above}}.", FRAME)
    assert swapped_labels("Gain below the median admission grade was {{A2-below}}.", FRAME) == []
    # A label that names the other value says how they relate: not a swap.
    assert (
        swapped_labels("For GB-ES1 − GB-E, the course-level bootstrap gave {{A1-course}}.", FRAME)
        == []
    )


def test_a_cited_source_is_a_premise_with_its_abstract_and_the_researchers_note():
    source = Source(
        key="aulck2016",
        citation="Aulck et al. 2016",
        note="Predicts dropout from early academic records at a US university.",
        status="verified",
        title="Predicting Student Dropout in Higher Education",
        authors=["Aulck, Lovenoor", "Velagapudi, Nishant"],
        year=2016,
        abstract="We predict dropout from early records.",
    )
    frame = dataclasses.replace(FRAME, sources=[source])
    own = premises("Earlier work predicted dropout from early records [@aulck2016].", [], frame)
    assert own["C:aulck2016"].startswith("Aulck et al. (2016), “Predicting Student Dropout")
    assert "Abstract: We predict dropout" in own["C:aulck2016"]
    assert "early academic records at a US university" in own["C:aulck2016"]


def test_a_rerun_value_must_be_called_the_rerun_in_its_own_sentence():
    assert unnamed_reruns("The observed ranking gain was {{D1.A1}} {{D1.A1.ci}}.", FRAME)
    assert unnamed_reruns("The primary planned estimate was {{D1.A1}}.", FRAME)
    assert unnamed_reruns("The planned reruns gave {{D1.A1}} for A1.", FRAME) == []
    assert unnamed_reruns("With the planned one-hot coding the gain was {{D1.A1}}.", FRAME) == []


def test_a_value_copied_whole_is_a_verbatim_span():
    item = _item("The interval was {{A1.ci}}.")
    value = item.own["M:A1.ci"].rsplit(": ", 1)[-1]
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(sentence_id=item.sid, claims=[_claim("M:A1.ci", value)]),
        SHARED,
        FRAME,
    )
    assert item.check == "entailed", item.why


def test_a_broken_value_rule_fails_the_sentence_so_it_is_rewritten():
    item = _item("H2 was not shown ({{H2.verdict}}).")
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(sentence_id=item.sid, claims=[]),
        SHARED,
        FRAME,
    )
    assert item.check == "failed" and any("verdict word" in w for w in item.why)


def test_a_dropped_result_is_said_again_by_code():
    sentences = [
        Sentence(text="We report the planned comparisons.", role="topic"),
        Sentence(text="GB-ES1 beat GB-E everywhere by {{A1}} {{A1.ci}}.", role="evidence"),
    ]
    paper = Paper(
        title="T",
        abstract="A.",
        keywords=["k"],
        sections=[
            WrittenSection(
                section_id="results",
                heading="Results",
                paragraphs=[DraftParagraph(paragraph_id="results-1", sentences=sentences)],
            )
        ],
    )
    items = [Item("title", "T", [], "front"), Item("abstract.s1", "A.", [], "front")]
    items += [Item(f"results-1.s{n}", s.text, [], "results") for n, s in enumerate(sentences, 1)]
    for i in items:
        i.check = "entailed"
    items[-1].check = "failed"
    kept = _apply(paper, items, FRAME, Report()).sections[0].paragraphs[0].sentences
    core = kept[-1]
    assert core.origin == "code" and core.text.startswith("GB-ES1 − GB-E was {{A1}} {{A1.ci}}")
    assert "H1 was {{H1.verdict}}" in core.text
    assert FRAME.text_problems("results-1.s2", core.text) == []


def test_a_reason_a_statement_seeded_from_the_package_gives_is_the_record_itself():
    item = _item("H3 was deferred because the data has no entry year.", ["LIM-H3"])
    claims = Claims(
        sentence_id=item.sid,
        claims=[_claim("S:LIM-H3", "because the data has no entry year", "explain")],
    )
    judge(item, Followed(sentence_id=item.sid, follows=True), claims, SHARED, FRAME)
    assert item.check == "entailed", item.why


def test_dropping_the_only_sentence_with_the_ceiling_writes_it_again_by_code():
    evidence = build_evidence(
        ExperimentResultPackage.model_validate_json(erp_within_ceiling_bytes())
    )
    frame = dataclasses.replace(
        FRAME, evidence=evidence, allowed=typed_numbers(evidence), shown=shown(evidence)
    )
    dropped = "GB-ES1 came close to the bound of {{ceiling}} ({{mean-GB-ES1-recall_at_20}})."
    [core] = result_sentences(dropped, set(), frame)
    assert core.origin == "code" and "{{ceiling}}" in core.text
    assert "{{mean-GB-ES1-recall_at_20}}" in core.text
    assert frame.text_problems("results-1.s1", core.text) == []


def test_every_code_rule_runs_on_every_kind_of_mark_without_failing():
    marks = " ".join(f"{{{{{k}}}}}" for k in FRAME.ledger)
    text = f"GB-ES1 − GB-E and the gain below the median admission grade were {marks}."
    item = _item(text)
    code_problems(item, SHARED, FRAME)  # a verdict, a count, an interval and a share alike
    for c in canaries(FRAME, "seed", 40):
        code_problems(c, SHARED, FRAME)


def test_a_label_that_is_one_side_of_a_contrast_is_not_a_swap():
    text = "The gain below the median admission grade minus the gain above it was {{A2}}."
    assert swapped_labels(text, FRAME) == []


def test_the_researchers_account_of_the_study_is_a_shared_premise():
    paper = Paper(title="T", abstract="A.", keywords=["k"], sections=[])
    case = {
        "intent": "Decide whether the tutoring team can rely on the list.",
        "problem": "How well can dropout be predicted?",
        "context": "Advisers contact about a fifth of first-year students each January.",
        "constraints": ["Make no causal claim"],
    }
    shared = record(paper, FRAME, case)
    assert "a fifth of first-year students each January" in shared["R:case"]
    assert "Make no causal claim" in shared["R:case"]
    assert "R:case" not in record(paper, FRAME)


def test_the_conclusion_keeps_each_hypothesis_result_even_when_results_states_it_too():
    def section(sid, sentences):
        return WrittenSection(
            section_id=sid,
            heading=sid.title(),
            paragraphs=[DraftParagraph(paragraph_id=f"{sid}-1", sentences=sentences)],
        )

    results = [Sentence(text="GB-ES1 − GB-E was {{A1}} {{A1.ci}}.", role="evidence")]
    conclusion = [
        Sentence(text="GB-ES1 improved ranking by {{A1}}; H1 was {{H1.verdict}}.", role="topic"),
        Sentence(text="Further evaluation is needed.", role="summary"),
    ]
    paper = Paper(
        title="T",
        abstract="A.",
        keywords=["k"],
        sections=[section("results", results), section("conclusion", conclusion)],
    )
    items = [Item("title", "T", [], "front"), Item("abstract.s1", "A.", [], "front")]
    items += [Item("results-1.s1", results[0].text, [], "results")]
    items += [
        Item(f"conclusion-1.s{n}", s.text, [], "conclusion") for n, s in enumerate(conclusion, 1)
    ]
    for i in items:
        i.check = "entailed"
    items[3].check = "failed"
    kept = _apply(paper, items, FRAME, Report()).sections[1].paragraphs[0].sentences
    assert any(s.origin == "code" and "H1 was {{H1.verdict}}" in s.text for s in kept)


def test_a_value_copied_from_a_statement_is_a_verbatim_span():
    item = _item("The gain was {{A1}}.", ["C1"])
    shared = {**SHARED, "S:X": "the gain was +0.111 in this polytechnic"}
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(sentence_id=item.sid, claims=[_claim("S:X", "+0.111")]),
        shared,
        FRAME,
    )
    assert item.check == "entailed", item.why


def test_code_names_a_left_out_exhibit_with_a_locked_claim_on_its_values():
    finding = Statement(
        statement_id="F1",
        type="finding",
        status="supported",
        text="GB-ES1 exceeded GB-E by {{A1}} {{A1.ci}}; H1 was {{H1.verdict}}.",
        keys=["A1", "A1.ci", "H1.verdict"],
    )
    frame = dataclasses.replace(FRAME, statements={**FRAME.statements, "F1": finding})
    results = WrittenSection(
        section_id="results",
        heading="Results",
        paragraphs=[
            DraftParagraph(
                paragraph_id="results-1",
                sentences=[Sentence(text="The models were compared.", role="topic")],
            )
        ],
    )
    last = name_every_exhibit([results], frame)[0].paragraphs[-1].sentences[-1]
    assert last.text == (
        "GB-ES1 exceeded GB-E by {{A1}} {{A1.ci}}; H1 was {{H1.verdict}} ({{tab:main}})."
    )
    assert last.statements == ["F1"] and last.origin == "code"
    assert frame.text_problems("results-1.s2", last.text) == []


def test_a_rewrite_that_states_a_locked_statement_it_did_not_carry_takes_it_on():
    item = _item("H3 was deferred because the data has no entry year.")
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(
            sentence_id=item.sid,
            claims=[_claim("S:LIM-H3", "deferred because the data has no entry year")],
        ),
        SHARED,
        FRAME,
    )
    assert item.check == "entailed", item.why
    assert item.adopted == ["LIM-H3"]
    # A statement that is not locked is no premise at all.
    item = _item("H7 was deferred because the data has no entry year.")
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(sentence_id=item.sid, claims=[_claim("S:LIM-H7", "deferred because the data")]),
        SHARED,
        FRAME,
    )
    assert item.check == "failed" and item.adopted == []


def test_exhibits_a_statement_covers_share_one_pointer_sentence():
    frame = dataclasses.replace(
        FRAME,
        labels={"fig:a", "tab:b"},
        shown={"fig:a": {"A1"}, "tab:b": {"A1"}},
        statements={
            "F1": Statement(
                statement_id="F1", type="finding", status="supported", text="It rose.", keys=["A1"]
            )
        },
    )
    told = pointer_sentences(["fig:a", "tab:b"], frame)
    assert [s.text for s in told] == ["It rose ({{fig:a}}; {{tab:b}})."]


def test_a_rewrite_says_less_never_more():
    item = _item("The gain held.", ["C1"])
    told = fix_problems(item, "The gain held at {{A1}}.", FRAME)
    assert any("did not print" in p for p in told)


def test_a_consequence_rests_on_what_the_researchers_will_do_with_the_answer():
    frame = dataclasses.replace(FRAME, story=StoryNeeds(consequence="rely on the January list"))
    item = Item(
        "introduction-2.s3",
        "Without it, the team cannot rely on the list.",
        [],
        "introduction",
        role="consequence",
    )
    own = own_premises(item, frame)
    assert "rely on the January list" in own["P:consequence"]
    item.role = "topic"
    assert "P:consequence" not in own_premises(item, frame)


def test_a_dropped_sentence_the_story_needs_is_said_in_the_words_of_its_statement():
    dropped = Sentence(
        text="H3 waits for later cohorts.", role="further_research", statements=["LIM-H3"]
    )
    told = story_sentences(dropped, [], FRAME)
    assert [(s.text, s.role, s.origin) for s in told] == [
        ("H3 was deferred because the data has no entry year.", "further_research", "code")
    ]
    assert story_sentences(dropped, told, FRAME) == []


def test_a_point_with_values_is_not_said_again_in_the_introduction():
    frame = dataclasses.replace(
        FRAME,
        statements={
            **FRAME.statements,
            "C9": Statement(
                statement_id="C9", type="conclusion", status="supported", text="It rose by {{A1}}."
            ),
        },
    )
    dropped = Sentence(text="The point.", role="point", statements=["C9"])
    assert story_sentences(dropped, [], frame, "introduction") == []
    assert [s.text for s in story_sentences(dropped, [], frame, "conclusion")] == [
        "It rose by {{A1}}."
    ]


def test_a_rewrite_that_copies_a_sentence_of_another_section_is_not_taken():
    said = "The proposed test of whether second-semester results add to GB-ES1 was deferred."
    conclusion = Item("conclusion-1.s8", said, ["H6"], "conclusion")
    discussion = Item("discussion-4.s3", "H6 is left open.", [], "discussion")
    items = [conclusion, discussion]
    assert repeated(discussion, said, items)
    assert not repeated(discussion, "Whether second-semester results add remains open.", items)


def test_a_sentence_another_section_says_word_for_word_fails_by_code():
    item = _item("The gain held in these splits.", section="conclusion")
    item.twin = "discussion-3.s1"
    assert any("word for word" in p for p in code_problems(item, SHARED, FRAME))


def test_a_rewrite_of_the_abstract_is_no_longer_than_its_sentence():
    item = Item("abstract.s4", "The gain was {{A1}}.", [], "front")
    longer = "The estimated gain in these random splits was {{A1}}."
    assert any("no longer" in p for p in fix_problems(item, longer, FRAME))


def test_code_never_says_again_a_story_sentence_the_paper_says_already():
    implication = Statement(
        statement_id="IMP1",
        type="implication",
        status="proposed",
        text="The findings support evaluating the ranking before adoption.",
    )
    frame = dataclasses.replace(FRAME, statements={"IMP1": implication})
    dropped = Sentence(text="It may matter.", role="significance", statements=["IMP1"])
    assert story_sentences(dropped, [], frame, "discussion")
    said = {"The findings support evaluating the ranking before adoption."}
    assert story_sentences(dropped, [], frame, "discussion", said) == []


def test_a_hypothesis_named_beside_a_shared_verdict_mark_gets_its_own_verdict_premise():
    told = premises("H2 and H4 were {{H2.verdict}}.", [], FRAME)
    assert "M:H2.verdict" in told and "M:H4.verdict" in told
    assert told["M:H2.verdict"] == "H2 was not shown."
    assert told["M:H4.verdict"] == "H4 was not shown."


def test_a_rewrite_of_an_abstract_sentence_is_judged_in_the_whole_abstract():
    items = [
        Item("title", "Early warning of student dropout from first-semester records", [], "front"),
        Item("abstract.s1", "The gain was {{A1}} {{A1.ci}}; H1 was {{H1.verdict}}.", [], "front"),
        Item("abstract.s2", "H2 and H4 were {{H2.verdict}}.", [], "front"),
        Item("abstract.s3", "The subgroup difference was {{A2}}.", [], "front"),
    ]
    again = "The subgroup difference was {{A2}}; H2 was {{H2.verdict}}."
    assert abstract_breaks(items[3], again, items, FRAME)
    assert abstract_breaks(items[3], "The subgroup difference was {{A2}}.", items, FRAME) == []
    assert abstract_breaks(_item("The gain held."), "It held.", items, FRAME) == []


def test_a_dropped_consequence_is_said_again_from_the_researchers_span():
    story = StoryNeeds(consequence="The tutoring team can rely on a first-semester warning list")
    frame = dataclasses.replace(FRAME, story=story)
    dropped = Sentence(text="It matters.", role="consequence")
    told = story_sentences(dropped, [], frame, "introduction")
    assert [s.text for s in told] == [
        "Without this answer, it cannot be known whether the tutoring team can rely on a "
        "first-semester warning list."
    ]
    assert story_sentences(dropped, [], frame, "discussion") == []


def test_the_verifier_is_given_the_order_of_the_models_by_code():
    ranked = rankings(FRAME)["R:rank-recall_at_20"]
    order = [ranked.index(t) for t in ("GB-ES1U (sensitivity)", "GB-ES1 (proposed)", "LR-E")]
    assert order == sorted(order)
    # The sensitivity variant is read beside the models, not ranked against them.
    assert "Of the proposed, baseline and control models, GB-ES1 is best." in ranked
    assert "R:rank-recall_at_20" in record(
        Paper(title="T", abstract="A.", keywords=[], sections=[]), FRAME
    )


def test_a_rewrite_that_says_again_what_its_section_says_is_held_to_the_papers_own_rule():
    later = Item(
        "introduction-1.s7",
        "The analysis uses information known at enrolment and results available by the end of "
        "the first semester.",
        [],
        "introduction",
    )
    earlier = Item(
        "introduction-1.s5", "The practical task is to predict early.", [], "introduction"
    )
    rewrite = (
        "The analysis assesses prediction using enrolment information and results available by "
        "the end of the first semester."
    )
    # The rewrite comes before the sentence it repeats; it is still a repeat.
    assert repeated(earlier, rewrite, [earlier, later])
    assert not repeated(earlier, "The tutoring team acts each January.", [earlier, later])


def test_a_sentence_about_the_rerun_prints_the_reruns_value_not_the_first_runs():
    said = "In the planned one-hot rerun, GB-ES1 exceeded GB-E by {{A1}}."
    assert rerun_said_of_first_run(said, FRAME) == [
        "the sentence speaks of the rerun as planned (one-hot categories) but prints {{A1}}, the "
        "value of the runs as first made; the rerun is {{D1.A1}}"
    ]
    both = "GB-ES1 exceeded GB-E by {{A1}}; the rerun as planned gave {{D1.A1}}."
    assert rerun_said_of_first_run(both, FRAME) == []


def test_a_rewrite_never_speaks_of_the_checks_of_the_text():
    item = _item("The grade-group result reads as no clear difference.", ["C1"])
    told = fix_problems(item, "The read-back holds every sentence to no clear difference.", FRAME)
    assert any("never mention the premises" in p for p in told)


def test_only_a_value_of_a_run_made_again_is_called_a_rerun():
    from logos_writing.verify import rerun_said_of_no_rerun

    told = rerun_said_of_no_rerun("The course-level rerun estimate was {{A3-course}}.", FRAME)
    assert told and "no run was made again" in told[0]
    assert rerun_said_of_no_rerun("In the rerun as planned, the gain was {{D1.A1}}.", FRAME) == []


def test_a_card_s_paper_is_cited_only_for_what_its_own_sentences_state():
    from logos_writing.sources import Source
    from logos_writing.verify import source_premise

    paper = Source(
        key="kemper2020",
        citation="10.1080/21568235.2020.1718520",
        note="A note that says more than the paper.",
        status="verified",
        authors=["Kemper, L.", "Vorhoff, G."],
        year=2020,
        title="Predicting Student Dropout",
        abstract="An abstract that says more than the quote.",
        card_id="card-kemper",
        quotes=["Predictions from the first semester alone were less accurate."],
    )
    premise = source_premise(paper)
    assert "What the source states: Predictions from the first semester alone" in premise
    assert "note" not in premise.lower() and "abstract that says more" not in premise
