import dataclasses
import json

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
from logos_writing.style import split_sentences
from logos_writing.verify import (
    Claim,
    Claims,
    Followed,
    Item,
    Report,
    Support,
    _apply,
    _items,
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
            # Named by what it says: the Methods introduce only the hypotheses tested.
            text=(
                "The hypothesis that the gain holds in later cohorts was deferred because the data "
                "has no entry year."
            ),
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


def test_a_planted_sentence_is_false_on_a_metric_where_lower_is_better():
    """COIL planted "LR-NONE did better than LR-CW, by −0.142" on the Brier score, where lower is
    better: the sentence was true, and the verifier that passed it was called unreliable."""
    doc = json.loads(erp_bytes())
    for metric in doc["protocol"]["specification"]["metrics"]:
        metric["direction"] = "lower"
    first = next(c for c in doc["results"]["comparisons"] if c["comparison_id"] == "A1")
    target, control = first["label"].split(" − ")
    assert first["estimate"] > 0
    lower = build_evidence(ExperimentResultPackage.model_validate(doc))

    def said(frame) -> str:
        return " ".join(c.text for c in canaries(frame, "seed", 40))

    # the target scored higher: better where higher is better, worse where lower is
    assert f"{control} did better than {target}, by {{{{A1}}}}" in said(FRAME)
    assert f"{target} did better than {control}, by {{{{A1}}}}" in said(
        dataclasses.replace(FRAME, evidence=lower)
    )


def test_no_planted_sentence_is_true_of_a_plan_locked_a_second_time():
    doc = json.loads(erp_bytes())
    doc["protocol"]["lock"]["relocked"] = [
        {"hypothesis_id": "H2", "at": "2026-12-23T05:47:48+00:00", "before_seal": True}
    ]
    again = build_evidence(ExperimentResultPackage.model_validate(doc))
    planted = canaries(dataclasses.replace(FRAME, evidence=again), "seed", 40)
    assert not any("locked after" in c.text for c in planted)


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


def test_a_table_is_named_in_results_where_its_values_are_printed_though_later_named():
    def section(sid, text):
        return WrittenSection(
            section_id=sid,
            heading=sid.title(),
            paragraphs=[
                DraftParagraph(
                    paragraph_id=f"{sid}-1", sentences=[Sentence(text=text, role="evidence")]
                )
            ],
        )

    # v114: Results printed the table's values without naming it, the Discussion named it, and
    # the table stood in the Discussion.
    out = name_every_exhibit(
        [
            section("results", "GB-ES1 − GB-E was {{A1}}."),
            section("discussion", "The comparison stayed clear ({{tab:main}})."),
        ],
        FRAME,
    )
    assert out[0].paragraphs[0].sentences[0].text == "GB-ES1 − GB-E was {{A1}} ({{tab:main}})."
    assert out[1].paragraphs[0].sentences[0].text.endswith("({{tab:main}}).")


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


def test_a_contrast_named_with_the_part_its_value_is_taken_on_is_not_a_swap():
    # A2-below compares the same two treatments as A1, on a part of the data: naming the
    # contrast and the part says what the value is.
    text = "GB-ES1 − GB-E below the median admission grade was {{A2-below}}."
    assert swapped_labels(text, FRAME) == []


def test_a_contrast_named_without_the_part_its_value_is_taken_on_is_still_a_swap():
    assert swapped_labels("GB-ES1 − GB-E was {{A2-below}}.", FRAME)
    # Only one part of the two the value sets apart is said.
    assert swapped_labels("GB-ES1 − GB-E below the median admission grade was {{A2}}.", FRAME)
    # The part is said, but the contrast named is of two other treatments.
    assert swapped_labels("GB-E − LR-E below the median admission grade was {{A2-below}}.", FRAME)


def test_a_descriptive_of_an_analysis_of_the_same_treatments_said_with_its_part_is_no_swap():
    import copy

    frame = copy.deepcopy(FRAME)
    text = "GB-ES1 − GB-E flagged {{A5}} with no first-semester evaluation."
    # The descriptive belongs to no analysis that compares these treatments: still a swap.
    assert swapped_labels(text, frame)
    a5 = next(d for d in frame.evidence.pkg.results.descriptives if d.descriptive_id == "A5")
    a5.analysis_id = "A2"
    assert swapped_labels(text, frame) == []
    assert swapped_labels("GB-ES1 − GB-E flagged {{A5}}.", frame)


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
    # Said in words, as code writes the result in the Results, never as a table's label.
    assert core.origin == "code" and core.text == (
        "The mean gain in recall at 20% flagged of GB-ES1 over GB-E was {{A1}} "
        "(95% interval {{A1.ci}}); H1 was {{H1.verdict}}; the whole interval lies beyond the "
        "smallest effect of interest, 0.05."
    )
    assert FRAME.trusted(core)
    assert FRAME.text_problems("results-1.s2", core.text) == []


def test_a_dropped_claim_said_again_with_its_result_is_not_followed_by_the_result_twice():
    frame = dataclasses.replace(
        FRAME,
        statements={
            **FRAME.statements,
            "C9": Statement(
                statement_id="C9",
                type="conclusion",
                status="supported",
                text="First-semester results raised recall by {{A1}} {{A1.ci}}; H1 was "
                "{{H1.verdict}}.",
            ),
        },
    )
    sentences = [
        Sentence(
            text="First-semester inputs lifted recall by {{A1}} {{A1.ci}}; H1 was {{H1.verdict}}.",
            role="point",
            statements=["C9"],
        ),
        Sentence(text="Whether it holds for later cohorts remains open.", role="further_research"),
    ]
    paper = Paper(
        title="T",
        abstract="A.",
        keywords=["k"],
        sections=[
            WrittenSection(
                section_id="conclusion",
                heading="Conclusion",
                paragraphs=[DraftParagraph(paragraph_id="conclusion-1", sentences=sentences)],
            )
        ],
    )
    items = [Item("title", "T", [], "front"), Item("abstract.s1", "A.", [], "front")]
    items += [
        Item(f"conclusion-1.s{n}", s.text, list(s.statements), "conclusion")
        for n, s in enumerate(sentences, 1)
    ]
    for i in items:
        i.check = "entailed"
    items[2].check = "failed"
    kept = _apply(paper, items, frame, Report()).sections[0].paragraphs[0].sentences
    printing = [s.text for s in kept if "{{A1}}" in s.text]
    assert printing == [
        "First-semester results raised recall by {{A1}} {{A1.ci}}; H1 was {{H1.verdict}}."
    ]


def test_a_reason_a_statement_seeded_from_the_package_gives_is_the_record_itself():
    item = _item(
        "The hypothesis that the gain holds in later cohorts was deferred because the data has "
        "no entry year.",
        ["LIM-H3"],
    )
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


def test_words_several_labels_share_before_their_comma_name_no_one_value():
    import copy
    from dataclasses import replace

    frame = copy.deepcopy(FRAME)
    share = frame.ledger["A5"]
    frame.ledger["A5"] = replace(share, label="Share of the excess Brier score a shift removed")
    text = "The shift removed {{A5}} of its Brier score excess."
    frame.ledger["Z1"] = replace(share, label="Brier score, weighted model")
    # One value goes by these words: printing another beside them is a swap.
    assert swapped_labels(text, frame)
    # Two values do (I16): the words name the measure.
    frame.ledger["Z2"] = replace(share, label="Brier score, unweighted model")
    assert swapped_labels(text, frame) == []


def test_a_sentence_that_names_the_treatments_a_comparison_sets_side_by_side_is_not_a_swap():
    # The treatment's own means have labels too ("GB-ES1-SEM, mean over …"): naming the
    # treatment says what the value compares, not that the sentence prints its mean.
    import copy
    from dataclasses import replace

    frame = copy.deepcopy(FRAME)
    a1 = next(c for c in frame.evidence.pkg.results.comparisons if c.comparison_id == "A1")
    a1.target_treatment_id = "GB-ES1-SEM"
    mean = "mean-GB-ES1-recall_at_20"
    frame.ledger[mean] = replace(frame.ledger[mean], label="GB-ES1-SEM, mean over five splits")
    text = "GB-ES1-SEM raised recall at 20% flagged over GB-E by {{A1}}."
    assert swapped_labels(text, frame) == []
    # Naming another value's label is still a swap.
    a1.target_treatment_id = "GB-ES1"
    assert swapped_labels(text, frame)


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


def test_a_comparison_with_prior_studies_is_never_dropped_whole():
    topic = Sentence(text="The gain extends earlier work.", role="topic")
    a = Sentence(text="Chow et al. (2024) found an earlier gain [@chow2024].", role="comparison")
    b = Sentence(text="Martins (2023) found the same [@martins2023].", role="comparison")
    paper = Paper(
        title="T",
        abstract="A.",
        keywords=["k"],
        sections=[
            WrittenSection(
                section_id="discussion",
                heading="Discussion",
                paragraphs=[DraftParagraph(paragraph_id="discussion-4", sentences=[topic, a, b])],
            )
        ],
    )

    def kept(checks):
        items = [Item("title", "T", [], "front"), Item("abstract.s1", "A.", [], "front")]
        items += [
            Item(f"discussion-4.s{n}", x.text, [], "discussion")
            for n, x in enumerate([topic, a, b], 1)
        ]
        for i, c in zip(items, ["entailed", "entailed", *checks], strict=True):
            i.check = c
        out = _apply(paper, items, FRAME, Report()).sections[0].paragraphs[0].sentences
        return [(x.role, x.check) for x in out]

    # One comparison holds: the failed one is dropped, as any failed sentence is.
    assert kept(["entailed", "entailed", "failed"]) == [
        ("topic", "entailed"),
        ("comparison", "entailed"),
    ]
    # None holds: they stay, failed, so the paper shows the missing comparison as a draft.
    assert kept(["entailed", "failed", "failed"])[1:] == [
        ("comparison", "failed"),
        ("comparison", "failed"),
    ]


def test_a_failed_sentence_whose_drop_breaks_a_rule_of_the_paper_stays_failed():
    from collections import Counter

    from logos_writing.verify import held_drops

    topic = Sentence(text="The models differ for the subgroup.", role="topic", statements=["C1"])
    reading = Sentence(text="The interval was wide.", role="qualification", statements=["F1"])
    other = Sentence(text="A reader may doubt the split.", role="topic")
    answer = Sentence(text="But the split was fixed in advance.", role="summary")
    extra = Sentence(text="The plan was locked first.", role="evidence")
    paper = Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[
            WrittenSection(
                section_id="discussion",
                heading="Discussion",
                paragraphs=[
                    DraftParagraph(paragraph_id="discussion-2", sentences=[topic, reading]),
                    DraftParagraph(paragraph_id="discussion-5", sentences=[other, answer, extra]),
                ],
            )
        ],
    )

    def faults(p: Paper) -> Counter:
        # The guard of the paper: here, only a paragraph left with one sentence.
        return Counter(
            f"{q.paragraph_id}: one sentence"
            for sec in p.sections
            for q in sec.paragraphs
            if len(q.sentences) == 1
        )

    items = [
        Item(f"{pid}.s{n}", x.text, list(x.statements), "discussion", role=x.role)
        for pid, xs in (
            ("discussion-2", [topic, reading]),
            ("discussion-5", [other, answer, extra]),
        )
        for n, x in enumerate(xs, 1)
    ]
    for i in items:
        i.check = "failed" if i.sid in ("discussion-2.s2", "discussion-5.s2") else "entailed"
    hold = held_drops(paper, items, FRAME, faults)
    # The only sentence reading the result stays, failed: without it the paragraph is one
    # sentence. A failed sentence the paragraph can lose is dropped, as before.
    assert hold == {"discussion-2.s2"}
    assert "dropping it breaks a rule" in next(i for i in items if i.sid in hold).why[-1]
    report = Report()
    out = _apply(paper, items, FRAME, report, hold)
    kept = {q.paragraph_id: [x.check for x in q.sentences] for q in out.sections[0].paragraphs}
    assert kept == {
        "discussion-2": ["entailed", "failed"],
        "discussion-5": ["entailed", "entailed"],
    }
    assert report.checks["discussion-2.s2"]["check"] == "failed"
    assert report.checks["discussion-5.s2"]["check"] == "dropped"


def test_a_hypothesis_compared_with_prior_studies_keeps_its_failed_comparison():
    base = _bounded_frame()
    chow = base.sources[0].model_copy(update={"key": "chow2024", "card_id": "card-2"})
    lee = base.sources[0].model_copy(update={"key": "lee2022", "card_id": "card-3"})
    h1 = base.synthesis.comparisons[0]
    plan = base.synthesis.model_copy(
        update={
            "comparisons": [
                h1,
                h1.model_copy(update={"card_id": "card-2", "hypothesis_id": "H3"}),
                h1.model_copy(update={"card_id": "card-3"}),
            ]
        }
    )
    frame = dataclasses.replace(base, sources=[*base.sources, chow, lee], synthesis=plan)
    topic = Sentence(text="The gain extends earlier work.", role="topic")
    on_h1 = Sentence(text="Martins (2023) found the same [@martins2023].", role="comparison")
    on_h3 = Sentence(text="Chow et al. (2024) used another model [@chow2024].", role="comparison")
    on_h1_too = Sentence(text="Lee (2022) found it too [@lee2022].", role="comparison")
    sentences = [topic, on_h1, on_h3, on_h1_too]
    paper = Paper(
        title="T",
        abstract="A.",
        keywords=["k"],
        sections=[
            WrittenSection(
                section_id="discussion",
                heading="Discussion",
                paragraphs=[DraftParagraph(paragraph_id="discussion-4", sentences=sentences)],
            )
        ],
    )
    items = [Item("title", "T", [], "front"), Item("abstract.s1", "A.", [], "front")]
    items += [
        Item(f"discussion-4.s{n}", x.text, [], "discussion") for n, x in enumerate(sentences, 1)
    ]
    for i, c in zip(items, ["entailed"] * 4 + ["failed", "failed"], strict=True):
        i.check = c
    out = _apply(paper, items, frame, Report()).sections[0].paragraphs[0].sentences
    # H1 is still compared by Martins, so Lee's failed sentence goes; H3 has no other
    # comparison, so Chow's stays, failed, and the paper is a draft that shows it.
    assert [(x.text, x.check) for x in out[1:]] == [
        (on_h1.text, "entailed"),
        (on_h3.text, "failed"),
    ]


def test_a_claim_rests_on_two_places_of_the_record_or_on_a_comparison_and_its_source():
    frame = _bounded_frame()
    followed = Followed(sentence_id="introduction-4.s2", follows=True)
    shared = {
        **SHARED,
        "R:methods-2": "GB-C is gradient boosting on group C. GB-CW adds group W.",
        "R:methods-3": "The primary metric is the mean absolute error.",
    }
    item = Item("introduction-4.s2", "We compared the error with and without W.", [], "intro")
    item.own = {}
    record_twice = Claim(
        claim="The study compared the error of GB-C and GB-CW",
        label="supported",
        relation="aggregate",
        premise="R:methods-3",
        support_span="the mean absolute error",
        also=[Support(premise="R:methods-2", support_span="GB-CW adds group W")],
    )
    judge(item, followed, Claims(sentence_id=item.sid, claims=[record_twice]), shared, frame)
    assert item.check == "entailed", item.why
    # A side whose words are not in its premise still rests on nothing.
    wrong = record_twice.model_copy(
        update={"also": [Support(premise="R:methods-2", support_span="GB-CW drops group W")]}
    )
    judge(item, followed, Claims(sentence_id=item.sid, claims=[wrong]), shared, frame)
    assert item.check == "failed"

    item = Item("discussion-4.s2", "Martins et al. used another split.", [], "discussion")
    item.near = ["@martins2023"]
    item.own = own_premises(item, frame)
    item.own["C:martins2023"] = "We split the cohorts by year."
    stance = Claim(
        claim="The source and this study split the data differently",
        label="supported",
        relation="compare",
        premise="K:martins2023",
        support_span="a different split",
        also=[Support(premise="C:martins2023", support_span="split the cohorts by year")],
    )
    judge(item, followed, Claims(sentence_id=item.sid, claims=[stance]), SHARED, frame)
    assert item.check == "entailed", item.why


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


def test_a_result_said_first_in_results_is_not_the_repeat_of_the_conclusions_recall_in_code():
    # The Conclusion recalls H1 in code's words; Results said it first, in the same words.
    core = result_sentences("H1 was {{H1.verdict}} at {{A1}}.", set(), FRAME)[0]
    assert FRAME.trusted(core)
    model = core.model_copy(update={"origin": "model", "check": "pending"})

    def section(sid, sentence):
        return WrittenSection(
            section_id=sid,
            heading=sid.title(),
            paragraphs=[DraftParagraph(paragraph_id=f"{sid}-1", sentences=[sentence])],
        )

    paper = Paper(
        title="T",
        abstract="A.",
        keywords=["k"],
        sections=[section("results", model), section("conclusion", core)],
    )
    (item,) = [i for i in _items(paper, FRAME) if i.sid == "results-1.s1"]
    assert item.twin == ""
    # Said again after a sentence of the paper, it is the repeat.
    later = paper.model_copy(
        update={"sections": [section("results", core), section("conclusion", model)]}
    )
    (item,) = [i for i in _items(later, FRAME) if i.sid == "conclusion-1.s1"]
    assert item.twin == "results-1.s1"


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


def test_a_sentence_that_states_the_claim_another_sentence_of_its_paragraph_carries_fails():
    frame = dataclasses.replace(
        FRAME,
        statements={
            **FRAME.statements,
            "IMP9": Statement(
                statement_id="IMP9",
                type="implication",
                status="proposed",
                text="The gain supports evaluating a ranking for the January workflow.",
            ),
        },
    )
    item = Item(
        "discussion-6.s1",
        "For the team, the gain makes evaluating a ranking for the January workflow worthwhile.",
        [],
        "discussion",
        role="topic",
        near=["LIB-use-1", "IMP9"],
    )
    item.own = premises(item.text, [], frame)
    told = _claim("S:IMP9", "evaluating a ranking for the January workflow")
    followed = Followed(sentence_id=item.sid, follows=True)
    judge(item, followed, Claims(sentence_id=item.sid, claims=[told]), SHARED, frame)
    assert item.check == "failed"
    assert any("another sentence of its paragraph carries" in w for w in item.why)
    # The sentence that carries the implication states it.
    item.statements, item.near = ["IMP9"], ["IMP9"]
    item.own = premises(item.text, ["IMP9"], frame)
    judge(item, followed, Claims(sentence_id=item.sid, claims=[told]), SHARED, frame)
    assert item.check == "entailed", item.why


def test_a_sentence_that_rewords_the_implication_another_sentence_carries_is_told_so():
    frame = dataclasses.replace(
        FRAME,
        statements={
            **FRAME.statements,
            "IMP9": Statement(
                statement_id="IMP9",
                type="implication",
                status="proposed",
                text="The gain supports evaluating a ranking for the January workflow.",
            ),
        },
    )
    item = Item(
        "discussion-7.s1",
        "A ranking may be piloted in January, with people reviewing it.",
        ["LIB-use-1"],
        "discussion",
        role="topic",
        near=["LIB-use-1", "IMP9"],
    )
    item.own = premises(item.text, item.statements, frame)
    # The verifier rests the claim on the implication's bounds and finds no span for it.
    told = _claim("B:IMP9", "may be piloted in January")
    followed = Followed(sentence_id=item.sid, follows=True)
    judge(item, followed, Claims(sentence_id=item.sid, claims=[told]), SHARED, frame)
    assert any("it states IMP9, which another sentence" in w for w in item.why), item.why


def test_a_rewrite_that_states_a_locked_statement_it_did_not_carry_takes_it_on():
    item = _item(
        "The hypothesis that the gain holds in later cohorts was deferred because the data has "
        "no entry year."
    )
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
        (
            "The hypothesis that the gain holds in later cohorts was deferred because the data "
            "has no entry year.",
            "further_research",
            "code",
        )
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


def test_a_dropped_sentence_that_carried_a_claim_is_said_in_its_approved_words_in_any_role():
    # The implication planned as a paragraph's summary: dropped, the Discussion would end on the
    # limit before it and never say what the reader may do.
    implication = Statement(
        statement_id="IMP1",
        type="implication",
        status="proposed",
        text="The findings support evaluating the ranking before adoption.",
        approved_text="The results suggest evaluating the ranking before adoption.",
    )
    limit = Statement(statement_id="LIM-1", type="limitation", status="bounded", text="A limit.")
    frame = dataclasses.replace(FRAME, statements={"IMP1": implication, "LIM-1": limit})
    dropped = Sentence(text="It may matter.", role="summary", statements=["IMP1"])
    told = story_sentences(dropped, [], frame, "discussion")
    assert [(s.text, s.role, s.statements) for s in told] == [
        ("The results suggest evaluating the ranking before adoption.", "summary", ["IMP1"])
    ]
    # Another sentence of the paragraph says the claim still; a limit dropped is not restored.
    assert story_sentences(dropped, told, frame, "discussion") == []
    bound = Sentence(text="It is bounded.", role="qualification", statements=["LIM-1"])
    assert story_sentences(bound, [], frame, "discussion") == []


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


def _bounded_frame():
    from logos_writing.argument import ToulminCard
    from logos_writing.synthesis import Attribute, Comparison, SynthesisPlan

    source = Source(
        key="martins2023",
        citation="Martins et al. 2023",
        note="",
        status="verified",
        title="Early prediction of student performance",
        card_id="card-1",
    )
    card = ToulminCard(
        claim_id="F1",
        claim="The gain was {{A1}}.",
        data=["A1"],
        warrant="A positive interval supports a measured gain.",
        qualifier="within the evaluated splits",
        rebuttals=["The analysis does not establish performance at other institutions."],
    )
    plan = SynthesisPlan(
        comparisons=[
            Comparison(
                card_id="card-1",
                hypothesis_id="H1",
                attributes=[
                    Attribute(attribute="dataset", atom_id="CARD:card-1.data1", same=True),
                    Attribute(attribute="metric", atom_id="CARD:card-1.finding1", same=True),
                    Attribute(attribute="outcome", atom_id="n/r", same=False),
                    Attribute(attribute="split", atom_id="CARD:card-1.data2", same=False),
                ],
                finding="CARD:card-1.finding1",
                direction="same",
                relation="confirms_assumption",
                # The argument locked the comparison of the two results on the same metric.
                statement_id="CMP1",
            )
        ]
    )
    statements = {
        **FRAME.statements,
        "F1": Statement(statement_id="F1", type="finding", status="supported", text="A gain."),
        "C2": Statement(
            statement_id="C2",
            type="conclusion",
            status="supported",
            text="The gain helps.",
            links_from=["F1"],
            origin="model",
        ),
    }
    return dataclasses.replace(
        FRAME, sources=[source], bounds={"F1": card}, synthesis=plan, statements=statements
    )


def test_a_sentence_that_bounds_a_claim_rests_on_the_claims_own_toulmin_card():
    frame = _bounded_frame()
    # A qualification carries no statement: it bounds the claim its paragraph argues.
    item = Item("discussion-1.s3", "It does not reach other institutions.", [], "discussion")
    item.near = ["C2"]
    own = own_premises(item, frame)
    assert "within the evaluated splits" in own["B:F1"]
    assert "does not establish performance at other institutions" in own["B:F1"]
    # An objection's acknowledgment bounds the claim it was raised against.
    ack = Item("discussion-2.s1", "Students share courses.", ["ACK-F1.independence"], "discussion")
    assert "B:F1" in own_premises(ack, frame)
    # A paragraph that argues no claim with a card has no bounds to rest on.
    alone = Item("discussion-3.s1", "It does not reach other institutions.", ["C1"], "discussion")
    assert not any(k.startswith("B:") for k in own_premises(alone, frame))


def test_a_comparison_rests_on_what_the_synthesis_plan_recorded_for_its_source():
    frame = _bounded_frame()
    item = Item("discussion-4.s3", "The two studies framed the outcome apart.", [], "discussion")
    item.near = ["@martins2023"]
    told = own_premises(item, frame)["K:martins2023"]
    assert "the same dataset" in told
    assert "a different split" in told
    assert "not reported by the source: outcome" in told
    assert "this study tests what the source assumed" in told
    assert "runs the same way" in told


def test_each_sentence_knows_what_its_paragraph_argues_and_cites():
    from logos_writing.verify import _items

    para = DraftParagraph(
        paragraph_id="discussion-1",
        sentences=[
            Sentence(text="The gain was {{A1}} [@martins2023].", role="topic", statements=["C2"]),
            Sentence(text="It holds only within these splits.", role="qualification"),
        ],
    )
    paper = Paper(
        title="A title of the paper",
        abstract="An abstract.",
        keywords=["a", "b", "c"],
        sections=[WrittenSection(section_id="discussion", heading="Discussion", paragraphs=[para])],
    )
    last = next(i for i in _items(paper, _bounded_frame()) if i.sid == "discussion-1.s2")
    assert last.near == ["C2", "@martins2023"]
    assert {"B:F1", "K:martins2023"} <= set(last.own)


def test_a_premise_says_what_code_makes_the_sentence_say():
    # An interval through zero is worded "no clear difference"; its premise says it holds zero.
    assert premises("{{A2.ci}}", [], FRAME)["M:A2.ci"].endswith("(the interval includes zero)")
    assert premises("{{A1.ci}}", [], FRAME)["M:A1.ci"].endswith("(the interval lies above zero)")
    # A warrant no source states is worded as the study's assumption; its premise says so.
    frame = dataclasses.replace(FRAME, assumed={"C1"})
    assert "working assumption" in premises("", ["C1"], frame)["S:C1"]
    assert "working assumption" not in premises("", ["C1"], FRAME)["S:C1"]


def test_a_locked_claims_premise_is_its_approved_wording_not_the_statement_it_came_from():
    # The statement hedged it twice ("indicate … may"); the researcher approved one hedge, and a
    # sentence that says the approved wording follows from its premise.
    c1 = FRAME.statements["C1"].model_copy(
        update={
            "text": "These results indicate that the record may help.",
            "approved_text": "The results suggest that the record helps.",
        }
    )
    frame = dataclasses.replace(FRAME, statements={**FRAME.statements, "C1": c1})
    told = premises("", ["C1"], frame)["S:C1"]
    assert "suggest that the record helps" in told and "may help" not in told


def test_what_several_sources_share_rests_on_each_of_their_premises():
    def source(key: str, quote: str) -> Source:
        return Source(
            key=key,
            citation=key,
            note="",
            status="verified",
            title=key,
            authors=[f"{key.title()}, A"],
            year=2023,
            card_id=f"card-{key}",
            quotes=[quote],
        )

    frame = dataclasses.replace(
        FRAME,
        sources=[
            source("martins2023", "We used data from a Portuguese polytechnic."),
            source("carballo2025", "We used data from a Mexican public university."),
        ],
    )
    text = "The studies differ in their populations [@martins2023; @carballo2025]."
    item = Item("introduction-2.s3", text, [], "introduction")
    item.own = premises(text, [], frame)
    sides = Claim(
        claim="The studies differ in populations",
        label="supported",
        relation="compare",
        premise="C:martins2023",
        support_span="a Portuguese polytechnic",
        also=[Support(premise="C:carballo2025", support_span="a Mexican public university")],
    )
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(sentence_id=item.sid, claims=[sides]),
        SHARED,
        frame,
    )
    assert item.check == "entailed", item.why
    # v103: what one source found and where, from two places of its own words, is one claim on
    # that source; the same span given twice is not.
    both = Claim(
        claim="Martins et al. found the gain in a Portuguese polytechnic",
        label="supported",
        relation="restate",
        premise="C:martins2023",
        support_span="data from a Portuguese polytechnic",
        also=[Support(premise="C:martins2023", support_span="We used data")],
    )
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(sentence_id=item.sid, claims=[both]),
        SHARED,
        frame,
    )
    assert item.check == "entailed", item.why
    twice = both.model_copy(
        update={"also": [Support(premise="C:martins2023", support_span=both.support_span)]}
    )
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(sentence_id=item.sid, claims=[twice]),
        SHARED,
        frame,
    )
    assert item.check == "failed"
    # One source's side said of both, or a side no premise states, rests on nothing.
    one = sides.model_copy(update={"also": []})
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(
            sentence_id=item.sid,
            claims=[one.model_copy(update={"support_span": "differ in their populations"})],
        ),
        SHARED,
        frame,
    )
    assert item.check == "failed"
    wrong = sides.model_copy(
        update={"also": [Support(premise="C:carballo2025", support_span="a US university")]}
    )
    judge(
        item,
        Followed(sentence_id=item.sid, follows=True),
        Claims(sentence_id=item.sid, claims=[wrong]),
        SHARED,
        frame,
    )
    assert item.check == "failed" and "no verbatim support" in item.why[0]


def test_a_claim_held_within_a_limit_rests_on_the_claim_and_on_the_limit():
    frame = dataclasses.replace(
        FRAME,
        statements={
            **FRAME.statements,
            "C1": Statement(
                statement_id="C1",
                type="conclusion",
                status="proposed",
                text="In these splits, first-semester results improved recall at 20% flagged.",
            ),
            "LIM-time": Statement(
                statement_id="LIM-time",
                type="limitation",
                status="bounded",
                text="The test sets are not later than the training sets.",
            ),
        },
    )
    text = "The gain of first-semester results therefore holds within these splits, not later."
    item = Item("limitations-1.s2", text, ["C1", "LIM-time"], "limitations")
    item.own = premises(text, ["C1", "LIM-time"], frame)
    held = Claim(
        claim="The first-semester gain holds within these splits, not for later cohorts",
        label="supported",
        relation="aggregate",
        premise="S:C1",
        support_span="first-semester results improved recall",
        also=[Support(premise="S:LIM-time", support_span="not later than the training sets")],
    )
    followed = Followed(sentence_id=item.sid, follows=True)
    judge(item, followed, Claims(sentence_id=item.sid, claims=[held]), SHARED, frame)
    assert item.check == "entailed", item.why
    # The limit's side must be the limit's own words.
    wrong = held.model_copy(
        update={"also": [Support(premise="S:LIM-time", support_span="never tested on cohorts")]}
    )
    judge(item, followed, Claims(sentence_id=item.sid, claims=[wrong]), SHARED, frame)
    assert item.check == "failed"
    # The claim said again within its limit is the same claim, whichever relation names it.
    restated = held.model_copy(update={"relation": "restate"})
    judge(item, followed, Claims(sentence_id=item.sid, claims=[restated]), SHARED, frame)
    assert item.check == "entailed", item.why
    guessed = held.model_copy(update={"relation": "generalize"})
    judge(item, followed, Claims(sentence_id=item.sid, claims=[guessed]), SHARED, frame)
    assert item.check == "failed"


def test_what_code_says_in_place_of_a_dropped_sentence_reads_as_the_paper_and_is_true():
    frame = dataclasses.replace(
        FRAME,
        statements={
            **FRAME.statements,
            "H3": Statement(
                statement_id="H3",
                type="hypothesis",
                status="approved",
                text="The gain of H1 holds when earlier cohorts train and later cohorts test.",
            ),
            "ACK-1": Statement(
                statement_id="ACK-1",
                type="acknowledgment",
                status="approved",
                text="A reader may object: The analysis was chosen after the data were seen. "
                "The paper's answer: A1 is in the protocol locked before the first run.",
            ),
        },
    )
    # A hypothesis left open is asked, never stated as if it held.
    left = Sentence(text="It stays open.", role="further_research", statements=["H3"])
    assert [s.text for s in story_sentences(left, [], frame)] == [
        "Whether the gain of H1 holds when earlier cohorts train and later cohorts test remains "
        "open."
    ]
    # The question is the hypothesis the protocol states, never the statement's verdict wrapped
    # in "Whether …".
    wrapped = dataclasses.replace(
        frame,
        statements={
            **frame.statements,
            "H3": frame.statements["H3"].model_copy(
                update={
                    "text": "It was hypothesized that the gain of H1 would hold when earlier "
                    "cohorts train, but H3 was {{H3.verdict}}."
                }
            ),
        },
    )
    assert [s.text for s in story_sentences(left, [], wrapped)] == [
        "Whether the gain of H1 holds when earlier cohorts train and later cohorts test remains "
        "open."
    ]
    # An objection reads as the doubt and the paper's answer; a sentence that stood for several
    # statements says them all.
    from logos_writing.verify import _approved_text

    ack = Item("discussion-4.s1", "x", ["ACK-1"], "discussion")
    # Never "It is easy to think …", which the paper's own rule on "It is" openings rejects.
    assert _approved_text(ack, frame) == (
        "At first sight, it can seem that the analysis was chosen after the data were seen, but "
        "A1 is in the protocol locked before the first run."
    )
    both = Item("limitations-6.s1", "x", ["LIM-H3", "C1"], "limitations")
    assert _approved_text(both, frame) == (
        "The hypothesis that the gain holds in later cohorts was deferred because the data has no "
        "entry year; adding first-semester results helps the ranking in this polytechnic."
    )
    # A result kept for its obligation reads as a sentence, with both ends of its range.
    texts = [s.text for s in result_sentences("{{A1.cases}} {{A1.cases.lo}}", set(), frame)]
    assert any(t.startswith("For GB-ES1 − GB-E, that is {{A1.cases}} per test set") for t in texts)
    assert all(": {{" not in t for t in texts)


def test_a_claim_said_again_word_for_word_in_a_later_section_is_a_hard_fault():
    from logos_writing.steps.draft import claim_repeat_problems, said_before

    c1 = Statement(
        statement_id="C1",
        type="conclusion",
        status="approved",
        text="Adding first-semester results improved the ranking of students at risk.",
    )
    frame = dataclasses.replace(FRAME, statements={**FRAME.statements, "C1": c1})
    said = (
        "For these splits, the results suggest that adding first-semester results improved the "
        "ranking of students at risk over enrolment-only gradient boosting."
    )

    def section(sid, role, text, statements=("C1",)):
        return WrittenSection(
            section_id=sid,
            heading=sid.title(),
            paragraphs=[
                DraftParagraph(
                    paragraph_id=f"{sid}-1",
                    sentences=[Sentence(text=text, role=role, statements=list(statements))],
                )
            ],
        )

    before = said_before([section("discussion", "topic", said)], frame)
    # A limitation's closing that says the claim's whole sentence again.
    again = section("limitations", "summary", said)
    assert claim_repeat_problems(again, before, frame)
    # Said as what of it stands under the limit, it is the claim in its place.
    bounded = section(
        "limitations",
        "summary",
        "The gain therefore holds within these splits, not for later periods.",
    )
    assert claim_repeat_problems(bounded, before, frame) == []
    # A point is held to its statement's own words; a sentence carrying no claim is the
    # said-once score's.
    assert claim_repeat_problems(section("conclusion", "point", said), before, frame) == []
    assert claim_repeat_problems(section("limitations", "summary", said, ()), before, frame) == []
    # The Conclusion sums the paper up: it restates each claim as it was approved, by design,
    # whether or not the claim prints a value.
    assert claim_repeat_problems(section("conclusion", "summary", said), before, frame) == []

    # Written at the same time as the Discussion, the section is held to it afterwards: the
    # paragraph that says the claim again is said anew, told what repeats (COIL's Introduction
    # and Limitations kept the fault, which was only scored).
    from logos_writing.steps.draft import held_to_paper

    asked = []

    def revise(placed, para, named, held):
        asked.append((para.paragraph_id, named, held(para)))
        return bounded.paragraphs[0], []

    paper = Paper(title="", abstract="", keywords=[], sections=[again])
    paragraphs, left = held_to_paper(
        paper,
        "limitations",
        again.paragraphs,
        [],
        lambda now: claim_repeat_problems(
            again.model_copy(update={"paragraphs": list(now)}), before, frame
        ),
        revise,
    )
    assert [(pid, held) for pid, _, held in asked] == [("limitations-1", None)]
    assert "says C1 again nearly word for word" in asked[0][1][0]
    assert paragraphs == bounded.paragraphs and left == []


def test_a_section_written_beside_the_discussion_is_told_the_main_point_s_own_words():
    from logos_writing.free import main_point_elsewhere, said_again_problems

    words = (
        "Adding first-semester results improved the ranking of students at risk over "
        "enrolment-only gradient boosting on these splits."
    )
    once = {"main_point": "C1", "main_point_words": words}

    def paper(text: str) -> Paper:
        said = [
            DraftParagraph(paragraph_id="discussion-1", sentences=[Sentence(text=t)])
            for t in [text]
            if t
        ]
        discussion = WrittenSection(section_id="discussion", heading="Discussion", paragraphs=said)
        return Paper(title="", abstract="", keywords=[], sections=[discussion])

    elsewhere = main_point_elsewhere("introduction", paper(""), FRAME, once)
    assert elsewhere == [("main_point_words", words, False)]
    found = said_again_problems("introduction", [("introduction-3.s4", words)], elsewhere)
    assert found and "main_point_words" in found[0]
    # once the Discussion is written it is read itself, and it may say its own point
    assert main_point_elsewhere("introduction", paper("It rose."), FRAME, once) == []
    assert main_point_elsewhere("discussion", paper(""), FRAME, once) == []
    assert main_point_elsewhere("related_work", paper(""), FRAME, {"main_point": "C1"}) == []


def test_code_reads_which_side_of_zero_each_printed_value_lies():
    told = premises("It was {{A1}} ({{A1.ci}}) and {{A2}} ({{A2.ci}}).", [], FRAME)
    assert told["M:A1"].endswith("(the estimate is positive)")
    assert told["M:A1.ci"].endswith("(the interval lies above zero)")
    assert told["M:A2"].endswith("(the estimate is negative)")
    assert told["M:A2.ci"].endswith("(the interval includes zero)")


def test_a_statement_premise_carries_codes_reading_of_its_values():
    finding = Statement(
        statement_id="F2",
        type="finding",
        status="established",
        text="The contrast was {{A2}} (95% interval {{A2.ci}}); H2 was {{H2.verdict}}.",
    )
    frame = dataclasses.replace(FRAME, statements={"F2": finding})
    said = premises("The estimate went the negative way.", ["F2"], frame)["S:F2"]
    assert "the estimate is negative" in said and "the interval includes zero" in said
    # A sentence reading the number from its statement now has the words to rest on.
    item = Item("discussion-1.s3", "The estimate went the negative way.", ["F2"], "discussion")
    item.own = own_premises(item, frame)
    claims = Claims(
        sentence_id=item.sid,
        claims=[
            _claim("S:F2", "the interval includes zero"),
            _claim("S:F2", "the estimate is negative"),
        ],
    )
    judge(item, Followed(sentence_id=item.sid, follows=True), claims, SHARED, frame)
    assert item.check == "entailed", item.why


def test_a_conclusion_rests_on_the_findings_it_is_drawn_from():
    finding = Statement(
        statement_id="F3", type="finding", status="established", text="It was {{A3}}."
    )
    claim = Statement(
        statement_id="C2",
        type="conclusion",
        status="supported",
        text="The two models did not differ clearly.",
        links_from=["F3"],
    )
    frame = dataclasses.replace(FRAME, statements={"F3": finding, "C2": claim})
    told = premises("They did not differ clearly.", ["C2"], frame)
    assert "S:F3" in told and "the estimate is positive" in told["S:F3"]


def test_a_sentence_rests_on_its_paragraphs_limit_but_not_on_its_paragraphs_claim():
    limit = Statement(
        statement_id="LIM-ceiling",
        type="limitation",
        status="established",
        text="The ceiling leaves little room above the mean of GB-ES1.",
    )
    claim = Statement(
        statement_id="C9", type="conclusion", status="supported", text="The gain is real."
    )
    frame = dataclasses.replace(FRAME, statements={"LIM-ceiling": limit, "C9": claim})
    item = Item(
        "limitations-4.s2",
        "The gain from more columns is therefore bounded.",
        [],
        "limitations",
        near=["LIM-ceiling", "C9"],
    )
    own = own_premises(item, frame)
    assert "S:LIM-ceiling" in own
    assert "S:C9" not in own


def test_a_claim_its_section_still_says_is_not_said_again_where_a_sentence_was_dropped():
    claim = Statement(
        statement_id="C1",
        type="conclusion",
        status="supported",
        text="Adding first-semester results helps the ranking.",
    )
    frame = dataclasses.replace(FRAME, statements={"C1": claim})
    closing = Sentence(
        text="The gain stands under the check.", role="qualification", statements=["C1"]
    )
    # The answer paragraph says the claim: the closing of an objection only recalled it.
    assert story_sentences(closing, [], frame, "discussion", held={"C1"}) == []
    # Said nowhere else in the section, the claim the paragraph was there for is said again.
    told = story_sentences(closing, [], frame, "discussion", held=set())
    assert [s.text for s in told] == [claim.text]


def test_an_analysis_id_outside_methods_fails_by_code():
    item = _item("For A3, the course-level interval still included zero.", section="limitations")
    assert any("analysis id" in p for p in code_problems(item, SHARED, FRAME))
    methods = _item("A3 estimated the gain.", section="methods")
    assert not any("analysis id" in p for p in code_problems(methods, SHARED, FRAME))
    # A model's or a hypothesis's id is the paper's own name, defined for the reader.
    named = _item("GB-ES1 found more dropouts, and H1 was supported.", section="discussion")
    assert not any("analysis id" in p for p in code_problems(named, SHARED, FRAME))


def test_a_figure_named_by_a_typed_number_fails_by_code():
    item = _item("The monthly values are shown in Figure 3 ({{tab:main}}).")
    assert any("is typed" in p for p in code_problems(item, SHARED, FRAME))
    assert not any(
        "is typed" in p for p in code_problems(_item("They rose ({{tab:main}})."), SHARED, FRAME)
    )


def test_a_result_said_again_by_code_names_no_analysis_id_and_keeps_its_interval():
    dropped = "The A1 with a course-level bootstrap was {{A1-course}} ({{A1-course.ci}})."
    told = result_sentences(dropped, set(), FRAME)
    texts = " ".join(s.text for s in told)
    assert texts and "A1 with" not in texts
    for s in told:
        if "{{A1-course}}" in s.text:
            assert "{{A1-course.ci}}" in s.text


def test_the_abstract_must_rest_a_sentence_on_one_of_the_main_limits():
    from logos_writing.steps.draft import abstract_limit_gaps, main_limits

    def st(sid, type_, text="x", keys=(), links=(), obligations=()):
        return Statement(
            statement_id=sid,
            type=type_,
            status="established",
            text=text,
            keys=list(keys),
            links_from=list(links),
            obligations=list(obligations),
        )

    frame = dataclasses.replace(
        FRAME,
        statements={
            "F1": st("F1", "finding", keys=["A1", "A1.ci"]),
            "C1": st("C1", "conclusion", links=["F1"]),
            "IMP1": st("IMP1", "implication", links=["C1"]),
            "LIM-F-early": st(
                "LIM-F-early", "limitation", keys=["A1"], obligations=["flag-F-early"]
            ),
            "LIM-condition-1": st("LIM-condition-1", "limitation", obligations=["condition-1"]),
            "LIM-D1": st("LIM-D1", "limitation", obligations=["deviation-D1"]),
        },
    )
    limits = main_limits(frame)
    # The flag on the results the main point rests on first, then the scope; never a deviation.
    assert limits == ["LIM-F-early", "LIM-condition-1"]
    stated = Report(model_sentences=2)
    stated.checks = {
        "abstract.s1": {"check": "entailed", "why": [], "text": "", "spans": ["M:A1"]},
        "abstract.s5": {"check": "entailed", "why": [], "text": "", "spans": ["S:LIM-F-early"]},
    }
    assert abstract_limit_gaps(stated, limits) == []
    silent = Report(model_sentences=1)
    silent.checks = {"abstract.s1": stated.checks["abstract.s1"]}
    assert "states none of the main limits" in abstract_limit_gaps(silent, limits)[0]


def test_a_comparison_is_set_beside_this_studys_claim_on_its_own_hypothesis():
    from logos_writing.synthesis import (
        Attribute,
        Comparison,
        SynthesisPlan,
        brief,
        claims_by_hypothesis,
    )

    statements = {
        "F1": Statement(statement_id="F1", type="finding", status="supported", hypothesis_id="H1"),
        "C1": Statement(
            statement_id="C1",
            type="conclusion",
            status="supported",
            text="Weather helps.",
            links_from=["F1"],
        ),
        "F3": Statement(
            statement_id="F3",
            type="finding",
            status="supported",
            hypothesis_id="H3",
            text="Boosting beat Poisson.",
        ),
    }
    # v113: the writer, told only "H3", compared every study with the first hypothesis's claim.
    assert claims_by_hypothesis(statements) == {"H1": ["C1"], "H3": ["F3"]}
    plan = SynthesisPlan(
        comparisons=[
            Comparison(
                card_id="card-1",
                hypothesis_id="H3",
                attributes=[
                    Attribute(attribute="metric", atom_id="CARD:card-1.finding1", same=True)
                ],
                finding="CARD:card-1.finding1",
                direction="same",
                relation="additional_support",
                statement_id="CMP1",
            ),
        ]
    )
    given = brief(plan, [], {"card-1": "jaber2023"}, statements)
    assert given[0]["this_study"] == [{"statement": "F3", "text": "Boosting beat Poisson."}]
    assert "this_study" not in brief(plan, [], {"card-1": "jaber2023"})[0]


def _ack_frame() -> Frame:
    return dataclasses.replace(
        FRAME,
        statements={
            **FRAME.statements,
            "ACK-F1.prespecified": Statement(
                statement_id="ACK-F1.prespecified",
                type="acknowledgment",
                status="approved",
                text="A reader may object: The analysis was chosen after the outcome data were "
                "seen. The paper's answer: A1 is in the protocol locked before the first run.",
                links_from=["F1"],
            ),
        },
    )


def test_an_objection_is_judged_with_its_answer_and_rests_on_the_objection_it_records():
    frame = _ack_frame()
    # v118's discussion-4: the objection in s1, the answer in s2; the verifier read s1 alone,
    # took the reader's doubt for the paper's speculation and failed it.
    sentences = [
        Sentence(
            text="At first sight, it can seem that the analysis was chosen after the outcome "
            "data were seen.",
            role="topic",
            statements=["ACK-F1.prespecified"],
        ),
        Sentence(
            text="But the comparison was in the protocol locked before the first run.",
            role="summary",
            statements=["ACK-F1.prespecified"],
        ),
    ]
    paper = Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[
            WrittenSection(
                section_id="discussion",
                heading="Discussion",
                paragraphs=[DraftParagraph(paragraph_id="discussion-4", sentences=sentences)],
            )
        ],
    )
    raised, answer = _items(paper, frame)
    assert raised.answer == sentences[1].text and answer.answer == ""
    doubt = "The analysis was chosen after the outcome data were seen"
    claims = Claims(
        sentence_id=raised.sid,
        claims=[_claim("S:ACK-F1.prespecified", doubt, "speculate", "insufficient_evidence")],
    )
    # The reader's doubt, in the words of the objection the paper records, is no speculation of
    # the paper's, however a pass labels it; and said as the doubt it is, it is supported.
    judge(raised, Followed(sentence_id=raised.sid, follows=True), claims, SHARED, frame)
    assert raised.check == "entailed", raised.why
    claims.claims[0].label, claims.claims[0].relation = "supported", "restate"
    judge(raised, Followed(sentence_id=raised.sid, follows=True), claims, SHARED, frame)
    assert raised.check == "entailed", raised.why
    # Words the objection does not hold are no part of it.
    claims.claims[0].relation, claims.claims[0].support_span = "speculate", "chosen by chance"
    judge(raised, Followed(sentence_id=raised.sid, follows=True), claims, SHARED, frame)
    assert raised.check == "failed"
    claims.claims[0].support_span = doubt
    # A doubt that is not the objection the paper records is the paper's own speculation.
    claims.claims[0].premise, claims.claims[0].support_span = "S:C1", "helps the ranking"
    judge(raised, Followed(sentence_id=raised.sid, follows=True), claims, SHARED, frame)
    assert raised.check == "failed" and "not the objection" in raised.why[-1]


def test_a_verdict_read_from_its_interval_rests_on_the_decision_rule():
    # v118's results-4.s2: "inconclusive because the interval included zero" had no premise
    # that applies the rule to that interval.
    item = Item(
        "results-4.s1",
        "GB-E − LR-E was {{A3}} {{A3.ci}}; H4 was {{H4.verdict}}.",
        ["F3"],
        "results",
    )
    item.own = own_premises(item, FRAME)
    rule = item.own["D:H4"]
    assert "An interval that includes 0 is no clear difference" in rule
    assert "A3: the interval [−0.007, 0.021] includes 0.000, so H4 was not shown" in rule
    claims = Claims(
        sentence_id=item.sid,
        claims=[_claim("D:H4", "An interval that includes 0 is no clear difference", "explain")],
    )
    judge(item, Followed(sentence_id=item.sid, follows=True), claims, SHARED, FRAME)
    assert item.check == "entailed", item.why
    # A sentence of another hypothesis gets no rule of this one.
    other = Item("results-2.s1", "GB-ES1 − GB-E was {{A1}}.", [], "results")
    assert "D:H4" not in own_premises(other, FRAME)


def test_a_span_from_a_locked_statement_s_own_words_is_its_words():
    # v118's conclusion-1.s5 rested on IMP1's own words, which its approved wording had left out.
    frame = dataclasses.replace(
        FRAME,
        statements={
            **FRAME.statements,
            "IMP1": Statement(
                statement_id="IMP1",
                type="implication",
                status="approved",
                text="The tutoring team can rank risk with first-semester results, because "
                "GB-ES1 improved recall at the team's 20% flagging capacity over GB-E.",
                approved_text="The results suggest that the tutoring team can rank risk with "
                "first-semester results.",
            ),
        },
    )
    item = Item("discussion-5.s3", "x", ["IMP1"], "discussion")
    item.own = premises("", ["IMP1"], frame)
    span = "GB-ES1 improved recall at the team's 20% flagging capacity over GB-E"
    claims = Claims(sentence_id=item.sid, claims=[_claim("S:IMP1", span)])
    judge(item, Followed(sentence_id=item.sid, follows=True), claims, SHARED, frame)
    assert item.check == "entailed", item.why
    claims.claims[0].support_span = "GB-ES1 was deployed"
    judge(item, Followed(sentence_id=item.sid, follows=True), claims, SHARED, frame)
    assert item.check == "failed"


def test_code_never_puts_back_the_words_the_verifier_just_dropped_or_what_the_body_says():
    frame = dataclasses.replace(
        FRAME,
        statements={
            **FRAME.statements,
            "IMP1": Statement(
                statement_id="IMP1",
                type="implication",
                status="approved",
                text="Use first-semester results alongside enrolment data to rank dropout risk.",
                approved_text="As a candidate for human decision support within this "
                "institution, the results suggest that the tutoring team can use first-semester "
                "results alongside enrolment data to rank dropout risk.",
            ),
        },
    )
    dropped = Sentence(
        text="As a candidate for human decision support within this institution, the results "
        "suggest that the tutoring team can use first-semester results alongside enrolment data "
        "to rank dropout risk.",
        role="summary",
        statements=["IMP1"],
    )
    # v118's conclusion-1.s5: dropped, then put back word for word as code's, marked entailed.
    assert story_sentences(dropped, [], frame, "conclusion", set(), failed=dropped.text) == []
    # Nor what the body says already in nearly its words (the Discussion's last sentence).
    reworded = dropped.model_copy(update={"text": "The team may use them."})
    said = {
        "As a candidate for human decision support within this institution and these splits, "
        "the results suggest that the tutoring team can use first-semester results alongside "
        "enrolment data to rank dropout risk."
    }
    assert story_sentences(reworded, [], frame, "conclusion", said, failed=reworded.text) == []
    # With neither, the claim is said again, and checked like any sentence before it stands.
    (back,) = story_sentences(reworded, [], frame, "conclusion", set(), failed=reworded.text)
    assert back.origin == "code" and back.check == "pending"


def test_a_sentence_code_puts_in_is_checked_and_goes_when_it_does_not_follow():
    from logos_writing.verify import inserted_items, with_inserted_checked

    before = Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[
            WrittenSection(
                section_id="conclusion",
                heading="Conclusion",
                paragraphs=[
                    DraftParagraph(
                        paragraph_id="conclusion-1",
                        sentences=[Sentence(text="The point.", role="point", statements=["C1"])],
                    )
                ],
            )
        ],
    )
    put = Sentence(
        text="Adding first-semester results helps the ranking in this polytechnic.",
        role="summary",
        statements=["C1"],
        origin="code",
        check="pending",
    )
    sec = before.sections[0]
    after = before.model_copy(
        update={
            "sections": [
                sec.model_copy(
                    update={
                        "paragraphs": [
                            sec.paragraphs[0].model_copy(
                                update={"sentences": [*sec.paragraphs[0].sentences, put]}
                            )
                        ]
                    }
                )
            ]
        }
    )
    (item,) = inserted_items(before, after, FRAME)
    assert item.sid == "conclusion-1.s2" and "S:C1" in item.own
    item.check, item.why = "failed", ["no verbatim support"]
    report = Report()
    kept = with_inserted_checked(after, [item], report)
    assert [s.text for s in kept.sections[0].paragraphs[0].sentences] == ["The point."]
    assert report.checks["conclusion-1.s2 (put in by code)"]["check"] == "dropped"
    item.check = "entailed"
    kept = with_inserted_checked(after, [item], Report())
    assert kept.sections[0].paragraphs[0].sentences[-1].check == "entailed"


def test_a_paragraph_a_revision_left_with_a_sentence_that_does_not_follow_goes_back():
    """v141: a revision put a false sentence at the head of the Introduction; the final check
    found it did not follow, and it was printed, because dropping it left the paragraph with no
    point. The paragraph goes back to its checked words from before the review."""
    from collections import Counter

    from logos_writing.paper import DraftParagraph, Paper, Sentence, WrittenSection
    from logos_writing.verify import Report, back_to_checked

    def paper(first: str, check: str) -> Paper:
        return Paper(
            title="",
            abstract="",
            keywords=[],
            sections=[
                WrittenSection(
                    section_id="introduction",
                    heading="Introduction",
                    paragraphs=[
                        DraftParagraph(
                            paragraph_id="introduction-1",
                            sentences=[
                                Sentence(text=first, role="topic", check=check),
                                Sentence(text="Prior studies add later records.", check="entailed"),
                            ],
                        )
                    ],
                )
            ],
        )

    before = paper("The team decides whether to add first-semester results.", "entailed")
    revised = paper("The team uses admission grades to choose students.", "pending")
    report = Report()
    report.checks = {"introduction-1.s1": {"check": "failed", "why": ["insufficient evidence"]}}

    def none(p: Paper) -> Counter:
        return Counter()

    back, undone = back_to_checked(revised, before, report, none)
    assert back.paragraph("introduction-1").sentences[0].text.startswith("The team decides")
    assert undone and "reads as it did before the review" in undone[0]
    # A sentence that failed as it was written has no checked words to go back to.
    assert back_to_checked(before, before, report, none) == (before, [])
    # Nor does the paragraph go back to words that had not passed either.
    unchecked = paper("The team decides whether to add first-semester results.", "failed")
    assert back_to_checked(revised, unchecked, report, none) == (revised, [])


def test_the_paper_s_own_supplementary_tables_are_a_premise_of_a_sentence_that_points_to_one():
    """v141: the sentence the Limitations must hold, naming the table of the limits set aside,
    failed the check every time: nothing told the verifier what that table holds."""
    from logos_writing.paper import Paper
    from logos_writing.verify import record

    shared = record(Paper(title="", abstract="", keywords=[], sections=[]), FRAME)
    assert "Supplementary Table S2 gives the results by group" in shared["R:supplementary"]
    # The table of prior studies too (COIL run fef1934e: its pointer was refused and dropped).
    table = {"name": "Supplementary Table S8", "holds": "Prior studies at a glance"}
    with_prior = dataclasses.replace(FRAME, prior_tables=[table])
    shared = record(Paper(title="", abstract="", keywords=[], sections=[]), with_prior)
    assert "Supplementary Table S8 (prior studies at a glance)" in shared["R:supplementary"]


def test_a_sentence_is_judged_as_the_kind_of_sentence_it_is():
    from types import SimpleNamespace

    from logos_writing.verify import PASS_A, PASS_B, sentence_kind

    frame = SimpleNamespace(
        statements={
            "LIM1": SimpleNamespace(type="limitation"),
            "IMP1": SimpleNamespace(type="implication"),
            "F1": SimpleNamespace(type="finding"),
            "EXP1": SimpleNamespace(type="warrant"),
            "BG1": SimpleNamespace(type="background"),
            "CMP1": SimpleNamespace(type="comparison"),
        }
    )
    # A sentence that bounds a claim is a limitation whatever else it carries.
    assert sentence_kind(["F1", "LIM1"], "evidence", "x", frame) == "limitation"
    assert sentence_kind(["IMP1"], "point", "x", frame) == "implication"
    assert sentence_kind(["EXP1"], "point", "x", frame) == "interpretation"
    assert sentence_kind(["CMP1", "F1"], "comparison", "x", frame) == "comparison with prior work"
    assert sentence_kind(["BG1"], "topic", "Studies report it [@a2020].", frame) == "prior work"
    assert sentence_kind(["BG1"], "topic", "Tutoring teams contact students.", frame) == "context"
    assert sentence_kind([], "further_research", "x", frame) == "future work"
    # A sentence with no statement is judged as any sentence: code grants no kind.
    assert sentence_kind([], "transition", "We turn to the subgroups.", frame) == ""
    assert sentence_kind([], "evidence", "It was {{A1}}.", frame) == ""
    # Both passes are told how each kind follows.
    for prompt in (PASS_A, PASS_B):
        assert 'A sentence given with a "kind"' in prompt and "- a limitation says" in prompt


def test_a_failed_opening_of_the_abstract_stays_when_dropping_it_opens_on_a_measure():
    """I16: the abstract's two sentences of context failed and were dropped, as the rest stated
    every verdict and stayed long enough, and the abstract opened "We tested whether weighting
    worsened the Brier score"."""
    filler = " ".join(["The cohort and the models are described in full in the Methods."] * 14)
    sentences = [
        "Schools need to know early which students will leave.",
        "Recall at 20% flagged was compared between the models on held-out students.",
        "The hypothesis H1 was {{H1.verdict}}, H2 was {{H2.verdict}} and H4 was {{H4.verdict}}.",
        filler,
    ]
    paper = Paper(title="T", abstract=" ".join(sentences), keywords=["k"], sections=[])
    items = [Item("title", "T", [], "front")]
    items += [
        Item(f"abstract.s{n}", t, [], "front")
        for n, t in enumerate(split_sentences(paper.abstract), start=1)
    ]
    for i in items:
        i.check = "entailed"
    items[1].check = "failed"
    report = Report()
    out = _apply(paper, items, FRAME, report)
    assert out.abstract.startswith("Schools need to know early")
    assert report.checks["abstract.s1"]["check"] == "failed"
    # with an opening that stands without it, the failed sentence goes
    items[2].text = "Schools need a ranking of the students they can act on first."
    out = _apply(paper, items, FRAME, Report())
    assert out.abstract.startswith("Schools need a ranking")


def test_a_sentence_the_last_check_let_stand_is_not_asked_again(monkeypatch):
    """I16: an abstract's opening sentence passed at the first sign-off, was refused at the second
    in the same words against the same record, and the abstract lost it."""
    from types import SimpleNamespace

    from logos_writing import verify

    asked: list[str] = []

    def batch(ctx, ask, items, shared, name, role, **k):
        asked.extend(i.text for i in items)
        return {i.sid: Followed(sentence_id=i.sid, follows=True) for i in items}, {}

    def judged(item, a, b, shared, frame):
        item.check, item.spans = "entailed", ["S:C1"]

    monkeypatch.setattr(verify, "_ask_batch", batch)
    monkeypatch.setattr(verify, "judge", judged)
    ctx = SimpleNamespace(
        run_id="run-1",
        settings=SimpleNamespace(verify_model_role="review", verify_canaries=0),
        checkpoint=lambda: None,
    )
    monkeypatch.setattr(verify, "side_by_side", lambda ctx, jobs: [j() for j in jobs])

    def paper(second):
        return Paper(title="", abstract=f"The ranking rose. {second}", keywords=[], sections=[])

    def check(p, earlier=None, frame=FRAME):
        asked.clear()
        _, report = verify.verify_paper(ctx, frame, p, None, rewrite=False, earlier=earlier)
        return report

    first = check(paper("It held."))
    assert sorted(asked) == ["It held.", "The ranking rose."]
    again = check(paper("It may hold."), first.as_json())
    assert asked == ["It may hold."]
    assert again.checks["abstract.s1"]["check"] == "entailed"
    assert again.checks["abstract.s1"]["spans"] == ["S:C1"]
    # A claim worded anew is another record: every sentence is read against it.
    c1 = FRAME.statements["C1"].model_copy(update={"approved_text": "It may help."})
    other = dataclasses.replace(FRAME, statements={**FRAME.statements, "C1": c1})
    check(paper("It held."), first.as_json(), other)
    assert sorted(asked) == ["It held.", "The ranking rose."]


def test_a_writing_mended_from_another_is_asked_only_of_what_changed(monkeypatch):
    """COIL run 600e28b6: each fix of the Results had every sentence read again, and the title and
    abstract kept were read again in the words they were scored in, which lost one of them."""
    from types import SimpleNamespace

    from logos_writing import verify
    from logos_writing.steps import draft

    asked: list[str] = []

    def batch(ctx, ask, items, shared, name, role, **k):
        asked.extend(i.text for i in items)
        return {i.sid: Followed(sentence_id=i.sid, follows=True) for i in items}, {}

    def judged(item, a, b, shared, frame):
        ok = "wrong" not in item.text
        item.check, item.spans = ("entailed", ["S:C1"]) if ok else ("failed", [])

    monkeypatch.setattr(verify, "_ask_batch", batch)
    monkeypatch.setattr(verify, "judge", judged)
    monkeypatch.setattr(verify, "side_by_side", lambda ctx, jobs: [j() for j in jobs])
    monkeypatch.setattr(draft, "record_sections", lambda *a: {})
    monkeypatch.setattr(draft, "case_of", lambda ctx: None)
    monkeypatch.setattr(draft, "brief", lambda evidence, case: {"case": None})
    ctx = SimpleNamespace(
        run_id="run-1",
        settings=SimpleNamespace(verify_model_role="review", verify_canaries=0),
        checkpoint=lambda: None,
    )

    def read(second, earlier=None):
        asked.clear()
        text = f"The ranking rose. {second}"
        paper = Paper(title="", abstract=text, keywords=[], sections=[])
        return draft.verified(ctx, FRAME, paper, earlier)

    n, failed, report = read("It is wrong.")
    assert n == 1 and failed[0].startswith("abstract.s2: ")
    # The mended writing: only the sentence that changed is asked of.
    n, failed, again = read("It held.", report)
    assert (n, failed, asked) == (0, [], ["It held."])
    # The one kept is read once more on the way out: nothing of it is asked again.
    assert read("It held.", again)[0] == 0 and asked == []


def _noted(frame_: Frame = FRAME, **notes: Statement) -> Frame:
    return dataclasses.replace(frame_, statements={**frame_.statements, **notes})


def _note(sid: str, analysis: str, **kw) -> Statement:
    return Statement(
        statement_id=sid,
        type=kw.pop("type", "note"),
        status="established",
        analysis_ids=[analysis],
        **kw,
    )


def test_the_judge_reads_a_sentence_as_it_prints():
    """COIL run 52a0fa62: 55 sentences that follow were refused as "not assessable: its interval
    was {{A8.ci}}"."""
    from logos_writing.verify import as_read

    said = as_read("The gain was {{A1}} ({{A1.ci}}) [@kemper2020] ({{tab:main}}).", FRAME)
    assert "{{" not in said and "+0.111" in said
    assert "[@kemper2020]" in said and "(tab:main)" in said


def test_a_statement_with_no_text_of_its_own_rests_on_the_records_words():
    """COIL run 52a0fa62: 15 of 24 limitations gave the judge an empty premise."""
    from logos_writing.verify import recorded

    (deviation,) = [d for d in EVIDENCE.pkg.protocol.deviations if d.deviation_id == "D1"]
    st = _note("LIM-D1", "A1", type="limitation", obligations=["deviation-D1"])
    said = recorded(st, FRAME)
    assert deviation.description.rstrip(".") in said
    assert said in premises("x", ["LIM-D1"], _noted(**{"LIM-D1": st}))["S:LIM-D1"]


def test_a_note_says_what_its_analysis_estimates_with_all_its_values_and_its_margin():
    """COIL run 52a0fa62: "… across development folds" was refused four times for the folds, the
    margin in three rounds for its size, and the last three values of P1 were missing."""
    from logos_writing.verify import RESULT, run_facts

    frame = _noted(
        **{
            "N-A4": _note("N-A4", "A4", keys=["A4-171"]),
            "N-A1": _note("N-A1", "A1", keys=["A1"]),
            "R-A1": _note("R-A1", "A1", keys=["A1-course"]),
        }
    )
    estimand = {a.analysis_id: a.estimand.rstrip(".") for a in EVIDENCE.pkg.analyses()}
    told = premises("x", ["N-A4", "N-A1", "R-A1"], frame)
    assert f"What A4 estimates: {estimand['A4']}." in told["S:N-A4"]
    assert "Course 9991" in told["S:N-A4"]  # a value the plan did not keep
    assert (
        "The locked margin of A1, the smallest difference that counts, is 0.05." in (told["S:N-A1"])
    )
    # the note of the rechecks is of what they were read as, not of the analysis itself
    assert "What A1 estimates" not in told["S:R-A1"]
    shared = run_facts(frame)
    assert f"What A4 estimates: {estimand['A4']}." in shared[f"{RESULT}N-A4"]
    assert "Course 9991" in shared[f"{RESULT}N-A4"]
    # what is left to the supplementary material is no premise of the paper's sentences
    frame.aside = ["N-A4"]
    assert f"{RESULT}N-A4" not in run_facts(frame)


def test_a_values_premise_prints_it_as_the_sentence_does():
    from logos_writing.tokens import printed

    told = premises("The gain was {{A1}} ({{A1.ci}}).", [], FRAME)
    assert f": {printed(FRAME.ledger, 'A1')} (" in told["M:A1"]
    assert printed(FRAME.ledger, "A1.ci") in told["M:A1.ci"]


def test_a_rewritten_title_is_not_held_to_the_statements_the_whole_paper_rests_on():
    """COIL run 52a0fa62: a title was asked to say "We assume that …" and went back seven times."""
    frame = _noted(**{"W1": Statement(statement_id="W1", type="warrant", status="approved")})
    frame.assumed = {"W1"}
    title = "First-Semester Results and Dropout"
    listed = [Sentence(text=title, statements=["C1", "W1"])]
    assert any("We assume that" in p for p in frame.sentence_problems("title", listed[0]))
    item = Item("title", "First-Semester Results and Dropout Ranking", ["C1", "W1"], "front")
    assert fix_problems(item, title, frame) == []


def test_a_sentence_refused_and_not_mended_stands_refused_at_the_check_right_after(monkeypatch):
    """COIL run 52a0fa62: one paragraph put back at the sign-off had the paper's four open
    sentences judged and rewritten again, two and a half minutes."""
    from types import SimpleNamespace

    from logos_writing import verify

    asked: list[str] = []

    def batch(ctx, ask, items, shared, name, role, **k):
        asked.extend(i.text for i in items)
        return {i.sid: Followed(sentence_id=i.sid, follows=True) for i in items}, {}

    def judged(item, a, b, shared, frame):
        ok = "wrong" not in item.text
        item.check, item.why = ("entailed", []) if ok else ("failed", ["it says too much"])

    monkeypatch.setattr(verify, "_ask_batch", batch)
    monkeypatch.setattr(verify, "judge", judged)
    monkeypatch.setattr(verify, "side_by_side", lambda ctx, jobs: [j() for j in jobs])
    ctx = SimpleNamespace(
        run_id="run-1",
        settings=SimpleNamespace(verify_model_role="review", verify_canaries=0),
        checkpoint=lambda: None,
    )

    def check(second, earlier=None, **kw):
        asked.clear()
        paper = Paper(title="", abstract=f"It is wrong. {second}", keywords=[], sections=[])
        return verify.verify_paper(ctx, FRAME, paper, None, rewrite=False, earlier=earlier, **kw)[1]

    first = check("It held.")
    first.canaries, first.canaries_passed = 2, ["c1", "c2"]
    again = check("It may hold.", first.as_json(), just_checked=True)
    assert asked == ["It may hold."]
    assert again.checks["abstract.s1"]["check"] == "failed"
    assert again.checks["abstract.s1"]["why"] == ["it says too much"]
    assert again.canaries == 2 and again.canaries_passed == ["c1", "c2"]
    # A check made later, on its own, reads what was refused again.
    check("It may hold.", first.as_json())
    assert set(asked) == {"It is wrong.", "It may hold."}
