"""A sentence that cites a source, the plan that compares the findings with prior studies, the
figures a table already shows, and the summary for readers outside the field."""

import json

from logos_contract.artifacts import EvidenceArtifact, ExperimentResultPackage

from logos_writing import craft, exhibits, style
from logos_writing.argument import Statement
from logos_writing.cards import card_atoms
from logos_writing.evidence import build_evidence
from logos_writing.exhibits import repeated_figures
from logos_writing.journal import GENERIC
from logos_writing.lay import LaySentence, LaySummary, lay_problems
from logos_writing.paper import Frame, Sentence, citing_problems, typed_numbers
from logos_writing.sources import Source
from logos_writing.synthesis import (
    Attribute,
    Comparison,
    SynthesisPlan,
    comparison_problems,
    plan_problems,
)
from logos_writing.verify import source_premise

from .support.data import CARD_ABSTRACTS, CARDS, erp_bytes

KEMPER = "10.1080/21568235.2020.1718520"
QUOTE = "Predictions from the first semester alone were less accurate."


def _kemper(**more) -> Source:
    fields = {
        "key": "kemper2020",
        "citation": KEMPER,
        "note": "Predicts dropout from exam data at a German university.",
        "status": "verified",
        "doi": KEMPER,
        "abstract": CARD_ABSTRACTS[KEMPER],
        "card_id": "card-kemper",
        "authors": ["Kemper, L.", "Vorhoff, G.", "Wigger, B."],
        "year": 2020,
    }
    return Source(**(fields | more))


def _frame(sources: list[Source]) -> Frame:
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    statements = {
        "F1": Statement(
            statement_id="F1",
            type="finding",
            status="supported",
            keys=["A1"],
            hypothesis_id="H1",
            text="Adding first-semester results raised recall.",
        ),
        "L1": Statement(
            statement_id="L1",
            type="limitation",
            status="supported",
            text="The data come from one institution.",
        ),
    }
    frame = Frame(
        evidence, GENERIC, sources, set(), typed_numbers(evidence), statements, cards=True
    )
    frame.strength = {"F1": "indicate", "L1": "none"}
    frame.atoms = card_atoms(EvidenceArtifact.model_validate(CARDS).cards, sources)
    return frame


# ---------- quotations ----------
def test_a_quotation_stands_only_word_for_word_with_its_citation_and_short():
    quotes = [QUOTE]
    exact = f"Kemper et al. found that “{QUOTE[:-1]}” [@kemper2020]."
    assert style.quotation_problems(exact, quotes) == []
    altered = "Kemper et al. found that “predictions from one semester were weaker” [@kemper2020]."
    assert "not word for word" in style.quotation_problems(altered, quotes)[0]
    uncited = f"They wrote that “{QUOTE[:-1]}”."
    assert "needs the citation" in style.quotation_problems(uncited, quotes)[0]
    # Forty words go in a block of their own (APA style); a sentence quotes fewer.
    block = "“" + " ".join(["word"] * 40) + "” [@kemper2020]."
    stated = [" ".join(["word"] * 41)]
    assert "fewer than 40" in style.quotation_problems(block, stated)[0]
    assert style.quotation_problems(block.replace("word ", "", 1), stated) == []
    # A journal with its own block length sets it.
    assert style.quotation_problems(block, stated, block_words=50) == []
    # A short name in quotation marks is a name, not a quotation.
    assert style.quotation_problems("The class “Dropout” [@kemper2020].", quotes) == []


def test_an_uncited_quotation_needs_its_citation_unless_the_record_says_it():
    # Writing Craft CR-1305: a quotation stands with its citation. The study's own record is not
    # another work, so its words may be quoted as it states them.
    frame = _frame([_kemper(quotes=[QUOTE])])
    uncited = f"Prior work found that “{QUOTE[:-1]}”."
    assert "needs the citation" in citing_problems(uncited, frame)[0]
    record = (
        "The protocol excludes students still enrolled: “their final outcome is not known yet”."
    )
    assert citing_problems(record, frame) == []
    invented = "The protocol says “every student is followed for two years”."
    assert "needs the citation" in citing_problems(invented, frame)[0]
    assert citing_problems("The class “Dropout” was the outcome.", frame) == []


def test_a_sentence_reporting_the_records_robustness_analysis_may_call_it_robust():
    frame = _frame([_kemper(quotes=[QUOTE])])
    frame.statements["R1"] = Statement(
        statement_id="R1",
        type="note",
        status="supported",
        keys=["A1-course"],
        text="The course-level bootstrap kept the A1 interval above zero.",
    )
    robust = "The A1 gain was robust to clustering by course."

    def told(statements: list[str]) -> list[str]:
        sentence = Sentence(text=robust, statements=statements)
        return [p for p in frame.sentence_problems("results-5.s1", sentence) if "“robust”" in p]

    assert told(["R1"]) == []
    assert told(["F1"])


# ---------- what a citing sentence may say ----------
def test_a_citing_sentence_prints_none_of_the_studys_own_values():
    frame = _frame([_kemper(quotes=[QUOTE])])
    own = "The first-semester record raised recall by {{A1}}, as in prior work [@kemper2020]."
    assert "prints none of this study's values" in citing_problems(own, frame)[0]
    assert (
        citing_problems("Prior work predicted dropout from exam data [@kemper2020].", frame) == []
    )


def test_a_source_the_run_could_not_read_is_only_listed_and_its_premise_says_so():
    unread = _kemper(abstract="", card_id="", key="berens2019")
    frame = _frame([unread])
    assert unread.unreadable
    told = "Berens et al. reported that early grades predict dropout [@berens2019]."
    assert "could not be read" in citing_problems(told, frame)[0]
    listed = "Studies of early warning include administrative data [@berens2019]."
    assert citing_problems(listed, frame) == []
    premise = source_premise(unread)
    assert "never a finding" in premise
    # With literature cards a premise is the source's own words, never the note on it.
    assert "note" in source_premise(unread) and "note" not in source_premise(unread, cards=True)


# ---------- where citations stand ----------
def test_one_bracket_cites_at_most_four_sources_and_each_at_its_claim():
    piled = "Dropout has been predicted many times [@a; @b; @c; @d; @e]."
    whys = [i.why for i in craft.sentence_issues("discussion-1.s1", piled, "discussion")]
    assert any("cites 5 sources" in w for w in whys)
    fewer = [
        i.why
        for i in craft.sentence_issues("discussion-1.s1", piled, "discussion", cites_per_bracket=5)
    ]
    assert not any("sources: at most" in w for w in fewer)
    ended = "Grades predict dropout, but social ties matter more [@a; @b]."
    whys = [i.why for i in craft.sentence_issues("discussion-1.s1", ended, "discussion")]
    assert any("one citation at the end of two claims" in w for w in whys)
    placed = "Grades predict dropout [@a], but social ties matter more [@b]."
    whys = [i.why for i in craft.sentence_issues("discussion-1.s1", placed, "discussion")]
    assert not any("end of two claims" in w for w in whys)


# ---------- the synthesis plan ----------
def _plan(**more) -> SynthesisPlan:
    base = {
        "card_id": "card-kemper",
        "hypothesis_id": "H1",
        # The two results are on the same metric and the argument locked their comparison, so
        # they stand side by side.
        "attributes": [
            Attribute(attribute="dataset", atom_id="CARD:card-kemper.finding2", same=False),
            Attribute(attribute="metric", atom_id="CARD:card-kemper.finding2", same=True),
        ],
        "finding": "CARD:card-kemper.finding2",
        "direction": "same",
        "relation": "wider_application",
        "warrant": "none",
        "statement_id": "CMP1",
    }
    return SynthesisPlan(comparisons=[Comparison(**(base | more))])


def test_a_source_whose_result_shares_no_attribute_with_this_study_is_context_not_compared():
    from logos_writing.synthesis import brief

    frame = _frame([_kemper(quotes=[QUOTE])])
    keys = frame.card_keys
    # Another dataset, and no outcome or metric the two share: the plan agrees with the source,
    # but there is no result of this study on the same thing to agree with.
    apart = _plan(
        attributes=[
            Attribute(attribute="dataset", atom_id="CARD:card-kemper.finding2", same=False),
            Attribute(attribute="metric", atom_id="n/r", same=False),
        ]
    )
    assert not apart.comparisons[0].comparable and _plan().comparisons[0].comparable
    # On the same metric and locked, a result that answers another question (one model's score
    # beside what an input brought) neither agrees nor parts: it is context.
    other_question = _plan(direction="n/r", relation="perspective", warrant="authority")
    assert not other_question.comparisons[0].comparable
    agreeing = [
        (
            "discussion-3.s2",
            "comparison",
            "Kemper et al. found predictions from the first semester alone less accurate "
            "[@kemper2020]; consistent with their finding, this study examined first-semester "
            "data.",
        )
    ]
    told = comparison_problems(agreeing, apart, frame.atoms, keys)
    assert any("not compared" in p and "consistent with" in p for p in told)
    parting = [(agreeing[0][0], "comparison", agreeing[0][2].replace("consistent", "whereas"))]
    assert any("not compared" in p for p in comparison_problems(parting, apart, frame.atoms, keys))
    # Said as context, what the source studied and found, it is not asked to agree or part.
    context = [
        (
            "discussion-3.s2",
            "comparison",
            "Kemper et al. found predictions from the first semester alone less accurate "
            "[@kemper2020].",
        )
    ]
    # Cited only for what it studied, it explains nothing of the results: it is read as one
    # possible reason for this study's result on its hypothesis, marked as one.
    told = comparison_problems(context, apart, frame.atoms, keys)
    assert any("one possible reason" in p for p in told)
    read = [
        (
            "discussion-3.s2",
            "comparison",
            "Kemper et al. found predictions from the first semester alone less accurate "
            "[@kemper2020]; one possible reason for the gain here is that the first semester "
            "adds to what enrolment data hold.",
        )
    ]
    assert comparison_problems(read, apart, frame.atoms, keys) == []
    # A finding that explains nothing of the result may say where it may not hold, marked so.
    reach = [
        (
            "discussion-3.s2",
            "comparison",
            "Kemper et al. found predictions less accurate for courses held out of training "
            "[@kemper2020]; it is possible that the gain here would be smaller for such courses, "
            "which this study did not test.",
        )
    ]
    assert comparison_problems(reach, apart, frame.atoms, keys) == []
    # A result against this study's on nothing they share is not one the Discussion must answer.
    against = _plan(
        attributes=apart.comparisons[0].attributes,
        direction="opposite",
        relation="kind",
        warrant="method",
    )
    assert comparison_problems([], against, frame.atoms, keys) == []
    # A source whose result is compared with nothing of this study's is not discussed: it is
    # among the studies the Introduction reviews (the stored run forced one in per hypothesis).
    assert brief(apart, frame.atoms, keys) == []


def test_code_holds_each_planned_comparison_to_the_cards_and_the_stance_to_the_direction():
    frame = _frame([_kemper(quotes=[QUOTE])])
    keys, ids = frame.card_keys, {"H1", "H2"}
    assert plan_problems(_plan(), frame.atoms, keys, ids) == []
    assert "not a card" in plan_problems(_plan(card_id="card-x"), frame.atoms, keys, ids)[0]
    assert "not one of" in plan_problems(_plan(hypothesis_id="H9"), frame.atoms, keys, ids)[0]
    foreign = _plan(
        attributes=[Attribute(attribute="metric", atom_id="CARD:card-tinto.finding1", same=True)]
    )
    assert any("not a quoted atom" in p for p in plan_problems(foreign, frame.atoms, keys, ids))
    against = _plan(direction="opposite")
    assert any("disagreement" in p for p in plan_problems(against, frame.atoms, keys, ids))
    unwarranted = _plan(direction="opposite", relation="part_whole")
    assert any("warrant" in p for p in plan_problems(unwarranted, frame.atoms, keys, ids))
    nothing = _plan(attributes=[Attribute(attribute="split", atom_id="n/r", same=False)])
    assert any("states none" in p for p in plan_problems(nothing, frame.atoms, keys, ids))
    # A direction is read from what the source found, never from its setting.
    unread = _plan(finding="n/r")
    told = plan_problems(unread, frame.atoms, keys, ids)
    assert any("finding atom it rests on" in p for p in told)
    assert plan_problems(_plan(finding="n/r", direction="n/r"), frame.atoms, keys, ids) == []
    foreign_finding = _plan(finding="CARD:card-tinto.finding1")
    found = plan_problems(foreign_finding, frame.atoms, keys, ids)
    assert any("not a quoted finding atom" in p for p in found)


def test_a_comparison_names_a_planned_attribute_and_a_disagreement_says_where_they_part():
    frame = _frame([_kemper(quotes=[QUOTE])])
    keys = frame.card_keys
    vague = [("discussion-4.s2", "comparison", "Our result agrees with prior work [@kemper2020].")]
    assert (
        "names none of the attributes" in comparison_problems(vague, _plan(), frame.atoms, keys)[0]
    )
    bare = [
        (
            "discussion-4.s2",
            "comparison",
            "Kemper et al. found predictions from the first semester alone less accurate "
            "[@kemper2020].",
        )
    ]
    # v93: the paper agreed with the source but never said so.
    assert (
        "say how this study's claim agrees"
        in comparison_problems(bare, _plan(), frame.atoms, keys)[0]
    )
    # An agreement said only in the topic sentence, or a bare "also", states none.
    topic = [("discussion-4.s1", "topic", "This study is consistent with prior work."), *bare]
    assert (
        "say how this study's claim agrees"
        in comparison_problems(topic, _plan(), frame.atoms, keys)[0]
    )
    also = [(bare[0][0], "comparison", bare[0][2][:-1] + "; the study also used a split.")]
    assert (
        "say how this study's claim agrees"
        in comparison_problems(also, _plan(), frame.atoms, keys)[0]
    )
    named = [(bare[0][0], "comparison", bare[0][2][:-1] + "; this study found the same as well.")]
    assert comparison_problems(named, _plan(), frame.atoms, keys) == []
    disagree = _plan(direction="opposite", relation="part_whole", warrant="method")
    assert (
        "say where the two studies part"
        in comparison_problems(named, disagree, frame.atoms, keys)[0]
    )
    parted = [(named[0][0], "comparison", named[0][2][:-1] + ", whereas ours were not.")]
    assert comparison_problems(parted, disagree, frame.atoms, keys) == []
    # How the paper stands to a source is said where that source is cited: a closing sentence
    # that agrees with "prior work" in general says it of none of them.
    closing = [*bare, ("discussion-4.s3", "summary", "Together, prior work supports this.")]
    assert (
        "say how this study's claim agrees"
        in comparison_problems(closing, _plan(), frame.atoms, keys)[0]
    )
    # A card whose result runs against the paper's is discussed.
    silent = [("discussion-1.s1", "topic", "The first-semester record raised recall.")]
    assert "runs against" in comparison_problems(silent, disagree, frame.atoms, keys)[-1]
    # A sentence of another role that sets the source beside this study is held to the same.
    beside = [("discussion-2.s3", "evidence", "Our gain is in line with prior work [@kemper2020].")]
    assert (
        "names none of the attributes" in comparison_problems(beside, _plan(), frame.atoms, keys)[0]
    )
    told = [("discussion-2.s3", "evidence", "Prior work on this cohort exists [@kemper2020].")]
    assert comparison_problems(told, _plan(), frame.atoms, keys) == []


# ---------- each datum once ----------
def test_a_figure_whose_values_a_table_shows_is_left_out_of_the_paper():
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    # The planned gains (fig2) and the runs of each model (fig1) are rows of the tables; the
    # recall by course (fig3) is in no table.
    assert repeated_figures(evidence) == ["fig:fig1", "fig:fig2"]


def test_a_paper_whose_only_figure_repeats_the_table_keeps_it():
    # The comparisons of two groups of rows are all in the table, and the paper had no figure.
    raw = json.loads(erp_bytes())
    raw["figures"] = [f for f in raw["figures"] if f["figure_id"] == "fig2"]
    evidence = build_evidence(ExperimentResultPackage.model_validate(raw))
    assert exhibits.figure_keys(evidence.pkg) == ["fig:fig2"]
    assert repeated_figures(evidence) == []


# ---------- the summary for readers outside the field ----------
def test_the_lay_summary_holds_to_plain_words_and_the_statements_given():
    frame = _frame([])
    plain = LaySummary(
        sentences=[
            LaySentence(text="Adding first-semester results raised recall.", statements=["F1"]),
            LaySentence(text="The data come from one institution.", statements=["L1"]),
        ]
    )
    assert lay_problems(plain, frame) == []
    numbered = LaySummary(
        sentences=[LaySentence(text="Recall rose by 11 points.", statements=["F1"])]
    )
    assert any("no number" in p for p in lay_problems(numbered, frame))
    coded = LaySummary(
        sentences=[LaySentence(text="The GB-ES1 model raised recall.", statements=["F1"])]
    )
    assert any("abbreviation" in p for p in lay_problems(coded, frame))
    long = LaySummary(sentences=[LaySentence(text=" ".join(["word"] * 21), statements=["F1"])])
    assert any("at most 20" in p for p in lay_problems(long, frame))
    unknown = LaySummary(sentences=[LaySentence(text="Recall rose.", statements=["X9"])])
    assert any("not among the statements" in p for p in lay_problems(unknown, frame))


def test_a_work_named_as_the_subject_is_named_as_its_source_names_its_authors():
    from logos_writing.paper import misnamed_problems
    from logos_writing.sources import Source

    def source(key: str, authors: list[str]) -> Source:
        return Source(key=key, citation=key, note="", status="verified", authors=authors, year=2025)

    andika = source("andikaputra2025", ["Andika Putra, Febri", "Mirajdandi, S.", "Nandra, N."])
    morsu = source("morsu2025", ["Morsu, Harish Reddy"])
    told = "{} reported X, while Morsu (2025) reported Y [@andikaputra2025; @morsu2025]."
    problems = misnamed_problems(told.format("Andikaputra et al. (2025)"), [andika, morsu])
    assert problems == [
        "“Andikaputra et al. (2025)” names no work this sentence cites; name its authors as the "
        "source gives them: “Andika Putra et al. (2025)”"
    ]
    assert misnamed_problems(told.format("Andika Putra et al. (2025)"), [andika, morsu]) == []


def test_a_comparison_never_sets_the_studies_apart_on_what_they_share():
    from logos_writing.synthesis import same_attribute_problems

    shared = _plan(
        attributes=[
            Attribute(attribute="dataset", atom_id="CARD:card-kemper.finding2", same=True),
            Attribute(attribute="metric", atom_id="CARD:card-kemper.finding2", same=True),
        ]
    )
    # The stored run: a source on this study's own public dataset, set apart on its data.
    apart = (
        "Kemper et al. reported more recall [@kemper2020], whereas their report used a public "
        "dataset."
    )
    assert same_attribute_problems(apart, "kemper2020", shared.comparisons)
    together = "Kemper et al. reported more recall on the same public dataset [@kemper2020]."
    assert same_attribute_problems(together, "kemper2020", shared.comparisons) == []


def test_code_bounds_a_comparison_that_agrees_from_what_the_synthesis_plan_records():
    from logos_writing.paper import (
        DraftParagraph,
        ParagraphContract,
        Sentence,
        SentencePlan,
        with_core,
    )

    frame = _frame([_kemper(quotes=[QUOTE])])
    frame.synthesis = _plan(
        attributes=[
            Attribute(attribute="dataset", atom_id="CARD:card-kemper.finding2", same=True),
            Attribute(attribute="population", atom_id="CARD:card-kemper.data1", same=False),
            Attribute(attribute="metric", atom_id="CARD:card-kemper.finding2", same=True),
            Attribute(attribute="split", atom_id="n/r", same=False),
        ]
    )
    bounds = frame.bounds_of(["kemper2020"])
    assert bounds == (
        "That study and this one share the data set and metric but differ in population, so "
        "the two results are compared in direction, not in size [@kemper2020]."
    )
    plan = SentencePlan(role="qualification", cites=["kemper2020"])
    assert frame.core_of(plan, "discussion-3") == bounds
    # Only the Discussion's comparisons, and only one that agrees: a disagreement is bounded by
    # the warrant the two rest on differently, which the writer words.
    assert frame.core_of(plan, "introduction-2") is None
    parting = _frame([_kemper(quotes=[QUOTE])])
    parting.synthesis = _plan(direction="opposite", relation="perspective", warrant="method")
    assert parting.bounds_of(["kemper2020"]) is None
    # The writer's own bounds, which named things the source never reported, gives way to code's,
    # once, wherever the writer put it.
    compared = Sentence(
        text="Kemper et al. found the same [@kemper2020].", role="comparison", statements=["CMP1"]
    )
    invented = Sentence(
        text="The report does not specify its overlap handling or timing [@kemper2020].",
        role="qualification",
    )
    para = DraftParagraph(paragraph_id="discussion-3", sentences=[compared, invented])
    contract = ParagraphContract(
        paragraph_id="discussion-3",
        job="Compare.",
        moves=["comparison"],
        sentences=[
            SentencePlan(role="comparison", statements=["CMP1"], cites=["kemper2020"]),
            plan,
        ],
    )
    out = with_core(para, contract, frame)
    assert [s.text for s in out.sentences] == [compared.text, bounds]
    assert frame.trusted(out.sentences[1])
    again = with_core(out, contract, frame)
    assert [s.text for s in again.sentences] == [compared.text, bounds]


def test_each_comparison_says_its_own_stance_and_only_results_that_run_alike_agree():
    # v128 called a source's best model "consistent with" this study's no clear difference: the
    # stance was read once for every sentence that cited the source, and a "whereas" in the
    # objection beside it met the other comparison's (the user chose 2026-11-22: only results
    # that run the same way are "consistent").
    from logos_writing.synthesis import mixed_stance_plan_problems, stance_problems

    agrees = _plan().comparisons[0]
    parts = agrees.model_copy(
        update={
            "hypothesis_id": "H4",
            "statement_id": "CMP3",
            "direction": "opposite",
            "relation": "kind",
            "warrant": "method",
        }
    )
    plan = SynthesisPlan(comparisons=[agrees, parts])
    said = [
        (
            "discussion-4.s2",
            ["CMP1"],
            "Kemper et al. reported higher recall; consistent with this, "
            "this study found a gain [@kemper2020].",
        ),
        (
            "discussion-4.s6",
            ["CMP3"],
            "Kemper et al. found logistic regression best; consistent "
            "with that, this study found no clear difference [@kemper2020].",
        ),
    ]
    (told,) = stance_problems(said, plan)
    assert told.startswith("discussion-4.s6: CMP3 does not run the same way as its source")
    fixed = [
        said[0],
        (
            "discussion-4.s6",
            ["CMP3"],
            "Kemper et al. found logistic regression best, whereas "
            "this study found no clear difference [@kemper2020].",
        ),
    ]
    assert stance_problems(fixed, plan) == []
    # Results that run alike are said to agree, never only set side by side ("while").
    beside = [
        (
            "discussion-3.s6",
            ["CMP1"],
            "The source reported higher recall, while this study found a gain [@kemper2020].",
        )
    ]
    assert "runs the same way" in stance_problems(beside, plan)[0]
    # A source whose result is not compared (context) keeps the rule that sets it beside nothing.
    context = SynthesisPlan(comparisons=[agrees.model_copy(update={"direction": "n/r"})])
    assert stance_problems([("discussion-2.s4", ["CMP1"], "Kemper ranked models.")], context) == []
    # The plan never puts two comparisons that stand differently in one sentence.
    (split,) = mixed_stance_plan_problems("discussion-4", [["CMP1", "CMP3"]], plan)
    assert "plan each comparison in a sentence of its own" in split
    assert mixed_stance_plan_problems("discussion-4", [["CMP1"], ["CMP3"]], plan) == []


def _studies():
    from logos_writing.citing import Studies

    def of(key, authors, year, abstract):
        return Source(
            key=key, citation=key, status="verified", note="", title="", authors=authors, year=year,
            abstract=abstract,
        )  # fmt: skip

    return Studies.of(
        [
            of(
                "saerens2002",
                ["Saerens, Marco", "Latinne, Patrice", "Decaestecker, Christine"],
                2002,
                "Adjusting the outputs of a classifier to new priors improved classification "
                "accuracy in the experiments.",
            ),
            of(
                "rahayu2026",
                ["Rahayu, Slamet"],
                2026,
                "Weighting and oversampling increased uncalibrated Brier scores in online purchase "
                "prediction.",
            ),
            of("ahn2025", ["Ahn, Chiwon", "Park, Yeonkyung"], 2025, "Nurses were surveyed."),
            of("ahn2026", ["Ahn, Chiwon", "Park, Yeonkyung"], 2026, "Class weighting hurt."),
        ]
    )


def test_a_study_named_by_its_authors_is_dated_by_code():
    """COIL run 7: every sentence that named its authors was sent back for the year."""
    mend = _studies().mend
    assert mend("Saerens et al. adjusted outputs [@saerens2002].") == (
        "Saerens et al. (2002) adjusted outputs [@saerens2002]."
    )
    # Two works of the same authors: the one the sentence cites; named with neither, it stays.
    assert mend("Ahn and Park found harm [@ahn2026].").startswith("Ahn and Park (2026) found")
    assert mend("Ahn and Park found harm.") == "Ahn and Park found harm."
    # Dated already, or not the study's own name: as written.
    for said in (
        "Saerens et al. (2002) adjusted outputs [@saerens2002].",
        "The method follows Saerens's rule.",
    ):
        assert mend(said) == said


def test_each_study_is_cited_where_the_sentence_says_what_it_found():
    """COIL run 7: "… reported by Saerens et al. (2002) (Rahayu, 2026)", a bracket of another
    study behind the name of the one the clause speaks of."""
    mend = _studies().mend
    assert mend(
        "In an online purchase study, weighting and oversampling increased uncalibrated Brier "
        "scores, whereas adjusting classifier outputs improved classification accuracy in the "
        "experiments of Saerens et al. (2002) [@rahayu2026; @saerens2002]."
    ) == (
        "In an online purchase study, weighting and oversampling increased uncalibrated Brier "
        "scores [@rahayu2026], whereas adjusting classifier outputs improved classification "
        "accuracy in the experiments of Saerens et al. (2002) [@saerens2002]."
    )
    # What both show together stays cited together, and so does what code cannot place.
    for said in (
        "Weighting and prior adjustment both change what a classifier says "
        "[@rahayu2026; @saerens2002].",
        "One study looked at harm, while another looked at nothing of the kind here "
        "[@ahn2025; @saerens2002].",
    ):
        assert mend(said) == said
