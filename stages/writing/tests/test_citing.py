"""A sentence that cites a source, the plan that compares the findings with prior studies, the
figures a table already shows, and the summary for readers outside the field."""

from logos_contract.artifacts import EvidenceArtifact, ExperimentResultPackage

from logos_writing import craft, style
from logos_writing.argument import Statement
from logos_writing.cards import card_atoms
from logos_writing.evidence import build_evidence
from logos_writing.exhibits import repeated_figures
from logos_writing.journal import GENERIC
from logos_writing.lay import LaySentence, LaySummary, lay_problems
from logos_writing.paper import Frame, citing_problems, typed_numbers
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
        "attributes": [
            Attribute(attribute="dataset", atom_id="CARD:card-kemper.finding2", same=False)
        ],
        "direction": "same",
        "relation": "wider_application",
        "warrant": "none",
    }
    return SynthesisPlan(comparisons=[Comparison(**(base | more))])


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


def test_a_comparison_names_a_planned_attribute_and_a_disagreement_says_where_they_part():
    frame = _frame([_kemper(quotes=[QUOTE])])
    keys = frame.card_keys
    vague = [("discussion-4.s2", "comparison", "Our result agrees with prior work [@kemper2020].")]
    assert (
        "names none of the attributes" in comparison_problems(vague, _plan(), frame.atoms, keys)[0]
    )
    named = [
        (
            "discussion-4.s2",
            "comparison",
            "Kemper et al. found predictions from the first semester alone less accurate "
            "[@kemper2020].",
        )
    ]
    assert comparison_problems(named, _plan(), frame.atoms, keys) == []
    disagree = _plan(direction="opposite", relation="part_whole", warrant="method")
    assert (
        "say where the two studies part"
        in comparison_problems(named, disagree, frame.atoms, keys)[0]
    )
    parted = [(named[0][0], "comparison", named[0][2][:-1] + ", whereas ours were not.")]
    assert comparison_problems(parted, disagree, frame.atoms, keys) == []
    # A card whose result runs against the paper's is discussed.
    silent = [("discussion-1.s1", "topic", "The first-semester record raised recall.")]
    assert "runs against" in comparison_problems(silent, disagree, frame.atoms, keys)[-1]


# ---------- each datum once ----------
def test_a_figure_whose_values_a_table_shows_is_left_out_of_the_paper():
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    # The planned gains (fig2) and the runs of each model (fig1) are rows of the tables; the
    # recall by course (fig3) is in no table.
    assert repeated_figures(evidence) == ["fig:fig1", "fig:fig2"]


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
