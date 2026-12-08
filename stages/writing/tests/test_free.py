"""A section written free inside its plan: its paragraphs never taken for the plan's, held to the
rules a plan otherwise keeps, judged at two looks and never judged again once passed, never
rewritten alone by a later step, and read with the paper as a whole before it is handed over."""

import json
import re
from types import SimpleNamespace

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing import free, verify
from logos_writing.argument import Statement
from logos_writing.document import cross_checks, document_problems, scans
from logos_writing.edits import paper_faults
from logos_writing.evidence import build_evidence
from logos_writing.journal import GENERIC
from logos_writing.paper import (
    FREE_ID,
    TIME_SPLIT,
    UNTESTED_USE,
    DraftParagraph,
    Frame,
    Outline,
    OutlineSection,
    Paper,
    Sentence,
    WrittenSection,
    free_cite_problems,
    free_id,
    free_paragraph,
    free_sections,
    free_shape_problems,
    outline_problems,
    said_on_condition,
    typed_numbers,
)
from logos_writing.sources import Source
from logos_writing.steps.axis import compared_study_problems

from .support.data import erp_bytes


def _source() -> Source:
    return Source(
        key="kemper2020",
        citation="10.1080/21568235.2020.1718520",
        note="Predicts dropout from exam data.",
        status="verified",
        doi="10.1080/21568235.2020.1718520",
        authors=["Kemper, L.", "Vorhoff, G."],
        year=2020,
    )


def _frame() -> Frame:
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    statements = {
        "F1": Statement(
            statement_id="F1", type="finding", status="supported", keys=["A1"], hypothesis_id="H1"
        ),
        "BG1": Statement(
            statement_id="BG1",
            type="background",
            status="established",
            text="Exam data predict dropout.",
            sources=["kemper2020"],
        ),
        "IMP1": Statement(
            statement_id="IMP1", type="implication", status="supported", text="Use it."
        ),
        TIME_SPLIT: Statement(
            statement_id=TIME_SPLIT, type="limitation", status="bounded", text="Random splits."
        ),
        "GAP1": Statement(statement_id="GAP1", type="gap", status="established", text="Open."),
        "O1": Statement(statement_id="O1", type="objective", status="established", text="Aim."),
    }
    return Frame(evidence, GENERIC, [_source()], set(), typed_numbers(evidence), statements)


def _para(n: int, *sentences: tuple[str, list[str]], section: str = "discussion") -> DraftParagraph:
    return DraftParagraph(
        paragraph_id=free_id(section, n),
        sentences=[Sentence(text=t, statements=st) for t, st in sentences],
    )


def _paper(*paragraphs: DraftParagraph, section: str = "discussion") -> Paper:
    return Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[WrittenSection(section_id=section, heading=section, paragraphs=list(paragraphs))],
    )


def test_a_paragraph_the_writer_divided_is_never_taken_for_the_plan_s():
    assert free_id("discussion", 2) == f"discussion-{FREE_ID + 2}"
    assert free_paragraph("related_work-101")
    assert not free_paragraph("discussion-2")
    assert not free_paragraph("discussion-100")
    paper = _paper(_para(1, ("A sentence.", [])))
    assert free_sections(paper) == {"discussion"}
    planned = paper.model_copy(
        update={
            "sections": [
                WrittenSection(
                    section_id="discussion",
                    heading="d",
                    paragraphs=[
                        DraftParagraph(paragraph_id="discussion-1", sentences=[Sentence(text="x.")])
                    ],
                )
            ]
        }
    )
    assert free_sections(planned) == set()


def test_a_condition_said_once_in_the_paragraph_answers_for_its_other_sentences():
    p = _para(
        1,
        ("The gain supports contacting flagged students.", ["IMP1"]),
        ("This holds if the gain is confirmed on later data.", ["IMP1"]),
    )
    fault = [f"{p.paragraph_id}.s1: {UNTESTED_USE}"]
    assert said_on_condition(fault, p, 1) == []
    # A sentence of another statement is no answer for it, and a paragraph of one sentence
    # keeps the rule as it was.
    other = _para(
        1,
        ("The gain supports contacting flagged students.", ["IMP1"]),
        ("This holds if the gain is confirmed on later data.", ["F1"]),
    )
    assert said_on_condition(fault, other, 1) == fault
    alone = _para(1, ("The gain supports contacting flagged students.", ["IMP1"]))
    assert said_on_condition(fault, alone, 1) == fault


def test_a_section_written_free_keeps_what_a_plan_keeps():
    frame = _frame()
    one = _para(1, ("Only one sentence here.", []))
    two = _para(
        2,
        ("The first says {{H1.verdict}}.", ["F1"]),
        ("The second says {{H1.verdict}} again.", ["F1"]),
    )
    labelled = _para(3, ("As H1 predicted, it held.", ["F1"]), ("A second sentence.", []))
    found = free_shape_problems(_paper(one, two, labelled), "discussion", frame)
    assert any("one sentence does not develop a point" in f for f in found)
    assert any("H1.verdict is said already" in f for f in found)
    assert any("“H1” is a label the reader has not met" in f for f in found)
    # A label the sentence gives in brackets, or the reader met before, may be used.
    given = _para(3, ("The hypothesis that it held (H1) was tested.", ["F1"]), ("As H1 said.", []))
    assert not any("label" in f for f in free_shape_problems(_paper(given), "discussion", frame))


def test_a_study_named_is_cited_and_a_statement_resting_on_a_study_cites_it():
    frame = _frame()
    named = [_para(1, ("Kemper and others studied exam data.", []), ("More.", []))]
    assert any(
        "names Kemper without the study's mark" in f for f in free_cite_problems(named, frame)
    )
    uncited = [_para(1, ("Exam data predict dropout.", ["BG1"]), ("More.", []))]
    assert any("no sentence that says BG1 cites" in f for f in free_cite_problems(uncited, frame))
    cited = [_para(1, ("Exam data predict dropout [@kemper2020].", ["BG1"]), ("More.", []))]
    assert free_cite_problems(cited, frame) == []


def test_the_plan_s_paragraph_rules_are_not_held_against_a_section_written_free(monkeypatch):
    frame = _frame()
    calls = []
    import logos_writing.edits as edits

    monkeypatch.setattr(edits, "draft_problems", lambda d, c, f: calls.append(d) or ["plan fault"])
    tree = SimpleNamespace(paragraphs=lambda: [])
    monkeypatch.setattr(
        edits,
        "contracts_in",
        lambda t: [
            {
                "section_id": "discussion",
                "paragraph_id": "discussion-1",
                "job": "j",
                "moves": [],
                "sentences": [{"role": "topic", "statements": []}],
            }
        ],
    )
    faults = paper_faults(frame, tree=tree, define=[], skeletons=[], exhibits=[], core={})
    free_paper = _paper(_para(1, ("One.", []), ("Two.", [])))
    assert "plan fault" not in faults(free_paper)
    assert calls == []


def test_a_sentence_written_free_is_not_judged_again_once_judged(monkeypatch):
    frame = _frame()
    passed = _para(1, ("It passed.", []), ("It was refused.", []))
    passed.sentences[0].check = "entailed"
    passed.sentences[1].check = "refused"
    paper = _paper(passed)
    asked = []
    monkeypatch.setattr(verify, "_ask_batch", lambda *a, **k: asked.append(a[2]) or ({}, {}))
    ctx = SimpleNamespace(
        settings=SimpleNamespace(
            verify_model_role="review",
            verify_canaries=12,
            verify_attempts=0,
            verify_second_look=True,
        ),
        run_id="r",
        checkpoint=lambda: None,
    )
    _, report = verify.verify_paper(ctx, frame, paper, None, rewrite=False, audit=False)
    assert asked == []
    sid = passed.paragraph_id
    assert report.checks[f"{sid}.s1"]["check"] == "entailed"
    assert report.checks[f"{sid}.s2"]["check"] == "refused"
    # Refused, it is listed as not passed; on the researcher's ruling it stands, still listed.
    assert any(p.startswith(f"{sid}.s2: refused") for p in report.problems())
    ruled = free.with_rulings(paper, {"It was refused.": "the record states it"}, frame)
    assert ruled.sections[0].paragraphs[0].sentences[1].check == "ruled"
    _, report = verify.verify_paper(ctx, frame, ruled, None, rewrite=False, audit=False)
    assert any("researcher's recorded ruling" in p for p in report.problems())


def test_an_abstract_judged_as_written_is_not_judged_again_while_it_reads_so(monkeypatch):
    frame = _frame()
    asked = []
    monkeypatch.setattr(verify, "_ask_batch", lambda *a, **k: asked.append(a[2]) or ({}, {}))
    ctx = SimpleNamespace(
        settings=SimpleNamespace(
            verify_model_role="review",
            verify_canaries=12,
            verify_attempts=0,
            verify_second_look=True,
        ),
        run_id="r",
        checkpoint=lambda: None,
    )
    text = "The study asked a question. It found an answer."
    paper = Paper(title="", abstract=text, abstract_judged=text, keywords=[], sections=[])
    checked, report = verify.verify_paper(ctx, frame, paper, None, rewrite=False, audit=False)
    assert asked == []
    assert checked.abstract == text
    assert report.checks["abstract.s1"]["check"] == "entailed"


def test_two_looks_refuse_only_what_both_refuse(monkeypatch):
    frame = _frame()
    looks = {"n": 0}

    def look(self, items, tag):
        looks["n"] += 1
        # The first look refuses both; the second passes the first sentence.
        return {
            i.sid: {
                "check": "entailed"
                if (looks["n"] == 2 and i.text.startswith("True"))
                else "failed",
                "why": ["no"],
            }
            for i in items
        }

    monkeypatch.setattr(free.Judge, "_look", look)
    judge = free.Judge.__new__(free.Judge)
    judge.ctx = SimpleNamespace(checkpoint=lambda: None)
    judge.frame, judge.record, judge.shared = frame, [], {}
    judge.seen, judge.calls, judge.asked = {}, 0, 0
    section = WrittenSection(
        section_id="discussion",
        heading="d",
        paragraphs=[_para(1, ("True words.", []), ("False words.", []))],
    )
    got = judge.section(section)
    checks = sorted(r["check"] for r in got.values())
    assert checks == ["entailed", "refused"]
    # Judged once, a sentence in the same words is never asked again.
    judge.section(section)
    assert looks["n"] == 2


def test_a_later_step_never_rewrites_a_paragraph_written_free_from_a_contract(monkeypatch):
    from logos_writing.steps import readback

    para = _para(1, ("One.", []), ("Two.", []))
    seen = {}

    def revise(ctx, frame, paper, p, problems, name, guard=None, **k):
        seen.update(paragraph=p.paragraph_id, problems=problems)
        return p, []

    monkeypatch.setattr(free, "revise_paragraph", revise)
    out, left = readback.rewrite(
        SimpleNamespace(), para, None, ["a fault"], _frame(), "whole-1", paper=_paper(para)
    )
    assert seen == {"paragraph": para.paragraph_id, "problems": ["a fault"]}
    assert (out, left) == (para, [])


def test_a_study_the_supplementary_comparison_names_is_said_in_the_text():
    given = {
        "BG1": Statement(
            statement_id="BG1", type="background", status="established", sources=["kemper2020"]
        )
    }
    assert compared_study_problems(given, ["kemper2020"], set()) == []
    found = compared_study_problems(given, ["kemper2020", "wijiyanto2026"], set())
    assert len(found) == 1 and "wijiyanto2026" in found[0]
    # A study no one could read is not asked for.
    assert compared_study_problems(given, ["wijiyanto2026"], {"wijiyanto2026"}) == []


def test_related_work_that_positions_the_study_carries_its_gap_and_objective():
    frame = _frame()
    frozen = ["GAP1", "O1", "BG1"]
    sections = [
        OutlineSection(
            section_id="introduction", purpose="p", moves=["niche"], statements=["GAP1", "O1"]
        ),
        OutlineSection(
            section_id="related_work",
            purpose="p",
            moves=["theme", "comparison"],
            statements=["BG1"],
        ),
    ]
    outline = Outline(
        working_title="A working title",
        storyline=["GAP1", "O1"],
        contributions=["c"],
        sections=sections,
    )
    assert any(
        "related_work: its comparison" in p for p in outline_problems(outline, frame, frozen)
    )
    sections[1] = sections[1].model_copy(update={"statements": ["BG1", "GAP1", "O1"]})
    outline = outline.model_copy(update={"sections": sections})
    assert not any(
        "related_work: its comparison" in p for p in outline_problems(outline, frame, frozen)
    )


def test_the_document_read_whole_finds_what_the_page_shows():
    md = (
        "# T\n\nAbstract text about H1 here.\n\n**Keywords**: a\n\n## Methods\n\nMethods text.\n\n"
        "## Results\n\nThe the gain held (Smith, 2020) (Smith, 2020). "
        "It was 0.25 of the students.\n"
        "A {{A1}} left raw.\n\n## References\n\nSmith, A. (2020). A study.\n"
    )
    found = scans(md)
    assert found["a word printed twice"] == ["The the"]
    assert found["a citation printed twice"]
    assert found["a mark left unrendered"] == ["{{A1}}"]
    assert found["a share printed as a fraction"]
    assert "H1" in found["a study code in the abstract"]
    clean = "# T\n\nThe study asked.\n\n## Methods\n\nIt was done.\n\n## References\n"
    assert not any(scans(clean).values())
    # A typed citation with the mark's bracket printed inside it.
    nested = clean.replace("It was done.", "It did better (Song et al., 2023 (Song et al., 2023)).")
    assert scans(nested)["a citation printed twice"]


def test_the_document_read_whole_holds_one_part_against_another():
    frame = _frame()
    md = (
        "# T\n\n## Methods\n\nIt was done.\n\n## Results\n\n"
        "See Supplementary Table S1.\n\n## References\n"
    )
    supplement = (
        "## Supplementary Table S1: Runs\n\n| a |\n|---|\n| 1 |\n\n"
        "## Supplementary Table S2: Other\n\n| b | c |\n|---|---|\n| This study | n/r |\n"
    )
    found = cross_checks(frame, md, supplement, "\\begin{document}--onehot")
    assert found["a supplementary table the text never names"] == ["S2"]
    assert found["this study's own row says a thing is not reported"]
    assert found["two hyphens of a command that print as a dash"] == ["--onehot"]
    assert any(
        p.startswith("a supplementary table the text never names")
        for p in document_problems(frame, md, supplement, "")
    )


async def test_a_run_written_free_is_published_with_every_section_s_free_way_scored(tmp_path):
    from .support.author import Script
    from .test_engine import _create, _published, _start

    script = Script()
    h = await _start(tmp_path, script, section_writing="free")
    try:
        files = await _published(h, await _create(h, "auto"))
    finally:
        await h.stop()
    kinds = {c.split(":", 1)[1] for c in script.calls}
    # Every section a model writes but the Results was written free beside its plan, and the
    # abstract too; the two other planned ways of a section are not written in this mode.
    assert {"free_section", "free_abstract"} <= kinds
    asked = [t for t in script.tasks if t["kind"] == "free_section"]
    assert len({t["section"]["heading"] for t in asked}) >= 4
    # The Discussion's step wrote the sections that need no other one beside it, at once (their
    # tries interleave with its own), and their steps took them as written: none is written
    # again after the Discussion's last try.
    heads = [t["section"]["heading"] for t in asked]
    last = max(n for n, x in enumerate(heads) if x == "Discussion")
    for other in ("Limitations", "Introduction"):
        at = [n for n, x in enumerate(heads) if x == other]
        assert at and at[0] < last and at[-1] <= last + 2, heads
    paper = json.loads(files["paper.json"][1]) if "paper.json" in files else None
    assert files
    if paper is not None:
        for s in paper["sections"]:
            ids = [p["paragraph_id"] for p in s["paragraphs"]]
            # A section is all the writer's own paragraphs or all the plan's.
            assert len({free_paragraph(i) for i in ids}) <= 1, ids


def test_a_reading_said_as_found_in_a_free_paragraph_is_left_to_the_reader_who_judges_it():
    from logos_writing.paper import READ_AS_FOUND, DraftParagraph, Sentence, free_read

    fault = f"discussion-101.s1: it {READ_AS_FOUND} F-early only reads into a measurement"
    other = "discussion-101.s1: typed numbers 23%"
    free = DraftParagraph(paragraph_id="discussion-101", sentences=[Sentence(text="x.")])
    planned = DraftParagraph(paragraph_id="discussion-1", sentences=[Sentence(text="x.")])
    assert free_read([fault, other], free) == [other]
    assert free_read([fault, other], planned) == [fault, other]


def test_a_section_that_compares_with_prior_studies_names_the_table_that_sets_them_side_by_side():
    from logos_writing.free import comparison_table_problems

    frame = SimpleNamespace(
        statements={
            "CMP1": SimpleNamespace(type="comparison"),
            "F1": SimpleNamespace(type="finding"),
        }
    )
    tables = [
        {"name": "Supplementary Table S7", "holds": "Limitations weighed as changing no claim"},
        {"name": "Supplementary Table S8", "holds": "Prior studies at a glance"},
    ]
    found = comparison_table_problems("Earlier studies also gained.", ["CMP1"], frame, tables)
    assert found and "Supplementary Table S8" in found[0]
    named = "Earlier studies also gained (Supplementary Table S8)."
    assert comparison_table_problems(named, ["CMP1"], frame, tables) == []
    assert comparison_table_problems("A finding.", ["F1"], frame, tables) == []
    assert comparison_table_problems("Earlier studies.", ["CMP1"], frame, tables[:1]) == []


def test_a_section_written_ahead_is_taken_once_and_only_with_the_notes_it_was_written_with():
    from logos_writing.steps.draft import ahead_taken

    stored = {"limitations": {"notes": "", "section": {}, "left": [], "report": {}}}
    used: dict = {}
    assert ahead_taken(stored, "limitations", "", used) is stored["limitations"]
    # Asked to write it again, the step writes it anew: the copy written ahead is spent.
    assert ahead_taken(stored, "limitations", "", used) is None
    # A note given since it was written ahead, or a section not written ahead, takes nothing.
    assert ahead_taken(stored, "limitations", "say the course split", {}) is None
    assert ahead_taken(stored, "conclusion", "", {}) is None


def test_a_section_written_ahead_is_held_to_the_paper_as_it_now_stands():
    from logos_writing.paper import DraftParagraph, Paper, Sentence, WrittenSection
    from logos_writing.steps.draft import held_to_paper

    def para(pid, text):
        return DraftParagraph(paragraph_id=pid, sentences=[Sentence(text=text)])

    ahead = [para("limitations-101", "C1 again, word for word."), para("limitations-102", "Ok.")]
    paper = Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[WrittenSection(section_id="limitations", heading="Limitations", paragraphs=[])],
    )

    def faults(now):
        # The paper's checks find the first paragraph saying the Discussion's claim again.
        return [f"{p.paragraph_id}: says C1 again" for p in now if "again" in p.sentences[0].text]

    asked = []

    def revise(placed, p, named, held):
        asked.append((p.paragraph_id, named, held(para(p.paragraph_id, "Worse again."))))
        return para(p.paragraph_id, "What limits the claim."), []

    paragraphs, left = held_to_paper(paper, "limitations", ahead, ["kept"], faults, revise)
    # Only the paragraph the checks name is said again, told what they find; a version that
    # still holds the fault adds none, so the hold lets it through to the revision's own check.
    assert asked == [("limitations-101", ["limitations-101: says C1 again"], None)]
    assert paragraphs[0].sentences[0].text == "What limits the claim."
    assert paragraphs[1] is ahead[1]
    assert left == ["kept"]
    # What the checks still find after the revision is left open.
    stuck = held_to_paper(
        paper, "limitations", ahead, [], faults, lambda placed, p, named, held: (p, ["no fix"])
    )[1]
    assert stuck == ["no fix", "limitations-101: says C1 again"]


def test_a_reading_said_as_found_is_left_to_the_reader_in_the_verifier_and_the_section_card(
    monkeypatch,
):
    from logos_writing.paper import READ_AS_FOUND, DraftParagraph, Sentence, WrittenSection
    from logos_writing.steps.draft import section_card
    from logos_writing.verify import Item, code_problems

    from .test_verify import FRAME, SHARED

    early = f"it {READ_AS_FOUND} F-early only reads into a measurement"
    monkeypatch.setattr(type(FRAME), "text_problems", lambda self, *a, **k: [early, "other"])
    monkeypatch.setattr(type(FRAME), "sentence_problems", lambda self, *a, **k: [early, "other"])
    free_item = Item(sid="discussion-101.s1", text="It rose.", statements=[], section="discussion")
    planned_item = Item(sid="discussion-1.s1", text="It rose.", statements=[], section="discussion")
    assert early not in code_problems(free_item, SHARED, FRAME)
    assert "other" in code_problems(free_item, SHARED, FRAME)
    assert early in code_problems(planned_item, SHARED, FRAME)

    def card(pid):
        section = WrittenSection(
            section_id="discussion",
            heading="Discussion",
            paragraphs=[DraftParagraph(paragraph_id=pid, sentences=[Sentence(text="It rose.")])],
        )
        rows = section_card("S:discussion", section, FRAME, [], None).rows
        return [r.note for r in rows if r.rule == "sentence-rules" and not r.passed]

    assert not any(READ_AS_FOUND in (n or "") for n in card("discussion-101"))
    assert any(READ_AS_FOUND in (n or "") for n in card("discussion-1"))


def test_a_citation_mark_is_printed_where_the_author_year_style_puts_it():
    from logos_writing.render import narrated
    from logos_writing.sources import Source

    def source(key, family, year, n=1):
        authors = [f"{family}, A."] + [f"Other{i}, B." for i in range(n - 1)]
        return Source(
            key=key, citation="", note="", status="verified", title="T", authors=authors, year=year
        )

    sources = {
        "feng2026": source("feng2026", "Feng", 2026),
        "martins2023": source("martins2023", "Martins", 2023, 4),
        "realinho2022": source("realinho2022", "Realinho", 2022, 4),
    }
    text = (
        "Specifically, [@feng2026] added records, and [@martins2023] reported results. "
        "A tool gave estimates. [@realinho2022] Prior work [@martins2023] found gains."
    )
    printed, named = narrated(text, sources)
    # A mark standing as a clause's subject is the source named, printed as a narrative citation.
    assert "Specifically, Feng (2026) added" in printed
    assert "and Martins et al. (2023) reported" in printed
    assert named == {"feng2026": "Feng (2026)", "martins2023": "Martins et al. (2023)"}
    # A mark after its sentence's stop goes inside the sentence; one after a noun stays a bracket.
    assert "gave estimates [@realinho2022]. Prior work [@martins2023] found" in printed


def test_the_document_read_whole_finds_a_citation_bracket_where_a_name_belongs():
    md = (
        "# T\n\n## Related work\n\nSpecifically, (Feng, 2026) added records. A tool gave "
        "estimates. (Realinho et al., 2022) Prior work (Martins et al., 2023) found gains.\n\n"
        "## References\n"
    )
    found = scans(md)["a citation bracket where a name or the sentence belongs"]
    assert ", (Feng, 2026) added" in found
    assert ". (Realinho et al., 2022)" in found
    assert not any("Martins" in f for f in found)


def test_a_rule_met_by_the_estimate_says_what_the_interval_says_of_the_smallest_effect():
    from logos_writing.verbalize import minimum_clause

    rule = SimpleNamespace(null_value=0.0, direction="greater", min_effect=0.05)
    analysis = SimpleNamespace(decision=rule)

    def comparison(est, lo, hi):
        return SimpleNamespace(estimate=est, ci_low=lo, ci_high=hi)

    # The whole interval past the smallest effect of interest: the effect is at least that large.
    assert "whole interval lies beyond" in minimum_clause(analysis, comparison(0.115, 0.097, 0.134))
    # The estimate reaches it, the interval does not: the rule passes, the effect is not shown.
    assert "does not exclude" in minimum_clause(analysis, comparison(0.06, 0.01, 0.11))
    # Short of it, or with no smallest effect in the rule: the verdict alone says it.
    assert minimum_clause(analysis, comparison(0.03, 0.01, 0.05)) == ""
    no_minimum = SimpleNamespace(decision=SimpleNamespace(null_value=0.05, min_effect=None))
    assert minimum_clause(no_minimum, comparison(0.115, 0.097, 0.134)) == ""


def test_a_sentence_calls_exploratory_only_what_was_explored(monkeypatch):
    from logos_writing.paper import class_word_problems

    frame = SimpleNamespace(
        statements={
            "R-A1": SimpleNamespace(keys=["A1-course"]),
            "N-A1-split": SimpleNamespace(keys=["A1-split"]),
        },
        ledger={"A1-course": 1, "A1-split": 1},
        evidence=None,
    )
    monkeypatch.setattr("logos_writing.paper.exploratory_keys", lambda evidence: {"A1-split"})
    said = "In exploratory analyses accounting for course-level dependence, the gain held."
    # The planned course-level check is the plan's, not an exploratory analysis.
    assert class_word_problems(said, ["R-A1"], frame)
    # A sentence about what was explored, or one that does not call it exploratory, is fine.
    assert not class_word_problems(said, ["R-A1", "N-A1-split"], frame)
    assert not class_word_problems("The course-level check held.", ["R-A1"], frame)


def test_a_pointer_sends_the_reader_where_the_values_of_its_clause_are():
    from logos_writing.tokens import pointer_problems

    shown = {"tab:main": {"SA", "A1"}}
    text = "Columns changed recall by {{SA}}; among {{A5.n}}, {{A5|pct}} sat none ({{tab:main}})."
    assert pointer_problems(text, shown)
    fine = "Columns changed recall by {{SA}} ({{tab:main}}); among {{A5.n}}, {{A5|pct}} sat none."
    assert not pointer_problems(fine, shown)


def test_a_pointer_that_misses_its_values_is_told_which_exhibit_shows_them():
    from logos_writing.exhibits import shown
    from logos_writing.tokens import pointer_problems

    from .test_standard_input import EVIDENCE

    held = shown(EVIDENCE)
    by_group = held["Supplementary Table S2"]
    share = next(k for k in by_group if "." not in k)
    # A share by group pointed at the comparisons table (v142): the reader is sent to S2.
    wrong = f"Among the flagged, {{{{{share}|pct}}}} sat no evaluation ({{{{tab:main}}}})."
    told = pointer_problems(wrong, held)
    assert told and "they are shown in Supplementary Table S2" in told[0]
    # Named by its number in words, the right table passes; a wrong one is caught.
    assert not pointer_problems(
        f"Among the flagged, {{{{{share}|pct}}}} sat no evaluation (Supplementary Table S2).", held
    )
    assert pointer_problems("The gain was {{A1}} (Supplementary Table S2).", held)


def test_a_value_code_computes_from_a_carried_result_is_the_record_not_a_new_claim():
    from logos_writing.paper import Sentence
    from logos_writing.steps.readback import derived_only

    entry = SimpleNamespace(inputs=("A1", "split-1.test_dropouts"))
    frame = SimpleNamespace(
        statements={"F1": SimpleNamespace(keys=["A1", "A1.ci"])},
        ledger={
            "A1": SimpleNamespace(inputs=()),
            "A1.cases": entry,
            "A5": SimpleNamespace(inputs=()),
        },
    )
    # v142: the gain as dropouts found at the test set's size was read back as a new claim.
    cases = Sentence(
        text="This gain corresponded to {{A1.cases}}, with a range of {{A1.cases.lo}} to "
        "{{A1.cases.hi}}.",
        statements=["F1"],
    )
    assert derived_only(cases, frame)
    # A value of another result, or a claim verb, is not the carried result's record.
    assert not derived_only(Sentence(text="It was {{A5}}.", statements=["F1"]), frame)
    assert not derived_only(
        Sentence(text="This shows {{A1.cases}} more were found.", statements=["F1"]), frame
    )


def test_a_revision_that_loses_a_qualifier_or_adds_a_claim_is_undone_at_sign_off():
    from logos_writing.paper import DraftParagraph, Paper, Sentence, WrittenSection
    from logos_writing.steps.signoff import lost_in_revision

    def paper(*texts):
        paragraphs = [
            DraftParagraph(paragraph_id=f"discussion-10{n}", sentences=[Sentence(text=t)])
            for n, t in enumerate(texts, start=1)
        ]
        section = WrittenSection(
            section_id="discussion", heading="Discussion", paragraphs=paragraphs
        )
        return Paper(title="", abstract="", keywords=[], sections=[section])

    before = paper("The gain held within these splits.", "It may help the team.")
    after = paper("The gain held.", "It may help the team.")
    delta = {
        "missing_caveat": [{"sentence_id": "discussion-101.s1", "match": "C1"}],
        "new": [{"sentence_id": "discussion-102.s1", "claim": "It may help the team."}],
    }
    lost = lost_in_revision(delta, after, before)
    # The revision dropped the qualifier: undone. The other paragraph is as the review got it:
    # what the read-back finds there is not the revision's.
    assert list(lost) == ["discussion-101"] and "without its qualifier" in lost["discussion-101"][0]


def test_a_finding_on_a_free_paragraph_counts_fixed_only_when_its_quoted_words_are_gone():
    from logos_writing.paper import DraftParagraph, Sentence
    from logos_writing.steps.revision import answered

    frame = SimpleNamespace(sources=[], ledger={}, labels=set())

    def para(text):
        return DraftParagraph(paragraph_id="discussion-104", sentences=[Sentence(text=text)])

    before = para("These checks address course clustering and split overlap.")
    issue = {"comment_id": "R1", "quote": "these checks address course clustering"}
    told = {"comment_id": "R1", "quote": "These checks address course clustering"}
    # Another sentence changed, the quoted words stand: not answered (v142 counted it fixed).
    kept = para("These checks address course clustering and split overlap. Each covers one.")
    assert answered(told, before, kept, frame).outcome == "not_fixed"
    gone = para("Each check covers one source of dependence, not both at once.")
    assert answered(told, before, gone, frame).outcome == "fixed"
    assert answered({"comment_id": "R2", "quote": ""}, before, gone, frame).outcome == "fixed"
    assert issue  # a quote in other case is the reviewer's copy, read as written


def test_an_implication_is_drawn_once_in_a_section():
    from logos_writing.free import implication_once_problems

    frame = SimpleNamespace(statements={"IMP1": SimpleNamespace(type="implication")})
    twice = [
        ("discussion-101.s3", "If it holds, the team may use it.", ["IMP1"]),
        ("discussion-106.s1", "The team could use it.", ["IMP1"]),
    ]
    (told,) = implication_once_problems(twice, frame)
    assert told.startswith("discussion-106.s1: it draws IMP1 again")
    # Two sentences of the paragraph that ends on it draw it together: said once.
    one = [("discussion-106.s1", "a", ["IMP1"]), ("discussion-106.s2", "b", ["IMP1"])]
    assert implication_once_problems(one, frame) == []


def test_a_share_is_said_of_what_it_is_taken_over_not_of_another_thing():
    from logos_writing.tokens import taken_over_problems

    from .test_standard_input import EVIDENCE

    ledger = EVIDENCE.ledger
    key = next(
        k
        for k, e in ledger.items()
        if e.kind == "share" and f"{k}.n" in ledger and (e.unit or "").startswith("share of ")
    )
    own = ledger[key].unit.removeprefix("share of ")
    assert not taken_over_problems(f"In a check, {{{{{key}|pct}}}} of {own} had none.", ledger)
    assert not taken_over_problems(f"Among {{{{{key}.n}}}}, {{{{{key}|pct}}}} had none.", ledger)
    # Said of another thing typed beside it, before or after, the share reads as that thing's.
    other = "flagged students" if "student" not in own else "flagged cases"
    assert taken_over_problems(f"In a check, {{{{{key}|pct}}}} of {other} had none.", ledger)
    assert taken_over_problems(f"Among {other}, the share with none was {{{{{key}|pct}}}}.", ledger)


def test_a_warrant_copied_in_its_general_words_is_refused():
    """v143 discussion-101.s2 said the Toulmin card's warrant nearly word for word."""
    from logos_writing.free import warrant_copy_problems
    from logos_writing.paper import DraftParagraph, Sentence

    warrant = (
        "When an evaluated result addresses the decision's specific outcome and setting, it can "
        "inform the research question about whether the added information improves that outcome "
        "there, without establishing broader operational validity."
    )
    copied = (
        "We assume that an evaluated result addressing the decision’s outcome and setting can "
        "inform whether added information improves that outcome there, without establishing "
        "broader operational validity."
    )
    concrete = (
        "Because both gradient-boosting models were tuned and tested on the same splits, the "
        "difference isolates what first-semester results add under this protocol."
    )
    arguments = [{"claim": "C1", "warrant": warrant}]
    p = DraftParagraph(
        paragraph_id="discussion-101",
        sentences=[Sentence(text=copied, statements=[]), Sentence(text=concrete, statements=[])],
    )
    found = warrant_copy_problems([p], arguments)
    assert len(found) == 1 and found[0].startswith("discussion-101.s1 says the warrant of C1")
    assert warrant_copy_problems([p], []) == []


def test_a_supplementary_table_named_beside_results_it_does_not_show_is_refused():
    """v143 discussion-102/103: the H2 and H4 results, which Table 2 shows, pointed at
    Supplementary Table S2 (results by group)."""
    from logos_writing.tokens import carried_pointer_problems

    shown = {
        "tab:main": {"A1", "A2", "A2.ci", "A3", "A3.ci"},
        "Supplementary Table S2": {"A5", "A6-LR-E"},
    }
    text = (
        "The planned admission-grade comparison found no clear difference between gains below and "
        "above each split's training median (Supplementary Table S2)."
    )
    found = carried_pointer_problems(text, [["A2", "A2.ci"]], shown)
    assert len(found) == 1 and "Supplementary Table S2 is named" in found[0]
    assert "{{tab:main}}" in found[0]
    right = text.replace("Supplementary Table S2", "{{tab:main}}")
    assert carried_pointer_problems(right, [["A2", "A2.ci"]], shown) == []
    assert carried_pointer_problems(text, [["A5"]], shown) == []


def test_a_share_in_brackets_after_its_own_count_is_refused():
    """v143 results-6.s2: “Of 721 flagged dropout cases across the 5 test sets (22.6%),
    students had no first-semester evaluation”; every number right, their relation wrong."""
    from logos_writing.tokens import share_after_count_problems

    broken = "Of {{A5.n}} ({{A5|pct}}), students had no first-semester evaluation."
    found = share_after_count_problems(broken)
    assert len(found) == 1 and "{{A5|pct}} of {{A5.n}} had" in found[0]
    assert share_after_count_problems("Of {{A5.n}}, {{A5|pct}} had no evaluation.") == []
    assert share_after_count_problems("{{A6.n}} ({{A5|pct}})") == []


def test_a_revision_not_taken_is_written_once_more_told_why(monkeypatch):
    """v143: the researcher's findings were dropped at the first refusal of their patch."""
    from logos_writing import free
    from logos_writing.paper import DraftParagraph, Sentence

    para = DraftParagraph(
        paragraph_id="results-106", sentences=[Sentence(text="Old.", statements=[])]
    )
    fixed = DraftParagraph(
        paragraph_id="results-106", sentences=[Sentence(text="New.", statements=[])]
    )
    seen: list[tuple[list[str], str]] = []

    def once(ctx, frame, paper, p, problems, name, guard, judge, rulings, results):
        seen.append((list(problems), name))
        return results.pop(0)

    results = [
        (para, ["results-106: the revision broke a rule: write “{{A5}} of {{A5.n}} …”"]),
        (fixed, []),
    ]
    monkeypatch.setattr(free, "_revised_once", lambda *a: once(*a, results))
    out, why = free.revise_paragraph(
        None, None, None, para, ["Fix the broken sentence."], "revise-3"
    )
    assert out is fixed and why == []
    assert len(seen) == 2 and seen[1][1] == "revise-3-again"
    assert "was not taken: results-106: the revision broke a rule" in seen[1][0][-1]

    results[:] = [(para, ["first"]), (para, ["second"])]
    out, why = free.revise_paragraph(None, None, None, para, ["Fix."], "revise-3")
    assert out is para and why == ["second"]

    seen.clear()
    results[:] = [(fixed, [])]
    out, why = free.revise_paragraph(None, None, None, para, ["Fix."], "revise-3")
    assert out is fixed and len(seen) == 1


def test_the_researchers_own_answer_to_two_reviewers_is_what_the_revision_does():
    """v143 ask_user-13/14: the researcher answered in their own words; the answer was read as
    the lenient reviewer's and never reached the paper."""
    from logos_writing.steps.review import researcher_directives

    said = "End the Introduction on the main result, not on the timing limitation."
    out = researcher_directives(
        "2-1",
        "how the Introduction ends",
        said,
        ["introduction-105.s2", "introduction-104.s2", "introduction-105.s2"],
    )
    assert [i["locator"] for i in out] == ["introduction-105.s2", "introduction-104.s2"]
    assert all(
        i["route"] == "revision" and i["reviewer"] == "researcher" and not i["settled"] for i in out
    )
    assert out[0]["suggestion"] == said and said in out[0]["issue"]
    assert researcher_directives("2-1", "x", "", ["a"]) == []


def test_a_long_class_name_may_break_at_its_inner_capitals():
    """v143 Methods: “HistGradientBoostingClassifier” ran into the margin."""
    from logos_writing.render import paragraph_latex

    out = paragraph_latex("used HistGradientBoostingClassifier and LogisticRegression", {}, {})
    assert "Hist\\allowbreak{}Gradient\\allowbreak{}Boosting\\allowbreak{}Classifier" in out
    assert "LogisticRegression" in out  # short enough to fit a line


def test_a_pointer_in_a_clause_without_values_is_held_even_when_the_sentence_prints_a_verdict():
    """v142pf3 Conclusion: the H1 result pointed at Supplementary Table S2, with the verdict
    printed in the next clause."""
    from logos_writing.tokens import carried_pointer_problems

    shown = {"tab:main": {"A1", "A1.ci", "H1.verdict"}, "Supplementary Table S2": {"A5"}}
    text = (
        "On common splits, GB-ES1 had higher recall at 20% flagged than GB-E (Supplementary "
        "Table S2); H1 was {{H1.verdict}}."
    )
    found = carried_pointer_problems(text, [["A1", "A1.ci"]], shown)
    assert len(found) == 1 and found[0].startswith("Supplementary Table S2 is named")
    fine = text.replace("Supplementary Table S2", "{{tab:main}}")
    assert carried_pointer_problems(fine, [["A1", "A1.ci"]], shown) == []


def test_a_claim_verb_whose_objects_are_denied_claims_nothing():
    """v142pf3 discussion-104: “it establishes neither equivalence nor absence of a meaningful
    difference” was read as a claim with “show”."""
    from logos_writing.style import strength_of

    assert strength_of("it establishes neither equivalence nor absence of a difference") == "none"
    assert strength_of("the comparison shows no difference") == "show"


def test_the_researchers_own_scope_decision_reaches_the_sections_that_answer_the_question():
    """v143: the researcher answered “how well” with the planned estimates at the data report;
    no section was told, and the Conclusion gave no figure."""
    from logos_writing.steps.common import researcher_decided

    decided = {
        "decisions": [
            {"stop": "K01", "answer": "keep", "by": "researcher", "question": "Keep them?"},
            {
                "stop": "D-scope",
                "answer": "other",
                "by": "researcher",
                "research": True,
                "question": "How should the paper go on?",
                "options": [{"id": "write"}, {"id": "send_back"}],
                "why": "Answer how well with the planned estimates.",
            },
            {
                "stop": "D-x",
                "answer": "write",
                "by": "researcher",
                "research": True,
                "question": "q",
                "options": [{"id": "write"}],
                "why": "chosen way",
            },
        ]
    }

    class Ctx:
        def exists(self, step, name):
            return step == "data_report"

        def read_json(self, step, name):
            return decided

    said = researcher_decided(Ctx(), "conclusion")
    assert said == [
        "The researcher decided, on “How should the paper go on?”: Answer how well with the "
        "planned estimates."
    ]
    assert researcher_decided(Ctx(), "abstract") == said


def test_a_verdict_is_said_of_its_hypothesis_not_of_a_question():
    """v142pf3 Introduction: “whether this gain was larger … and whether gradient boosting … had
    higher recall … were both not shown”."""
    from logos_writing.paper import whether_verdict_problems

    bad = (
        "whether this gain was larger below the median and whether gradient boosting had higher "
        "recall were both {{H2.verdict}}."
    )
    found = whether_verdict_problems(bad)
    assert len(found) == 1 and "H2 was {{H2.verdict}}" in found[0]
    assert (
        whether_verdict_problems("We tested whether the gain was larger; H2 was {{H2.verdict}}.")
        == []
    )
    assert (
        whether_verdict_problems("It is unclear whether H2, which was {{H2.verdict}}, holds.") == []
    )
    # A sentence that ends before the verdict's sentence does not lend it its "whether".
    assert (
        whether_verdict_problems("We asked whether it adds. The hypothesis was {{H1.verdict}}.")
        == []
    )


def test_a_range_of_two_counts_prints_its_noun_once_in_the_pdf_too():
    """v143 and v142pf3 PDFs: “ranging from 28 more dropouts to 38 more dropouts”; the Markdown
    already printed the noun once."""
    from logos_writing.evidence import Entry
    from logos_writing.render import paragraph_latex

    ledger = {
        "A1.cases.lo": Entry(
            key="A1.cases.lo", value=28, kind="count", source="x", label="low", noun="more dropouts"
        ),
        "A1.cases.hi": Entry(
            key="A1.cases.hi",
            value=38,
            kind="count",
            source="x",
            label="high",
            noun="more dropouts",
        ),
    }
    tex = paragraph_latex("ranging from {{A1.cases.lo}} to {{A1.cases.hi}}.", ledger, {})
    assert tex == "ranging from 28 to 38 more dropouts."


def test_that_points_back_only_to_what_the_sentence_before_names():
    """v142 Results: “The base rate of dropout was 39.1%. That ceiling was 0.514 …”."""
    from logos_writing.free import pointed_back_problems

    bad = [
        ("results-1.s1", "The base rate of dropout was 39.1%.", []),
        ("results-1.s2", "That ceiling was 0.514.", []),
    ]
    found = pointed_back_problems(bad)
    assert len(found) == 1 and found[0].startswith("results-1.s2: “That ceiling”")
    good = [
        ("results-1.s1", "The data impose a ceiling on recall.", []),
        ("results-1.s2", "That ceiling was 0.514.", []),
    ]
    assert pointed_back_problems(good) == []
    plural = [("x.s1", "Two checks were run.", []), ("x.s2", "Those checks agree.", [])]
    assert pointed_back_problems(plural) == []


def test_a_statement_id_typed_into_the_text_is_refused():
    """v142pf4 Limitations: “… not in later periods (LIM-time-split)”."""
    from logos_writing.paper import statement_id_problems

    statements = _frame().statements
    found = statement_id_problems(
        "Performance holds only in these splits (" + TIME_SPLIT + ").", statements
    )
    assert len(found) == 1 and TIME_SPLIT in found[0]
    assert statement_id_problems("Performance holds only in these splits.", statements) == []
    # A mark of a value is not an id typed by hand.
    assert statement_id_problems("The gain was {{A1}}.", statements) == []


def test_a_noun_right_after_a_count_mark_is_refused():
    """v142pf5 Limitations: “{{signals.inconclusive_tests}} confirmatory intervals included
    zero” printed “2 inconclusive tests confirmatory intervals …”."""
    from logos_writing.evidence import Entry
    from logos_writing.tokens import noun_after_count_problems

    ledger = {
        "t": Entry(key="t", value=2, kind="count", source="x", label="t", noun="inconclusive tests")
    }
    assert (
        len(noun_after_count_problems("and {{t}} confirmatory intervals included zero", ledger))
        == 1
    )
    assert noun_after_count_problems("and {{t}} whose intervals include zero", ledger) == []
    assert noun_after_count_problems("and {{t}} in the planned comparisons", ledger) == []
    assert noun_after_count_problems("and {{t|int}} confirmatory intervals", ledger) == []


def test_a_gap_is_said_once_in_a_section():
    """v142pf5 Related work said what the studies leave open four times."""
    from logos_writing.free import implication_once_problems

    frame = _frame()
    sentences = [
        ("related_work-101.s3", "These metrics do not establish the gain.", ["GAP1"]),
        ("related_work-101.s4", "The studies leave the gain unknown.", ["GAP1"]),
    ]
    found = implication_once_problems(sentences, frame)
    assert len(found) == 1 and found[0].startswith("related_work-101.s4: it says GAP1 again")
    assert implication_once_problems(sentences[:1], frame) == []


def test_a_sentence_that_only_sends_the_reader_to_a_section_is_refused():
    """v142pf6 Discussion: “the course-level check is also reported there … Course-level results
    are reported in Results.”"""
    from logos_writing.paper import section_where_problems

    headings = ["Introduction", "Results", "Discussion"]
    assert section_where_problems("Course-level results are reported in Results.", headings)
    assert (
        section_where_problems(
            "The course-level interval reported in Results stayed above 0.05.", headings
        )
        == []
    )
    assert section_where_problems("The gain was larger below the median.", headings) == []


def test_the_checks_of_one_analysis_are_weighed_together():
    """v142pf7 Discussion: six short sentences, one per check of A1."""
    from logos_writing.free import checks_together_problems
    from logos_writing.paper import DraftParagraph, Sentence, section_where_problems

    checked = {"R-A1": "A1", "N-A1-split": "A1", "N-A1-adj": "A1", "N-A4": ""}
    listed = DraftParagraph(
        paragraph_id="discussion-102",
        sentences=[
            Sentence(text=f"Check {x} held.", statements=[x])
            for x in ("R-A1", "N-A1-split", "N-A1-adj", "N-A4")
        ],
    )
    found = checks_together_problems([listed], checked)
    assert len(found) == 1 and "weigh the checks of A1 a sentence each" in found[0]
    together = DraftParagraph(
        paragraph_id="discussion-102",
        sentences=[Sentence(text="All three held.", statements=["R-A1", "N-A1-split", "N-A1-adj"])],
    )
    assert checks_together_problems([together], checked) == []
    assert section_where_problems("A version is reported in Supplementary Table S5.", ["Results"])


def test_a_spread_over_groups_is_said_by_its_values():
    """v142pf8 Discussion folded the courses' recall into a sentence that printed none of it."""
    from logos_writing.argument import Statement
    from logos_writing.free import spread_said_problems
    from logos_writing.paper import DraftParagraph, Sentence

    frame = _frame()
    frame.statements["N-A4"] = Statement(
        statement_id="N-A4", type="note", status="exploratory", keys=["A4-171", "A4-9991"]
    )
    folded = DraftParagraph(
        paragraph_id="discussion-102",
        sentences=[Sentence(text="Other checks stayed unresolved.", statements=["N-A4"])],
    )
    said = DraftParagraph(
        paragraph_id="discussion-102",
        sentences=[
            Sentence(text="Recall ran from {{A4-171}} to {{A4-9991}}.", statements=["N-A4"])
        ],
    )
    assert len(spread_said_problems([folded], {"N-A4": ""}, frame)) == 1
    assert spread_said_problems([said], {"N-A4": ""}, frame) == []


def test_a_sentence_said_again_in_another_section_is_refused():
    """v142pf9 Related work gave the dataset again in the Introduction's words; a sentence code
    wrote elsewhere (the Methods' quoted question) is not held against, and the Conclusion sums
    the paper up."""
    from logos_writing.free import said_again_problems

    said = (
        "The dataset combines demographic, socioeconomic, macroeconomic and academic records "
        "from enrollment and later semesters for a tutoring team."
    )
    again = (
        "The dataset combines demographic, socioeconomic, macroeconomic and academic records from "
        "enrollment and later semesters, developed for a tutoring team."
    )
    mine = [("related_work-104.s2", again)]
    found = said_again_problems("related_work", mine, [("introduction-101.s2", said, False)])
    assert len(found) == 1 and found[0].startswith(
        "related_work-104.s2: says again what introduction-101.s2"
    )
    assert said_again_problems("related_work", mine, [("methods-1.s1", said, True)]) == []
    assert said_again_problems("conclusion", mine, [("introduction-101.s2", said, False)]) == []
    assert said_again_problems("related_work", [("related_work-104.s1", said), *mine], []) != []


def test_a_sentence_that_only_carries_its_paragraphs_statements_again_is_refused():
    """v142pf9 Discussion: the implication for the tutoring team said three times in one
    paragraph."""
    from logos_writing.free import restated_problems

    sentences = [
        (
            "discussion-105.s1",
            "First-semester results are a candidate input to the ranking.",
            ["IMP1"],
        ),
        ("discussion-105.s2", "The ranking therefore remains a candidate, not a tool.", ["IMP1"]),
    ]
    (found,) = restated_problems(sentences, set())
    assert found.startswith("discussion-105.s2: it carries only ['IMP1'], which discussion-105.s1")
    # A value, a study, another statement or code's own sentence each adds something.
    for text, st in (
        ("It was {{A1}}.", ["IMP1"]),
        ("Feng reported it [@feng2026].", ["IMP1"]),
        ("It holds only here.", ["IMP1", "LIM-x"]),
    ):
        assert restated_problems([sentences[0], ("discussion-105.s2", text, st)], set()) == [], text
    assert restated_problems(sentences, {"discussion-105.s2"}) == []
    # Another paragraph may carry it again (said once in a section is held elsewhere).
    assert restated_problems([sentences[0], ("discussion-106.s1", "Again.", ["IMP1"])], set()) == []


def test_a_short_statement_id_alone_in_a_bracket_is_refused():
    """v142pf10 Conclusion: “… but do not establish prospective early warning (C1)”, “H1 was
    supported (F1)”; F1 as a word of the field (“F1 score”) is left alone."""
    from logos_writing.paper import statement_id_problems

    statements = _frame().statements
    short = sorted(
        k for k, v in statements.items() if v.type != "hypothesis" and re.fullmatch(r"[A-Z]\d+", k)
    )
    assert short, "the fixture has a short statement id"
    k = short[0]
    (found,) = statement_id_problems(f"The gain held in this setting ({k}).", statements)
    assert found.startswith(k)
    assert len(statement_id_problems(f"Both held ({', '.join(short[:2])}).", statements)) == 1
    assert statement_id_problems(f"The {k} score rose.", statements) == []
    assert statement_id_problems("The gain held (Table 2).", statements) == []


def test_a_citation_bracket_right_before_another_bracket_is_refused():
    """v142pf10 Discussion: “… (Andika Putra et al., 2025) (Supplementary Table S8)”."""
    from logos_writing.paper import cite_then_bracket_problems

    assert cite_then_bracket_problems("It improved [@andika2025] ({{tab:S8}}).")
    assert cite_then_bracket_problems("It improved [@andika2025], as {{tab:S8}} lists.") == []
    assert cite_then_bracket_problems("It improved ({{tab:S8}}) [@andika2025].") == []


def test_a_sentence_with_a_mark_the_ledger_lacks_is_read_without_stopping():
    """v144: the writer typed “{{A4.course_min}}”; reading the unchecked sentence for the
    said-again check raised KeyError and failed the run. The mark stays as written; the token
    check reports it."""
    frame = _frame()
    out = free.reads("Recall ran from {{A4.course_min}} upward.", frame)
    assert "{{A4.course_min}}" in out
    found = free.said_again_problems(
        "discussion", [("discussion-101.s1", out)], [("results-1.s1", "Other text.", False)]
    )
    assert found == []


def test_a_sentence_that_weighs_a_result_may_recall_the_results_sentence():
    """v144: the Discussion printed the course spread by its values, as it must, and was refused
    as saying again the Results' sentence; another section's twin is still refused."""
    from logos_writing.free import said_again_problems

    results = (
        "Exploratory course-level recall at 20% flagged ranged from 0.000 in course 171 to "
        "0.666 in course 9991 across the evaluated test sets."
    )
    mine = [
        (
            "discussion-102.s3",
            "Exploratory course-level recall at 20% flagged ranged from 0.000 in course 171 to "
            "0.666 in course 9991, so the gain is not uniform across courses.",
        )
    ]
    held = [("results-5.s4", results, False)]
    assert said_again_problems("discussion", mine, held)
    assert said_again_problems("discussion", mine, held, {"discussion-102.s3"}) == []
    other = [("introduction-101.s2", results, False)]
    assert said_again_problems("discussion", mine, other, {"discussion-102.s3"})


def test_a_fault_the_rounds_left_is_mended_in_its_paragraph(monkeypatch):
    """v144: the Discussion was built again three times for faults its writer had been told
    of; now the paragraph a fault names is said again on it, and a version that adds a fault
    is not taken."""
    from logos_writing.free import FreeSection, Para, Said, as_paragraphs, mended_in_place
    from logos_writing.paper import Paper, WrittenSection

    out = FreeSection(
        paragraphs=[
            Para(steps=["s"], sentences=[Said(text="It shows a bad gain.")]),
            Para(steps=["s"], sentences=[Said(text="It is fine.")]),
        ]
    )
    paragraphs = as_paragraphs("discussion", out)
    ids = [p.paragraph_id for p in paragraphs]

    def problems(o, final):
        return [
            f"{pid}.s1: “show” where the evidence allows “suggest”"
            for pid, p in zip(ids, o.paragraphs, strict=True)
            if "show" in p.sentences[0].text
        ] + [
            f"{pid}.s1: says again what results-1.s1 said"
            for pid, p in zip(ids, o.paragraphs, strict=True)
            if "again" in p.sentences[0].text
        ]

    seen = []

    def revise(ctx, frame, paper, para, named, name, guard=None, judge=None):
        seen.append((para.paragraph_id, named, name))
        worse = para.model_copy(
            update={"sentences": [para.sentences[0].model_copy(update={"text": "Said again."})]}
        )
        assert guard(worse)  # a version adding a fault is refused
        good = para.model_copy(
            update={
                "sentences": [para.sentences[0].model_copy(update={"text": "It suggests a gain."})]
            }
        )
        assert guard(good) is None
        return good, []

    monkeypatch.setattr(free, "revise_paragraph", revise)

    def placed(ps):
        return WrittenSection(section_id="discussion", heading="Discussion", paragraphs=ps)

    paper = Paper(title="", abstract="", keywords=[], sections=[placed([])])
    new, left = mended_in_place(
        None, None, paper, "discussion", paragraphs, out, problems, None, placed
    )
    assert [p.paragraph_id for p in new] == ids
    assert len(seen) == 1 and seen[0][0] == ids[0] and seen[0][2] == f"free-discussion-fix-{ids[0]}"
    assert new[0].sentences[0].text == "It suggests a gain." and new[1] is paragraphs[1]
    assert left == []


def test_a_pointer_in_the_verdicts_own_clause_is_held_to_what_the_verdict_rests_on():
    """v144 Conclusion: “… and H1 was {{H1.verdict}} (Supplementary Table S1)”, the table of
    the runs; the comparison H1 rests on is in Table 2."""
    from logos_writing.tokens import carried_pointer_problems

    shown = {"tab:main": {"A1", "A1.ci"}, "Supplementary Table S1": {"t11", "t12"}}
    text = "GB-ES1 had higher recall than GB-E, and H1 was {{H1.verdict}} (Supplementary Table S1)."
    (found,) = carried_pointer_problems(text, [["A1", "A1.ci"]], shown)
    assert found.startswith("Supplementary Table S1 is named")
    fine = text.replace("Supplementary Table S1", "{{tab:main}}")
    assert carried_pointer_problems(fine, [["A1", "A1.ci"]], shown) == []


def test_the_verifier_reads_what_the_design_fixes_and_what_each_analysis_estimates():
    """An outside review of v144: “optimizing recall alone may favor rankings with more
    false-positive contacts” where the number flagged is fixed, and a spread of GB-ES1's recall
    by course read as a spread of the gain."""
    frame = _frame()
    facts = verify.design_facts(frame)
    assert "R:metrics" in facts and "R:estimands" in facts
    assert "one model's value is not a difference between models" in facts["R:estimands"]
    if "R:fixed" in facts:
        assert "never trade off" in facts["R:fixed"]
    shared = verify.record(free.Paper(title="", abstract="", keywords=[], sections=[]), frame)
    assert {"R:metrics", "R:estimands"} <= set(shared)


def test_a_comparison_with_a_study_on_the_same_dataset_must_say_the_agreement_is_not_independent():
    """An outside review of v144: v142's paper said the agreement with a study of the same public
    dataset is not independent evidence; v144's lost it when the debate did not raise it."""
    from types import SimpleNamespace

    from logos_writing.argument import Statement

    frame = _frame()
    key = frame.sources[0].key
    frame.statements["CMP9"] = Statement(
        statement_id="CMP9", type="comparison", status="established", sources=[key]
    )
    frame.synthesis = SimpleNamespace(
        of_card=lambda card: [
            SimpleNamespace(
                comparable=True, attributes=[SimpleNamespace(attribute="dataset", same=True)]
            )
        ]
    )
    frame.sources[0] = frame.sources[0].model_copy(update={"card_id": "card-1"})
    wanted = free.with_same_data(frame, ["F1", "CMP9"])
    sid = f"ACK-{key}.same-data"
    assert wanted == ["F1", "CMP9", sid]
    assert "not independent evidence" in frame.statements[sid].text
    assert free.with_same_data(frame, ["F1"]) == ["F1"]


def test_a_revision_may_recite_a_bracket_and_print_the_values_a_finding_names():
    """v144: 3 of the researcher's 7 findings were refused because the copy editor's form check
    keeps a citation bracket whole and adds no mark; the finding asked for exactly that."""
    from logos_writing.free import allowed_by, asked_marks

    allow = frozenset({"@a2025", "@b2020", "@w2026"})
    assert allowed_by("[@a2025; @b2020; @w2026] is missing: keep it exactly as written", allow)
    assert allowed_by("[@w2026] is not in the facts: remove it", allow)
    assert not allowed_by("[@other2019] is not in the facts: remove it", allow)
    frame = _frame()
    entry = frame.ledger["A1"]
    shown = free.render_value(entry, None).lstrip("+−-")
    assert "{{A1}}" in asked_marks(f"State the gain with its estimate ({shown}).", frame)
    assert asked_marks("State the gain plainly.", frame) == []


def test_a_comparison_names_its_source_and_says_no_direction_an_interval_does_not_show():
    """v144: CMP2 gave Feng's values with no study named; CMP3 said GB-E had a higher recall
    than LR-E though A3's interval includes zero."""
    from types import SimpleNamespace

    from logos_writing.paper import direction_problems
    from logos_writing.steps.axis import source_named_problems

    feng = SimpleNamespace(key="feng2026", authors=["Feng, Yanping"])
    unnamed = SimpleNamespace(sources=["feng2026"], text="The ROC-AUC values were 0.836 and 0.917.")
    assert source_named_problems(unnamed, [feng])
    named = SimpleNamespace(
        sources=["feng2026"], text="Feng (2026) reported ROC-AUC values of 0.836."
    )
    assert source_named_problems(named, [feng]) == []
    frame = _frame()
    open_ = next(
        k.removesuffix(".ci")
        for k, e in frame.ledger.items()
        if k.endswith(".ci") and isinstance(e.value, tuple) and e.value[0] < 0 < e.value[1]
    )
    said = f"this study found GB-E had a higher recall than LR-E, a difference of {{{{{open_}}}}}."
    assert direction_problems(said, frame.ledger)


def test_the_abstract_says_how_many_were_analysed_and_the_title_what_the_comparison_adds():
    """An outside review of v144: its abstract dropped the 3,630 records, and its title the
    first-semester results that v142's named."""
    from logos_writing.free import abstract_size_problems
    from logos_writing.paper import primary_addition, title_factor_problems

    frame = _frame()
    key = next(k for k in frame.ledger if k.endswith(".analysed"))
    assert abstract_size_problems("We analysed records of one polytechnic.", frame)
    assert abstract_size_problems(f"We analysed {{{{{key}}}}} of one polytechnic.", frame) == []
    added = primary_addition(frame)
    assert added == "first-semester results"
    assert title_factor_problems("Dropout Risk Prediction at 20% Contact Capacity", frame)
    assert (
        title_factor_problems("Dropout Risk with First-Semester Results at 20% Capacity", frame)
        == []
    )


def test_a_result_planned_in_two_paragraphs_is_printed_by_the_first_and_named_by_the_other():
    """v144: F1 and the check of it (N-A1-split) carried one value, so the Results plan printed
    it in two paragraphs and was sent back seven times. Code leaves it to the first paragraph."""
    from logos_writing.paper import (
        ParagraphContract,
        SentencePlan,
        contract_said_once_problems,
        print_once,
    )

    frame = _frame()
    value = next(k for k, e in frame.ledger.items() if e.kind in ("estimate", "number"))
    other = next(
        k for k, e in frame.ledger.items() if e.kind in ("estimate", "number") and k != value
    )
    plan = [
        ParagraphContract(
            paragraph_id="results-1",
            job="j",
            moves=["m"],
            sentences=[SentencePlan(role="evidence", statements=["F1"], keys=[value])],
        ),
        ParagraphContract(
            paragraph_id="results-2",
            job="j",
            moves=["m"],
            sentences=[SentencePlan(role="evidence", statements=["F1"], keys=[value, other])],
        ),
    ]
    assert contract_said_once_problems("results", plan, frame)  # the fault the planner was told
    print_once("results", plan, frame)
    assert [s.keys for p in plan for s in p.sentences] == [[value], [other]]
    assert contract_said_once_problems("results", plan, frame) == []
