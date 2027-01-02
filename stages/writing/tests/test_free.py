"""A section written free inside its plan: its paragraphs never taken for the plan's, held to the
rules a plan otherwise keeps, judged at two looks and never judged again once passed, never
rewritten alone by a later step, and read with the paper as a whole before it is handed over."""

import json
import re
from collections import Counter
from types import SimpleNamespace

import pytest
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


def test_an_answer_the_researcher_worded_is_said_with_its_values():
    frame = _frame()
    mine = Statement(
        statement_id="ACK-F1.size",
        type="acknowledgment",
        status="approved",
        text="A reader may object: Small. The paper's answer: It was {{A1}} ({{A1.ci}}).",
        keys=["A1", "A1.ci"],
        approved_by="researcher",
    )
    frame.statements[mine.statement_id] = mine
    said = ["ACK-F1.size"]
    (found,) = free.answer_value_problems(["The pattern stood.", "It was {{A1}}."], said, frame)
    assert "{{A1.ci}}" in found and "{{A1}}" not in found
    assert not free.answer_value_problems(["It was {{A1}} (95% interval {{A1.ci}})."], said, frame)
    # an answer of the debate's own words is the writer's to say
    frame.statements[mine.statement_id] = mine.model_copy(update={"approved_by": None})
    assert not free.answer_value_problems(["The pattern stood."], said, frame)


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


def test_a_study_named_as_the_list_names_it_is_not_refused_since_it_prints_once():
    """COIL run 8e6e2995: "Ahn … [@key]" sent a Related work back, though the paper prints the
    year after the name and no bracket."""
    frame = _frame()
    twice = "prints the name twice"

    def refused(text: str) -> bool:
        return any(twice in p for p in free.sentence_truth("s1", text, ["BG1"], frame))

    assert not refused("Kemper and Vorhoff [@kemper2020] predicted dropout from exam data.")
    assert free.reads("Kemper and Vorhoff [@kemper2020] predicted dropout.", frame) == (
        "Kemper and Vorhoff (2020) predicted dropout."
    )
    # "et al." of two authors is no name the list gives: the bracket would print both after it
    assert refused("Kemper et al. [@kemper2020] predicted dropout from exam data.")


def test_a_warrant_listed_by_the_claim_s_own_sentence_is_named_and_given_its_own():
    """COIL run 8e6e2995: "a warrant no source states …", said of a paragraph, went back seven
    times while the sentence that states the claim listed the warrant."""
    from logos_writing.paper import argued_problems

    frame = SimpleNamespace(
        ack_levels={}, assumed={"W-C1"}, statements={}, sex_term="", evidence=None
    )
    [told] = argued_problems(Sentence(text="Weights hurt.", statements=["C1", "W-C1"]), frame)
    assert told.startswith("W-C1 is a warrant no source states")
    assert "does not list it" in told
    said = Sentence(text="We assume that both rows are alike.", statements=["W-C1"])
    assert argued_problems(said, frame) == []
    assert argued_problems(Sentence(text="Weights hurt.", statements=["C1"]), frame) == []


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


def test_each_part_takes_its_second_look_at_once_and_none_for_what_code_refuses(monkeypatch):
    asked = []

    def batch(ctx, ask, items, shared, name, role, **k):
        asked.append((name, [i.text for i in items]))
        return {}, {}

    def judged(item, follows, claims, shared, frame):
        item.ruled = ["a rule of code"] if item.text.startswith("Ruled") else []
        ok = item.text.startswith("True") or (
            item.text.startswith("Later") and "-2-" in asked[-1][0]
        )
        item.check, item.why = ("entailed", []) if ok else ("failed", item.ruled or ["no"])

    monkeypatch.setattr(verify, "_ask_batch", batch)
    monkeypatch.setattr(verify, "judge", judged)
    judge = free.Judge.__new__(free.Judge)
    judge.ctx = SimpleNamespace(
        checkpoint=lambda: None,
        settings=SimpleNamespace(verify_batch=2, verify_model_role="review", parallel_calls=1),
    )
    judge.frame, judge.record, judge.shared = _frame(), [], {}
    judge.seen, judge.calls, judge.asked = {}, 0, 0
    section = WrittenSection(
        section_id="discussion",
        heading="d",
        paragraphs=[
            _para(1, ("True words.", []), ("Later passed.", [])),
            _para(2, ("Ruled out by code.", []), ("Never passed at all.", [])),
        ],
    )
    judge.section(section)
    assert {t: r["check"] for t, r in judge.seen.items()} == {
        "True words.": "entailed",
        "Later passed.": "entailed",
        "Ruled out by code.": "refused",
        "Never passed at all.": "refused",
    }
    seconds = [texts for name, texts in asked if "-2-" in name]
    # What code's own rules refuse gets no second look: they would refuse it again.
    assert sorted(t for texts in seconds for t in texts) == [
        "Later passed.",
        "Never passed at all.",
    ]
    assert judge.seen["Ruled out by code."] == {
        "check": "refused",
        "why": ["a rule of code"],
        "looks": 1,
        "first": "failed",
    }
    # A part goes on to its own second look before the next part is read, not after all of them.
    names = [name for name, _ in asked]
    assert names.index("free-judge-1-2-1") < names.index("free-judge-1-1-2")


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


def test_the_last_check_of_the_document_raises_no_false_alarm():
    """COIL's paper came to its sign-off with 24 repeated analyses said to be undescribed, which
    the Methods described as a group, and with its one tall table said to be out of place."""
    from logos_writing.document import whole
    from logos_writing.render import AFTER_TALL, TALL_FLOAT, supplement_latex

    frame = _frame()
    asked = "an analysis the results report that the Methods do not describe"
    md = (
        "# T\n\n## Methods\n\nThe analysis of the difference (A3) used a bootstrap. As checks, we "
        "repeated A3 in 2 ways: with new seeds (R1) and without one column (R2).\n\n"
        "## Results\n\n| Id | Comparison |\n|---|---|\n| A3 | B |\n| A3-R1 | B |\n| A3-R2 | B |\n"
        "| A3-R3 | B |\n| A6-R1 | B |\n\n## References\n"
    )
    # A way or an analysis the Methods do not name is still found.
    assert cross_checks(frame, md, "", "")[asked] == ["A3-R3", "A6-R1"]
    moved = "a table or figure that may move away from its paragraph"
    tex = f"{TALL_FLOAT}\nx\n{AFTER_TALL}\ny\n\\begin{{figure}}[t]"
    assert whole(frame, md, "", tex)[moved] == ["\\begin{figure}[t]"]
    # Every heading asks its room right before it; one with none is named, however many lines
    # that lead a table in ask theirs.
    set_ = supplement_latex(
        "## Supplementary Table S1: Runs\n\n| a |\n|---|\n| 1 |\n\nThe second group:\n\n"
        "| b |\n|---|\n| 2 |\n"
    )
    apart = "a heading that may stand apart from its table"
    assert cross_checks(frame, md, "", set_)[apart] == []
    bare = set_ + "\n\\subsection*{Supplementary Table S2: Other}"
    assert cross_checks(frame, md, "", bare)[apart] == [
        "\\subsection*{Supplementary Table S2: Other}"
    ]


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


def test_the_whole_paper_check_leaves_a_judged_free_sentence_to_its_reader(monkeypatch):
    from logos_writing.paper import READ_AS_FOUND, paper_problems

    frame = _frame()
    monkeypatch.setattr(
        Frame, "sentence_problems", lambda self, sid, s: [f"{sid}: it {READ_AS_FOUND} F-late"]
    )
    free_one = _paper(_para(1, ("Some units left early.", []), ("A second sentence.", [])))
    planned = free_one.model_copy(deep=True)
    planned.sections[0].paragraphs[0].paragraph_id = "discussion-1"
    assert not any(READ_AS_FOUND in p for p in paper_problems(free_one, frame))
    assert any(READ_AS_FOUND in p for p in paper_problems(planned, frame))


def test_a_discussion_that_compares_with_prior_studies_names_the_table_that_sets_them_beside():
    from logos_writing.gates import prior_table_problems

    def paper(text: str) -> Paper:
        para = DraftParagraph(paragraph_id="discussion-101", sentences=[Sentence(text=text)])
        sec = WrittenSection(section_id="discussion", heading="Discussion", paragraphs=[para])
        return Paper(title="T", abstract="", keywords=[], sections=[sec])

    def frame(kind: str, tables: list) -> SimpleNamespace:
        held = {"X": SimpleNamespace(type=kind, status="established")}
        return SimpleNamespace(statements=held, prior_tables=tables)

    tables = [
        {"name": "Supplementary Table S8", "holds": "Prior studies at a glance"},
        {"name": "Supplementary Table S9", "holds": "Prior studies compared with this study"},
    ]
    bare = paper("Earlier studies also gained.")
    found = prior_table_problems(bare, frame("comparison", tables))
    assert len(found) == 1 and found[0].startswith("discussion: ")
    assert "Supplementary Table S8 (prior studies at a glance)" in found[0]
    named = paper("Earlier studies also gained (Supplementary Table S8).")
    assert prior_table_problems(named, frame("comparison", tables)) == []
    assert prior_table_problems(bare, frame("finding", tables)) == []
    assert prior_table_problems(bare, frame("comparison", [])) == []


def test_a_section_written_ahead_is_taken_once_with_the_notes_and_wording_it_was_written_with():
    from logos_writing.steps.draft import ahead_taken

    said = {"C1": "supports"}
    entry = {"notes": [], "strength": said, "section": {}, "left": [], "report": {}}
    stored = {"limitations": entry}
    used: dict = {}
    assert ahead_taken(stored, "limitations", [], said, used) is entry
    # Asked to write it again, the step writes it anew: the copy written ahead is spent.
    assert ahead_taken(stored, "limitations", [], said, used) is None
    # A note given since it was written ahead, another wording of a claim, or a section not
    # written ahead, takes nothing.
    assert ahead_taken(stored, "limitations", ["say the course split"], said, {}) is None
    assert ahead_taken(stored, "limitations", [], {"C1": "suggests"}, {}) is None
    assert ahead_taken(stored, "conclusion", [], said, {}) is None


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

    rule = SimpleNamespace(null_value=0.0, direction="greater", min_effect=0.05, model_extra={})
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

    # A sentence the paragraph said before is not what the revision brought (I16): going back
    # would keep it and lose what the revision mended beside it.
    def two(first, second):
        p = paper(first).sections[0].paragraphs[0]
        p = p.model_copy(update={"sentences": [*p.sentences, Sentence(text=second)]})
        s = paper(first).sections[0].model_copy(update={"paragraphs": [p]})
        return paper(first).model_copy(update={"sections": [s]})

    sid = "discussion-101.s1"
    caveat = {"missing_caveat": [{"sentence_id": sid, "match": "C1"}]}
    new = {"new": [{"sentence_id": sid, "claim": "Fairness is not assessed."}]}
    use = "We restrict its use here to a comparison of methods."
    before = two(use, "The separate fitted model held.")
    kept = two(use, "The separately fitted model held.")
    assert lost_in_revision(caveat, kept, before) == lost_in_revision(new, kept, before) == {}
    near = two(use.replace(" here", ""), "The separately fitted model held.")
    assert lost_in_revision(new, near, before) == {}
    assert list(lost_in_revision(caveat, near, before)) == ["discussion-101"]
    other = two("Fairness holds in every group.", "The separately fitted model held.")
    assert list(lost_in_revision(new, other, before)) == ["discussion-101"]


def test_a_qualifier_that_stands_beside_or_never_stood_is_not_lost_by_the_revision():
    """Joint paper of 25 December 2026: Results 1 went back though its next sentence gave the
    assumption, and Conclusion 1 went back for one its earlier words had never given. What the
    researcher had asked for went with them, and one false sentence came back."""
    from logos_writing.paper import DraftParagraph, Paper, Sentence, WrittenSection
    from logos_writing.steps.signoff import lost_in_revision

    def paper(*texts):
        p = DraftParagraph(paragraph_id="results-1", sentences=[Sentence(text=t) for t in texts])
        s = WrittenSection(section_id="results", heading="Results", paragraphs=[p])
        return Paper(title="", abstract="", keywords=[], sections=[s])

    held = "assuming that drawings by the same writer are independent"
    first, second = "results-1.s1", "results-1.s2"
    missing = {"missing_caveat": [{"sentence_id": first, "match": "F2"}]}
    before = paper(f"The score was lower, {held}.", "It was supported.")
    after = paper("The score was lower on all rows.", f"It was supported, {held}.")
    beside = {
        **missing,
        "matched": [{"sentence_id": second, "match": "F2", "caveat_present": True}],
    }
    assert lost_in_revision(beside, after, before, {"F2": held}) == {}
    # another claim's qualifier there is not this one's
    other = {**missing, "matched": [{"sentence_id": second, "match": "F3", "caveat_present": True}]}
    assert list(lost_in_revision(other, after, before, {"F2": held})) == ["results-1"]
    # the words before the revision never held it: nothing was lost
    bare = paper("The score was lower.", "It was supported.")
    assert lost_in_revision(missing, after, bare, {"F2": held}) == {}
    # they held it, and it is gone from the paragraph: undone, as before
    gone = paper("The score was lower on all rows.", "It was supported.")
    assert list(lost_in_revision(missing, gone, before, {"F2": held})) == ["results-1"]


def test_a_claim_the_paragraph_made_inside_a_longer_sentence_is_not_new():
    """Joint paper of 25 December 2026: Results 4 went back for the count of matched images,
    which its earlier words gave at the end of a longer sentence."""
    from logos_writing.paper import DraftParagraph, Paper, Sentence, WrittenSection
    from logos_writing.steps.signoff import lost_in_revision

    def paper(*texts):
        p = DraftParagraph(paragraph_id="results-4", sentences=[Sentence(text=t) for t in texts])
        s = WrittenSection(section_id="results", heading="Results", paragraphs=[p])
        return Paper(title="", abstract="", keywords=[], sections=[s])

    before = paper(
        "The fold results may understate the error on new images because some scoring rows "
        "copied a training row; 577 sealed images matched a development image on every "
        "measurement and 5,423 did not."
    )
    after = paper(
        "In the sealed part, 577 images matched a development image on every measurement, "
        "whereas for the other 5,423 none did; the exact copies were left in the folds."
    )
    count = "577 sealed images matched a development image on every measurement and 5,423 did not."
    said = {"new": [{"sentence_id": "results-4.s1", "claim": count}]}
    assert lost_in_revision(said, after, before) == {}
    gained = {"new": [{"sentence_id": "results-4.s1", "claim": "SMOTE harms every benchmark."}]}
    assert list(lost_in_revision(gained, after, before)) == ["results-4"]


def test_the_response_letter_claims_no_change_the_final_check_undid():
    from logos_writing.steps.revision import response_letter

    def issue(name, at):
        return {
            "issue_id": name, "reviewer": "researcher", "severity": "blocking", "locator": at,
            "issue": "Say it.", "outcome": "fixed", "note": "",
        }  # fmt: skip

    log = [
        {
            "round": 1,
            "issues": [issue("r-1", "results-5"), issue("r-2", "results-1")],
            "diff": [{"sentence_id": "results-5.s9"}, {"sentence_id": "results-1.s7"}],
        }
    ]
    told = response_letter(log, undone=["results-5: the revision was undone: a new claim"])
    five, one = told.split("- **r-2**")
    assert "Response: Changed" not in five and "revision was undone: a new claim" in five
    assert "Response: Changed. In results-1.s7." in one
    assert response_letter(log).count("Response: Changed") == 2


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

    def once(ctx, frame, paper, p, problems, name, guard, judge, rulings, findings, *more):
        results = more[-1]
        seen.append((list(problems), name))
        return results.pop(0)

    results = [
        (para, ["results-106: the revision broke a rule: write “{{A5}} of {{A5.n}} …”"]),
        (fixed, []),
    ]
    monkeypatch.setattr(free, "_revised_once", lambda *a: once(*a, results))
    judge = SimpleNamespace(not_taken={})
    out, why = free.revise_paragraph(
        None, None, None, para, ["Fix the broken sentence."], "revise-3", judge=judge
    )
    assert out is fixed and why == []
    assert len(seen) == 2 and seen[1][1] == "revise-3-again"
    assert "was not taken: results-106: the revision broke a rule" in seen[1][0][-1]

    results[:] = [(para, ["first"]), (para, ["second"])]
    out, why = free.revise_paragraph(None, None, None, para, ["Fix."], "revise-3", judge=judge)
    assert out is para and why == ["second"]

    seen.clear()
    results[:] = [(fixed, [])]
    out, why = free.revise_paragraph(None, None, None, para, ["Fix."], "revise-3", judge=judge)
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
    from logos_writing.tokens import printed

    allow = frozenset({"@a2025", "@b2020", "@w2026"})
    assert allowed_by("[@a2025; @b2020; @w2026] is missing: keep it exactly as written", allow)
    assert allowed_by("[@w2026] is not in the facts: remove it", allow)
    assert not allowed_by("[@other2019] is not in the facts: remove it", allow)
    frame = _frame()
    shown = printed(frame.ledger, "A1").lstrip("+−-")
    assert "{{A1}}" in asked_marks(f"State the gain with its estimate ({shown}).", frame)
    assert asked_marks("State the gain plainly.", frame) == []
    asked = asked_marks("Give it with its 95% interval {{A1.ci}}, not in 30% of cases.", frame)
    assert "95%" in asked and "30%" not in asked


def test_a_finding_may_bring_in_a_study_the_paragraph_does_not_cite(monkeypatch):
    """Runs 7ba7d8cc and 4d857d45: asked to set the result beside the nearest study, the editor
    wrote it in and had to take its mark out, and the verifier refused it for having no source."""
    from logos_writing.free import allowed_by, asked_sources
    from logos_writing.sources import Source

    def source(key, author, year):
        said = f"{author} found poor calibration."
        return Source(citation=key, note="", status="verified", key=key, authors=[f"{author}, A."],
                      year=year, quotes=[said])  # fmt: skip

    near, far = source("near2022", "van den Berg", 2022), source("far2019", "Van Calster", 2019)
    frame = SimpleNamespace(
        statements={}, ledger={}, profile=GENERIC, sources=[near, far], labels={}
    )
    for text in ("Set it beside Van den Berg et al. (2022).", "Cite [@near2022] here."):
        assert asked_sources(text, frame) == [near]
    # another year, or a name alone, is no source of the paper's
    assert asked_sources("As van den Berg et al. (2020) and Van Calster say.", frame) == []

    para = _para(1, ("Ours was worse.", []))
    given = []

    def edited(ctx, frame, heading, paras, rules, name, allow, findings, held, refused):
        given.append((allow, held))
        return paras, ["unchanged"]

    monkeypatch.setattr(free, "edited", edited)
    monkeypatch.setattr(free, "guide_of", lambda *a: {"edit": []})
    asked = [{"found": "The nearest study is missing.", "ask": "Add [@near2022]."}]
    judge = SimpleNamespace(record=[], known=lambda ps: None)
    free._revised_once(None, frame, _paper(para), para, [], "r", None, judge, None, asked)
    allow, held = given[0]
    assert held["sources"] == {"[@near2022]": "van den Berg found poor calibration."}
    assert allowed_by("[@near2022] is not in the facts: remove it", allow)
    assert not allowed_by("[@far2019] is not in the facts: remove it", allow)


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


async def test_a_run_written_free_only_writes_no_planned_section_beside_the_free_one(tmp_path):
    """A Writing Workspace writes free with no planned fallback and one way of the Results: in a
    run with a researcher, no section a model writes free is written as planned too (a fault left
    goes to the researcher), and the Results once; an auto run, with no one to ask, still falls
    back."""
    from .support.author import Script
    from .test_engine import _create, _drive, _recommended, _start

    script = Script()
    h = await _start(
        tmp_path, script, section_writing="free", free_fallback=False,
        planned_alternatives=False,
    )  # fmt: skip
    try:
        await _drive(h, await _create(h, "light"), _recommended)
    finally:
        await h.stop()
    planned = [t["section"]["heading"] for t in script.tasks if t["kind"] == "section"]
    assert set(planned) == {"Results"}, planned
    assert not [t for t in script.tasks if t["kind"] == "section" and t.get("strategy")]


def _section(sid: str, *texts: str) -> WrittenSection:
    return WrittenSection(
        section_id=sid,
        heading=sid.title(),
        paragraphs=[_para(1, *((t, []) for t in texts), section=sid)] if texts else [],
    )


def test_a_section_is_shown_every_section_written_that_the_paper_prints_after_it():
    # The Introduction is written after the Results and the Discussion, and is held to what
    # they say: it is shown them, not only the one section that follows it.
    paper = Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[
            _section("introduction"),
            _section("related_work"),
            _section("results", "A1 was found."),
            _section("discussion", "C1 holds."),
        ],
    )
    shown = [s.section_id for s in free.written_after(paper, "introduction")]
    assert shown == ["results", "discussion"]
    assert free.written_after(paper, "discussion") == []
    assert "names the claim in words that fit this place" in free.WRITER


def test_the_writer_is_told_the_words_of_its_section_and_of_the_paper():
    frame = _frame()
    paper = Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[_section("introduction"), _section("discussion", "One two three four five.")],
    )
    told = free.length_of("introduction", paper, frame)
    assert told["paper_words"] == list(frame.profile.total_words)
    assert told["paper_words_written"] == 5
    assert told["section_words"] == list(frame.profile.section("introduction").words)
    still = told.get("sections_still_to_write", [])
    assert "Introduction" not in still and "Discussion" not in still
    assert "`length` gives the words this section usually takes" in free.WRITER


def test_a_section_is_not_held_to_the_length_of_a_paper_still_being_written():
    # C01: with the later sections unwritten the paper is short of its range, and the count
    # ("the body has 1656 words") changed with every section, so each was held to break it.
    frame = _frame()
    faults = paper_faults(frame, tree=None, define=[], skeletons=[], exhibits=[], core={})
    guard = free.Guard(faults)
    paper = _paper(_para(1, ("The models were compared on later cases.", [])))
    added = [
        _para(1, ("Logistic regression was fitted on the earlier cases.", []), section="discussion")
    ]
    assert not [f for f in guard.section(paper, "discussion", added) if "body" in f]
    _, high = frame.profile.total_words
    assert any("the body is under" in f for f in faults(paper))
    # The paper put together is still held to its range, with the count.
    from logos_writing.gates import length_problems

    assert length_problems(paper, frame)[0].startswith("the body has ")
    # A section that takes the paper past its range is held to it.
    long = [_para(1, *(("word " * 60 + ".", []) for _ in range(int(high * 1.3 / 60) + 1)))]
    assert any("the body is over" in f for f in guard.section(paper, "discussion", long))


def test_the_data_statement_leaves_to_the_authors_what_the_record_does_not_hold():
    from logos_writing.steps.signoff import data_line

    held = SimpleNamespace(name="wdbc", version="v2", license="CC BY 4.0", citation="Wolberg, 1990")
    assert data_line(held) == "wdbc (v2), CC BY 4.0, cited as Wolberg, 1990"
    bare = SimpleNamespace(name="wdbc", version=None, license=None, citation=None)
    line = data_line(bare)
    assert "None" not in line
    assert line.startswith("wdbc, [[To be completed by the authors: the licence of wdbc]]")


def test_what_the_researcher_asks_of_a_paragraph_is_carried_out_before_any_rule(monkeypatch):
    """I16 of 22 December: seven findings at sign-off reached the editor as rules of style under
    "add no fact", and the paragraphs came back word for word."""
    from logos_writing.reader_edit import Edited, EditedParagraph
    from logos_writing.steps import reader

    asked = "The training-prior shift is computed from the training share and needs no other set."
    finding = {
        "found": "The comparison stops at the direction.",
        "ask": f"Add after the first sentence: “{asked}”",
    }
    para = _para(1, ("Smith fitted a recalibration.", ["CMP1"]))
    seen: dict = {}

    def ask(ctx, name, *, system, task, check, **k):
        same = EditedParagraph(sentences=[Edited(text=para.sentences[0].text, says=[1])])
        done = EditedParagraph(sentences=[*same.sentences, Edited(text=asked, says=[1])])
        seen.update(system=system, task=task, same=check(same, False), last=check(same, True))
        seen["done"] = check(done, False)
        return done, []

    def once_refused():
        free.edited(None, frame, "Discussion", [para], [], "r", findings=[finding], refused=True)
        return seen["same"]

    monkeypatch.setattr(free, "ask", ask)
    monkeypatch.setattr(free, "glossary", lambda pkg: {"terms": {}})
    monkeypatch.setattr(free, "paragraph_truth", lambda p, frame: [])
    monkeypatch.setattr(reader, "_marks", lambda p, frame: {})
    frame = SimpleNamespace(
        profile=GENERIC,
        evidence=SimpleNamespace(pkg=None),
        ledger={},
        sources=[],
        labels=set(),
        statements={},
        allowed=SimpleNamespace(parameters=set()),
    )
    monkeypatch.setattr(free, "reads", lambda text, frame: text)

    (new,), (became,) = free.edited(None, frame, "Discussion", [para], [], "r", findings=[finding])
    assert became == "edited" and new.sentences[1].text == asked
    assert seen["task"]["findings"] == [finding]
    assert "Carry out every finding first" in seen["system"]
    assert len(seen["same"]) == 1 and "the paragraph does not say it" in seen["same"][0]
    assert seen["last"] == [] and seen["done"] == []
    assert once_refused() == []

    free.edited(None, frame, "Discussion", [para], [], "r")
    assert "findings" not in seen["task"] and "finding" not in seen["system"]


def test_a_sentence_the_revision_left_alone_does_not_cost_it_the_rest(monkeypatch):
    """I16 of 22 December: discussion-102 opened on a sentence refused at the draft, and every
    revision of the sentences after it was thrown away for it."""
    old = _para(1, ("Refused before.", ["C1"]), ("Old words.", ["C1"]))
    paper = _paper(old)
    sid = old.paragraph_id
    seen: list[tuple[str, list, dict, bool]] = []

    def revised(text):
        def edited(ctx, frame, heading, paras, rules, name, allow, findings, held, refused):
            seen.append((name, rules, held, refused))
            s = [
                old.sentences[0],
                *(old.sentences[1].model_copy(update={"text": x}) for x in text[len(seen) - 1]),
            ]
            return [old.model_copy(update={"sentences": s})], ["edited"]

        return edited

    judge = SimpleNamespace(
        record=[],
        not_taken={},
        known=lambda ps: None,
        checked=lambda ps: ps,
        section=lambda s: {
            f"{sid}.s{n}": {
                "check": "entailed" if x.text == "New words." else "refused",
                "why": ["does not follow: beyond"],
            }
            for n, x in enumerate(s.paragraphs[0].sentences, start=1)
        },
    )
    monkeypatch.setattr(free, "guide_of", lambda *a: {"edit": []})
    monkeypatch.setattr(free, "reads", lambda text, frame: text)
    frame = SimpleNamespace(
        profile=GENERIC,
        statements={"C1": SimpleNamespace(approved_text="The claim.", text="")},
        ledger={},
        sources=[],
    )
    finding = {"found": "Unclear.", "ask": "Say it anew."}

    monkeypatch.setattr(free, "edited", revised([["New words."]]))
    out, why = free.revise_paragraph(None, frame, paper, old, [], "r", judge=judge)
    assert why == [] and [s.text for s in out.sentences] == ["Refused before.", "New words."]
    assert seen[0][2] is None

    # What the researcher asks is tried twice more, told each refused sentence and its reason.
    seen.clear()
    monkeypatch.setattr(
        free, "edited", revised([["New words.", "Too much."], ["Still much."], ["New words."]])
    )
    out, why = free.revise_paragraph(
        None, frame, paper, old, [], "r", judge=judge, findings=[finding]
    )
    assert why == [] and out.sentences[1].text == "New words."
    assert [x[0] for x in seen] == ["r", "r-again", "r-again-2"]
    assert seen[0][2] == {"record": {}, "statements": {"C1": "The claim."}}
    # The words the verifier refused are not asked for again word by word.
    assert [x[3] for x in seen] == [False, True, True]
    told = seen[1][1][-1]["statement"]
    assert told.endswith("write them again word for word: “New words.”")
    assert "word for word" not in seen[2][1][-1]["statement"]
    assert "“Too much.”: does not follow: beyond" in told and "Refused before" not in told
    assert "say that part as `record` or `statements` holds it" in told


def _revising(monkeypatch, says):
    """``revise_free_section`` with a writer that answers from ``says``: (paragraph, how many
    times it was asked) to the sentence it writes. Returns what the writer was asked, with the
    first sentence each other paragraph had then."""
    from logos_writing import free
    from logos_writing.steps import common, revision

    asked: list[tuple[str, tuple[str, ...]]] = []

    def revise(ctx, frame, paper, para, asks, name, guard, judge, rulings, findings):
        seen = tuple(
            p.sentences[0].text
            for p in paper.sections[0].paragraphs
            if p.paragraph_id != para.paragraph_id
        )
        asked.append((para.paragraph_id, seen))
        n = sum(1 for pid, _ in asked if pid == para.paragraph_id)
        new = para.model_copy(update={"sentences": [Sentence(text=says[para.paragraph_id, n])]})
        why = guard(new)
        return (para, [why]) if why else (new, [])

    monkeypatch.setattr(free, "revise_paragraph", revise)
    monkeypatch.setattr(free, "Judge", lambda *a: None)
    monkeypatch.setattr(common, "record_sections", lambda *a: {})
    monkeypatch.setattr(
        revision,
        "answered",
        lambda i, *a: revision.Response(issue_id=i["comment_id"], outcome="fixed"),
    )
    monkeypatch.setattr(revision, "semantic_diff", lambda *a: [])
    return asked


#: A run that starts its calls side by side, and a frame the revision asks nothing of.
RUN = SimpleNamespace(checkpoint=lambda: None, settings=SimpleNamespace(parallel_calls=4))
BARE = SimpleNamespace(evidence=None, sources={}, profile=None)


def _said_twice(paper):
    """One fault: two paragraphs of the section that say the same sentence."""
    texts = Counter(p.sentences[0].text for p in paper.sections[0].paragraphs)
    return Counter(f"discussion: said twice: {t}" for t, n in texts.items() if n > 1)


def _issue(n: int) -> dict:
    return {"comment_id": f"i{n}", "locator": free_id("discussion", n), "issue": "Say it plainly."}


def test_the_paragraphs_of_a_free_section_are_revised_at_once_on_the_text_reviewers_read(
    monkeypatch,
):
    from logos_writing.steps.revision import revise_free_section

    one, two = free_id("discussion", 1), free_id("discussion", 2)
    asked = _revising(monkeypatch, {(one, 1): "First, plainly.", (two, 1): "Second, plainly."})
    paper = _paper(_para(1, ("First.", [])), _para(2, ("Second.", [])))
    done, given, _, left = revise_free_section(
        RUN, paper, "discussion", [_issue(1), _issue(2)], BARE, 1, _said_twice
    )
    # Each was revised once, beside the other as the reviewers read it.
    assert sorted(asked) == [(one, ("Second.",)), (two, ("First.",))]
    assert [p.sentences[0].text for p in done.sections[0].paragraphs] == [
        "First, plainly.",
        "Second, plainly.",
    ]
    assert [(r.issue_id, r.outcome) for r in given] == [("i1", "fixed"), ("i2", "fixed")]
    assert left == []


def test_a_paragraph_that_clashes_with_another_s_revision_is_revised_again_beside_it(monkeypatch):
    from logos_writing.steps.revision import revise_free_section

    one, two = free_id("discussion", 1), free_id("discussion", 2)
    asked = _revising(
        monkeypatch,
        {(one, 1): "The same line.", (two, 1): "The same line.", (two, 2): "Another line."},
    )
    paper = _paper(_para(1, ("First.", [])), _para(2, ("Second.", [])))
    done, given, _, left = revise_free_section(
        RUN, paper, "discussion", [_issue(1), _issue(2)], BARE, 1, _said_twice
    )
    # The second is asked again with the first's revision in place, and only the second.
    assert asked[-1] == (two, ("The same line.",)) and len(asked) == 3
    assert not _said_twice(done)
    assert done.sections[0].paragraphs[1].sentences[0].text == "Another line."
    assert [r.outcome for r in given] == ["fixed", "fixed"] and left == []


def test_a_paragraph_that_still_clashes_stays_as_it_was_and_its_issue_is_left(monkeypatch):
    from logos_writing.steps.revision import revise_free_section

    one, two = free_id("discussion", 1), free_id("discussion", 2)
    same = "The same line."
    _revising(monkeypatch, {(one, 1): same, (two, 1): same, (two, 2): same})
    paper = _paper(_para(1, ("First.", [])), _para(2, ("Second.", [])))
    done, given, _, left = revise_free_section(
        RUN, paper, "discussion", [_issue(1), _issue(2)], BARE, 1, _said_twice
    )
    assert [p.sentences[0].text for p in done.sections[0].paragraphs] == [same, "Second."]
    assert [r.outcome for r in given] == ["fixed", "not_fixed"]
    assert len(left) == 1


def test_a_revised_part_changes_that_part_of_the_paper_only():
    from logos_writing.steps.revision import with_part

    paper = _paper(_para(1, ("First.", [])))
    paper.sections.append(
        WrittenSection(section_id="limitations", heading="Limitations", paragraphs=[])
    )
    other = paper.model_copy(deep=True, update={"title": "New", "abstract": "New."})
    other.sections[0].paragraphs[0].sentences[0].text = "Changed."
    section = with_part(paper, other, "discussion")
    assert (section.title, section.sections[0].paragraphs[0].sentences[0].text) == ("", "Changed.")
    front = with_part(paper, other, "front")
    assert (front.title, front.abstract) == ("New", "New.")
    assert front.sections[0].paragraphs[0].sentences[0].text == "First."


def _rewriting(monkeypatch, para, answers: list[list[Sentence]], refused: set[str]):
    """``revise_paragraph`` on an editor that gives ``answers`` in turn and a judge that refuses
    the sentences ``refused``: the names of the calls made, and the judge."""
    calls: list[str] = []

    def edited(ctx, frame, heading, paras, rules, name, *more):
        calls.append(name)
        given = answers[min(len(calls), len(answers)) - 1]
        return [para.model_copy(update={"sentences": given})], ["edited"]

    judge = SimpleNamespace(
        record=[],
        not_taken={},
        known=lambda ps: None,
        checked=lambda ps: ps,
        section=lambda s: {
            f"{p.paragraph_id}.s{n}": {
                "check": "refused" if x.text in refused else "entailed",
                "why": ["does not follow"],
            }
            for p in s.paragraphs
            for n, x in enumerate(p.sentences, start=1)
        },
    )
    monkeypatch.setattr(free, "edited", edited)
    monkeypatch.setattr(free, "guide_of", lambda *a: {"edit": []})
    monkeypatch.setattr(free, "reads", lambda text, frame: text)
    return calls, judge


def test_a_revision_keeps_what_was_asked_and_puts_back_a_refused_sentence_nobody_asked_about(
    monkeypatch,
):
    """COIL run fef1934e, related_work-104: asked to mend its second sentence, the editor also
    touched its first; that one was refused, and the mended sentence was lost three times."""
    para = _para(
        1, ("Benchmarks and theory give complementary views.", []), ("It says it again.", ["C1"])
    )
    pid = para.paragraph_id
    one, two = para.sentences
    touched = one.model_copy(update={"text": "Benchmarks and theory give complementary insights."})
    mended = two.model_copy(update={"text": "Only what is new."})
    frame = SimpleNamespace(statements={}, ledger={}, profile=GENERIC, sources=[])
    calls, judge = _rewriting(monkeypatch, para, [[touched, mended]], {touched.text})
    asked = [f"{pid}.s2 (restates): “It says it again.”: said before."]
    out, why = free.revise_paragraph(None, frame, _paper(para), para, asked, "r", judge=judge)
    assert why == [] and calls == ["r"]
    assert [s.text for s in out.sentences] == [one.text, "Only what is new."]

    # A refused sentence that was asked about, or that took over what another carried, is not.
    for refused, answer in (
        (mended.text, [one, mended]),
        (touched.text, [touched.model_copy(update={"statements": ["C1"]}), mended]),
    ):
        _, judge = _rewriting(monkeypatch, para, [answer], {refused})
        out, why = free.revise_paragraph(None, frame, _paper(para), para, asked, "r", judge=judge)
        assert out is para and "a sentence was refused" in why[0]


def test_what_was_asked_of_the_same_words_and_refused_is_not_asked_again(monkeypatch):
    """COIL run fef1934e, related_work-105: nine rewrites in four rounds for one finding on the
    same words, each refused as the one before."""
    para = _para(1, ("One.", []), ("It says it again.", []))
    pid = para.paragraph_id
    mended = para.sentences[1].model_copy(update={"text": "Beyond the record."})
    frame = SimpleNamespace(statements={}, ledger={}, profile=GENERIC, sources=[])
    calls, judge = _rewriting(monkeypatch, para, [[para.sentences[0], mended]], {mended.text})

    def ask(problems, name, p=para, **more):
        return free.revise_paragraph(None, frame, _paper(p), p, problems, name, judge=judge, **more)

    _, why = ask([f"{pid}.s2 (restates): “It says it again.”: said before."], "whole-1")
    assert calls == ["whole-1", "whole-1-again"] and "was refused" in why[0]
    # Another reading that finds the same sentence repeated asks the same thing.
    assert ask([f"{pid}.s2: “It says it again.”: it says again what x.s1 said"], "twice-1") == (
        para,
        why,
    )
    assert len(calls) == 2
    # Something else asked of it, other words, or the researcher's own finding is asked.
    ask([f"{pid}.s2: name the measure"], "final-1")
    changed = para.model_copy(update={"sentences": para.sentences[1:]})
    ask([f"{pid}.s2 (restates): “It says it again.”: said before."], "whole-2", p=changed)
    assert "final-1" in calls and "whole-2" in calls
    n = len(calls)
    ask(
        [f"{pid}.s2 (restates): “It says it again.”: said before."],
        "sign",
        findings=[{"found": "Unclear.", "ask": "Say it once."}],
    )
    assert len(calls) > n


def test_a_result_nothing_refused_stays_in_the_abstract():
    """COIL run fef1934e: 99.6% left the abstract for a clause on the mechanism beside it."""
    said = "The constant removed {{P1-5|pct}} of the excess, without establishing its mechanism."
    clause = {
        said: {"why": ["no verbatim support in S:C2 for: It does not establish its mechanism."]}
    }
    assert free.unrefused_values(clause) == ["P1-5"]
    whole = {said: {"why": [f"does not follow: {said}"]}}
    assert free.unrefused_values(whole) == []
    named = {said: {"why": ["{{P1-5}} is no share of the excess"]}}
    assert free.unrefused_values(named) == []


def _answer(*paragraphs: tuple[str, ...]):
    from logos_writing.free import FreeSection, Para, Said

    return FreeSection(
        paragraphs=[Para(steps=["s"], sentences=[Said(text=t) for t in p]) for p in paragraphs]
    )


def _texts(out) -> list[list[str]]:
    return [[s.text for s in p.sentences] for p in out.paragraphs]


def test_an_answer_writes_out_only_the_paragraphs_it_changes():
    """COIL run c8ae194c: the Discussion was written again whole fourteen times, mostly for one
    sentence of it."""
    from logos_writing.free import FreeSection, fill_kept, numbered

    before = _answer(("One.", "Two."), ("Three.",), ("Four.",))
    assert [p["number"] for p in numbered(before)["paragraphs"]] == [1, 2, 3]
    out = FreeSection.model_validate(
        {
            "paragraphs": [
                {"keep": 1},
                {"steps": ["t"], "sentences": [{"text": "New."}]},
                # The checks call it "discussion-103".
                {"keep": 103},
            ]
        }
    )
    assert fill_kept(out, before) == []
    assert _texts(out) == [["One.", "Two."], ["New."], ["Four."]]
    assert [p.steps for p in out.paragraphs] == [["s"], ["t"], ["s"]]
    # What the next answer mends stays its own: the answer that went back is not changed.
    out.paragraphs[0].sentences[0].text = "Other."
    assert _texts(before)[0] == ["One.", "Two."]
    # Whole once filled: read again as logged, with nothing left to fill.
    again = FreeSection.model_validate(out.model_dump(mode="json"))
    assert fill_kept(again, None) == [] and _texts(again) == _texts(out)


def test_a_paragraph_that_cannot_be_kept_is_told_and_one_written_out_counts():
    from pydantic import ValidationError

    from logos_writing.free import FreeSection, Para, fill_kept

    before = _answer(("One.",), ("Two.",))
    out = FreeSection.model_validate(
        {
            "paragraphs": [
                {"keep": 2, "sentences": [{"text": "Two, said better."}]},
                {"keep": 1},
                {"keep": 1},
                {"keep": 7},
            ]
        }
    )
    (told,) = fill_kept(out, before)
    assert told.startswith("no paragraph 7 to keep: the answer before this one has 2")
    assert _texts(out) == [["Two, said better."], ["One."]] and out.paragraphs[0].steps == ["s"]
    # A first answer has nothing to keep, and an answer of nothing is none.
    with pytest.raises(ValueError, match="no paragraph 1 to keep"):
        fill_kept(FreeSection.model_validate({"paragraphs": [{"keep": 1}]}), None)
    for empty in ({}, {"steps": ["s"]}, {"sentences": [{"text": "x"}]}):
        with pytest.raises(ValidationError):
            Para.model_validate(empty)


def test_code_writes_the_sentence_that_sends_the_reader_to_a_supplementary_table():
    """The writer was asked to name Supplementary Table S8 by one rule and refused by two others
    in every wording (COIL run c8ae194c, nine answers of the Discussion)."""
    from logos_writing.free import FreeSection, Para, Said, point_to_tables

    frame = _frame()
    frame.cards = True
    frame.statements["CMP1"] = Statement(
        statement_id="CMP1", type="comparison", status="supported", text="It compares."
    )
    frame.prior_tables = [
        {"name": "Supplementary Table S8", "holds": "Prior studies at a glance"},
        {"name": "Supplementary Table S9", "holds": "Prior studies compared with this study"},
    ]
    out = FreeSection(
        paragraphs=[
            Para(steps=["s"], sentences=[Said(text="The gain was {{A1}}.", statements=["F1"])]),
            Para(steps=["s"], sentences=[Said(text="Others found less.", statements=["CMP1"])]),
            Para(steps=["s"], sentences=[Said(text="Use it.", statements=["IMP1"])]),
        ]
    )
    paper = _paper(_para(1, ("x.", [])))
    (text,) = point_to_tables(out, "discussion", paper, frame)
    assert text == "Supplementary Table S8 sets prior studies beside this one."
    # After the last comparison, once.
    assert [p.sentences[-1].text for p in out.paragraphs][1] == text
    assert point_to_tables(out, "discussion", paper, frame) == []
    # No rule of a sentence refuses it.
    assert free.sentence_truth("discussion-102.s2", text, [], frame) == []
    frame.aside = [{"statement_id": TIME_SPLIT}]
    limits = FreeSection(paragraphs=[Para(steps=["s"], sentences=[Said(text="One site.")])] * 1)
    (text,) = point_to_tables(limits, "limitations", _paper(section="limitations"), frame)
    assert (
        text.startswith("Supplementary Table S7 lists")
        and limits.paragraphs[-1].sentences[-1].text == text
    )
    assert free.sentence_truth("limitations-101.s2", text, [], frame) == []
    assert point_to_tables(limits, "limitations", _paper(section="limitations"), frame) == []


def test_a_count_s_number_alone_is_printed_where_the_sentence_names_the_things_counted():
    """One rule advised “{{n|int}} sealed customers” and another refused it."""
    from logos_writing.evidence import Entry
    from logos_writing.tokens import noun_after_count_problems, token_problems

    ledger = {"n": Entry(key="n", value=2947, kind="count", source="x", label="n", noun="rows")}
    (told,) = noun_after_count_problems("on {{n}} sealed customers", ledger)
    assert "{{n|int}} sealed customers" in told
    for fine in ("on {{n|int}} sealed customers", "on {{n|int}} customers"):
        assert token_problems(fine, ledger, {}, []) == []
    # Alone it names nothing, and nothing says what it counts.
    for bare in ("The test set held {{n|int}}.", "it held {{n|int}} and was sealed"):
        assert any("prints with its noun" in p for p in token_problems(bare, ledger, {}, []))


def test_the_numbers_of_the_record_s_own_words_are_said_with_them():
    """COIL run c8ae194c: “repeated without 72 columns” is what a value is, in the record's
    words, and “attributes 1–43” a limitation's: both were refused as typed results."""
    from dataclasses import replace

    frame = _frame()
    frame.evidence.ledger["A1"] = replace(
        frame.evidence.ledger["A1"], label="A1, the main analysis repeated without 72 columns"
    )
    text = "Without the 72 columns the difference was {{A1}}."
    typed = "typed numbers"
    assert not any(typed in p for p in frame.text_problems("x", text))
    # Said of nothing the sentence prints or carries, the number is still a typed one.
    assert any(typed in p for p in frame.text_problems("x", "It dropped 72 columns."))
    frame.statements[TIME_SPLIT].text = "The file does not say that attributes 1–43 are areas."
    told = "Attributes 1–43 may be areas."
    assert any(typed in p for p in frame.text_problems("x", told))
    assert not any(typed in p for p in frame.text_problems("x", told, statements=[TIME_SPLIT]))


def test_a_source_that_counts_in_words_is_stated_in_words():
    """“in all four algorithms” was refused in six answers though the source says “for all four
    algorithms” (COIL run c8ae194c)."""
    from logos_writing.paper import figures_of

    assert figures_of(["for all four algorithms, in all 50 splits"]) == {"4", "50"}


def test_the_abstract_names_the_data_set_and_is_told_how_much_to_cut():
    from logos_writing.free import abstract_problems
    from logos_writing.paper import abstract_id_problems

    frame = _frame()
    name = frame.evidence.pkg.provenance.data[0].name
    frame.evidence.pkg.provenance.data[0].name = "CDCL 2000 records"
    try:
        found = abstract_id_problems("We used the CDCL 2000 records and the XQZ score.", frame)
    finally:
        frame.evidence.pkg.provenance.data[0].name = name
    assert [p.split("”")[0] for p in found] == ["abstract: “XQZ"]
    low, high = frame.profile.abstract_words
    long = ["Word " * (high + 9) + "ends."]
    (told,) = [p for p in abstract_problems(long, frame) if " words; write " in p]
    assert f"write {low}-{high}: cut about {high + 10 - (low + high) // 2}" in told


def test_every_abstract_is_held_to_the_length_and_key_term_its_scorecard_fails_it_on():
    """COIL run 600e28b6: an abstract of 254 words was offered with no hard rule failing and the
    editor returned the paper for it, and the free abstract lost for a key term its writer was
    never told to open on."""
    from logos_writing.free import abstract_problems
    from logos_writing.paper import Front, abstract_side_problems, front_problems
    from logos_writing.steps.draft import front_card

    frame = _frame()
    frame.key_terms = ["early warning"]
    low, high = frame.profile.abstract_words

    def card(text):
        front = Front(title="Early warning", abstract=text, keywords=["a", "b", "c"])
        return {r.rule: r for r in front_card(front, frame, []).rows if not r.passed}, front

    long, fits = "Word " * (high + 3) + "ends.", "Word " * (high - 9) + "ends."
    failed, front = card(long)
    assert failed["abstract-length"].kind == "H"
    # The planned abstract's writer is told how much to cut, as the free one's is.
    assert any(
        f"cut about {high + 4 - (low + high) // 2}" in p for p in front_problems(front, frame)
    )
    assert "abstract-length" not in card(fits)[0]
    # The rule on the first sentence is told to whoever writes it.
    asks = "the first sentence carries at least one key term"
    assert any(asks in p for p in abstract_problems([fits], frame))
    assert not any(asks in p for p in abstract_problems(["Early warning " + fits], frame))
    # A change of one sentence is refused only when it takes the abstract out of its range.
    assert abstract_side_problems(fits, frame) == []
    assert abstract_side_problems(long, frame) == abstract_side_problems(long + " More.", frame)
    assert "over" in abstract_side_problems(long, frame)[0]


def test_a_plan_points_at_the_exhibit_that_shows_its_values():
    """COIL run c8ae194c: the plan of the Results was written again whole for three pointers the
    record settles."""
    from logos_writing.paper import ParagraphContract, SectionContracts, SentencePlan
    from logos_writing.steps.contracts import mend_pointers

    shown = {"tab:main": {"A1", "A1.ci"}, "tab:models": {"M1"}, "Supplementary Table S2": {"G1"}}
    plan = SectionContracts(
        paragraphs=[
            ParagraphContract(
                paragraph_id="results-1",
                job="x",
                moves=["m1"],
                sentences=[
                    SentencePlan(role="evidence", keys=["A1", "tab:models"]),
                    SentencePlan(role="evidence", keys=["G1", "tab:main"]),
                    SentencePlan(role="evidence", keys=["M1", "tab:models"]),
                    SentencePlan(role="topic", keys=["tab:main"]),
                ],
            )
        ]
    )
    mend_pointers(plan, shown)
    assert [s.keys for s in plan.paragraphs[0].sentences] == [
        ["A1", "tab:main"],
        # Only a supplementary table shows it, which the writer names in words.
        ["G1"],
        ["M1", "tab:models"],
        ["tab:main"],
    ]


def test_a_section_is_given_no_mark_it_may_not_print():
    """COIL run 52a0fa62: the Introduction's writer was given the main point with four marks and
    told it might print them; the check refused all four in three answers running."""
    from logos_writing.free import REPORTED_ELSEWHERE, named_here, without_values

    frame = _frame()
    said = "Recall rose by {{A1}} ({{A1.ci}}); H1 was {{H1.verdict}} ({{tab:main}})."
    told = without_values(said, "introduction", {"A1"}, frame)
    assert told.count(REPORTED_ELSEWHERE) == 2 and "{{tab:main}}" in told
    # A section that prints some results is given their marks, and not those of the others.
    assert without_values(said, "discussion", {"A1"}, frame) == said
    assert "{{A1}}" not in without_values(said, "discussion", {"A3"}, frame)
    # One held to no list prints any.
    assert without_values(said, "results", None, frame) == said
    (given,) = named_here(
        [{"statement_id": "F1", "text": said, "approved_text": ""}], "introduction", None, frame
    )
    assert given["text"] == said and given["approved_text"] == ""


def test_the_editors_answer_is_mended_like_the_writers():
    from logos_writing.free import EditedParagraph, mend_edit

    frame = _frame()
    out = EditedParagraph.model_validate(
        {"sentences": [{"text": "Kemper and Vorhoff predict dropout [@kemper2020].", "says": [1]}]}
    )
    mend_edit(out, frame)
    assert out.sentences[0].text == "Kemper and Vorhoff (2020) predict dropout [@kemper2020]."


def test_a_claim_matched_to_several_statements_in_one_answer_is_one_claim_for_each():
    """COIL run 7: "H1;H2;H3" as one id sent the reading back, 54 seconds."""
    from logos_writing.steps.readback import ReadClaim, each_match

    frame = _frame()

    def matched(match: str) -> list[str]:
        claim = ReadClaim(
            sentence_id="results-1.s1", claim="c", strength="show", scope="same", match=match
        )
        return [c.match for c in each_match(claim, frame)]

    assert matched("F1; GAP1") == ["F1", "GAP1"] == matched("F1;GAP1;F1")
    assert matched("F1") == ["F1"] and matched("new") == ["new"]
    # One of them unknown: the reader is told, as before.
    assert matched("F1; F9") == ["F1; F9"]
