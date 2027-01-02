"""The argued paragraphs edited for their reader: an edit is kept only when the paragraph carries
what it carried."""

import json

import pytest
from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_engine.testing import EngineHarness

from logos_writing.engine import build_spec
from logos_writing.paper import DraftParagraph, Sentence
from logos_writing.reader_edit import (
    Edited,
    EditedOnFinding,
    EditedParagraph,
    ParagraphOnFindings,
    edited_paragraph,
    form_problems,
    not_carried_out,
    said_by_one,
    same,
)

from .support.author import AuthorFactory, Script
from .support.data import FakeSources, case_dict, erp_bytes
from .test_engine import _published

PARAGRAPH = DraftParagraph(
    paragraph_id="discussion-1",
    sentences=[
        Sentence(
            text="The results suggest that the added inputs help.", role="topic", statements=["C1"]
        ),
        Sentence(
            text="B had a lower error than A, a difference of {{A1}} (95% interval {{A1.ci}}).",
            role="evidence",
            statements=["F1"],
            origin="code",
        ),
        Sentence(
            text="Smith et al. (2019) reported the same direction in 12 wards [@smith2019].",
            role="comparison",
            statements=["CMP1"],
        ),
        Sentence(
            text="The comparison rests on one site.", role="qualification", statements=["LIM-1"]
        ),
    ],
)
FIXED = {2}


def _edit(*items: tuple[str, list[int]]) -> EditedParagraph:
    return EditedParagraph(sentences=[Edited(text=t, says=n) for t, n in items])


def _as_written() -> list[tuple[str, list[int]]]:
    return [(s.text, [n]) for n, s in enumerate(PARAGRAPH.sentences, start=1)]


def test_a_paragraph_given_back_as_it_is_breaks_nothing_and_is_the_same_paragraph():
    out = _edit(*_as_written())
    assert form_problems(PARAGRAPH, FIXED, out) == []
    assert same(PARAGRAPH, edited_paragraph(PARAGRAPH, out))


def test_a_claim_said_by_one_sentence_is_said_by_one_after_the_edit():
    """An edit that parts the sentence of the main point gave it to both halves, and the paper
    then "says the main point again": a finding of the researcher's was lost for it."""
    parted = _edit(
        ("The wards differ in size.", [1]),
        ("The results suggest that the added inputs help in every ward.", [1]),
        *[(s.text, [n]) for n, s in enumerate(PARAGRAPH.sentences[1:], start=2)],
    )
    after = edited_paragraph(PARAGRAPH, parted)
    assert [("C1" in s.statements) for s in after.sentences[:2]] == [True, True]
    claims = {"C1": "The added inputs help in the wards studied."}
    told = said_by_one(PARAGRAPH, after, claims)
    assert [s.statements for s in told.sentences[:2]] == [[], ["C1"]]
    # what the other sentences carry stays theirs, and no word is changed
    assert told.sentences[2:] == after.sentences[2:]
    assert told.text == after.text
    # a claim two sentences stated before the edit, or no claim, is left as it is
    twice = PARAGRAPH.model_copy(
        update={"sentences": [*PARAGRAPH.sentences, PARAGRAPH.sentences[0]]}
    )
    assert said_by_one(twice, after, claims) == after
    assert said_by_one(PARAGRAPH, after, {}) == after


def test_two_sentences_joined_carry_the_statements_of_both_and_are_read_again():
    items = _as_written()
    joined = (
        "In 12 wards, Smith et al. (2019) reported the same direction [@smith2019], though the "
        "comparison rests on one site.",
        [3, 4],
    )
    out = _edit(items[0], items[1], joined)
    assert form_problems(PARAGRAPH, FIXED, out) == []
    edit = edited_paragraph(PARAGRAPH, out)
    assert [s.statements for s in edit.sentences] == [["C1"], ["F1"], ["CMP1", "LIM-1"]]
    # The sentences given back as they were are those sentences still, code's among them.
    assert edit.sentences[0] is PARAGRAPH.sentences[0]
    assert edit.sentences[1].origin == "code"
    # The joined one is the first's by role, a model's, and not yet read by the verifier.
    assert (edit.sentences[2].role, edit.sentences[2].origin, edit.sentences[2].check) == (
        "comparison",
        "model",
        "pending",
    )


@pytest.mark.parametrize(
    ("items", "told"),
    [
        # A sentence said by none of the editor's.
        (lambda w: w[:3], "sentence 4 is said by none of yours"),
        # Code's sentence reworded.
        (
            lambda w: [w[0], ("B beat A by {{A1}} (95% interval {{A1.ci}}).", [2]), w[2], w[3]],
            "sentence 2 is fixed",
        ),
        # A citation lost.
        (
            lambda w: [
                w[0],
                w[1],
                ("Smith et al. (2019) reported the same direction in 12 wards.", [3]),
                w[3],
            ],
            "[@smith2019] is missing",
        ),
        # A number typed that the paragraph did not hold.
        (
            lambda w: [w[0], w[1], w[2], ("The comparison rests on one site of 3.", [4])],
            "“3” is not in the facts",
        ),
        # A number of the paragraph changed.
        (
            lambda w: [
                w[0],
                w[1],
                ("Smith et al. (2019) reported the same direction in 21 wards [@smith2019].", [3]),
                w[3],
            ],
            "“12” of the facts is missing",
        ),
        # A sentence that names a sentence the paragraph does not have.
        (lambda w: [*w[:3], (w[3][0], [5])], "says names sentence 5"),
    ],
)
def test_an_edit_that_loses_adds_or_changes_what_the_paragraph_holds_is_told_why(items, told):
    problems = form_problems(PARAGRAPH, FIXED, _edit(*items(_as_written())))
    assert any(told in p for p in problems), problems


def test_a_cited_sentence_is_not_split_from_its_sources():
    """COIL's Introduction: the editor split "…; simulation studies found … [@a; @b]" and the
    sentence on the simulation studies stood with no source."""
    paragraph = DraftParagraph(
        paragraph_id="introduction-1",
        sentences=[
            Sentence(
                text="One study rarely saw it assessed; simulation studies found the beta map "
                "best [@smith2019; @lee2020].",
                role="evidence",
                statements=["BG1"],
            )
        ],
    )
    parted = [
        ("One study rarely saw it assessed [@smith2019; @lee2020].", [1]),
        ("Simulation studies found the beta map best.", [1]),
    ]
    problems = form_problems(paragraph, set(), _edit(*parted))
    assert len(problems) == 1 and "“Simulation studies found the beta map …”" in problems[0]
    # a sentence added for a finding goes with the cited one and rests on a statement of its own
    added = ParagraphOnFindings(
        sentences=[
            EditedOnFinding(text=paragraph.sentences[0].text, says=[1]),
            EditedOnFinding(text="Our study fits no map.", says=[1], rests_on=["Q1"]),
        ]
    )
    assert form_problems(paragraph, set(), added) == []


def test_a_mark_printed_more_often_than_before_is_refused():
    items = _as_written()
    again = (items[3][0] + " The difference was {{A1}}.", [4])
    problems = form_problems(PARAGRAPH, FIXED, _edit(items[0], items[1], items[2], again))
    assert any("{{A1}} appears 2 times and appeared 1" in p for p in problems), problems


async def _run(tmp_path, script: Script, **settings) -> tuple[dict, list[dict]]:
    spec = build_spec(tmp_path / "runs", fetch_factory=lambda ctx: FakeSources())
    h = EngineHarness(
        spec,
        tmp_path / "runs",
        client_factory=AuthorFactory(script),
        settings={"stop_after": "draft", **settings},
    )
    await h.start()
    try:
        ref = h.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp_bytes(), "erp-1")
        run_id = await h.create(
            "auto", inputs={"artifacts": [ref], "params": {"case": case_dict()}}
        )
        files = await _published(h, run_id)
    finally:
        await h.stop()
    read = [json.loads(p.read_text()) for p in (tmp_path / "runs").rglob("WholeRead.json")]
    return files, (read[-1].get("reader_edit") or [] if read else [])


@pytest.mark.slow
async def test_every_argued_paragraph_is_edited_once_and_an_edit_that_holds_is_printed(tmp_path):
    files, record = await _run(tmp_path, Script(reader_edit="reworded"))
    assert record, "the editor read the paragraphs"
    done = {r["paragraph_id"]: r["done"] for r in record}
    # Data and Methods are the record's sentences: no editor says them again.
    assert not any(pid.startswith(("data-", "methods-")) for pid in done)
    assert "edited" in done.values()
    draft = files["Draft_1.md"][1].decode()
    edited = [r for r in record if r["done"] == "edited"]
    assert all(any(t.startswith("As the section shows, ") for t in r["now"]) for r in edited)
    assert "As the section shows, " in draft
    # What an edit is not taken for is recorded, and the paragraph stays as written.
    for r in record:
        if r["done"] == "kept":
            assert r["why"]


@pytest.mark.slow
async def test_an_edit_that_types_a_number_or_leaves_a_sentence_out_is_not_printed(tmp_path):
    files, record = await _run(tmp_path, Script(reader_edit="leaves_out"))
    assert record and "edited" not in {r["done"] for r in record}
    assert all(r["why"] for r in record if r["done"] == "kept")
    assert "As the section shows, " not in files["Draft_1.md"][1].decode()


@pytest.mark.slow
async def test_with_the_edit_switched_off_no_editor_is_asked(tmp_path):
    script = Script(reader_edit="reworded")
    spec = build_spec(tmp_path / "runs", fetch_factory=lambda ctx: FakeSources())
    h = EngineHarness(
        spec,
        tmp_path / "runs",
        client_factory=AuthorFactory(script),
        settings={"stop_after": "draft", "reader_edit": False},
    )
    await h.start()
    try:
        ref = h.platform.add_input(PLATFORM_EXPERIMENT_RESULT, erp_bytes(), "erp-1")
        run_id = await h.create(
            "auto", inputs={"artifacts": [ref], "params": {"case": case_dict()}}
        )
        files = await _published(h, run_id)
    finally:
        await h.stop()
    assert not [c for c in script.calls if "reader_edit" in c]
    assert "As the section shows, " not in files["Draft_1.md"][1].decode()


def test_a_wording_the_researcher_gives_is_looked_for_in_the_revised_text():
    before = "The profile check is told here. The rerun gave the same result."
    ask = (
        "Replace “The profile check is told here.” by “In a later check, {{E5-14}} of the "
        "{{E2-1}} sealed rows matched a development row on all predictors.” Drop “the rerun”, "
        "and mend “The profile check … result”."
    )
    # The sentence to replace stands in the text, one is a term, one is cut short: none is given.
    assert len(not_carried_out(ask, before, before)) == 1
    unmarked = "In a later check, some sealed rows matched a development row on all predictors."
    (told,) = not_carried_out(ask, before, unmarked)
    assert "{{E2-1}}, {{E5-14}} not printed" in told or "{{E5-14}}, {{E2-1}} not printed" in told
    joined = (
        "However, in a later check {{E5-14}} of the {{E2-1}} sealed rows matched a development "
        "row on all of the predictors, and the rerun gave the same result."
    )
    assert not_carried_out(ask, before, joined) == []
    assert not_carried_out("Say it more plainly.", before, before) == []


def test_a_sentence_added_for_a_finding_carries_the_statement_it_says():
    """I16's Conclusion: the sentence on why the loss arose was read only against the statements
    of the sentence beside it, never against the claim it said."""
    kept = [EditedOnFinding(text=t, says=n) for t, n in _as_written()]
    added = EditedOnFinding(text="A shift removed most of it.", says=[4], rests_on=["C2"])
    out = ParagraphOnFindings(sentences=[*kept, added])
    edit = edited_paragraph(PARAGRAPH, out)
    assert edit.sentences[-1].statements == ["LIM-1", "C2"]
    assert edit.sentences[:-1] == PARAGRAPH.sentences
