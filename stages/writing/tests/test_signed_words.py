"""A paper sent back at sign-off is revised from the words the researcher read there, and what the
final check then undoes goes back to those words, not to the ones before the review (the joint
paper of 26 December 2026)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from logos_writing.feedback import Feedback
from logos_writing.paper import DraftParagraph, Paper, Sentence, WrittenSection
from logos_writing.steps.common import PAPER_JSON
from logos_writing.steps.revision import SIGNED, as_signed
from logos_writing.steps.signoff import lost_in_revision, paper_before


def _paper(*texts: str, title: str = "T") -> Paper:
    p = DraftParagraph(paragraph_id="results-7", sentences=[Sentence(text=t) for t in texts])
    s = WrittenSection(section_id="results", heading="Results", paragraphs=[p])
    return Paper(title=title, abstract="", keywords=[], sections=[s])


def _ctx(files: dict[str, Paper]) -> SimpleNamespace:
    return SimpleNamespace(
        run_id="run-1",
        exists=lambda step, name: name == PAPER_JSON and step in files,
        read_json=lambda step, name: files[step].model_dump(mode="json"),
    )


def test_a_revision_starts_from_the_words_read_at_sign_off():
    own, read = _paper("The gap was 0.251.", title="Old"), _paper("The share was 0.985.")
    ctx = _ctx({"signoff": read})
    started = as_signed(ctx, own.model_copy(update={"byline": "kept"}))
    assert started.sections == read.sections and started.title == "T"
    assert started.byline == "kept"
    # the first revision, before any sign-off, works on the paper it was given
    assert as_signed(_ctx({}), own) == own


def test_the_final_check_goes_back_to_what_the_researcher_read(tmp_path: Path):
    feedback = Feedback(tmp_path)
    received = _paper("It fell with SMOTE.")
    read = _paper("Average precision fell with SMOTE in every data set.")
    ctx = _ctx({"readback": received, "signoff": read})
    # no pass of the researcher yet: the words the review received
    assert paper_before(ctx, feedback) == received
    last = {"paper": read.model_dump(mode="json"), "round": 4}
    feedback.save(ctx, "last", last)
    assert paper_before(ctx, feedback) == received
    feedback.save(ctx, "last", {**last, SIGNED: read.model_dump(mode="json")})
    before = paper_before(ctx, feedback)
    assert before == read
    # a paragraph the pass left as it was is not judged again, whatever the new reading finds
    claim = "Average precision fell in every data set."
    delta = {"new": [{"sentence_id": "results-7.s1", "claim": claim}]}
    assert lost_in_revision(delta, read, before) == {}
    assert paper_before(_ctx({}), Feedback(tmp_path / "other")) is None
