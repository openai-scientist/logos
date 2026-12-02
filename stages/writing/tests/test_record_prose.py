"""Data and Methods in prose: what code keeps of a model's paragraph, and what the run prints
when a paragraph does not carry the sentences it was written from."""

import json

import pytest
from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_contract.artifacts import ExperimentResultPackage
from logos_engine.testing import EngineHarness

from logos_writing.engine import build_spec
from logos_writing.evidence import build_evidence
from logos_writing.journal import PROFILES
from logos_writing.record_prose import carried_problems, fixed_words
from logos_writing.settings import WritingSettings
from logos_writing.steps.common import RECORD_PROSE, headings, record_facts, record_sections
from logos_writing.verbalize import code_sections

from .support.author import AuthorFactory, Script
from .support.data import FakeSources, case_dict, erp_bytes
from .test_engine import _published

FACTS = [
    "To test H1, A1 estimated the mean gain of GB-ES1 over GB-E, using a paired bootstrap over "
    "test students, 10,000 resamples within each split, with a 95% percentile interval.",
    "To test H4, A3 estimated the mean gain of GB-E over LR-E, using a paired bootstrap over "
    "test students, 10,000 resamples within each split, with a 95% percentile interval.",
    "The paired bootstrap was used as published [@efron1994].",
    "The file holds {{UCI-697.rows}}, and the second metric is the area under the curve (AUC).",
    "The split followed the rule the protocol states: “One stratified split per seed”.",
    "The supplementary material gives the plan as it was locked (Supplementary Table S4).",
]
#: The same facts as an author says them: the shared method said once, the order changed.
PROSE = [
    "Two planned analyses were estimated on the file of {{UCI-697.rows}}: A1 tested H1 by the "
    "mean gain of GB-ES1 over GB-E, and A3 tested H4 by the mean gain of GB-E over LR-E.",
    "Each used a paired bootstrap over test students [@efron1994], with 10,000 resamples within "
    "each split and a 95% percentile interval.",
    "The area under the curve (AUC) is the second metric.",
    "Splits followed the protocol's rule, “One stratified split per seed”, and the plan as it "
    "was locked is given in Supplementary Table S4.",
]


def test_facts_said_in_other_words_with_the_shared_part_said_once_are_carried():
    assert carried_problems(FACTS, FACTS) == []
    assert carried_problems(FACTS, PROSE) == []


@pytest.mark.parametrize(
    ("change", "told"),
    [
        # a mark dropped; a mark the facts do not hold
        (("{{UCI-697.rows}}", "4,424 rows"), "{{UCI-697.rows}} is missing"),
        (("the second metric", "{{UCI-697.columns}} the second metric"), "is not in the facts"),
        # a citation dropped
        ((" [@efron1994]", ""), "[@efron1994] is missing"),
        # a number written another way, which is one number missing and one added
        (("10,000", "10000"), "“10,000” of the facts is missing"),
        (("10,000", "10000"), "“10000” is not in the facts"),
        # a number the facts do not hold, a name of them changed, one of them dropped
        (("Each used", "Each of the 2 used"), "“2” is not in the facts"),
        (("GB-ES1", "GB-ES1U"), "“GB-ES1U” is not in the facts"),
        ((" and A3 tested H4 by the mean gain of GB-E over LR-E", ""), "“A3” of the facts"),
        # the record's words quoted otherwise
        (("One stratified split per seed", "One split per seed"), "is not the record's words"),
        # an abbreviation left without its long form
        (("The area under the curve (AUC)", "AUC"), "AUC is no longer defined"),
        # a table no longer named
        (("Supplementary Table S4", "the supplement, S4"), "“Supplementary Table S4” is missing"),
    ],
)
def test_each_thing_prose_may_not_change_is_caught_when_it_is_changed(change, told):
    old, new = change
    prose = [s.replace(old, new) for s in PROSE]
    assert prose != PROSE
    assert any(told in p for p in carried_problems(FACTS, prose)), carried_problems(FACTS, prose)


def test_a_quotation_said_in_the_author_s_own_words_without_quotation_marks_is_carried():
    prose = [
        s.replace("“One stratified split per seed”", "one stratified split per seed") for s in PROSE
    ]
    assert carried_problems(FACTS, prose) == []


def test_an_empty_paragraph_or_an_empty_sentence_is_no_paragraph():
    assert carried_problems(FACTS, [])
    assert carried_problems(FACTS, [*PROSE, " "])


def test_the_fixed_words_are_numbers_identifiers_and_names_of_code_as_written():
    text = (
        "H1's gain (GB-ES1, 2008/09–2018/19) used LogisticRegression (L2) on 3,630 rows at "
        "10:50 UTC; C ∈ {0.1, 1, 10}; code SHA-256 1d369d7a50ee…; see {{runs.completed}} "
        "[@kapoor2023] `python run_all.py 5`."
    )
    assert fixed_words(text) == {
        "H1", "GB-ES1", "2008/09", "2018/19", "LogisticRegression", "L2", "3,630", "10:50",
        "UTC", "0.1", "1", "10", "SHA-256", "1d369d7a50ee",
    }  # fmt: skip


class _Kept:
    """A run whose outline kept ``paragraphs`` in prose."""

    def __init__(self, paragraphs: dict):
        self.paragraphs = paragraphs

    def exists(self, step: str, name: str) -> bool:
        return (step, name) == ("outline", RECORD_PROSE)

    def read_json(self, step: str, name: str) -> dict:
        return {"paragraphs": self.paragraphs}


def test_prose_stands_only_while_code_still_writes_the_sentences_it_was_written_from():
    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    profile = PROFILES[WritingSettings().journal_profile]
    fixed = code_sections(evidence, [], headings(profile))
    first, second = fixed["data"].paragraphs[:2]
    facts = [x.text for x in first.sentences]
    prose = ["Said as an author says it."]
    kept = _Kept({first.paragraph_id: {"facts": facts, "sentences": prose, "kept": "prose"}})
    shown = record_sections(kept, evidence, [], profile)
    assert [x.text for x in shown["data"].paragraphs[0].sentences] == prose
    assert {x.origin for x in shown["data"].paragraphs[0].sentences} == {"code"}
    assert shown["data"].paragraphs[0].move == first.move
    assert shown["data"].paragraphs[1] == second and shown["methods"] == fixed["methods"]
    # Every check reads the paragraph against the sentences code wrote for it.
    assert record_facts(kept, evidence, [], profile) == {first.paragraph_id: first.text}
    # The record changed since: code writes other sentences now, and they are what is printed.
    stale = _Kept({first.paragraph_id: {"facts": facts[:-1], "sentences": prose, "kept": "prose"}})
    assert record_sections(stale, evidence, [], profile) == fixed
    assert record_facts(stale, evidence, [], profile) == {}
    # A paragraph that kept code's sentences holds no prose.
    code = _Kept({first.paragraph_id: {"facts": facts, "sentences": [], "kept": "code"}})
    assert record_sections(code, evidence, [], profile) == fixed


async def _run(tmp_path, script: Script, **settings) -> tuple[dict, dict, Script]:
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
    kept = [json.loads(p.read_text()) for p in (tmp_path / "runs").rglob("record_prose.json")]
    return files, (kept[-1]["paragraphs"] if kept else {}), script


def _prose_calls(script: Script) -> list[str]:
    return [c for c in script.calls if "record_prose" in c]


@pytest.mark.slow
async def test_the_paper_prints_each_paragraph_in_the_prose_that_carries_its_facts(tmp_path):
    files, kept, script = await _run(tmp_path, Script(prose="reworded"))
    assert kept and {r["kept"] for r in kept.values()} == {"prose"}
    assert set(kept) >= {"data-1", "methods-1", "methods-6"}
    draft = files["Draft_1.md"][1].decode()
    data = draft.split("## Data\n", 1)[1].split("\n## ", 1)[0]
    # The paragraph opens as the author worded it, and code's own opening is not printed.
    assert data.lstrip().startswith("As the record states, we used")
    assert "\n\nWe used" not in data
    # One writing and one reading for each paragraph: nothing was sent back.
    assert len(_prose_calls(script)) == 2 * len(kept)
    # The sentences stay the record's: code-written for every later step, checked by none again.
    papers = [json.loads(p.read_text()) for p in (tmp_path / "runs").rglob("paper.json")]
    record = [
        x
        for section in papers[-1]["sections"]
        if section["section_id"] in ("data", "methods")
        for paragraph in section["paragraphs"]
        for x in paragraph["sentences"]
    ]
    assert record and {x["origin"] for x in record} == {"code"}
    assert {x["check"] for x in record} <= {"code", "pending"}


@pytest.mark.slow
async def test_a_paragraph_that_types_a_number_keeps_the_sentences_code_writes(tmp_path):
    files, kept, script = await _run(tmp_path, Script(prose="types"))
    assert kept and {r["kept"] for r in kept.values()} == {"code"}
    assert all("“7” is not in the facts" in " ".join(r["why"]) for r in kept.values())
    draft = files["Draft_1.md"][1].decode()
    assert "repeated 7 times" not in draft
    assert draft.split("## Data\n", 1)[1].lstrip().startswith("We used")
    # No reader is asked about a paragraph code did not keep.
    assert not [c for c in _prose_calls(script) if c.endswith("record_prose_read")]


@pytest.mark.slow
async def test_what_the_reader_finds_goes_back_once_and_a_paragraph_mended_is_kept(tmp_path):
    files, kept, script = await _run(tmp_path, Script(prose="drops"))
    assert kept and {r["kept"] for r in kept.values()} == {"prose"}
    # A dropped fact that held a name or a value is caught by code, in the same conversation;
    # one that held neither is caught by the reader, and the paragraph is written once more.
    told = [t for t in script.tasks if t["kind"] == "record_prose" and "reader_found" in t]
    assert 1 <= len(told) < len(kept)
    assert all("is left out" in t["reader_found"][0] for t in told)
    assert len(_prose_calls(script)) > 2 * len(kept)


@pytest.mark.slow
async def test_a_paragraph_the_reader_still_faults_keeps_the_sentences_code_writes(tmp_path):
    files, kept, script = await _run(tmp_path, Script(prose="reworded", prose_reader_objects=True))
    assert kept and {r["kept"] for r in kept.values()} == {"code"}
    assert "As the record states" not in files["Draft_1.md"][1].decode()
    # Written twice and read twice, never a third time.
    assert len(_prose_calls(script)) == 4 * len(kept)


@pytest.mark.slow
async def test_with_the_setting_off_no_model_is_asked_and_code_s_sentences_are_printed(tmp_path):
    files, kept, script = await _run(tmp_path, Script(prose="reworded"), record_prose=False)
    assert kept == {} and not _prose_calls(script)
    assert "As the record states" not in files["Draft_1.md"][1].decode()


def test_prose_that_types_again_the_noun_a_count_mark_prints_keeps_codes_sentences(monkeypatch):
    # A reviewer read "2,904 records records were used for training": the mark prints its noun.
    from types import SimpleNamespace

    from logos_contract.artifacts import ExperimentResultPackage

    from logos_writing.evidence import build_evidence
    from logos_writing.exhibits import shown
    from logos_writing.journal import PROFILES
    from logos_writing.paper import DraftParagraph, Frame, Sentence, typed_numbers
    from logos_writing.steps import record

    from .support.data import erp_bytes

    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    frame = Frame(
        evidence=evidence,
        profile=PROFILES["generic"],
        sources=[],
        labels=set(),
        allowed=typed_numbers(evidence),
        shown=shown(evidence),
    )
    key, entry = next((k, e) for k, e in frame.ledger.items() if e.kind == "count" and e.noun)
    fact = f"The analysis used {{{{{key}}}}}."
    doubled = f"The analysis used {{{{{key}}}}} {entry.noun}."
    answers = iter([doubled])

    def ask(ctx, name, *, role, system, task, schema, check):
        out = schema(sentences=[next(answers)])
        return out, check(out, True)

    monkeypatch.setattr(record, "ask", ask)
    paragraph = DraftParagraph(
        paragraph_id="methods-1", sentences=[Sentence(text=fact, role="method", origin="code")]
    )
    got = record._in_prose(SimpleNamespace(), frame, "Methods", paragraph, [], [])
    assert got["kept"] == "code" and got["sentences"] == []
    assert any("already prints its noun" in why for why in got["why"])
