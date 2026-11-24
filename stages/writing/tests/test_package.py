import json

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import build_evidence
from logos_writing.exhibits import figure_caption, tables
from logos_writing.package import overlap, reporting, supplement
from logos_writing.paper import DraftParagraph, Paper, Sentence, WrittenSection
from logos_writing.sources import Source

from .support.data import erp_bytes, erp_with
from .test_desk import _frame, _paper

PKG = ExperimentResultPackage.model_validate_json(erp_bytes())
EVIDENCE = build_evidence(PKG)


def test_the_main_gain_is_said_in_students_found_with_its_range():
    ledger = EVIDENCE.ledger
    assert (ledger["A1.cases"].value, ledger["A1.cases.lo"].value, ledger["A1.cases.hi"].value) == (
        32,
        26,
        37,
    )
    assert ledger["A1.cases"].formula == "A1 × split-1.test_dropouts"
    assert ledger["A1.cases"].inputs == ("A1", "split-1.test_dropouts")


def test_the_spread_across_splits_is_the_lowest_and_highest_run():
    runs = [
        o.value
        for o in PKG.results.observations
        if o.metric_id == "recall_at_20"
        and o.run_id
        in {
            r.run_id
            for r in PKG.execution.runs
            if next(j for j in PKG.design.jobs if j.job_id == r.job_id).treatment_id == "GB-ES1"
        }
    ]
    assert EVIDENCE.ledger["spread-GB-ES1.min"].value == min(runs)
    assert EVIDENCE.ledger["spread-GB-ES1.max"].value == max(runs)


def test_the_reader_needs_beside_the_result_are_obligations_of_the_results():
    ids = {o.obligation_id: o for o in EVIDENCE.obligations}
    assert {"practical-A1", "base-rate", "spread-GB-ES1", "calibration-brier"} <= set(ids)
    assert ids["base-rate"].requires == [["UCI-697.dropout_rate"]]
    assert all(ids[k].section == "results" for k in ("practical-A1", "base-rate"))


def _spec(**fields):
    return ExperimentResultPackage.model_validate_json(erp_with(**fields)).protocol.specification


def _methods(*methods):
    doc = json.loads(erp_bytes())
    doc["protocol"]["specification"]["classification"]["methods"] = list(methods)
    return doc["protocol"]["specification"]["classification"]


def test_the_checklists_follow_the_design_and_the_claim_the_record_states():
    # A predictive claim made by evaluating machine-learning models: REFORMS and TRIPOD+AI.
    assert reporting.standards_for(_spec()) == ("REFORMS", "TRIPOD+AI")
    # The same models read for a description: REFORMS alone, never TRIPOD+AI.
    assert reporting.standards_for(_spec(claim_kind="descriptive")) == ("REFORMS",)
    # An observational study of an association, with no model evaluated: STROBE, never REFORMS.
    observed = _spec(claim_kind="explanatory", classification=_methods("observational_evaluation"))
    assert reporting.standards_for(observed) == ("STROBE",)
    # An observational study that predicts: TRIPOD+AI, not STROBE.
    predicted = _spec(classification=_methods("observational_evaluation"))
    assert reporting.standards_for(predicted) == ("TRIPOD+AI",)
    assert len(reporting.REFORMS) == 32 and len({i.item_id for i in reporting.TRIPOD_AI}) == 52


def test_a_checklist_this_stage_does_not_itemise_is_the_authors_and_never_met():
    observed = erp_with(
        claim_kind="explanatory", classification=_methods("observational_evaluation")
    )
    rows = reporting.checklist(_paper(), _frame(observed), [])
    (whole,) = rows
    assert (whole.item.standard, whole.state, whole.record) == ("STROBE", "placeholder", False)
    assert reporting.faults(rows) == []
    assert reporting.authors_items(rows) == ["STROBE all: Every item of STROBE"]
    assert "not stated here" in reporting.markdown(rows)


def test_every_item_ends_in_one_of_four_states_with_where_it_stands():
    rows = reporting.checklist(_paper(), _frame(), [])
    assert {r.state for r in rows} <= {"reported", "placeholder", "not_applicable", "missing"}
    tuned = next(r for r in rows if r.item.standard == "REFORMS" and r.item.item_id == "5e")
    assert tuned.state in ("reported", "missing")
    evaluation = next(r for r in rows if r.item.item_id == "12f")
    assert evaluation.state == "not_applicable"
    silent = reporting.checklist(_paper(), _frame(erp_with(tuning=None)), [])
    tuning = next(r for r in silent if r.item.standard == "REFORMS" and r.item.item_id == "5e")
    assert not tuning.record  # the record does not say: the authors', never the paper's fault
    assert all("not reported" in f for f in reporting.faults(rows))
    assert "| 5e |" in reporting.markdown(rows)


def test_the_supplementary_tables_match_the_record():
    text = supplement.supplementary(EVIDENCE)
    for key in supplement.TABLES:
        assert f"## Supplementary Table {key}" in text
    first = PKG.results.observations[0]
    assert f"| {first.run_id} |" in text and f"{first.value:.4f}" in text
    small = [d for d in PKG.results.descriptives if d.analysis_id and d.n is not None and d.n < 30]
    if small:
        assert "small group" in text
    assert PKG.provenance.data[0].sha256 in text


def test_the_model_card_and_datasheet_hold_the_record_and_leave_the_rest_to_the_authors():
    card = supplement.model_card(EVIDENCE, ["A ranking supports a decision by people."], [])
    for heading in (
        "Model details",
        "Intended use",
        "Factors",
        "Metrics",
        "Evaluation data",
        "Training data",
        "Quantitative analyses",
        "Ethical considerations",
        "Caveats and recommendations",
    ):
        assert f"## {heading}" in card
    assert "GB-ES1" in card and "[[To be completed by the authors:" in card
    sheet = supplement.datasheet(EVIDENCE)
    for heading in (
        "Motivation",
        "Composition",
        "Collection process",
        "Uses",
        "Distribution",
        "Maintenance",
    ):
        assert f"### {heading}" in sheet


def test_captions_read_apart_from_the_text():
    main = tables(EVIDENCE)["tab:main"]
    assert "target minus control" in main.caption and "is better" in main.caption
    assert "Abbreviations: LR-E" in main.caption
    models = tables(EVIDENCE)["tab:models"]
    assert [r[0] for r in models.rows][:2] == ["LR-E", "GB-E"]  # baselines first
    caption = figure_caption(PKG.figures[0], PKG)
    assert caption.startswith(PKG.figures[0].title.rstrip("."))


def _model_paper(text: str) -> Paper:
    return Paper(
        title="t",
        abstract="a",
        keywords=["k"],
        sections=[
            WrittenSection(
                section_id="discussion",
                heading="Discussion",
                paragraphs=[
                    DraftParagraph(paragraph_id="discussion-1", sentences=[Sentence(text=text)])
                ],
            )
        ],
    )


SOURCE = Source(
    key="kemper2020",
    citation="Kemper et al. (2020)",
    note="",
    status="verified",
    title="Predicting student dropout",
    authors=["Kemper, L."],
    abstract="We show that grades in the first semester strongly predict which students leave "
    "the university before their second year of study.",
)


def test_a_sentence_that_copies_eight_words_of_a_source_is_caught():
    copied = _model_paper(
        "Our results agree: grades in the first semester strongly predict which students leave."
    )
    found = overlap.overlaps(copied, [SOURCE], [])
    assert overlap.copied(found) and "kemper2020" in overlap.copied(found)[0]


def test_shared_terms_are_not_copying():
    own = _model_paper("First semester grades help predict dropout at this polytechnic.")
    assert overlap.copied(overlap.overlaps(own, [SOURCE], ["first semester"])) == []


def test_code_sentences_are_not_held_against_the_sources():
    paper = _model_paper("grades in the first semester strongly predict which students leave")
    paper.sections[0].paragraphs[0].sentences[0].origin = "code"
    assert overlap.overlaps(paper, [SOURCE], []) == []


def test_the_derived_values_are_in_the_ledger_json():
    as_json = EVIDENCE.ledger["A1.cases"].as_json()
    assert as_json["formula"] and as_json["inputs"] == ["A1", "split-1.test_dropouts"]
    json.dumps(as_json)


# ---------- letters and formats ----------
def test_the_cover_letter_commits_nothing_for_the_authors():
    from logos_writing.package import letters

    text = letters.cover_letter(
        _paper(), "The first-semester record adds to early warning.", "original research"
    )
    assert "The first-semester record adds to early warning." in text
    for promise in ("original", "competing interests", "suggested reviewers", "prior or related"):
        assert any(
            promise in line and "[[To be completed by the authors:" in line
            for line in text.splitlines()
        )


def test_the_changes_between_versions_are_listed_sentence_by_sentence():
    from logos_writing.package import letters

    before = _paper()
    after = Paper.model_validate_json(before.model_dump_json().replace("a large gain", "a gain"))
    text = letters.changes_since(before, after, {"discussion-1.s1": "evidence-1"})
    assert "1 changed, 0 added, 0 removed" in text and "for evidence-1" in text
    assert "This is the first version." in letters.changes_since(None, after, {})


def test_the_blind_version_names_no_one_and_links_nowhere():
    from logos_writing.package import formats
    from logos_writing.render import AUTHOR_BLOCK, blind_version, review_version

    paper = _paper().model_copy(
        update={
            "back_matter": [
                WrittenSection(
                    section_id="code_availability",
                    heading="Code",
                    paragraphs=[
                        DraftParagraph(
                            paragraph_id="code-1",
                            sentences=[Sentence(text="The code is at https://github.com/x/y.")],
                        )
                    ],
                ),
                WrittenSection(
                    section_id="declarations",
                    heading="Declarations",
                    paragraphs=[
                        DraftParagraph(
                            paragraph_id="decl-1", sentences=[Sentence(text="Funding: none.")]
                        )
                    ],
                ),
            ]
        }
    )
    blind = formats.anonymized(paper)
    assert [s.section_id for s in blind.back_matter] == ["code_availability"]
    assert formats.REMOVED in blind.back_matter[0].paragraphs[0].text
    tex = f"\\title{{x}}\n{AUTHOR_BLOCK}\n\\begin{{document}}"
    assert AUTHOR_BLOCK not in blind_version(tex)
    assert "\\linenumbers" in review_version(tex) and "\\doublespacing" in review_version(tex)


def test_the_word_file_is_built_by_pandoc_or_its_absence_is_said():
    from logos_writing.package import formats

    doc, why = formats.docx("# Title\n\n| a | b |\n|---|---|\n| 1 | 2 |\n", {})
    assert (doc is not None and doc[:2] == b"PK") or why == "pandoc is not installed on this engine"


def test_a_paper_needs_as_many_signatures_as_the_settings_ask():
    from logos_writing.gates import Signature, evaluate
    from logos_writing.paper import typed_numbers

    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    common = dict(
        exhibits=[],
        sources=[],
        cards=True,
        placeholders=[],
        blockers=[],
        core={},
        verifier=None,
        signature=Signature("approve", "user"),
    )
    one = next(
        g for g in evaluate(_paper(), frame, **common, approvers=(1, 2)) if g.gate == "signature"
    )
    assert one.status == "failed" and "signed by 1 of the 2" in one.problems[0]
    two = next(
        g for g in evaluate(_paper(), frame, **common, approvers=(2, 2)) if g.gate == "signature"
    )
    assert two.status == "passed"


async def test_the_submission_package_holds_every_file_a_journal_asks_for(tmp_path):
    import io
    import zipfile

    from .test_engine import _create, _published, _start

    h = await _start(tmp_path, anonymize=True)
    try:
        files = await _published(h, await _create(h, "auto"))
        names = set(zipfile.ZipFile(io.BytesIO(files["SubmissionPackage.zip"][1])).namelist())
        assert {
            "paper.md",
            "paper.tex",
            "references.bib",
            "source.zip",
            "Supplementary.md",
            "ModelCard.md",
            "Datasheet.md",
            "ReportingChecklist.md",
            "CoverLetter.md",
            "SubmissionChecklist.md",
            "ChangesSinceLastVersion.md",
            "OpenIssues.md",
            "DeskLetter.md",
            "anonymized.md",
            "title_page.md",
            "LaySummary.md",
        } <= names
        bundle = zipfile.ZipFile(io.BytesIO(files["SubmissionPackage.zip"][1]))
        lay = bundle.read("LaySummary.md").decode()
        summary = lay.split("\n\n")[1]  # after the title, which is the paper's own
        assert "readers outside the field" in lay and not any(ch.isdigit() for ch in summary)
    finally:
        await h.stop()


def test_a_journal_s_interval_label_and_heading_case_are_printed():
    from logos_writing.steps.common import title_case

    frame = _frame()
    frame.interval_label = "CI"
    assert frame.polish("the 95% interval of A1") == "the 95% CI of A1"
    frame.interval_label = "interval"
    assert frame.polish("the 95% interval of A1") == "the 95% interval of A1"
    assert title_case("Data and methods of the study") == "Data and Methods of the Study"


def test_the_record_s_own_words_for_its_tuning_and_runtime_are_never_typed_results():
    from logos_writing.paper import typed_numbers
    from logos_writing.tokens import typed_number_problems

    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    allowed = typed_numbers(evidence)
    said = [
        "Grid search with five-fold cross-validation on the training part of each split.",
        "The design uses five stratified train/test splits.",
        "The computation ran in Python 3.13 on one laptop CPU.",
    ]
    assert all(typed_number_problems(s, evidence.ledger, allowed) == [] for s in said)
    typed = typed_number_problems("Recall rose by 0.11 in seven splits.", evidence.ledger, allowed)
    assert typed == ["0.11", "seven"]


def test_the_protocol_s_own_constants_and_counts_are_never_typed_results():
    from logos_writing.paper import typed_numbers
    from logos_writing.tokens import typed_number_problems

    evidence = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes()))
    allowed = typed_numbers(evidence)
    said = [
        "Claims concern entrants to 17 undergraduate degrees at one Portuguese polytechnic.",
        "The data are UCI record 697, downloaded 27 Oct 2026, under CC BY 4.0.",
        "The logistic-regression grid varies C over 0.1, 1 and 10.",
        "Evaluation uses five stratified 80/20 train/test splits.",
        "H1 asks for a gain of at least 0.05.",
        "The plan makes three confirmatory paired comparisons with 95% percentile intervals.",
        "Five-fold cross-validation selects the hyperparameters.",
        "The three columns with undocumented dates enter only the sensitivity analysis.",
        "Each model has five runs; 20 planned and completed runs in all.",
        "The study used seeds 1 through 5, on Python 3.13 with 11 recorded packages.",
        "The planned intervals are 95% percentile bootstrap intervals.",
        "Semester-two inputs are excluded, as are inputs known at the end of semester two.",
    ]
    assert {s: typed_number_problems(s, evidence.ledger, allowed) for s in said} == {
        s: [] for s in said
    }
    for result, typed in (
        ("GB-ES1 led in four of the five splits.", ["four"]),
        ("Three of the 17 courses fell.", ["Three"]),
        ("The gain was 0.071 for 885 students.", ["0.071", "885"]),
    ):
        assert typed_number_problems(result, evidence.ledger, allowed) == typed
