import json

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing import desk as d
from logos_writing.argument import Statement
from logos_writing.evidence import build_evidence
from logos_writing.gates import GateResult
from logos_writing.journal import GENERIC, SubmissionRequirement
from logos_writing.paper import DraftParagraph, Frame, Paper, Sentence, WrittenSection

from .support.data import erp_bytes, erp_silent_bytes, erp_with

LEAK = [{"step": "standardization of the numeric columns", "fitted_on": "the full dataset"}]


def _pkg(erp: bytes | None = None) -> ExperimentResultPackage:
    return ExperimentResultPackage.model_validate_json(erp or erp_bytes())


def _frame(erp: bytes | None = None, *, cards: bool = True, profile=GENERIC) -> Frame:
    evidence = build_evidence(_pkg(erp))
    statements = {
        "F1": Statement(statement_id="F1", type="finding", status="supported", keys=["A1"]),
        "C1": Statement(
            statement_id="C1",
            type="conclusion",
            status="supported",
            approved_text="The first-semester record improves early warning.",
        ),
    }
    return Frame(evidence, profile, [], set(), set(), statements, cards=cards)


def _para(pid: str, *sentences: tuple[str, str, list[str]]) -> DraftParagraph:
    return DraftParagraph(
        paragraph_id=pid,
        sentences=[Sentence(text=t, origin=o, statements=s) for t, o, s in sentences],
    )


def _paper() -> Paper:
    sec = lambda sid, *ps: WrittenSection(section_id=sid, heading=sid.title(), paragraphs=list(ps))  # noqa: E731
    return Paper(
        title="Early warning of student dropout from first-semester records",
        abstract="We compared models of dropout.",
        keywords=["dropout", "early warning", "records"],
        sections=[
            sec(
                "introduction",
                _para(
                    "introduction-1",
                    (
                        "We asked whether a student's first-semester record "
                        "adds to enrolment data.",
                        "model",
                        [],
                    ),
                ),
            ),
            sec(
                "methods",
                _para(
                    "methods-1",
                    ("Features were standardized on the training part of each split.", "code", []),
                    ("The dropout count was {{ceiling.n}}.", "code", []),
                ),
                _para("methods-2", ("The test set held {{split-1.n_test}} students.", "code", [])),
            ),
            sec(
                "results",
                _para(
                    "results-1",
                    ("Hyperparameters were chosen on the test folds.", "model", []),
                    ("The first-semester record improves early warning.", "model", ["C1"]),
                ),
            ),
            sec(
                "discussion",
                _para("discussion-1", ("The gain was a large gain.", "model", ["F1"])),
            ),
        ],
    )


def _read(paper: Paper | None = None, aims: str | None = None) -> d.Reading:
    return d.reading(paper or _paper(), str, aims)


def _reason(**kw) -> d.DeskReason:
    base = {"criterion": "readability", "severity": "note", "issue": "an issue"}
    return d.DeskReason.model_validate({**base, **kw})


def _ev(locator: str, quote: str) -> dict:
    return {"locator": locator, "quote": quote}


# ---------- the kinds of a reason ----------
def test_the_kind_of_a_reason_comes_from_its_criterion_or_gate():
    assert d.reason_type("form") == "technical"
    assert d.reason_type("answers_question") == "editorial"
    assert d.reason_type("soundness") == d.reason_type("record_mismatch") == "scientific"
    assert d.reason_type("responsible_use") == "integrity"
    assert d.reason_type("scope") == "journal"
    assert d.reason_type("form", "citations") == d.reason_type("form", "source_overlap")
    assert d.reason_type("form", "citations") == "integrity"
    assert d.reason_type("form", "values") == "technical"


# ---------- the validator ----------
def _decision(*reasons: d.DeskReason, decision: str = "send") -> d.DeskDecision:
    return d.DeskDecision(decision=decision, summary="s", reasons=list(reasons))


def test_return_needs_a_fatal_reason_and_send_has_none():
    read = _read()
    assert "return needs at least one fatal reason" in d.desk_problems(
        _decision(decision="return"), read, GENERIC
    )
    fatal = _reason(
        severity="fatal",
        problem_kind="unclear",
        fix_at="draft",
        evidence=[_ev("discussion-1", "The gain was a large gain.")],
    )
    assert any(
        "send must have no fatal" in p for p in d.desk_problems(_decision(fatal), read, GENERIC)
    )


def test_soundness_and_scope_never_return_a_paper_and_code_alone_raises_a_record_mismatch():
    read = _read()
    ev = [_ev("results-1", "Hyperparameters were chosen on the test folds.")]
    problems = d.desk_problems(
        _decision(
            _reason(
                criterion="soundness",
                severity="fatal",
                problem_kind="incorrect",
                topic="selection_on_test",
                fix_at="draft",
                evidence=ev,
            ),
            _reason(
                criterion="record_mismatch",
                severity="fatal",
                problem_kind="incorrect",
                fix_at="draft",
                evidence=ev,
            ),
            _reason(criterion="scope", severity="flag", problem_kind="incorrect", evidence=ev),
            _reason(criterion="readability", severity="flag", problem_kind="unclear", evidence=ev),
            _reason(criterion="soundness", severity="flag", problem_kind="incorrect", evidence=ev),
            decision="return",
        ),
        read,
        GENERIC,
    )
    assert any("soundness is never fatal" in p for p in problems)
    assert any("record_mismatch is code's to raise" in p for p in problems)
    assert any("no aims and scope are given" in p for p in problems)
    assert any("only soundness and scope flag" in p for p in problems)
    assert any("name the topic" in p for p in problems)


def test_the_kind_of_problem_must_fit_its_evidence():
    read = _read()
    problems = d.desk_problems(
        _decision(
            _reason(problem_kind="missing", evidence=[_ev("results-1", "on the test folds")]),
            _reason(problem_kind="incorrect", evidence=[_ev("results-1", "absent")]),
            _reason(problem_kind="inconsistent", evidence=[_ev("discussion-1", "a large gain")]),
        ),
        read,
        GENERIC,
    )
    assert any("needs a place marked" in p for p in problems)
    assert any("quote what is there" in p for p in problems)
    assert any("quotes from two different places" in p for p in problems)


def test_a_quote_must_stand_word_for_word_at_its_place():
    read = _read()
    good = _reason(
        problem_kind="unclear",
        evidence=[_ev("discussion-1", "a large\n gain"), _ev("introduction-1", "a student’s")],
    )
    bad = _reason(problem_kind="unclear", evidence=[_ev("discussion-1", "a huge gain")])
    lost = _reason(problem_kind="unclear", evidence=[_ev("discussion-9", "a large gain")])
    assert d.desk_problems(_decision(good), read, GENERIC) == []
    assert any("not at discussion-1" in p for p in d.desk_problems(_decision(bad), read, GENERIC))
    # after the one send back, code weighs a bad quote by the kind of the reason
    assert d.desk_problems(_decision(bad), read, GENERIC, quotes=False) == []
    assert any("unknown place" in p for p in d.desk_problems(_decision(lost), read, GENERIC))


def test_every_editor_requirement_of_the_journal_is_answered():
    profile = GENERIC.model_copy(
        update={
            "submission_requirements": [
                SubmissionRequirement(
                    req_id="R1",
                    text="A structured abstract",
                    check="editor",
                    fixable_by_writing=True,
                )
            ]
        }
    )
    problems = d.desk_problems(_decision(), _read(), profile)
    assert problems == ["answer the journal requirement R1"]


# ---------- the reasons, as code checks them ----------
def test_a_made_up_editorial_reason_is_only_a_note():
    frame = _frame()
    r = _reason(
        criterion="title_abstract",
        severity="fatal",
        problem_kind="incorrect",
        fix_at="draft",
        evidence=[_ev("title", "Deep learning for dropout")],
    )
    c = d.check_reason(r, _read(), frame, frame.evidence.pkg)
    assert (c.severity, c.downgraded, c.evidence_status) == (
        "note",
        "unverified-quote",
        "unverified",
    )
    assert not c.fatal


def test_an_integrity_concern_with_a_bad_quote_is_kept_unverified_never_silenced():
    frame = _frame()
    r = _reason(
        criterion="responsible_use",
        severity="fatal",
        problem_kind="incorrect",
        fix_at="draft",
        evidence=[_ev("discussion-1", "guide scholarship decisions")],
    )
    c = d.check_reason(r, _read(), frame, frame.evidence.pkg)
    assert c.severity == "fatal" and c.evidence_status == "unverified" and not c.fatal


def test_a_design_concern_with_a_bad_quote_is_still_held_against_the_record():
    frame = _frame(erp_with(preprocessing=LEAK))
    r = _reason(
        criterion="soundness",
        severity="flag",
        problem_kind="incorrect",
        topic="fit_on_test",
        evidence=[_ev("methods-1", "fitted on everything")],
    )
    c = d.check_reason(r, _read(), frame, frame.evidence.pkg)
    assert c.severity == "flag" and c.erp_check == "design_flawed"
    assert c.evidence_status == "verified" and c.evidence == []


def test_without_the_literature_cards_a_call_for_prior_studies_is_a_note():
    frame = _frame(cards=False)
    r = _reason(
        criterion="completeness_judgement",
        severity="fatal",
        problem_kind="missing",
        fix_at="contracts",
        issue="No comparison with prior studies is made",
        evidence=[_ev("discussion", "absent")],
    )
    c = d.check_reason(r, _read(), frame, frame.evidence.pkg)
    assert (c.severity, c.downgraded) == ("note", "cards-missing")


def test_a_confidence_changes_nothing():
    frame = _frame()
    base = dict(
        criterion="readability",
        severity="fatal",
        problem_kind="unclear",
        fix_at="draft",
        evidence=[_ev("discussion-1", "a large gain")],
    )
    a = d.check_reason(_reason(**base), _read(), frame, frame.evidence.pkg)
    b = d.check_reason(_reason(**base, confidence="low"), _read(), frame, frame.evidence.pkg)
    assert (a.severity, a.evidence_status, a.fix_at) == (b.severity, b.evidence_status, b.fix_at)


def test_without_aims_and_scope_the_scope_is_not_checked():
    frame = _frame()
    r = _reason(
        criterion="scope",
        severity="flag",
        problem_kind="incorrect",
        evidence=[_ev("introduction-1", "We asked")],
    )
    c = d.check_reason(r, _read(), frame, frame.evidence.pkg)
    assert (c.severity, c.evidence_status) == ("not_checked", "not_assessable")


# ---------- the record ----------
def _essential(erp: bytes, path: str) -> d.Essential:
    return next(e for e in d.essentials(_pkg(erp)) if e.path == path)


TUNING, FITTED = "protocol.specification.tuning", "protocol.specification.preprocessing"


def test_a_complete_record_lacks_nothing_essential():
    assert d.essential_gaps(_pkg()) == []


def test_a_split_told_without_sealed_rows_is_a_split():
    """A study of rolling origins was stopped before review as one that named no split."""
    doc = json.loads(erp_bytes())
    doc["design"]["randomization"] |= {"method": "5 origins (rolling origin)", "splits": []}
    path = "design.randomization.splits"
    assert not _essential(json.dumps(doc).encode(), path).missing
    doc["design"]["randomization"]["method"] = ""
    assert _essential(json.dumps(doc).encode(), path).missing


def test_a_record_silent_on_tuning_and_preprocessing_lacks_both():
    gaps = {e.path: e for e in d.essential_gaps(_pkg(erp_silent_bytes()))}
    assert set(gaps) == {TUNING, FITTED}
    # The models carry grids: tuning happened; whether a step learned from the data is unknown.
    assert gaps[TUNING].applicability == "applicable"
    assert gaps[FITTED].applicability == "unknown"
    assert "does not say whether a preprocessing step" in d.gap_line(gaps[FITTED])


def test_a_record_that_says_none_needs_nothing_more():
    assert _essential(erp_with(preprocessing=[]), FITTED).applicability == "not_applicable"
    doc = json.loads(erp_with(tuning="none"))
    for t in doc["protocol"]["specification"]["treatments"]:
        t["grid"] = {}
    fixed = json.dumps(doc).encode()
    assert _essential(fixed, TUNING).applicability == "not_applicable"
    assert not _essential(fixed, TUNING).missing
    # no grid and nothing said: unknown, held as missing, never as done
    doc["protocol"]["specification"].pop("tuning")
    silent = _essential(json.dumps(doc).encode(), TUNING)
    assert silent.applicability == "unknown" and silent.missing


def test_saying_none_while_the_models_carry_grids_is_still_missing():
    assert _essential(erp_with(tuning="none"), TUNING).missing


def test_each_design_concern_is_held_against_the_record():
    pkg = _pkg()
    assert d.erp_check("selection_on_test", pkg).check == "design_ok"
    assert d.erp_check("fit_on_test", pkg).check == "design_ok"
    assert d.erp_check("no_baseline", pkg).check == "design_ok"
    assert d.erp_check("population_mismatch", pkg).check == "undecidable"
    assert d.erp_check("unplanned_basis", pkg).check == "design_ok"
    leak = _pkg(erp_with(preprocessing=LEAK))
    assert d.erp_check("fit_on_test", leak).check == "design_flawed"
    tuned_on_test = _pkg(erp_with(tuning={"procedure": "grid search", "data": "the test folds"}))
    assert d.erp_check("selection_on_test", tuned_on_test).check == "design_flawed"
    silent = _pkg(erp_silent_bytes())
    assert d.erp_check("fit_on_test", silent).check == "silent-essential"
    fact = d.erp_check("fit_on_test", pkg).fact
    assert fact.startswith("the record states: protocol.specification.preprocessing = ")


# ---------- a paper that says otherwise than the record ----------
def _mismatch(
    quote: str, locator: str, kind: str = "incorrect", planned=None, topic="selection_on_test"
):
    frame = _frame()
    read = _read()
    r = _reason(
        criterion="soundness",
        severity="flag",
        problem_kind=kind,
        topic=topic,
        evidence=[_ev(locator, quote)],
    )
    c = d.check_reason(r, read, frame, frame.evidence.pkg)
    return c, d.record_mismatch(c, r, read, frame, frame.evidence.pkg, planned or {})


def test_words_a_writer_wrote_against_the_record_go_back_to_the_draft():
    c, m = _mismatch("Hyperparameters were chosen on the test folds.", "results-1")
    assert c.erp_check == "design_ok" and c.evidence_status == "contradicted"
    assert m.criterion == "record_mismatch" and m.fatal and m.fix_at == "draft"
    assert m.evidence[-1]["quote"].startswith("the record states:")


def test_a_concern_about_words_the_paper_never_wrote_raises_nothing():
    c, m = _mismatch(
        "features were standardized on the full dataset", "methods-1", topic="fit_on_test"
    )
    assert c.evidence_status == "contradicted" and m is None


def test_template_words_against_the_record_are_the_system_s_never_a_return():
    _, m = _mismatch(
        "Features were standardized on the training part", "methods-1", topic="fit_on_test"
    )
    assert (m.severity, m.route) == ("critical", "system") and not m.fatal


def test_the_claim_s_own_wording_against_the_record_goes_back_to_the_claims():
    _, m = _mismatch("The first-semester record improves early warning.", "results-1")
    assert m.fix_at == "evaluate"


def test_a_comparison_the_paper_leaves_out_goes_to_the_plan_or_the_draft():
    _, unplanned = _mismatch("absent", "results-1", kind="missing", topic="no_baseline")
    assert unplanned.fix_at == "contracts"
    planned = {"results-1": {"sentences": [{"keys": ["A1.estimate"]}]}}
    _, slotted = _mismatch(
        "absent", "results-1", kind="missing", topic="no_baseline", planned=planned
    )
    assert slotted.fix_at == "draft"


def test_a_doubt_the_record_settles_on_words_that_state_nothing_against_it_raises_nothing():
    c, m = _mismatch("Hyperparameters were chosen on the test folds.", "results-1", kind="unclear")
    assert c.erp_check == "design_ok" and c.evidence_status == "contradicted" and m is None


def test_the_letter_lists_a_design_concern_once_and_its_mismatch_with_the_reasons():
    c, m = _mismatch("Hyperparameters were chosen on the test folds.", "results-1")
    text = d.letter_markdown(
        [
            {
                "round": 1,
                "outcome": "return",
                "summary": "Returned.",
                "reasons": [c.as_json(), m.as_json()],
                "journal": {"scope_line": "Journal fit not checked: no journal profile."},
            }
        ]
    )
    checks = text.split("### Design checks", 1)[1].split("###", 1)[0]
    assert checks.count("selection_on_test: design_ok") == 1
    assert "says otherwise than the record" not in checks
    assert "says otherwise than the record" in text.split("### Design checks", 1)[0]


def test_what_a_place_leaves_to_the_authors_is_a_note_never_a_return():
    paper = _paper()
    paper.sections[1].paragraphs[1].sentences.append(
        Sentence(
            text="The columns are listed in [[To be completed by the authors: the column names]].",
            origin="code",
        )
    )
    read, frame = _read(paper), _frame()

    def judged(locator: str) -> d.Checked:
        r = _reason(
            criterion="completeness_judgement",
            severity="fatal",
            problem_kind="missing",
            fix_at="contracts",
            evidence=[_ev(locator, "absent")],
        )
        return d.check_reason(r, read, frame, frame.evidence.pkg)

    held = judged("methods-2")
    assert (held.severity, held.downgraded) == ("note", "author-placeholder") and not held.fatal
    assert judged("methods-1").fatal  # nothing there is left to the authors
    assert judged("methods").fatal  # one paragraph's placeholder does not answer for the section


# ---------- where a fatal reason is fixed ----------
def _fatal(**kw) -> d.Checked:
    frame = _frame()
    c = d.check_reason(
        _reason(severity="fatal", fix_at="draft", **kw), _read(), frame, frame.evidence.pkg
    )
    return d.correct_fix_at(c, _read(), frame)


def test_code_checks_where_a_fatal_reason_is_fixed():
    missing = _fatal(problem_kind="missing", evidence=[_ev("discussion", "absent")])
    assert (missing.fix_at, missing.fix_at_corrected) == ("contracts", "draft")
    claim = _fatal(
        criterion="claims_vs_evidence",
        problem_kind="incorrect",
        evidence=[_ev("results-1", "improves early warning")],
    )
    assert claim.fix_at == "evaluate"
    worded = _fatal(problem_kind="unclear", evidence=[_ev("discussion-1", "a large gain")])
    assert worded.fix_at == "draft" and worded.fix_at_corrected is None
    code = _fatal(problem_kind="incorrect", evidence=[_ev("methods-1", "standardized")])
    assert code.fix_at == "contracts"


def test_two_code_sentences_that_disagree_are_checked_against_their_record_values():
    frame = _frame()
    read = _read()
    r = _reason(
        criterion="readability",
        severity="fatal",
        problem_kind="inconsistent",
        fix_at="draft",
        evidence=[_ev("methods-1", "The dropout count"), _ev("methods-2", "The test set held")],
    )
    c = d.correct_fix_at(d.check_reason(r, read, frame, frame.evidence.pkg), read, frame)
    x = d.code_conflict(c, read, frame)
    assert x is not None and x.severity == "critical" and x.kind == "render_conflict"
    assert x.route == "system"


def test_the_earliest_fix_wins_and_names_what_to_write_again():
    a = d.Checked(
        "form",
        "fatal",
        "x",
        "technical",
        fix_at="draft",
        sections=["results"],
        evidence=[_ev("results-1", "q")],
    )
    b = d.Checked(
        "form",
        "fatal",
        "y",
        "technical",
        fix_at="contracts",
        sections=["discussion"],
        evidence=[_ev("abstract", "q")],
    )
    assert d.earliest([a, b]) == "contracts"
    assert d.redo_of([a, b]) == (["discussion", "results"], True)


def test_a_gate_s_problem_goes_back_to_the_section_that_holds_its_paragraph():
    gate = GateResult(
        "structure",
        "Each paragraph's point is where its shape puts it",
        "H",
        "failed",
        "system",
        fix_at="draft",
        problems=[
            "results-6.s2: the paragraph's point (N-SA) belongs in its first sentence",
            "the paper closes on no problem",
        ],
    )
    named, whole = d.from_gate(gate)
    assert named.sections == ["results"]
    assert d.redo_of([named]) == (["results"], False)
    # A problem that names no paragraph is fixed where the paper is put together.
    assert whole.sections == []


def test_the_letter_keeps_unverified_concerns_apart_from_reasons():
    frame = _frame()
    r = _reason(
        criterion="responsible_use",
        severity="fatal",
        problem_kind="incorrect",
        fix_at="draft",
        evidence=[_ev("discussion-1", "guide scholarship decisions")],
    )
    c = d.check_reason(r, _read(), frame, frame.evidence.pkg)
    text = d.letter_markdown(
        [
            {
                "round": 1,
                "outcome": "send",
                "summary": "Sent.",
                "reasons": [c.as_json()],
                "journal": {"scope_line": "Journal fit not checked: no journal profile."},
            }
        ]
    )
    assert "### Unverified concerns (not verified)" in text
    assert "### Reasons to return" not in text
    assert "Journal fit not checked: no journal profile." in text


def test_a_conclusion_said_in_words_still_rests_on_an_analysis_added_after_the_lock():
    from types import SimpleNamespace as NS

    from logos_writing.argument import Statement

    pkg = NS(
        protocol=NS(specification=NS()),
        results=NS(added_analyses=[NS(analysis_id="A9")]),
    )
    statements = {
        "F9": Statement(
            statement_id="F9",
            type="finding",
            status="supported",
            text="The added check was {{A9}}.",
            keys=["A9"],
            analysis_ids=["A9"],
        ),
        "C1": Statement(
            statement_id="C1",
            type="conclusion",
            status="proposed",
            text="The added check bears the claim out.",
            links_from=["F9"],
        ),
    }
    frame = NS(statements=statements)
    told = d.erp_check("unplanned_basis", pkg, frame)
    assert told.check == "design_flawed" and "A9" in told.value
