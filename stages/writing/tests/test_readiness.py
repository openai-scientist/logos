from types import SimpleNamespace

from logos_writing.gates import GateResult, Signature, open_blockers
from logos_writing.paper import DraftParagraph, Frame, Paper, Sentence, WrittenSection
from logos_writing.readiness import assess, open_issues, sheet
from logos_writing.render import latex, markdown


def _gate(gate: str, status: str, level: str = "fatal", problems=None) -> GateResult:
    return GateResult(gate, gate.title(), level, status, "system", "draft", problems or [], "note")


def _paper() -> Paper:
    return Paper(
        title="Early warning of student dropout",
        abstract="We predicted dropout. The model ranked students well.",
        keywords=["dropout", "prediction", "education"],
        sections=[
            WrittenSection(
                section_id="results",
                heading="Results",
                paragraphs=[
                    DraftParagraph(
                        paragraph_id="results-1",
                        sentences=[Sentence(text="One."), Sentence(text="Two.")],
                    )
                ],
            )
        ],
        back_matter=[
            WrittenSection(
                section_id="declarations",
                heading="Declarations",
                paragraphs=[
                    DraftParagraph(
                        paragraph_id="decl-1",
                        sentences=[Sentence(text="Funding: [[To be completed by the authors]]")],
                    )
                ],
            )
        ],
    )


def test_every_gate_passed_and_signed_is_ready_with_no_banner():
    r = assess([_gate("values", "passed"), _gate("signature", "passed", "ready_only")], [])
    assert r.status == "ready" and r.reasons == [] and r.banner is None
    assert "None: every check passed" in open_issues(r)


def test_a_check_that_is_not_built_keeps_the_paper_a_draft_but_never_blocks():
    gates = [_gate("values", "passed"), _gate("verifier", "not_built")]
    r = assess(gates, [])
    assert r.status == "draft"
    assert r.reasons[0].message == "Verifier: not checked yet (note)"
    assert r.banner == "Draft — not ready for submission: 1 open item"
    assert open_blockers(gates, []) == []


def test_a_partial_gate_is_not_a_pass_and_not_a_blocker():
    gates = [_gate("values", "partial")]
    assert assess(gates, []).status == "draft"
    assert open_blockers(gates, []) == []


def test_only_a_failed_fatal_gate_and_an_unsettled_blocking_issue_block():
    gates = [
        _gate("values", "failed", problems=["results-1.s2: typed numbers 3"]),
        _gate("placeholders", "failed", "ready_only", ["to complete: funding"]),
    ]
    issues = [
        {"locator": "results-1", "issue": "wrong", "reviewer": "evidence", "severity": "blocking"},
        {
            "locator": "results-1",
            "issue": "old",
            "reviewer": "evidence",
            "severity": "blocking",
            "settled": True,
        },
        {"locator": "results-1", "issue": "minor", "reviewer": "writing", "severity": "minor"},
        {
            "locator": "methods-2",
            "issue": "the placeholder is unresolved",
            "reviewer": "method",
            "severity": "blocking",
            "covered": True,
        },
    ]
    blockers = open_blockers(gates, issues)
    assert blockers[0] == "Values: results-1.s2: typed numbers 3"
    assert len(blockers) == 2 and "wrong" in blockers[1]


def test_reasons_name_the_place_and_who_acts():
    gates = [
        _gate("values", "failed", problems=["results-1.s2: typed numbers 3"]),
        GateResult(
            "placeholders",
            "Completed",
            "ready_only",
            "failed",
            "author",
            None,
            ["to complete: funding"],
        ),
    ]
    r = assess(gates, [])
    assert [(x.locator, x.owner) for x in r.reasons] == [
        ("results-1.s2", "system"),
        ("paper", "author"),
    ]
    table = open_issues(r)
    assert "| 2 | placeholders | paper | the authors | Completed: to complete: funding |" in table


def test_only_the_researcher_can_sign():
    assert Signature("approve", "user").signed
    assert not Signature("approve", "system").signed
    assert not Signature("comment", "user").signed


def test_the_sheet_has_a_row_for_every_sentence_a_reader_sees():
    rows = sheet(_paper())
    assert [r["sid"] for r in rows] == [
        "title",
        "abstract.s1",
        "abstract.s2",
        "results-1.s1",
        "results-1.s2",
        "decl-1.s1",
    ]
    assert all(r["needs_human"] for r in rows)  # model sentences wait; a placeholder waits too
    assert rows[-1]["origin"] == "code" and rows[1]["check"] == "pending"


def test_a_draft_opens_with_its_banner_in_markdown_and_latex():
    from logos_writing.journal import PROFILES

    paper = _paper()
    md = markdown(paper, {}, [], {}, {}, banner="Draft — not ready for submission: 3 open items")
    assert md.startswith("> **Draft — not ready for submission: 3 open items**\n\n# Early")
    tex = latex(paper, {}, {}, {}, {}, PROFILES["generic"], banner="Draft — 3 open items")
    assert tex.index("\\fbox") < tex.index("Early warning")
    assert "\\fbox" not in latex(paper, {}, {}, {}, {}, PROFILES["generic"])


def test_a_reason_names_the_figure_it_is_about():
    r = assess([_gate("exhibits", "failed", problems=["fig:fig2 is never named in the text"])], [])
    assert r.reasons[0].locator == "fig:fig2"


def test_open_issues_list_problems_found_apart_from_checks_not_run():
    gates = [
        _gate("values", "failed", problems=["results-1.s2: typed numbers 3"]),
        _gate("verifier", "not_built"),
    ]
    text = open_issues(assess(gates, []))
    found, unchecked = text.split("## Checks not run yet (1)")
    assert "## Problems found (1)" in found and "typed numbers 3" in found
    assert "Verifier: not checked yet (note)" in unchecked


def test_a_blocker_says_whether_the_text_was_revised_after_the_review():
    issue = {"locator": "discussion-5", "issue": "wrong range", "reviewer": "writing"}
    issue["severity"] = "blocking"
    assert open_blockers(None, [{**issue, "revised": True}])[0].endswith(
        "the text there was revised after this review, but no later review checked the change)"
    )
    assert open_blockers(None, [issue])[0].endswith("the text there is unchanged)")


def test_an_issue_that_names_what_a_placeholder_asks_for_is_on_the_authors_list():
    from logos_writing.steps.signoff import asks_for

    need = "the data each preprocessing step was fitted on"
    assert asks_for(need, "the methods leave the preprocessing-fit data unspecified")
    assert asks_for(
        "the hyperparameter selection procedure and its data",
        "how hyperparameters were selected is not reported",
    )
    assert not asks_for(need, "the ceiling 0.511 is below a test recall of 0.514")
    assert not asks_for(need, "data were split by student; the model step is unclear")
    assert asks_for("funding", "the paper never states who funded the work")


def test_a_reviewer_asking_for_citations_asks_for_the_reference_placeholder():
    from logos_writing.steps.signoff import asks_for

    need = (
        "the publication or software reference of LogisticRegression and "
        "HistGradientBoostingClassifier"
    )
    issue = (
        "The paper leaves the citations for LogisticRegression, HistGradientBoostingClassifier, "
        "and the paired bootstrap unfinished."
    )
    assert asks_for(need, issue.lower())
    assert not asks_for(need, "the ceiling 0.511 is below a test recall of 0.514")


def test_the_paper_says_held_out_where_the_record_says_sealed():
    frame = SimpleNamespace(spelling="en-US", terms=[], numbers="default", interval_label="")
    said = Frame.polish(
        frame, "Sealed rows gave {{D-A-sealed}}; the rule said “sealed rows”. They stayed sealed."
    )
    assert said == (
        "Held-out rows gave {{D-A-sealed}}; the rule said “sealed rows”. They stayed held out."
    )
