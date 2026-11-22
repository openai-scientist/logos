from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import build_evidence
from logos_writing.paper import DraftParagraph, Paper, Sentence, WrittenSection
from logos_writing.render import bibtex, defined_once, escape, paragraph_latex
from logos_writing.sources import Source

from .support.data import erp_bytes

LEDGER = build_evidence(ExperimentResultPackage.model_validate_json(erp_bytes())).ledger


def test_latex_escapes_text_and_keeps_math_values_and_citations():
    text = "A *gain* of {{A2}} (50% & more_x) with $n \\leq 5$ ({{fig:fig2}}) [@kapoor2023; @x]."
    tex = paragraph_latex(text, LEDGER, {"fig:fig2": "Figure 1"})
    assert tex == (
        "A \\emph{gain} of $-$0.031 (50\\% \\& more\\_x) with $n \\leq 5$ "
        "(Figure~\\ref{fig:fig2}) \\citep{kapoor2023,x}."
    )


def test_bullet_lines_become_an_itemize():
    tex = paragraph_latex("Two points:\n- first\n- second", LEDGER, {})
    assert tex == "Two points:\n\\begin{itemize}\n\\item first\n\\item second\n\\end{itemize}"


def test_bibtex_comes_from_the_source_record_and_only_for_cited_keys():
    s = Source(
        key="kapoor2023",
        citation="c",
        note="n",
        status="verified",
        via="crossref",
        kind="article",
        title="Leakage & Reproducibility",
        authors=["Kapoor, Sayash"],
        year=2023,
        venue="Patterns",
        doi="10.1016/j.patter.2023.100804",
    )
    out = bibtex([s], ["kapoor2023", "missing"])
    assert out.startswith("@article{kapoor2023,")
    assert "title = {{Leakage \\& Reproducibility}}" in out
    assert "doi = {10.1016/j.patter.2023.100804}" in out and "missing" not in out


def test_escape_handles_unicode_minus_and_specials():
    assert escape("−0.5 ≤ x_1 #2") == "$-$0.5 $\\leq$ x\\_1 \\#2"


def _kaufman() -> Source:
    return Source(
        key="kaufman2012",
        citation="c",
        note="",
        status="verified",
        title="Leakage in Data Mining",
        authors=["Kaufman, Shachar", "Rosset, Saharon", "Perlich, Claudia"],
        year=2012,
    )


def test_a_source_the_sentence_names_as_its_subject_is_cited_once():
    from logos_writing.render import narrated

    sources = {"kaufman2012": _kaufman()}
    text = (
        "Kaufman et al. (2012) described leakage [@kaufman2012; @x]. Leakage recurs [@kaufman2012]."
    )
    out, named = narrated(text, sources)
    # The first sentence names the source: it leaves the bracket; the second does not, so it stays.
    assert out == "Kaufman et al. (2012) described leakage [@x]. Leakage recurs [@kaufman2012]."
    assert named == {"kaufman2012": "Kaufman et al. (2012)"}
    alone, _ = narrated("Kaufman et al. (2012) described leakage [@kaufman2012].", sources)
    assert alone == "Kaufman et al. (2012) described leakage."


def test_latex_prints_a_narrative_citation_as_citet():
    text = "Kaufman et al. (2012) described leakage [@kaufman2012]."
    tex = paragraph_latex(text, LEDGER, {}, {"kaufman2012": _kaufman()})
    assert tex == "\\citet{kaufman2012} described leakage."


def test_tables_figures_and_keywords_read_in_the_papers_spelling():
    from logos_writing.craft import respell
    from logos_writing.exhibits import Table
    from logos_writing.render import spelled

    table = Table(
        "tab:m",
        "Models on enrolment data.",
        ["Id", "Treatment"],
        [["GB-E", "Gradient boosting on enrolment data"]],
        "ll",
    )
    tabs, figs = spelled(
        {"tab:m": table}, {"fig:a": "Recall by enrolment year"}, lambda t: respell(t, "en-US")
    )
    assert tabs["tab:m"].caption == "Models on enrollment data."
    assert tabs["tab:m"].rows == [["GB-E", "Gradient boosting on enrollment data"]]
    assert figs["fig:a"] == "Recall by enrollment year"


def test_a_single_page_number_is_an_article_number_and_a_range_is_pages():
    from logos_writing.render import reference_markdown
    from logos_writing.sources import Source

    article = Source(citation="c", note="", status="verified", title="T", pages="9202")
    assert "article 9202" in reference_markdown(article) and "pp." not in reference_markdown(
        article
    )
    pages = article.model_copy(update={"pages": "465--473"})
    assert "pp. 465–473" in reference_markdown(pages)


def test_set_symbols_the_text_font_lacks_go_to_math_and_the_author_line_wraps():
    from logos_writing.render import AUTHOR_BLOCK

    assert escape("alpha ∈ {0.01, 0.1}") == r"alpha $\in$ \{0.01, 0.1\}"
    assert "∈" not in escape("rate ∈ {1} ± 2 → ∞ ≠ 3")
    # The title block sets the author in one line unless it is a paragraph box.
    assert AUTHOR_BLOCK.startswith(r"\author{\parbox{\linewidth}{\centering ")
    assert AUTHOR_BLOCK.endswith("}}")


def test_an_abbreviation_is_introduced_once_in_the_body_where_it_is_first_used():
    def section(sid: str, *texts: str) -> WrittenSection:
        para = DraftParagraph(paragraph_id=f"{sid}-1", sentences=[Sentence(text=t) for t in texts])
        return WrittenSection(section_id=sid, heading=sid.title(), paragraphs=[para])

    paper = Paper(
        title="",
        abstract="The mean absolute error (MAE) fell.",
        keywords=[],
        sections=[
            section("introduction", "It is not known whether the mean absolute error (MAE) falls."),
            section(
                "methods",
                "The primary metric is the mean absolute error of the count (MAE).",
                "LogisticRegression (L2) was tuned, and H4 (H4) was deferred.",
            ),
        ],
    )
    printed = defined_once(paper)
    texts = [s.text for sec in printed.sections for p in sec.paragraphs for s in p.sentences]
    assert texts[0].endswith("error (MAE) falls.")
    # Once introduced, the abbreviation is used: its long form is not spelled out again.
    assert texts[1] == "The primary metric is the MAE of the count."
    # A hypothesis's id or a one-letter code is no abbreviation to introduce.
    assert texts[2] == "LogisticRegression (L2) was tuned, and H4 (H4) was deferred."
    # The abstract is read apart from the body and introduces its own.
    assert printed.abstract == paper.abstract
    # The sentences as written are kept: only what is printed changes.
    assert paper.sections[1].paragraphs[0].sentences[0].text.endswith("(MAE).")


def test_a_hyphenated_abbreviation_is_introduced_once_and_then_used():
    def section(sid: str, *texts: str) -> WrittenSection:
        para = DraftParagraph(paragraph_id=f"{sid}-1", sentences=[Sentence(text=t) for t in texts])
        return WrittenSection(section_id=sid, heading=sid.title(), paragraphs=[para])

    paper = Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[
            section(
                "introduction",
                "Tree models and neural basis expansion analysis for time series (N-BEATS) led.",
            ),
            section(
                "discussion",
                "Neural basis expansion analysis for time series (N-BEATS) led on error.",
                "The files carry Secure Hash Algorithm 256 (SHA-256) checksums.",
                "The Secure Hash Algorithm 256 checksum of the code is fixed.",
            ),
        ],
    )
    texts = [
        s.text for sec in defined_once(paper).sections for p in sec.paragraphs for s in p.sentences
    ]
    assert texts[0].endswith("time series (N-BEATS) led.")
    assert texts[1] == "N-BEATS led on error."
    assert texts[2].endswith("Algorithm 256 (SHA-256) checksums.")
    assert texts[3] == "The SHA-256 checksum of the code is fixed."


def test_a_long_form_is_read_back_from_the_letters_of_its_abbreviation():
    from logos_writing.render import long_form

    assert long_form("the lowest mean absolute error", "MAE") == "mean absolute error"
    assert long_form("by their Secure Hash Algorithm 256", "SHA-256") == "Secure Hash Algorithm 256"
    # Words that do not spell it are never taken for its long form.
    assert long_form("of the hourly count on the test month", "RMSE") is None


def test_a_robustness_check_is_described_once_in_its_paragraph():
    from logos_writing.render import checks_once

    check = "Under the robustness check (bootstrap over courses, 10,000 resamples), the"
    para = DraftParagraph(
        paragraph_id="results-5",
        sentences=[
            Sentence(text="The course-level checks kept the gain."),
            Sentence(text=f"{check} gain of A over B was {{{{A1-course}}}}."),
            Sentence(text=f"{check} gain of B over C was {{{{A3-course}}}}."),
        ],
    )
    paper = Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[WrittenSection(section_id="results", heading="Results", paragraphs=[para])],
    )
    texts = [s.text for s in checks_once(paper).sections[0].paragraphs[0].sentences]
    assert texts[1].startswith(check)
    # v114: the second sentence said the same check again, word for word.
    assert texts[2] == "Under the same check, the gain of B over C was {{A3-course}}."
