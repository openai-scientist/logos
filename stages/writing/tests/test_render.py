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


def test_a_source_with_no_date_named_as_the_subject_is_cited_once_too():
    from logos_writing.render import cited_as, narrated

    undated = _kaufman().model_copy(update={"key": "mckey", "authors": ["McKey, T."], "year": None})
    assert cited_as(undated) == "McKey, n.d."
    out, named = narrated("McKey (n.d.) reported higher persistence [@mckey].", {"mckey": undated})
    assert out == "McKey (n.d.) reported higher persistence."
    assert named == {"mckey": "McKey (n.d.)"}
    # Named with a year the source does not have, it is not the sentence's subject: it stays.
    other, _ = narrated("McKey (2020) reported higher persistence [@mckey].", {"mckey": undated})
    assert other.endswith("[@mckey].")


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


def test_the_supplementary_tables_are_set_after_the_paper_with_columns_that_fit():
    from logos_writing.render import supplement_latex

    md = "\n".join(
        [
            "# Supplementary material",
            "",
            "## Supplementary Table S1: Every run",
            "",
            "Locked by the team.",
            "",
            "| Run | Note |",
            "|---|---|",
            "| t01 | A long note that takes the room of the table & its 50% share |",
            "",
        ]
    )
    tex = supplement_latex(md)
    assert "\\subsection*{Supplementary Table S1: Every run}" in tex
    assert "Locked by the team." in tex
    assert "\\begin{longtable}" in tex and "\\end{longtable}" in tex
    assert "\\textbf{Run} & \\textbf{Note}" in tex
    # Text is escaped, and the column of prose is wider than the column of ids.
    assert "\\& its 50\\% share" in tex
    widths = [float(w) for w in __import__("re").findall(r"p\{([0-9.]+)\\linewidth\}", tex)]
    assert len(widths) == 2 and widths[1] > widths[0] and sum(widths) < 1
    # A table of many columns whose words alone overrun the page is set on a page turned.
    wide = "| " + " | ".join(f"Heading{i}long" for i in range(10)) + " |"
    turned = supplement_latex("\n".join([wide, "|" + "---|" * 10, wide]))
    assert "\\begin{landscape}" in turned and "\\begin{landscape}" not in tex


def test_citation_marks_side_by_side_print_as_one_bracket():
    """v141's Methods printed "(Nadeau and Bengio, 2003) (Dunn, 1961)": two marks set side by
    side are one bracket, each study once, wherever the paper is printed."""
    from logos_writing.render import joined, narrated

    assert joined("were used as published [@nadeau2003] [@dunn1961].") == (
        "were used as published [@nadeau2003; @dunn1961]."
    )
    assert joined("as reported [@a; @b] [@b][@c], and later [@d].") == (
        "as reported [@a; @b; @c], and later [@d]."
    )
    # Marks apart, each in its own clause, stay where they are.
    apart = "One study did [@a], and another did not [@b]."
    assert joined(apart) == apart
    out, _ = narrated("were used as published [@nadeau2003] [@dunn1961].", {})
    assert out == "were used as published [@nadeau2003; @dunn1961]."


def test_a_study_the_supplementary_table_names_is_in_the_references():
    """A reviewer found two studies in the supplementary comparison that the references did not
    hold: the list held only what the text cites. A source named there is listed too."""
    from logos_writing.journal import PROFILES
    from logos_writing.render import latex, markdown

    def source(key: str, family: str, year: int) -> Source:
        return Source(
            key=key,
            citation="c",
            note="n",
            status="verified",
            via="crossref",
            kind="article",
            title=f"A study by {family}",
            authors=[f"{family}, A."],
            year=year,
            venue="Journal",
        )

    para = DraftParagraph(
        paragraph_id="introduction-1",
        sentences=[Sentence(text="One study reported a gain [@cited2020].")],
    )
    paper = Paper(
        title="T",
        abstract="A.",
        keywords=[],
        sections=[
            WrittenSection(section_id="introduction", heading="Introduction", paragraphs=[para])
        ],
    )
    sources = [source("cited2020", "Cited", 2020), source("tabled2019", "Tabled", 2019)]
    alone = markdown(paper, {}, sources, {}, {})
    assert "A study by Cited" in alone and "A study by Tabled" not in alone
    both = markdown(paper, {}, sources, {}, {}, listed=["tabled2019", "cited2020"])
    assert "A study by Cited" in both and "A study by Tabled" in both
    assert both.count("A study by Cited") == 1
    tex = latex(paper, {}, {}, {}, {}, PROFILES["generic"], sources=sources, listed=["tabled2019"])
    assert "\\nocite{tabled2019}" in tex
    assert "\\nocite" not in latex(paper, {}, {}, {}, {}, PROFILES["generic"], sources=sources)


def test_a_table_and_a_figure_are_set_where_their_paragraph_ends_with_the_kernel_alone():
    """A reviewer found a sentence of the Results parted by a table and a figure LaTeX had moved
    to the top of the next page. Each is set in place in one unbroken block, and with no package:
    the engine could not fetch ``float`` and built no PDF."""
    from logos_writing.exhibits import Table
    from logos_writing.journal import PROFILES
    from logos_writing.render import figure_latex, latex, table_latex

    table = table_latex(
        Table(key="tab:main", caption="Means.", header=["Id"], rows=[["A"]], align="l")
    )
    figure = figure_latex("fig:one", "A curve.", "figures/one.pdf")
    for kind, tex in (("table", table), ("figure", figure)):
        assert f"\\begin{{{kind}}}" not in tex and "[H]" not in tex
        assert f"\\def\\@captype{{{kind}}}" in tex
        assert (
            tex.index("\\begin{minipage}") < tex.index("\\caption{") < tex.index("\\end{minipage}")
        )
    para = DraftParagraph(paragraph_id="results-1", sentences=[Sentence(text="A result.")])
    paper = Paper(
        title="T",
        abstract="A.",
        keywords=[],
        sections=[WrittenSection(section_id="results", heading="Results", paragraphs=[para])],
    )
    preamble = latex(paper, {}, {}, {}, {}, PROFILES["generic"]).split("\\begin{document}")[0]
    assert "float" not in preamble and "\\emergencystretch" in preamble


def test_the_supplement_keeps_a_checksum_in_its_column_and_a_heading_with_its_table():
    """In a reviewed paper the checksums of the supplement ran past the page's edge, the option
    "--onehot" printed as a dash, a heading stood at the foot of a page with its table on the
    next, and the rows of a table of prose read on into each other."""
    from logos_writing.render import BREAK_HERE, supplement_latex

    digest = "c1fd1ef3e7b6a97a91b288ff9ea76676551447f91474daa99743aabbccddeeff"
    wide = " | ".join(f"column{n} with words" for n in range(10))
    md = "\n".join(
        [
            "## Supplementary Table S6: Checksums",
            "",
            "| Kind | What | SHA-256 |",
            "|---|---|---|",
            f"| Code | python run_all.py data/data.csv --onehot | {digest} |",
            "",
            "## Supplementary Table S4: The plan",
            "",
            "Locked on 27 October 2026.",
            "",
            f"| {wide} |",
            "|" + "---|" * 10,
            "| "
            + " | ".join(["a cell of prose long enough to wrap over several lines"] * 10)
            + " |",
            "| " + " | ".join(["second row"] * 10) + " |",
        ]
    )
    tex = supplement_latex(md)
    # The digest may break every eight characters; the two hyphens stay two.
    assert "c1fd1ef3\\allowbreak{}e7b6a97a\\allowbreak{}" in tex and BREAK_HERE not in tex
    assert "-{}-onehot" in tex
    # Room is asked before a heading, and a turned table takes its heading and the line under
    # it onto its own page.
    assert tex.count("\\baselineskip\\newpage\\fi") == 1
    turned = tex.split("\\begin{landscape}", 1)[1].split("\\end{landscape}")[0]
    assert "\\subsection*{Supplementary Table S4: The plan}" in turned
    assert "Locked on 27 October 2026." in turned and "\\begin{longtable}" in turned
    assert tex.index("\\begin{landscape}") < tex.index("Supplementary Table S4")
    # Rows of prose are set apart; a table of short cells is not.
    assert turned.count("\\addlinespace") == 1
    first = tex.split("\\begin{landscape}", 1)[0]
    assert "\\addlinespace" not in first


def test_a_figure_names_its_interval_as_the_text_does_when_the_record_names_none():
    from types import SimpleNamespace

    from logos_writing.figures import _interval

    english, vietnamese = {"ci": "CI"}, {"ci": "KTC"}
    assert _interval(SimpleNamespace(interval=None), english) == "95% interval"
    assert _interval(SimpleNamespace(interval="90% CI"), english) == "90% interval"
    assert _interval(SimpleNamespace(interval="1 SD"), english) == "1 SD"
    assert _interval(SimpleNamespace(interval=None), vietnamese) == "KTC 95%"
    assert _interval(SimpleNamespace(interval="95% CI"), vietnamese) == "KTC 95%"


def test_the_supplement_is_in_the_papers_spelling_and_a_quote_keeps_its_own():
    """The body read "enrollment" and a supplementary table "enrolment": the supplement was set
    as the record spells it. A cell in quotation marks is a source's words and is not respelled."""
    from logos_writing.craft import polish
    from logos_writing.render import supplement_latex

    md = "\n".join(
        [
            "## Supplementary Table S3: Inputs known at enrolment",
            "",
            "| Group | Known at |",
            "|---|---|",
            "| E | enrolment |",
            "| Feng | “Model E included all enrolment variables.” |",
        ]
    )
    tex = supplement_latex(md, lambda text: polish(text, "en-US"))
    assert "Inputs known at enrollment" in tex and "E & enrollment" in tex
    # A name keeps its capital where the text would write the word in lower case, and a long
    # name of code is not broken like a checksum.
    cased = supplement_latex(
        "| Group | Column names | Model |\n|---|---|---|\n"
        "| E | Application order, Course, Gender | HistGradientBoostingClassifier |",
        lambda text: polish(text, "en-US", ["course"]),
    )
    assert "Application order, Course, Gender" in cased
    assert "HistGradientBoostingClassifier" in cased and "allowbreak" not in cased
    assert "``Model E included all enrolment variables.''" in tex


def test_an_option_keeps_its_two_hyphens_only_in_the_supplements_running_text():
    """The first fix kept the two hyphens of "--onehot" everywhere text is escaped, and the
    reference list printed "465––473": BibTeX writes a range of pages with two hyphens and makes
    a dash of each one it finds alone. The rule holds where the fault was, in the supplement."""
    from logos_writing.render import supplement_latex

    assert escape("pages 465--473") == "pages 465--473"
    assert escape("2008/09–2018/19") == "2008/09--2018/19"
    md = "| Code | What |\n|---|---|\n| run | python run_all.py --onehot, years 2008/09–2018/19 |"
    tex = supplement_latex(md)
    assert "-{}-onehot" in tex and "2008/09--2018/19" in tex
    paper = Paper(title="T", abstract="A.", keywords=[], sections=[])
    assert (
        "{}"
        not in bibtex(
            [
                Source(
                    key="a2020",
                    citation="c",
                    note="n",
                    status="verified",
                    via="crossref",
                    kind="article",
                    title="A study",
                    authors=["Author, A."],
                    year=2020,
                    venue="Journal",
                    pages="465--473",
                )
            ],
            ["a2020"],
        )
        .split("pages")[1]
        .split("\n")[0]
    )
    assert paper.title == "T"


def test_two_quotations_in_a_cell_are_not_set_as_code_and_a_code_span_still_is():
    """A table cell that held two quotations printed the words between them in a typewriter
    face: once escaped, a quotation mark is two backticks, which read as the marks of a code
    span."""
    from logos_writing.render import _inline

    said = _inline("“One study” and “another study” used `run_all.py --onehot`.")
    assert said == "``One study'' and ``another study'' used \\texttt{run\\_all.py --onehot}."


def test_a_record_of_a_repository_gives_its_doi_as_a_link_and_capitals_are_not_broken():
    """A reviewed paper listed a Zenodo record with no link, though its doi was known (the style
    prints none for that kind), and broke "JURNAL" across two lines as "JU-RNAL"."""
    from logos_writing.journal import PROFILES
    from logos_writing.render import latex

    record = Source(
        key="berens2019",
        citation="c",
        note="n",
        status="verified",
        via="datacite",
        kind="misc",
        title="Early detection",
        authors=["Berens, J."],
        year=2019,
        venue="Zenodo",
        doi="10.5281/zenodo.3594770",
    )
    entry = bibtex([record], ["berens2019"])
    assert "url = {https://doi.org/10.5281/zenodo.3594770}" in entry
    article = record.model_copy(update={"key": "a2020", "kind": "article"})
    assert "url =" not in bibtex([article], ["a2020"])
    paper = Paper(title="T", abstract="A.", keywords=[], sections=[])
    assert "\\uchyph=0" in latex(paper, {}, {}, {}, {}, PROFILES["generic"])


def test_a_pointer_to_a_table_right_after_a_bracket_joins_it():
    """Reviewers read "(95% interval [0.133, 0.176]) (Table 2)" and "(+0.115) (Table 2)" as two
    brackets in a row."""
    from logos_writing.render import joined

    assert joined("gave +0.157 (95% interval {{A1.ci}}) ({{tab:main}}).") == (
        "gave +0.157 (95% interval {{A1.ci}}; {{tab:main}})."
    )
    assert joined("ranged widely ({{A4-171}} to {{A4-9991}}) ({{fig:fig3}}).") == (
        "ranged widely ({{A4-171}} to {{A4-9991}}; {{fig:fig3}})."
    )
    # A bracket alone, or a pointer alone, stays as written.
    alone = "The gain was +0.115 ({{tab:main}}), and the interval (95%) held."
    assert joined(alone) == alone


def test_a_source_named_without_its_year_and_cited_too_is_named_once():
    """v142pf3: “agrees with Andika Putra et al., who reported … (Andika Putra et al., 2025)”;
    L171: “Kapoor and Narayanan's review (Kapoor and Narayanan, 2023)”."""
    from logos_writing.render import narrated
    from logos_writing.sources import Source

    a = Source(
        citation="x",
        note="",
        status="verified",
        title="T",
        year=2025,
        key="andikaputra2025",
        authors=["Andika Putra, Febri", "Mirajdandi, S", "Nandra, N"],
    )
    k = Source(
        citation="y",
        note="",
        status="verified",
        title="L",
        year=2023,
        key="kapoor2023",
        authors=["Kapoor, Sayash", "Narayanan, Arvind"],
    )
    src = {"andikaputra2025": a, "kapoor2023": k}
    text, named = narrated(
        "It agrees with Andika Putra et al., who reported recall [@andikaputra2025].", src
    )
    assert text == "It agrees with Andika Putra et al. (2025), who reported recall."
    assert named == {"andikaputra2025": "Andika Putra et al. (2025)"}
    text, named = narrated(
        "Kapoor and Narayanan's review found leakage [@kapoor2023; @andikaputra2025].", src
    )
    assert (
        text == "Kapoor and Narayanan's (2023) review found leakage [@andikaputra2025]."
        and not named
    )
    text, _ = narrated("Andika Putra et al. (2025) reported recall [@andikaputra2025].", src)
    assert text == "Andika Putra et al. (2025) reported recall."
    text, _ = narrated("Studies report recall [@andikaputra2025; @kapoor2023].", src)
    assert text == "Studies report recall [@andikaputra2025; @kapoor2023]."


def test_a_source_named_with_and_colleagues_takes_its_year_after_the_whole_name():
    """v142pf5: “Berens and colleagues report …” printed “Berens et al. (2019) and colleagues”."""
    from logos_writing.render import narrated, paragraph_latex
    from logos_writing.sources import Source

    b = Source(
        citation="z",
        note="",
        status="verified",
        title="E",
        year=2019,
        key="berens2019",
        authors=["Berens, J", "Schneider, K", "Gortz, S"],
    )
    text, named = narrated(
        "Berens and colleagues report accuracy [@berens2019].", {"berens2019": b}
    )
    assert text == "Berens and colleagues (2019) report accuracy."
    assert named == {"berens2019": "Berens and colleagues (2019)"}
    tex = paragraph_latex(
        "Berens and colleagues report accuracy [@berens2019].", {}, {}, {"berens2019": b}
    )
    assert tex == "\\citet{berens2019} report accuracy."
