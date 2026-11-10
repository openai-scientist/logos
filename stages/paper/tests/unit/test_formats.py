import io
import re
import shutil
import zipfile

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from logos_paper.document import (  # noqa: E402
    Block,
    Document,
    FigureFile,
    FigureMeta,
    Reference,
    Table,
    number,
)
from logos_paper.facts import Fact  # noqa: E402
from logos_paper.formats.latex import _columns, _glued, bibtex, escape, latex  # noqa: E402
from logos_paper.formats.markdown import markdown  # noqa: E402
from logos_paper.formats.package import sources_zip  # noqa: E402
from logos_paper.formats.pdf import compile_pdf  # noqa: E402


def _fact(fact_id: str, text: str, source: str) -> Fact:
    return Fact(id=fact_id, value=text, text=text, kind="word", sources=[source])


def _document(paragraph: str | None = None) -> Document:
    text = paragraph or (
        "We estimate {{ref:H1.estimate}} with interval {{ref:H1.interval}} "
        "{{cite:c1}}{{claim:H1}}{{point:L1}}, see {{fig:F2}} and {{tab:T1}}, "
        "also {{tab:S1}}. Rows: {{ref:data_rows}}."
    )
    return number(
        Document(
            title="A study of 50% effects",
            blocks=[
                Block(kind="heading", anchor="intro", level=1, text="Introduction"),
                Block(kind="paragraph", anchor="intro.p1", text=text),
                Block(kind="heading", anchor="intro.h", level=2, text="Scope"),
                Block(kind="list", anchor="intro.l", items=["First {{ref:H1.p}}", "Second"]),
                Block(kind="figure", anchor="results.f", ref="F2"),
                Block(kind="table", anchor="results.t", ref="T1"),
                Block(kind="heading", anchor="supplement.h", level=1, text="Tables"),
                Block(kind="table", anchor="supplement.t", ref="S1"),
            ],
            figures=[
                FigureMeta(
                    slot_id="F2",
                    chart_key="forest",
                    placement="main",
                    caption="Estimate {{ref:H1.estimate}} of H1.",
                    standard="none",
                    files=FigureFile(png="figures/F2.png", pdf="figures/F2.pdf"),
                )
            ],
            tables=[
                Table(
                    id="T1",
                    placement="main",
                    caption="Results",
                    columns=["Hypothesis", "Estimate | CI"],
                    rows=[["H1", "{{ref:H1.estimate}} {{ref:H1.interval}}"]],
                    notes=["Note on {{ref:H1.p}}"],
                ),
                Table(
                    id="S1",
                    placement="supplement",
                    caption="Extra",
                    columns=["Item", "Value"],
                    rows=[["rows", "{{ref:data_rows}}"]],
                ),
            ],
            references=[
                Reference(
                    card_id="c2",
                    record_id="r2",
                    key="never2020",
                    title="Never cited",
                    year=2020,
                ),
                Reference(
                    card_id="c1",
                    record_id="r1",
                    key="smith2021",
                    title="Salary and tenure",
                    year=2021,
                    doi="10.1000/x_1",
                    authors=[f"Author{i}" for i in range(8)],
                    journal="Journal of Pay",
                ),
            ],
            facts={
                "H1.estimate": _fact("H1.estimate", "0.25", "bundle:/a/value"),
                "H1.interval": _fact("H1.interval", "[0.10, 0.40]", "bundle:/a/ci"),
                "H1.p": _fact("H1.p", "p < 0.001", "bundle:/a/p"),
                "data_rows": _fact("data_rows", "1,200", "snapshot:/s/rows"),
                "unused": _fact("unused", "99", "bundle:/unused"),
            },
        )
    )


def _files() -> dict[str, bytes]:
    figure, axes = plt.subplots(figsize=(3, 2))
    axes.plot([0, 1], [0, 1])
    files = {}
    for ext in ("png", "pdf"):
        buffer = io.BytesIO()
        figure.savefig(buffer, format=ext)
        files[f"figures/F2.{ext}"] = buffer.getvalue()
    plt.close(figure)
    return files


def test_markdown_prints_fact_text_and_drops_claim_tokens():
    text = markdown(_document())
    assert "We estimate 0.25 with interval [0.10, 0.40] [1]" in text
    assert "{{" not in text
    assert "[1], see Figure 1" in text  # the claim and point tokens render as nothing
    assert "see Figure 1 and Table 1, also Supplementary Table 1." in text
    assert "![Figure 1](figures/F2.png)" in text
    assert "*Figure 1. Estimate 0.25 of H1.*" in text
    assert "Estimate \\| CI" in text


def test_markdown_lists_only_cited_references_with_six_authors():
    text = markdown(_document())
    references = text.split("## References")[1].split("## Numbers")[0]
    assert "[1] Author0, Author1, Author2, Author3, Author4, Author5 et al. (2021)." in references
    assert "Salary and tenure. Journal of Pay. https://doi.org/10.1000/x_1" in references
    assert "Never cited" not in references


def test_two_quotes_of_one_record_cite_it_once_and_a_later_cite_prints_again():
    text = markdown(
        _document("Pay {{cite:c1#effect1}} {{cite:c1#design}}. Again {{cite:c1#effect1}}.")
    )
    body = text.split("## References")[0]
    assert "Pay [1]. Again [1]." in body


def test_markdown_appendix_lists_referenced_facts_in_order_of_use():
    text = markdown(_document())
    appendix = text.split("## Numbers and their sources")[1]
    assert "| H1.estimate | 0.25 | bundle:/a/value |" in appendix
    assert "| data_rows | 1,200 | snapshot:/s/rows |" in appendix
    assert "unused" not in appendix
    assert (
        appendix.index("H1.estimate") < appendix.index("H1.interval") < appendix.index("data_rows")
    )


def test_latex_links_every_number_to_its_source_row():
    source = latex(_document())
    assert "\\hyperlink{fact:H1.estimate}{0.25}" in source
    assert "\\hypertarget{fact:H1.estimate}" in source
    assert "\\hyperlink{fact:data_rows}{1,200}" in source
    assert "\\hyperlink{ref:1}{[1]}" in source
    assert "\\hyperref[fig:F2]{Figure 1}" in source
    assert "\\includegraphics[width=\\linewidth]{figures/F2.pdf}" in source
    assert "\\label{fig:F2}" in source
    assert "\\label{tab:S1}" in source
    assert "\\bibitem[1]{smith2021}" in source
    assert "Never cited" not in source


def test_latex_supplement_resets_counters_with_s_prefix():
    source = latex(_document())
    supplement = source.index("\\renewcommand{\\thetable}{S\\arabic{table}}")
    assert source.index("\\label{tab:T1}") < supplement < source.index("\\label{tab:S1}")
    assert "\\setcounter{table}{0}" in source


def test_latex_escapes_special_characters():
    assert escape("50% & R_2 # {x} ~ ^ \\ $") == (
        "50\\% \\& R\\_2 \\# \\{x\\} \\textasciitilde{} \\textasciicircum{} \\textbackslash{} \\$"
    )
    assert escape("a \u2265 b \u2013 c \u00b1 \u2212") == "a $\\geq$ b -- c $\\pm$ $-$"
    source = latex(_document("Rate 50% & R_2 # done."))
    assert "Rate 50\\% \\& R\\_2 \\# done." in source


def test_bibtex_has_only_cited_references():
    bib = bibtex(_document())
    assert "@article{smith2021," in bib
    assert "never2020" not in bib
    assert "author = {Author0 and Author1" in bib


def test_unknown_fact_raises_key_error():
    document = _document("Broken {{ref:missing.fact}}.")
    with pytest.raises(KeyError):
        markdown(document)
    with pytest.raises(KeyError):
        latex(document)


def test_sources_zip_is_deterministic_and_sorted():
    files = {"b.txt": b"two", "a.txt": b"one", "figures/F2.png": b"png"}
    first = sources_zip(files)
    assert first == sources_zip(dict(reversed(list(files.items()))))
    with zipfile.ZipFile(io.BytesIO(first)) as archive:
        assert archive.namelist() == ["a.txt", "b.txt", "figures/F2.png"]
        assert archive.read("a.txt") == b"one"


def test_compile_pdf_without_engine_returns_reason(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    pdf, reason = compile_pdf("\\documentclass{article}", {})
    assert pdf is None
    assert "tectonic" in reason


needs_tectonic = pytest.mark.skipif(shutil.which("tectonic") is None, reason="tectonic missing")


@pytest.mark.slow
@needs_tectonic
def test_compile_pdf_builds_the_sample_paper():
    document = _document("Rate 50% & R_2 # done, {{ref:H1.p}} and {{ref:data_rows}}.")
    pdf, reason = compile_pdf(latex(document), _files())
    assert reason == ""
    assert pdf is not None and pdf.startswith(b"%PDF")


def _odd_names() -> Document:
    """The sample paper with a fact id built from a column name with TeX specials and a DOI with
    braces and a percent sign."""
    document = _document("Missing {{ref:H1.missing.pay_%#x}} and {{cite:c1}}.")
    odd = _fact("H1.missing.pay_%#x", "12", "bundle:/missing/pay_%#x")
    references = [
        r.model_copy(update={"doi": "10.1000/{x}%1 2"}) if r.card_id == "c1" else r
        for r in document.references
    ]
    return document.model_copy(
        update={"facts": {**document.facts, odd.id: odd}, "references": references}
    )


def test_latex_names_every_link_with_safe_characters_and_links_reach_their_targets():
    source = latex(_odd_names())
    links = set(re.findall(r"\\hyperlink\{([^}]*)\}", source))
    targets = set(re.findall(r"\\hypertarget\{([^}]*)\}", source))
    assert links and links <= targets
    assert all(re.fullmatch(r"[A-Za-z0-9._:-]+", name) for name in links | targets)
    assert r"\url{https://doi.org/10.1000/\%7Bx\%7D\%251\%202}" in source


@pytest.mark.slow
@needs_tectonic
def test_compile_pdf_builds_a_paper_with_tex_specials_in_ids_and_dois():
    pdf, reason = compile_pdf(latex(_odd_names()), _files())
    assert reason == ""
    assert pdf is not None and pdf.startswith(b"%PDF")


@pytest.mark.slow
@needs_tectonic
def test_compile_pdf_reports_the_first_error_of_a_broken_source():
    pdf, reason = compile_pdf("\\documentclass{article}\\begin{document}\\undefinedcommand", {})
    assert pdf is None
    assert reason and len(reason) <= 300


def test_every_column_of_a_table_has_room_for_its_longest_word():
    wants, needs, capacity = [40, 12, 30, 6], [11, 13, 6, 9], 92
    shares = [
        float(m) for m in re.findall(r"p\{([0-9.]+)\\dimexpr", _columns(wants, needs, capacity))
    ]
    assert len(shares) == 4 and abs(sum(shares) - 1) < 0.01
    assert all(share * capacity >= need - 0.5 for share, need in zip(shares, needs, strict=True))


def test_a_comparison_sign_stays_on_the_line_of_its_number():
    assert _glued("p < 0.001") == "p <~0.001"
    assert _glued("\u2265 0.5") == r"$\geq$~0.5"
    assert _glued("50% of a_b") == r"50\% of a\_b"
