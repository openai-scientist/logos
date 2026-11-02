from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import build_evidence
from logos_writing.render import bibtex, escape, paragraph_latex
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
