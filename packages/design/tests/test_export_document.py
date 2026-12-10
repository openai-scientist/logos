"""The analysis plan is one document: the page the platform shows and the LaTeX the PDF is compiled
from print the same sections, in the same order, with the same values."""

from __future__ import annotations

from logos_design import fill
from logos_design.export import document, latex
from tests.fixtures import bank_data, bank_decisions, bank_question

ADMIN = {
    "title": "H1·a",
    "version": 2,
    "status": "draft",
    "lock_hash": None,
    "designer": "A researcher",
    "approver": None,
    "project": "Test project",
    "history": [{"version": 1, "status": "rejected", "reason": "State the 50% & the $ cost"}],
}


def _protocol():
    return fill(bank_question(), bank_data(), bank_decisions(level="exploration")).protocol


def test_the_document_holds_every_section_of_the_plan_in_order():
    doc = document(_protocol(), ADMIN)
    assert [s["id"] for s in doc["sections"]] == [
        "admin",
        "question",
        "data",
        "matrix",
        "validation",
        "metrics",
        "rule",
        "sensitivity",
        "precision",
        "leakage",
        "dry_run",
        # the outputs of the nine steps (ed-1.2)
        "columns",
        "strategy",
        "if_then",
        "margin",
        "diagnosis",
        "robustness",
        # step 5 written out: how each result is read, the figures (no family: one hypothesis)
        "readings",
        "figures",
        # the rest of a statistical analysis plan: missing data, subgroups, the tables
        "missing",
        "subgroups",
        "estimator",
        "tables",
        "choices",
        "critique",
        "contract",
        "statement",
    ]
    assert not doc["locked"] and doc["question"] == bank_question().text
    for section in doc["sections"]:
        assert section["blocks"], section["id"]
        for block in section["blocks"]:
            assert block["type"] in {"pairs", "table", "text", "list", "quote", "subhead"}


def test_the_latex_prints_the_same_sections_and_escapes_what_people_typed():
    p = _protocol()
    doc = document(p, ADMIN)
    tex = latex(p, ADMIN)
    titles = [line for line in tex.splitlines() if line.startswith("\\section{")]
    assert len(titles) == len(doc["sections"])
    assert "50\\% \\& the \\$ cost" in tex
    assert "Not locked." in tex
    # the matrix the page shows is the matrix the PDF prints
    matrix = next(s for s in doc["sections"] if s["id"] == "matrix")["blocks"][0]
    for row in matrix["rows"]:
        assert f"{row[0]} & " in tex
    # inline marks become LaTeX, never literal stars or backticks
    assert "**" not in tex and "`" not in tex
    assert "\\textbf{Exploration}" in tex


def test_a_locked_plan_drops_the_draft_banner_and_prints_no_hash():
    p = _protocol()
    locked = {**ADMIN, "status": "committed", "lock_hash": "ab" * 32}
    doc = document(p, locked)
    assert doc["locked"] and doc["lock_hash"] == "ab" * 32
    tex = latex(p, locked)
    # the readable plan says it is locked; the hash is for machines (the JSON), never printed
    assert "Not locked." not in tex and "abababababab" not in tex and "locked" in tex
