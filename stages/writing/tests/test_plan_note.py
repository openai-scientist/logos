"""A researcher's note on the paragraph plan changes the plan: the sections it names are
planned again from what they were, and nothing the note does not name is dropped."""

from logos_writing.paper import ParagraphContract
from logos_writing.steps.contracts import dropped_by_mend, sections_named

IDS = ["introduction", "related_work", "results", "discussion", "limitations", "conclusion"]


def test_a_note_names_a_section_by_a_paragraph_of_it_or_by_its_name():
    assert sections_named("results-3 should open on the finding", IDS) == {"results"}
    assert sections_named("Shorten the Related work; keep the rest", IDS) == {"related_work"}
    assert sections_named("The Discussion must not repeat the Results.", IDS) == {
        "discussion",
        "results",
    }
    # A word that only holds a section's name is not its name.
    assert sections_named("State the conclusions more plainly, in fewer words", IDS) == set()
    assert sections_named("Make every paragraph shorter", IDS) == set()


def _paragraph(pid: str, statements: list[str], keys: list[str]) -> dict:
    return {
        "paragraph_id": pid,
        "job": "Says one thing.",
        "moves": ["report"],
        "sentences": [{"role": "evidence", "statements": statements, "keys": keys}],
    }


BEFORE = [
    _paragraph("results-1", ["F1"], ["tab:main", "A1.estimate"]),
    _paragraph("results-2", ["F2"], ["tab:models", "fig:evalue"]),
]


def _after(*paragraphs: dict) -> list[ParagraphContract]:
    return [ParagraphContract.model_validate(p) for p in paragraphs]


def test_a_mend_that_keeps_every_statement_and_exhibit_drops_nothing():
    moved = _after(
        _paragraph("results-1", ["F1", "F2"], ["tab:main", "tab:models"]),
        _paragraph("results-2", [], ["fig:evalue"]),
    )
    assert dropped_by_mend(BEFORE, moved, ["results-1: open on the finding"]) == []


def test_a_mend_that_loses_a_table_or_a_statement_nobody_named_is_sent_back():
    lost = _after(_paragraph("results-1", ["F1"], ["tab:main", "A1.estimate"]))
    problems = dropped_by_mend(BEFORE, lost, ["results-1: open on the finding"])
    assert [p.split(" ")[5] for p in problems] == ["F2,", "fig:evalue,", "tab:models,"]
    # A value key is the writer's to place; only statements and exhibits are held.
    fewer = _after(
        _paragraph("results-1", ["F1"], ["tab:main"]),
        _paragraph("results-2", ["F2"], ["tab:models", "fig:evalue"]),
    )
    assert dropped_by_mend(BEFORE, fewer, ["x"]) == []


def test_what_the_note_or_the_failing_rule_names_may_go():
    lost = _after(_paragraph("results-1", ["F1"], ["tab:main"]))
    told = ["F2 is reported in another section", "leave out fig:evalue and tab:models"]
    assert dropped_by_mend(BEFORE, lost, told) == []


def test_the_planner_is_told_which_statements_rest_on_one_source_sentence():
    from types import SimpleNamespace

    from logos_writing.paper import shared_spans

    statements = {
        "BG1": SimpleNamespace(spans=["mckey#states.1", "kiss2019#states.2"]),
        "GAP1": SimpleNamespace(spans=["mckey#states.1"]),
        "CMP1": SimpleNamespace(spans=["feng2026#states.1"]),
        "F1": SimpleNamespace(spans=[]),
    }
    assert shared_spans(statements) == [
        {"source_sentence": "mckey#states.1", "statements": ["BG1", "GAP1"]}
    ]
    assert shared_spans({"F1": SimpleNamespace(spans=[])}) == []


def test_the_planner_is_told_which_statements_carry_one_result():
    from types import SimpleNamespace

    from logos_writing.paper import shared_values

    statements = {
        "F1": SimpleNamespace(keys=["A1", "A1.ci", "H1.verdict", "tab:main"]),
        "C1": SimpleNamespace(keys=["A1"]),
        "F2": SimpleNamespace(keys=["A2", "A2.ci", "H2.verdict", "tab:main"]),
    }
    # An estimate and its interval are one result; a verdict and a table are no result.
    assert shared_values(statements) == [{"result": "A1", "statements": ["C1", "F1"]}]
