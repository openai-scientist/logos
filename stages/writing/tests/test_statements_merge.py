"""The statement writer sends only what it changes: a statement of its own an earlier answer gave
stays as last given when a later answer leaves it out, and goes only when it withdraws it. RUN-F44D
lost its gaps because a repair turn sent only the statements it fixed."""

from __future__ import annotations

import json
from types import SimpleNamespace

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import Obligation, build_evidence
from logos_writing.paper import (
    Frame,
    exploratory_keys,
    foreign_verdict_problems,
    unmet_words,
)
from logos_writing.steps.axis import (
    RegistryOut,
    StatementOut,
    back_to_draft,
    case_background,
    finding_pairs,
    merged,
)
from logos_writing.steps.common import ledger_lines
from logos_writing.tokens import TypedNumbers, typed_number_problems

from .support.data import erp_bytes


def _st(sid: str, type_: str = "gap", text: str = "Prior studies leave this open.") -> StatementOut:
    return StatementOut(statement_id=sid, type=type_, status="proposed", text=text)


def test_a_statement_a_later_answer_leaves_out_stays_as_last_given():
    kept = {"GAP1": _st("GAP1"), "C1": _st("C1", "conclusion", "The results suggest it.")}
    later = RegistryOut(statements=[_st("C1", "conclusion", "The results suggest it, here.")])
    whole = merged(later, kept)
    by = {s.statement_id: s for s in whole.statements}
    assert set(by) == {"GAP1", "C1"}
    assert by["C1"].text == "The results suggest it, here."  # the later wording wins


def test_a_withdrawn_statement_is_gone_and_a_fixed_one_keeps_the_words_it_was_given():
    kept = {"GAP1": _st("GAP1"), "GAP2": _st("GAP2"), "H1": _st("H1", "hypothesis", "A < B.")}
    later = RegistryOut(
        statements=[_st("C1", "conclusion", "The results suggest it.")], withdrawn=["GAP2"]
    )
    by = {s.statement_id: s for s in merged(later, kept).statements}
    assert set(by) == {"C1", "GAP1", "H1"}
    assert by["H1"].text == "A < B."


def test_a_fixed_statement_whose_words_broke_a_rule_goes_back_to_a_draft_that_can_stand():
    kept = {x: _st(x, "limitation") for x in ("LIM-L3", "LIM-L5", "LIM-condition-2")}
    problems = ["statement LIM-L3: typed numbers 72", "statement LIM-condition-2: it cites X"]
    # LIM-condition-2's draft cannot stand, so its last words stay and are refused again
    assert back_to_draft(kept, problems, drafts=["LIM-L3", "LIM-L5"]) == ["LIM-L3"]


def test_a_conclusion_is_paired_with_each_finding_it_is_drawn_from_as_printed():
    c1 = StatementOut(
        statement_id="C1",
        type="conclusion",
        status="proposed",
        text="Ranking differs between the models.",
        links_from=["F1", "F3", "N-P1", "F9"],
    )
    registry = {
        "F1": _st("F1", "finding", "A had a lower error than B."),
        "F3": _st("F3", "finding", "It prints {{gone}}."),
        "N-P1": _st("N-P1", "note"),
        "C1": c1,
    }
    pairs = finding_pairs([c1, _st("GAP1")], registry, ledger={})
    assert [(p["statement_id"], p["span_id"]) for p in pairs] == [("C1", "FINDING:F1")]
    assert pairs[0]["source_sentence"] == "A had a lower error than B."


def test_a_figure_of_the_source_may_be_said_in_words():
    text = "Ahn et al. (2026) reported it for all four algorithms in all 50 splits."
    assert typed_number_problems(text, {}, TypedNumbers(), {"4", "50"}) == []
    assert typed_number_problems(text, {}, TypedNumbers(), {"50"}) == ["four"]


def _verdicts(second: str):
    def word(v: str):
        return SimpleNamespace(kind="word", value=v)

    judged = [
        SimpleNamespace(hypothesis_id="H2", analysis_ids=["A6"]),
        SimpleNamespace(hypothesis_id="H3", analysis_ids=["A9"]),
    ]
    ledger = {"H2.verdict": word("equivalent"), "H3.verdict": word(second)}
    return SimpleNamespace(evidence=SimpleNamespace(judgements=judged), ledger=ledger)


def test_a_verdict_beside_anothers_values_is_told_the_way_its_other_rule_allows():
    text = "The difference was {{A6}}; H2 and H3 were {{H2.verdict}}."
    same = foreign_verdict_problems(text, _verdicts("equivalent"))
    assert len(same) == 1 and "leave H3 to the sentence that reports the values" in same[0]
    other = foreign_verdict_problems(text, _verdicts("not shown"))
    assert len(other) == 1 and "a clause after “whereas”" in other[0]


def test_the_ledger_says_which_rechecks_the_plan_made():
    evidence = build_evidence(ExperimentResultPackage.model_validate(json.loads(erp_bytes())))
    planned = [
        c.comparison_id
        for c in evidence.pkg.results.comparisons
        if c.role == "robustness" and c.comparison_id not in exploratory_keys(evidence)
    ]
    lines = {x.split(" = ", 1)[0]: x for x in ledger_lines(evidence)}
    assert planned and all("a recheck the locked plan made" in lines[k] for k in planned)
    assert "a recheck the locked plan made" not in lines["A1"]


def test_a_case_whose_context_states_its_intent_says_it_once():
    def case(context: str, intent: str):
        return SimpleNamespace(context=context, intent=SimpleNamespace(text=intent))

    said = "Tutors decide whom to call each term."
    assert case_background(case(f"{said} The data: 90 rows", said)).text.count(said) == 1
    assert case_background(case("Tutors call.", "Choose a list.")).text == (
        "Tutors call. Choose a list."
    )
    assert case_background(case("", "")) is None


def test_an_unmet_limit_says_which_values_meet_it():
    o = Obligation("flag-L1", "flag", "serious: wide", "limitations", [["D-A", "D-B"], ["H2.lo"]])
    assert unmet_words(o) == (
        "limitations: obligation flag-L1 is not met (serious: wide): where the text says it, "
        "print one of {{D-A}}, {{D-B}}; and {{H2.lo}}"
    )


def test_the_word_equivalent_is_the_papers_when_the_record_found_an_equivalence():
    def frame(verdict: str):
        f = _verdicts(verdict)
        f.statements = {
            "F3": _st("F3", "finding", "No clear difference."),
            "BG1": _st("BG1", "background", "Prior studies differ."),
        }
        f.statements["F3"].keys = ["A9", "H3.verdict"]
        return f

    def allowed(verdict: str, text: str, *carried: str) -> bool:
        f = frame(verdict)
        f.ledger["H2.verdict"].value = "not shown"
        return Frame.reads_equivalence(f, text, [f.statements[x] for x in carried])

    said = "The two were equivalent in ranking."
    assert allowed("equivalent", said, "F3")
    assert allowed("equivalent", "The two were equivalent ({{A9}}).")
    assert allowed("equivalent", "The same rule would read the constant as equivalent.")
    assert not allowed("equivalent", "The cohorts were equivalent.", "BG1")
    # with no equivalence found, the word is never the paper's
    assert not allowed("not shown", said, "F3")
