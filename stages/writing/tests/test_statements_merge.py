"""The statement writer sends only what it changes: a statement of its own an earlier answer gave
stays as last given when a later answer leaves it out, and goes only when it withdraws it. RUN-F44D
lost its gaps because a repair turn sent only the statements it fixed."""

from __future__ import annotations

from logos_writing.steps.axis import RegistryOut, StatementOut, merged


def _st(sid: str, type_: str = "gap", text: str = "Prior studies leave this open.") -> StatementOut:
    return StatementOut(statement_id=sid, type=type_, status="proposed", text=text)


def test_a_statement_a_later_answer_leaves_out_stays_as_last_given():
    kept = {"GAP1": _st("GAP1"), "C1": _st("C1", "conclusion", "The results suggest it.")}
    later = RegistryOut(statements=[_st("C1", "conclusion", "The results suggest it, here.")])
    whole = merged(later, kept, seeds=["Q1"])
    by = {s.statement_id: s for s in whole.statements}
    assert set(by) == {"GAP1", "C1"}
    assert by["C1"].text == "The results suggest it, here."  # the later wording wins


def test_a_withdrawn_statement_is_gone_and_a_fixed_one_is_codes():
    kept = {"GAP1": _st("GAP1"), "GAP2": _st("GAP2"), "Q1": _st("Q1", "question", "Why?")}
    later = RegistryOut(
        statements=[_st("C1", "conclusion", "The results suggest it.")], withdrawn=["GAP2"]
    )
    ids = {s.statement_id for s in merged(later, kept, seeds=["Q1"]).statements}
    assert ids == {"C1", "GAP1"}
