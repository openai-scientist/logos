from dataclasses import replace

import pytest

from logos_design.fill import fill
from logos_design.model import Critique, CritiqueItem, DryRun
from logos_design.phases import PLAN, Member, Progress, rows
from logos_design.problems import Problem
from tests.fixtures import bank_data, bank_decisions, bank_question


def _protocol(**changes):
    return fill(bank_question(**changes), bank_data(), bank_decisions()).protocol


def _complete():
    p = _protocol()
    p = p.model_copy(
        update={
            "dry_run": DryRun(
                plan_hash="plan", run_function_sha256="code", status="passed", rows=64
            ),
            "diagnosis": p.diagnosis.model_copy(update={"method": "analytic"}),
            "critique": Critique(plan_hash="plan", independent=True),
        }
    )
    return Member(
        "complete",
        p,
        status="committed",
        sealed=True,
        reasons=True,
        critiqued=True,
        locked=True,
        evidence={"design.decided": "record-1"},
    )


@pytest.mark.parametrize(
    "key",
    [e.key for phase in PLAN.phases for e in phase.exits],
)
def test_failure_is_read_from_the_condition_evidence(key):
    member = _complete()
    p = member.protocol
    protocol = {}
    attributes = {}
    codes = {
        "estimand": ("INPUT_NOT_OFFICIAL", "estimand"), "columns": ("COLUMN_UNKNOWN", "features"),
        "forbidden": ("COLUMN_FORBIDDEN", "features"), "rows": ("DATA_FACT_MISSING", "validation"),
        "configs": ("DECISION_INVALID", "arms"), "rule": ("CHOICE_NOT_ALLOWED", "target"),
        "power": ("SEALED_ROWS_SPENT", "diagnosis"),
        "sensitivity": ("SUBGROUP_INVALID", "subgroups"),
    }  # fmt: skip
    if key in codes:
        code, field = codes[key]
        attributes["problems"] = (Problem(code=code, field=field, message="Planted blocker"),)
    elif key == "signals":
        protocol["question"] = bank_question(hypothesis={"columns": {"predictors": ["omitted"]}})
    elif key == "rivals":
        protocol["question"] = bank_question(rivals=["Unanswered competing explanation"])
    elif key in ("dry_run", "aligned", "leakage"):
        changes = {
            "dry_run": {"status": "failed"},
            "aligned": {"status": "mismatch"},
            "leakage": {"status": "leak"},
        }
        protocol["dry_run"] = p.dry_run.model_copy(update=changes[key])
    elif key in ("answered", "no_blocker"):
        item = CritiqueItem(
            id="item",
            source="critic",
            ref="plan",
            text="An open issue.",
            verdict="fix",
            blocking=True,
        )
        protocol["critique"] = p.critique.model_copy(update={"items": [item]})
    elif key != "requests":
        attributes[key] = False
    member = replace(member, protocol=p.model_copy(update=protocol), **attributes)
    open_requests = ("request-1",) if key == "requests" else ()
    outcomes = rows(Progress((member,), open_requests=open_requests))
    (criterion,) = [row.criteria[key] for row in outcomes.values() if key in row.criteria]
    assert criterion.state == "fail"


def test_every_problem_code_that_can_block_belongs_to_a_phase_exit():
    import ast
    from pathlib import Path

    import logos_design
    from logos_design.phases import PROBLEM_EXIT

    keys = {exit.key for phase in PLAN.phases for exit in phase.exits}
    emitted = {
        keyword.value.value
        for path in Path(logos_design.__file__).parent.glob("*.py")
        for call in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(call, ast.Call)
        and not any(k.arg == "blocking" and ast.unparse(k.value) == "False" for k in call.keywords)
        for keyword in call.keywords
        if keyword.arg == "code"
        and isinstance(keyword.value, ast.Constant)
        and isinstance(keyword.value.value, str)
        and keyword.value.value.isupper()
    }
    assert emitted and emitted <= PROBLEM_EXIT.keys()
    assert set(PROBLEM_EXIT.values()) <= keys
