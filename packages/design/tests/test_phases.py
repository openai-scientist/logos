from dataclasses import replace

import pytest

from logos_design.fill import fill
from logos_design.model import Critique, CritiqueItem, DryRun
from logos_design.phases import PLAN, Member, Progress, rows
from logos_design.problems import Problem
from tests.fixtures import bank_data, bank_decisions, bank_question


def _protocol(**changes):
    return fill(bank_question(**changes), bank_data(), bank_decisions()).protocol


def test_empty_record_has_unknown_exits():
    progress = PLAN.progress(rows(Progress()), PLAN.first)
    assert [p["key"] for p in progress] == [
        "estimand",
        "analysis",
        "decision",
        "robustness",
        "dry_run",
        "lock",
    ]
    assert all(c["state"] == "unknown" for phase in progress for c in phase["exit"])


def test_family_uses_slowest_design_and_counts_evidence():
    protocol = _protocol()
    fast = Member("first", protocol)
    slow = Member(
        "second",
        protocol,
        problems=(
            Problem(
                code="EX-ED-04",
                field="features",
                message="Forbidden column",
            ),
        ),
    )
    row = rows(Progress((fast, slow)))["estimand"]
    assert row.criteria["forbidden"].state == "fail"
    assert row.criteria["forbidden"].evidence["designs"] == ["second"]
    assert row.counts["counts"]["forbidden"] == 1


def test_explore_skips_dry_run():
    protocol = _protocol(question_type="explore")
    row = rows(Progress((Member("explore", protocol),)))["dry_run"]
    assert not row.applicable and row.why_not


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
        sesoi_by_researcher=True,
        reasons=True,
        critiqued=True,
        locked=True,
        evidence={"design.decided": "record-1"},
    )


def test_complete_family_reads_every_exit_from_evidence():
    progress = PLAN.progress(
        rows(Progress((_complete(),), package=True, package_id="package-1")), "lock"
    )
    assert all(c["state"] == "pass" for phase in progress for c in phase["exit"])
    assert progress[-1]["counts"]["locked"] == 1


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
        "estimand": ("EX-ED-26", "estimand"), "columns": ("BR-ED-05", "features"),
        "forbidden": ("EX-ED-04", "features"), "rows": ("EX-ED-03", "validation"),
        "configs": ("BR-ED-03", "arms"), "rule": ("BR-ED-04", "analysis.rule"),
        "power": ("EX-ED-28", "diagnosis"), "ceiling": ("EX-ED-06", "level"),
        "sensitivity": ("EX-ED-33", "analysis.sensitivity"),
    }  # fmt: skip
    if key in codes:
        code, field = codes[key]
        attributes["problems"] = (Problem(code=code, field=field, message="Planted blocker"),)
    elif key == "signals":
        protocol["question"] = bank_question(hypothesis={"columns": {"predictors": ["omitted"]}})
    elif key == "rivals":
        protocol["question"] = bank_question(rivals=["Unanswered competing explanation"])
    elif key in ("dry_run", "aligned", "leakage", "budget"):
        changes = {
            "dry_run": {"status": "failed"},
            "aligned": {"status": "mismatch"},
            "leakage": {"status": "leak"},
            "budget": {"over_budget": True},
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
    elif key not in ("package", "requests"):
        attributes[key] = False
    member = replace(member, protocol=p.model_copy(update=protocol), **attributes)
    open_requests = ("request-1",) if key == "requests" else ()
    outcomes = rows(Progress((member,), package=key != "package", open_requests=open_requests))
    (criterion,) = [row.criteria[key] for row in outcomes.values() if key in row.criteria]
    assert criterion.state == "fail"


def test_rule_codes_have_a_phase_owner():
    import ast
    from pathlib import Path

    import logos_design
    from logos_design.phases import PROBLEM_EXIT

    keys = {exit.key for phase in PLAN.phases for exit in phase.exits}
    emitted = {
        keyword.value.value
        for path in Path(logos_design.__file__).parent.glob("*.py")
        for keyword in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(keyword, ast.keyword)
        and keyword.arg == "code"
        and isinstance(keyword.value, ast.Constant)
        and isinstance(keyword.value.value, str)
        and keyword.value.value.startswith(("BR-ED-", "EX-ED-"))
    }
    assert emitted <= PROBLEM_EXIT.keys()
    assert set(PROBLEM_EXIT.values()) <= keys
