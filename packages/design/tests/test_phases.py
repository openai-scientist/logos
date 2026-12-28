from dataclasses import replace

import pytest

from logos_design.fill import fill
from logos_design.model import Critique, CritiqueItem, DryRun, LookFact, Sealed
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
                code="COLUMN_FORBIDDEN",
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
        reasons=True,
        critiqued=True,
        locked=True,
        evidence={"design.decided": "record-1"},
    )


def test_complete_family_reads_every_exit_from_evidence():
    progress = PLAN.progress(rows(Progress((_complete(),))), "lock")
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
        "estimand": ("INPUT_NOT_OFFICIAL", "estimand"), "columns": ("COLUMN_UNKNOWN", "features"),
        "forbidden": ("COLUMN_FORBIDDEN", "features"), "rows": ("DATA_FACT_MISSING", "validation"),
        "configs": ("DECISION_INVALID", "arms"), "rule": ("POWER_TOO_LOW", "analysis.rule"),
        "power": ("PRECISION_TOO_LOW", "diagnosis"), "ceiling": ("LEVEL_ABOVE_CEILING", "level"),
        "sensitivity": ("GROUPS_UNBALANCED", "analysis.sensitivity"),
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
    elif key != "requests":
        attributes[key] = False
    member = replace(member, protocol=p.model_copy(update=protocol), **attributes)
    open_requests = ("request-1",) if key == "requests" else ()
    outcomes = rows(Progress((member,), open_requests=open_requests))
    (criterion,) = [row.criteria[key] for row in outcomes.values() if key in row.criteria]
    assert criterion.state == "fail"


def test_every_problem_code_belongs_to_a_phase_exit():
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
        and keyword.value.value.isupper()
    }
    assert emitted and emitted <= PROBLEM_EXIT.keys()
    assert set(PROBLEM_EXIT.values()) <= keys


def test_a_look_before_the_seal_leaves_an_exploration_open_and_a_confirmation_named_and_held():
    """Bench run 1221-175708-f7f0: four checks of the data stage read the outcome before the seal,
    and the design could leave Analysis at no level, with no word of what read the rows."""
    data = bank_data().model_copy(
        update={
            "sealed": Sealed(id="seal-1", method="tail_by_order", rows=10788, spent=True),
            "looks": [LookFact(columns=["y"], part="all", check="outcome_profile")],
        }
    )
    seen = data.sealed_seen()
    assert "outcome_profile" in seen

    def leave(level):
        protocol = _protocol().model_copy(update={"level": level})
        member = replace(
            _complete(), protocol=protocol, sealed=False, sealed_seen=seen, locked=None
        )
        progress = PLAN.progress(rows(Progress((member,))), "analysis")
        return next(c for p in progress for c in p["exit"] if c["key"] == "sealed")

    exploration, confirmation = leave("exploration"), leave("confirmation")
    assert exploration["state"] == "pass" and "outcome_profile" in exploration["why"]
    assert "no confirmation can rest on them" in exploration["why"]
    assert confirmation["state"] == "fail" and "outcome_profile" in confirmation["why"]
    assert "set the level to exploration" in confirmation["why"]
    ceiling = fill(bank_question(), data, bank_decisions()).protocol.ceiling
    assert ceiling.level == "exploration"


def test_a_plan_is_repaired_in_whatever_phase_the_fault_shows():
    from logos_design.phases import PLAN

    for phase in ("estimand", "dry_run", "lock"):
        refused = PLAN.tools_refused(phase)
        assert not {"design_decide", "design_dry_run"} & set(refused)


def _walk(record, *moves, ready=True, by="agent:a"):
    """Moves of the assistant on a plan whose conditions all hold, or whose rehearsal does not."""
    from logos_data.phase_plan import Row, check

    def progress():
        return PLAN.progress({
            p.key: Row({e.key: check(ready or p.key != "dry_run", "held", "open")
                        for e in p.exits})
            for p in PLAN.phases
        }, PLAN.current(record))  # fmt: skip

    note = ""
    for to in moves:
        note = PLAN.back_note(record, progress(), to)
        PLAN.move(record, progress(), to, by=by, summary="done", reason="to mend it")
    return note


def test_after_a_review_the_plan_is_mended_once_and_goes_straight_to_what_runs_again():
    from logos_data.objects import Limitation
    from logos_data.record import MemoryRecord

    record = MemoryRecord()
    with pytest.raises(ValueError, match="in order: Estimand goes on to Analysis next"):
        _walk(record, "decision")
    _walk(record, "analysis", "decision")
    _walk(record, "analysis", by="user:r")
    # left only by going back: not done, so not passed over
    with pytest.raises(ValueError, match="in order: Analysis goes on to Decision next"):
        _walk(record, "robustness")
    _walk(record, "decision", "robustness", "dry_run", "lock")
    record.append(Limitation(id="review-1", kind="design.critique", text=""))
    _walk(record, "analysis")
    with pytest.raises(ValueError, match="Dry run next"):  # the changed plan is not rehearsed
        _walk(record, "lock", ready=False)
    _walk(record, "dry_run", "lock")
    assert "nothing new came" in _walk(record, "analysis")  # told, and the move is made
    assert PLAN.current(record) == "analysis"
    _walk(record, "lock")
    record.append(Limitation(id="review-2", kind="design.critique", text=""))
    assert _walk(record, "analysis") == ""
    _walk(record, "lock")
    assert PLAN.current(record) == "lock"


@pytest.mark.parametrize(
    "value, said",
    [(None, "are one independent unit"), ({"repeats": False}, "one row, one unit")],
)
def test_the_estimand_speaks_of_repeated_units_only_where_a_unit_repeats(value, said):
    from logos_design.model import HandedRule

    data = bank_data()
    rule = HandedRule(kind="split_by_group", columns=["client"], value=value)
    data = data.model_copy(update={"constraints": [*data.constraints, rule]})
    made = fill(bank_question(), data, bank_decisions()).protocol
    assert said in made.estimand.model_dump_json()
