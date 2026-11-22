
from logos_contract.handoff import AnalysisPlan, Lock, content_hash
from logos_engine.decisions import record_review
from logos_engine.harness import Actor

from logos_experiment_design import handoff, items, ledger
from logos_experiment_design.plan import assemble
from tests.support import world


def test_the_lock_pins_the_plan_the_programs_and_the_goldens(locked):
    _, ws = locked
    lock = handoff.build_lock(ws)
    assert isinstance(lock, Lock) and lock.locked_by == "researcher"
    plan = assemble(ws)
    assert lock.spec_hash == content_hash(plan) and isinstance(plan, AnalysisPlan)
    assert lock.snapshot_version == 1 and lock.split_digest == "e" * 64
    assert len({lock.program_hash, lock.golden_outputs_hash}) == 2
    assert items.check_lock(ws).ok
    assert all(items.CONTRACT[i].check(ws).ok for i in range(len(items.CONTRACT)))


def test_final_review_keeps_its_findings_without_changing_the_locked_plan():
    ctx, ws = world.filled("lock")
    assert world.call(ctx, ws, "lock_plan")["ok"]
    approved = assemble(ws)
    lock = handoff.build_lock(ws)
    assert lock is not None
    finding = {
        "verification": "confirmed",
        "anchor": "Limits of generalization",
        "evidence": "The sample has no rural observations.",
        "severity": "minor",
    }
    assert record_review(ws, {"findings": [finding]}, ledger.STAGE)
    assert ledger.records(ws)[-1].kind == "review_finding"
    assert assemble(ws) == approved
    assert handoff.build_lock(ws) == lock

    revised = [row.model_dump(mode="json") for row in ledger.records(ws)]
    revised[0]["reason"] = "A new rationale added after the lock."
    ws.put(ledger.OBJECT, revised, Actor.code)
    assert not items.check_lock(ws).ok
    assert handoff.build_lock(ws) is None
