
from logos_contract.handoff import AnalysisPlan, Lock, content_hash

from logos_experiment_design import handoff, items
from logos_experiment_design.plan import assemble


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
