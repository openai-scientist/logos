"""The current phase is a recorded fact: the phase of the last ``PhaseEntered``, else the choice of
data, then the intake once there is a data version. The phases are best done in order: a change
forward goes to the next phase once the minimum holds, and writes a summary of the phase left
and the phase entered; each condition past the minimum not met becomes a limitation that reaches
the handoff. Nothing moves by itself."""

import pytest

from logos_data import phase_plan
from logos_dataset import handoff, phases
from logos_dataset.cleaning import Cleaning
from logos_dataset.dictionary import declare_one_row_per_case
from tests.bank_like import bank_like, checked_bank
from tests.phasing import progress


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    return checked_bank(tmp_path_factory.mktemp("bank"), bank_like(n=400))


def _fresh(bank) -> Cleaning:
    from logos_data.record import MemoryRecord

    record, version = bank
    copy = MemoryRecord()
    copy.lines, copy.raws, copy.tier1 = list(record.lines), record.raws, record.tier1
    return Cleaning(copy, version)


def _current(phases) -> dict:
    (now,) = [p for p in phases if p["current"]]
    return now


def test_with_a_data_version_it_is_in_the_intake_and_each_phase_has_goal_and_exit(bank):
    phases = progress(_fresh(bank))
    assert len(phases) == 9 and _current(phases)["key"] == "intake"
    now = [p["key"] for p in phases].index("intake")
    for at, phase in enumerate(phases):
        assert phase["value"] == handoff.GOALS[phase["key"]]
        assert [c["key"] for c in phase["exit"]] == [k for k, _ in handoff.EXITS[phase["key"]]]
        done = all(c["met"] for c in phase["exit"])
        assert (phase["state"] == "done") is (done and at <= now)
        assert all(c["state"] in phase_plan.STATES and c["why"] for c in phase["exit"])
        assert phase["decision"] in ("complete", "open", "blocked")
    understand = next(p for p in phases if p["key"] == "understand")
    states = {c["key"]: c["state"] for c in understand["exit"]}
    # the outcome is named by the check; no column has a meaning yet, no unit, no context:
    # each is "unknown", never a pass for lack of evidence
    assert states == {
        "columns_read": "unknown",
        "unit_settled": "unknown",
        "context_settled": "unknown",
        "timing_read": "na",  # no document times a column yet
        "outcome_decided": "pass",
    }
    survey = next(p for p in phases if p["key"] == "survey")
    assert {c["key"]: c["state"] for c in survey["exit"]}["checks_ran"] == "pass"


def test_rows_in_time_order_are_kept_in_order_and_a_random_seal_says_it_mixes_periods(tmp_path):
    from logos_data.objects import Constraint, DatasetVersion
    from logos_data.record import MemoryRecord
    from logos_dataset.dictionary import declare_time_order
    from logos_dataset.seal import SEAL_MIXES_PERIODS
    from logos_dataset.study import check

    path = tmp_path / "bank.csv"
    bank_like(n=300).to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", positive="yes", seal_text="random:0.2")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    declare_time_order(cleaning, "the codebook says the rows are ordered by date", "agent:a")
    kept = [c for c in record.items(Constraint) if c.kind == "keep_row_order"]
    assert kept and kept[0].value["reason"].startswith("the codebook")
    assert any(x.kind == SEAL_MIXES_PERIODS for x in cleaning.limitations())
    assert any(c["kind"] == "keep_row_order" for c in handoff.constraints(cleaning))


def test_a_condition_met_after_the_study_moved_on_leaves_the_label(bank):
    """Each condition left unmet is told once, and no more once the work it asked for is done."""
    from logos_data.objects import Limitation

    cleaning = _fresh(bank)
    later = dict.fromkeys(dict(handoff.EXITS["understand"]), "later")
    for to in ("understand", "survey"):
        now = progress(cleaning)
        phases.PLAN.move(cleaning.record, now, to, by="ana", summary="On.", reasons=later)

    def told():
        return [x["text"] for x in handoff.handoff(cleaning)["limitations"]
                if x["kind"] == handoff.PHASE_EXIT]  # fmt: skip

    before = told()
    unit = dict(handoff.EXITS["understand"])["unit_settled"]
    assert len(before) == len(set(before)) and sum(unit in t for t in before) == 1
    assert not list(cleaning.record.items(Limitation))
    declare_one_row_per_case(cleaning, by="ana")
    assert before != told() and not any(unit in t for t in told())
    left = {c["name"]: c for x in handoff.handoff(cleaning)["readiness"]["levels"]
            for c in x["conditions"]}["phase_exits_met"]  # fmt: skip
    assert unit not in left["why"] and left["holds"] is (not told())
