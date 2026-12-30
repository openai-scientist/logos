"""What the data calls for is decided, with why, or says it waits."""

import pytest

from logos_data.objects import Look
from logos_dataset.cleaning import CleaningError
from logos_dataset.context import add_range_check
from logos_dataset.handoff import handoff
from logos_dataset.runs import add_run
from tests.bank_like import bank_like
from tests.test_phase_contract import _study


def test_an_approved_step_another_needs_is_withdrawn_after_it(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400), outcome="y")
    made = []
    for kind, columns, params in (
        ("to_missing", ["pdays"], {"values": [999], "reason": "not_applicable"}),
        ("map_values", ["pdays__not_applicable"], {"mapping": {"True": "never"}}),
    ):
        step = cleaning.propose(kind, columns, params, reason="r", by="agent:a")
        assert cleaning.approve(step.id, "ana", "r").step.state == "approved"
        made.append(step.id)
    with pytest.raises(CleaningError, match=made[1]):
        cleaning.reject(made[0], "ana", "r")
    for step_id in reversed(made):
        cleaning.reject(step_id, "ana", "r")
    assert cleaning.recipe() == []


def test_the_positive_class_is_declared_without_a_look_and_reaches_the_handoff(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400))
    with pytest.raises(CleaningError, match="declare the outcome first"):
        cleaning.declare_positive("yes")
    cleaning.declare_outcome("y")
    from logos_data.objects import Look

    looks = len(list(cleaning.record.items(Look)))
    cleaning.declare_positive("yes")
    assert len(list(cleaning.record.items(Look))) == looks  # their word, no read of cells
    assert handoff(cleaning)["positive_class"] == "yes"

@pytest.mark.parametrize("said_after", [False, True])
def test_the_positive_class_keeps_its_meaning_through_a_change_of_codes(tmp_path, said_after):
    frame = bank_like(n=400)
    frame["y"] = frame["y"].map({"no": "1", "yes": "2"})  # 1: no, 2: subscribed
    cleaning = _study(tmp_path, frame, outcome="y")

    if not said_after:
        cleaning.declare_positive("2")
    step = cleaning.propose("map_values", ["y"], {"mapping": {"1": "0", "2": "1"}},
                            reason="the codebook", by="agent:a")  # fmt: skip
    cleaning.approve(step.id, "ana", "the codebook")
    if said_after:
        cleaning.declare_positive("1")  # as the table writes it now
    assert handoff(cleaning)["positive_class"] == "1"
    assert cleaning.positive_raw() == "2"  # as the uploaded table writes it, which the suite reads


def test_what_rests_on_the_outcome_says_it_read_it(tmp_path):
    cleaning = _study(tmp_path, bank_like(n=400).assign(y=range(400)), outcome="y")
    run = add_run(cleaning.record, command="python3 a.py", image="test", status="ok",
                  version_id=cleaning.version.id, tables={}, output={"n": 3},
                  reads_outcome=True)  # fmt: skip
    found = cleaning.add_finding(name="odd", kind="odd", columns=["job"], evidence_id=run.id)
    assert cleaning.reads_outcome(found.id)
    looks = cleaning.record.count(Look)
    own = {"kind": "reasoning", "said": "no more than 50"}
    ranged = add_range_check(cleaning, column="y", low=0, high=50, source=own,
                             evidence=[run.id], reason="Above the range.")  # fmt: skip
    assert ranged.reads_outcome and cleaning.record.count(Look) == looks + 1
