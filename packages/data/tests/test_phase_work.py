"""The list of work of each phase: every item has an id, a kind and who does it (``DOERS``, one
source beside ``EXITS``); a list is empty only when the phase's exit conditions hold, in each of
the nine phases; doing the judgment a phase asks empties it; a prediction with no content states
nothing."""

import pytest

from logos_data import handoff
from logos_data.dictionary import propose_meaning
from logos_data.objects import Prediction
from logos_data.record import MemoryRecord
from tests.bank_like import bank_like, checked_bank
from tests.test_phases import _fresh


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    return checked_bank(tmp_path_factory.mktemp("bank"), bank_like(n=400))


def _check(phases) -> None:
    assert len(phases) == 9
    for phase in phases:
        met = all(c["met"] for c in phase["exit"])
        assert bool(phase["todo"]) or met, phase["key"]
        if not met:
            assert phase["todo"], phase["key"]
        for item in phase["todo"]:
            assert item["id"] and item["doer"] == handoff.DOERS[item["kind"]]
            assert item["doer"] in ("system", "agent", "researcher")


def test_every_exit_condition_and_kind_of_item_has_who_does_it():
    keys = {k for exits in handoff.EXITS.values() for k, _ in exits}
    assert keys <= set(handoff.DOERS)
    assert set(handoff.ASKED) <= {k for k, v in handoff.DOERS.items() if v == "researcher"}


def test_with_no_data_each_phase_lists_its_unmet_conditions():
    _check(handoff.progress(None))
    _check(handoff.progress(None, chosen=True))
    assert handoff.progress(None, chosen=True)[0]["todo"] == []


def test_the_list_of_each_of_the_nine_phases_is_empty_only_when_it_is_done(bank):
    cleaning = _fresh(bank)
    phases = handoff.progress(cleaning)
    _check(phases)
    understand = phases[2]["todo"]
    kinds = [i["kind"] for i in understand]
    assert kinds[0] == "meaning" and any(k.startswith("timing") for k in kinds)
    # the meanings and the timing of every column: the phase of understanding is empty
    for column in [str(c) for c in cleaning.frame.columns]:
        if column != cleaning.outcome:
            propose_meaning(cleaning, column=column, meaning="a measure", role="measure", by="a")
            handoff.answer_timing(cleaning, column, True, "asked", "ana")
    propose_meaning(
        cleaning, column=cleaning.outcome, meaning="the outcome", role="outcome", by="a"
    )
    phases = handoff.progress(cleaning)
    _check(phases)
    assert phases[2]["todo"] == []
    # every unknown finding classified: the diagnosis is empty
    for item in phases[4]["todo"]:
        if item["kind"] == "classify":
            cleaning.classify(item["id"], "signal", "read", "ana")
    phases = handoff.progress(cleaning)
    _check(phases)
    assert phases[4]["todo"] == [] and all(c["met"] for c in phases[4]["exit"])
    # a failed entry is an item of its phase, with why
    failed = handoff.progress(cleaning, failed={"verify": "no table"})
    assert failed[7]["todo"][0]["kind"] == "entry_failed"
    assert failed[7]["todo"][0]["reason"] == "no table"


def test_a_prediction_with_no_content_states_nothing():
    record = MemoryRecord()
    record.append(Prediction(seal="s", columns=["a"], sequence=0))
    assert not handoff.stated(record)
    record.append(Prediction(seal="s", columns=["a"], note="a rises with b", sequence=1))
    assert handoff.stated(record)
