"""The list of work of each phase: every item has an id, a kind of ``decisions.DECISIONS`` and who
decides it; a phase's list is empty only when every item of it has an outcome, in each of the
nine phases; doing the judgment a phase asks empties it; a prediction with no content states
nothing."""

import pytest

from logos_data import decisions, handoff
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
        own = [i for i in phase["todo"] if i["phase"] == phase["key"]]
        met = all(c["met"] for c in phase["exit"])
        # items without an outcome hold the phase back; a phase ahead with none has not started
        assert not (own and met), phase["key"]
        assert met or own or phase["state"] == "not_started", phase["key"]
        for item in phase["todo"]:
            assert item["id"] and item["kind"] in decisions.DECISIONS
            assert item["doer"] == decisions.DECISIONS[item["kind"]].decider
            assert item["doer"] in ("system", "agent", "researcher", "critic")


def test_every_exit_condition_is_a_kind_of_item_with_who_decides_it():
    keys = {k for exits in handoff.EXITS.values() for k, _ in exits}
    assert keys <= set(decisions.DECISIONS)
    assert set(handoff.ASKED) <= {
        k for k, v in decisions.DECISIONS.items() if v.decider == decisions.RESEARCHER
    }


def test_with_no_data_each_phase_lists_its_unmet_conditions():
    _check(handoff.progress(None))
    _check(handoff.progress(None, chosen=True))
    assert handoff.progress(None, chosen=True)[0]["todo"] == []


def test_the_list_of_each_of_the_nine_phases_is_empty_only_when_it_is_done(bank):
    cleaning = _fresh(bank)
    phases = handoff.progress(cleaning)
    _check(phases)
    kinds = [i["kind"] for i in phases[2]["todo"]]
    assert kinds[0] == "meaning"
    # the meaning of every column, the unit, the context: the meanings leave the list
    for column in [str(c) for c in cleaning.frame.columns]:
        role = "outcome" if column == cleaning.outcome else "measure"
        propose_meaning(cleaning, column=column, meaning="a measure", role=role, by="a")
    phases = handoff.progress(cleaning)
    _check(phases)
    assert not [i for i in phases[2]["todo"] if i["kind"] == "meaning"]
    # every unknown finding classified: the diagnosis is empty
    for item in phases[4]["todo"]:
        if item["kind"] == "classify":
            cleaning.classify(item["finding"], "signal", "read", "ana")
    phases = handoff.progress(cleaning)
    _check(phases)
    assert phases[4]["todo"] == [] and all(c["met"] for c in phases[4]["exit"])
    # a failed entry is an item of its phase, with why
    failed = handoff.progress(cleaning, failed={"verify": "no table"})
    entry = [i for i in failed[7]["todo"] if i["kind"] == "entry"]
    assert entry and entry[0]["reason"] == "no table"


def test_a_prediction_with_no_content_states_nothing():
    record = MemoryRecord()
    record.append(Prediction(seal="s", columns=["a"], sequence=0))
    assert not handoff.stated(record)
    record.append(Prediction(seal="s", columns=["a"], note="a rises with b", sequence=1))
    assert handoff.stated(record)
