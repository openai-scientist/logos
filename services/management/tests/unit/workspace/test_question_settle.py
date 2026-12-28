"""What ``question_settle`` records: whose call it was, and on what it rests."""

from types import SimpleNamespace

import pytest
from logos_data.record import MemoryRecord
from logos_question.handoff import _size
from logos_question.objects import Decision, Sesoi
from logos_question.phases import sensitive_of

from management.workspace.question.agent import Settled, _settled

AGENT, PERSON = "agent:assistant", "person:1"
SIZE = Sesoi(value=5, metric="GPA points", source="what a grant costs")


def settle(record, words=None, **fields):
    item = Settled(because="the columns look so", **fields)
    said = (words, {"subject": ""}) if words else None
    return _settled(record, SimpleNamespace(columns=set()), item, said, AGENT, PERSON)


def test_an_assumption_after_i_do_not_know_is_the_assistants_and_unconfirmed():
    record = MemoryRecord()
    (made,) = settle(record, "I don't know", stop="sensitive", rests_on="assumed", choice="no",
                     reads_as="no", asked="Is it personal?")  # fmt: skip
    assert (made.by, made.known, made.choice) == (AGENT, False, "no")
    assert "I don't know" in made.reason
    assert sensitive_of(record) is True  # the ethics checklist is still asked
    (size,) = settle(record, "no idea", stop="sesoi", subject="q-1", rests_on="assumed",
                     choice="5 points", size=SIZE, asked="What size matters?")  # fmt: skip
    assert (size.by, size.known) == (AGENT, False)


def test_the_researchers_ref_is_their_answer_at_the_same_stop_on_the_same_thing():
    record = MemoryRecord()

    def answered(stop, subject, reads_as=None, choice="yes"):
        return record.append(Decision(stop=stop, subject=subject, choice=choice, by=PERSON,
                                      reads_as=reads_as)).id  # fmt: skip

    goal, sex = answered("goal", "goal"), answered("attribute", "sex", "yes")
    order = answered("row_order", "row_order", "no")
    fields = dict(rests_on="researcher", choice="yes", reads_as="yes")
    with pytest.raises(ValueError, match="at row_order"):
        settle(record, stop="row_order", ref=goal, **fields)
    with pytest.raises(ValueError, match="on origin"):
        settle(record, stop="attribute", subject="origin", ref=sex, **fields)
    with pytest.raises(ValueError, match="reads no"):
        settle(record, stop="row_order", ref=order, **fields)
    (made,) = settle(record, stop="attribute", subject="sex", ref=sex, **fields)
    assert made.known and made.based_on == [sex]


def test_a_size_from_a_source_is_not_given_by_the_researcher():
    record = MemoryRecord()
    held = SimpleNamespace(sesoi=SIZE, id="h-1", question="q-1", based_on=[])
    settle(record, stop="sesoi", subject="q-1", rests_on="source", choice="5 points", size=SIZE,
           ref="sourcecard-1", quote="5 points")  # fmt: skip
    assert "given_by" not in _size(record, held)
    settle(record, "5 points", stop="sesoi", subject="q-1", rests_on="researcher", size=SIZE,
           asked="What size matters?")  # fmt: skip
    assert _size(record, held)["given_by"] == "researcher"
