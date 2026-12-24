"""The handoff names every look of the ledger by id, the looks taken after a hypothesis was stated
too. Bench run 1221-125322-ee82: a recheck during the critique read the outcome
(look-9f822f2135c5565b, records.jsonl line 1265) after the hypothesis's last version, and the
handoff left it out, since a hypothesis names only the looks before its statement."""

from logos_data.objects import Look
from logos_question import data_view, proposals
from logos_question.handoff import handoff, schema_errors
from logos_question.objects import Hypothesis
from tests.test_rules import _record


def _look(record, columns, sequence, based_on=()):
    return record.append(
        Look(check="question_code", columns=list(columns), seal="s", rows_read=900,
             rows_digest="d", comparisons=1, sequence=sequence, based_on=list(based_on))
    )  # fmt: skip


def test_a_look_after_the_statement_is_named_by_id_in_the_handoff():
    record = _record(looked=[("work_hours", "gpa")])
    before = data_view.read(record)
    question = proposals.new_question(
        record, before, text="Do work hours lower the GPA?", source="researcher", kind="effect",
        family="effect", targets={"exposure": ["work_hours"], "outcome": ["gpa"]},
        proposed_by="person:dat", main=True, chosen_by="person:dat",
    )  # fmt: skip
    (first,) = before.looks
    record.append(
        Hypothesis(question=question.id, form="effect", statement="More hours, lower GPA.",
                   refuted_if="Inside the SESOI.", look="after", looked=[first.id],
                   columns={"exposure": ["work_hours"], "outcome": ["gpa"]},
                   proposed_by="agent:q")
    )  # fmt: skip
    later = _look(record, ("gpa", "work_hours"), 1, based_on=["run-recheck"])
    other = _look(record, ("year",), 2)  # no column of the hypothesis: in the ledger only
    document = handoff(record, data=data_view.read(record))
    assert schema_errors(document) == []
    (h,) = document["hypotheses"]
    assert h["looked"] == [first.id] and h["looked_after"] == [later.id]
    named = {k["id"]: k for k in document["looks"]}
    assert set(named) == {first.id, later.id, other.id}
    assert named[later.id]["based_on"] == ["run-recheck"]
