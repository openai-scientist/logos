"""What a later Workspace is told that an earlier one settled."""

from types import SimpleNamespace as N

from management.workspace import runs, settled


def _row(kind, seq=7, **payload):
    return N(kind=kind, payload=payload, refs=[], seq=seq)


def test_the_persons_words_travel_and_an_approval_does_not_verify():
    """Live: a person said how prices were entered and approved a repair of them; the next
    Workspace asked both again, since only the kind of the repair was handed on."""
    asked = "How were the high prices typed?"
    lines = settled.lines(
        [
            _row("turn.started", role="assistant", said="Do we go on filming?"),
            _row("turn.started", role="critic", said=None, text="Your blind analysis"),
            _row("turn.started", role="assistant", said=None, text="[platform] Go on."),
            _row("ask.resolved", question=asked, answer="In dollars."),
            _row("ask.resolved", question=asked, answer="I do not know."),
            _row("approval.decided", decision="rejected", summary="You rejected: Correct it.",
                 reason="Keep my question."),
            _row("approval.decided", decision="approved", summary="You approved: Apply it."),
        ],
        [{"kind": "convert_units", "columns": ["price"], "params": {"factor": 0.01},
          "reason": "They look a hundred times too high.", "approved_by": "researcher",
          "basis": "assumption"}],
    )  # fmt: skip
    text = "\n".join(lines)
    assert "Do we go on filming?" in text and "Keep my question." in text
    assert "I do not know." in text and "In dollars." not in text  # the latest answer holds
    assert "blind" not in text and "[platform]" not in text
    assert "Approved by the person. Not verified" in lines[-1]


def test_a_long_message_travels_whole_with_its_record():
    """Live (support2): of a message of 3,417 characters 2,000 went on, and the end said they could
    not confirm that the values of day 3 were taken before the decision."""
    last = "I still cannot give the order within that day."
    long = _row("turn.started", role="assistant", said=f"{'The plan. ' * 340}{last}")
    lines = settled.lines([*[_row("turn.started", role="assistant", said="Go on.")] * 9, long])
    assert len(lines) == 10 and last in lines[-1] and lines[-1].startswith("record 7: ")


def test_an_answer_says_whose_words_it_is_and_what_the_critic_found():
    """Live (real-8): "No" to sensitive data went on as settled after the critic showed loans."""
    lines = settled.lines(
        [
            _row("ask.resolved", question="Sensitive?", answer="No", response="choose"),
            _row("critic.answer_contradiction", question="Sensitive?"),
            _row("ask.resolved", question="Unit?", answer="I sell in dollars", response="answer"),
        ]
    )
    assert "chose the option" in lines[0] and "contradict it" in lines[0]
    assert 'answered: "I sell in dollars"' in lines[1] and "critic" not in lines[1]


def test_what_was_said_later_stands_later_whatever_its_kind():
    lines = settled.lines(
        [
            _row("ask.resolved", question="Unit?", answer="dollars"),
            _row("approval.decided", decision="rejected", summary="You rejected: Drop them.",
                 reason="Keep every row."),
            _row("turn.started", role="assistant", said="The unit is euros after all."),
            _row("ask.resolved", question="Since when?", answer="2010"),
        ]
    )  # fmt: skip
    told = ["dollars", "Keep every row.", "euros after all", "2010"]
    assert [next(t for t in told if t in line) for line in lines] == told


def test_what_was_turned_down_then_approved_says_so():
    lines = settled.lines(
        [
            _row("approval.decided", decision="rejected", summary="You rejected: Set the unit.",
                 reason="Not this one."),
            _row("approval.decided", decision="approved", summary="You approved: Set the unit."),
        ]
    )  # fmt: skip
    assert len(lines) == 1 and "later version of it was approved" in lines[0]


def test_an_input_taken_back_and_an_earlier_run_do_not_travel():
    def pin(input_id, source):
        row = _row("input.pinned", input_id=input_id, source_workspace_id=source)
        row.refs = [{"id": f"of-{source}", "version": 1}]
        return row

    rows = [pin("1", "a"), _row("input.unpinned", input_id="1"), pin("2", "b")]
    assert settled.pins_of(rows) == [("b", "of-b", 1)]
    other = _row("ask.resolved", 8, question="Another study?", answer="Yes")
    run = _row("run.started", 9, data={"question_intake": {"mode": "dsw"}})
    own = _row("ask.resolved", 10, question="This one?", answer="Yes")
    assert settled.of_its_run([rows[2], other, run, own]) == [rows[2], run, own]


def test_what_was_said_before_a_new_data_version_still_travels():
    """The new Run carries the work on (``question.store.load``): so do the words behind it."""
    first = _row("run.started", 1, data={"question_intake": {"mode": "dsw"}})
    said = _row("ask.resolved", 2, question="Which size matters?", answer="250 dollars")
    lineage = {"carries_after": 1}
    second = _row("run.started", 3, data={"question_intake": {"mode": "dsw"}, "lineage": lineage})
    rows = settled.of_its_run([first, said, second, _row("ask.resolved", 4, question="Unit?",
                                                         answer="dollars")])  # fmt: skip
    assert said in rows
    # said before the version now read: it stands, but for what is of one version alone
    old, new = settled.lines(rows)
    assert "250 dollars" in old and runs.EARLIER_DATA in old and runs.EARLIER_DATA not in new
    assert [x.get("note") for x in settled.said(rows)] == [runs.EARLIER_DATA, None]


def test_a_critic_is_not_given_the_assistants_reasons():
    facts = {"columns": ["price"], settled.STEPS: [{"reason": "too high"}]}
    data = {"settled": ["why"], "facts": facts}
    assert settled.for_a_critic(data) == {"facts": {"columns": ["price"]}}
