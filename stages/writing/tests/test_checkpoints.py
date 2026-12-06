from types import SimpleNamespace

import pytest
from logos_contract import InteractionMode
from logos_engine import Answer, AskLimitReached, StepError

from logos_writing import checkpoints
from logos_writing.checkpoints import Option, Row, Scorecard, rank, run_checkpoint
from logos_writing.feedback import Feedback


class Ctx:
    """What a checkpoint needs of a run: its id, its mode, questions and events."""

    def __init__(self, mode=InteractionMode.light, answers=(), policy=False):
        self.run_id = "run-1"
        self.mode = mode
        self.settings = SimpleNamespace(light_policy_approval=policy)
        self.answers = list(answers)
        self.asked: list[tuple[str, list[str], str]] = []
        self.events: list[str] = []

    def ask(self, question, options, recommended, why, action="", counted=True):
        # The engine's own bound on a question's options (``RunContext.ask_async``).
        if not 2 <= len(options) <= 3:
            raise ValueError(f"options must hold 2 or 3 entries, not {len(options)}")
        self.asked.append((question, [o.id for o in options], recommended))
        if not self.answers:
            raise AskLimitReached("no more")
        option_id, text, *params = self.answers.pop(0)
        return Answer(
            option_id=option_id,
            label="",
            text=text,
            by="researcher",
            params=params[0] if params else {},
        )

    def emit(self, name, payload, summary=""):
        self.events.append(name)

    def upload_blocking(self, name, schema, body):
        raise RuntimeError("no Platform")


def _card(key, hard=0, soft_failed=0):
    rows = [Row(rule="h", kind="H", passed=False) for _ in range(hard)]
    rows += [Row(rule="m", kind="M", passed=False) for _ in range(soft_failed)]
    rows += [Row(rule="m", kind="M", passed=True)]
    return Scorecard(checkpoint=key, rows=rows)


def _option(oid, key="P2", **kw):
    return Option(option_id=oid, label=oid, strategy=oid, scorecard=_card(key, **kw))


def _show(ctx, feedback, key, options):
    return run_checkpoint(
        ctx, feedback, key, "Take it?", lambda note: ([(o, o.option_id) for o in options], {})
    )


def test_code_ranks_by_hard_rules_then_the_verifier_then_the_other_rules_then_change():
    built = _option("built", soft_failed=1)
    cleaner = _option("A")
    broken = _option("B", hard=1)
    fewer_drops = _option("C", soft_failed=1).model_copy(update={"dropped": 0, "kept": 0.2})
    built = built.model_copy(update={"dropped": 2})
    assert [o.option_id for o in rank([built, cleaner, broken, fewer_drops])] == [
        "A",
        "C",
        "built",
        "B",
    ]


def test_auto_takes_a_plan_with_its_failing_rule_kept_and_stops_on_a_written_section(tmp_path):
    feedback = Feedback(tmp_path)
    ctx = Ctx(InteractionMode.auto)
    taken, decision = _show(ctx, feedback, "P2", [_option("built")])
    assert taken == "built" and decision.approved and decision.by == "agent"
    # a plan checkpoint goes on, its failing rule kept as a limit, not a stop of the stage
    _, plan = _show(ctx, feedback, "P3", [_option("built", key="P3", hard=1)])
    entry = checkpoints.load_state(ctx, feedback)["P3"]
    assert plan.approved and plan.by == "agent"
    assert entry["h_failed"] == 1 and entry["accepted_hard"] == 1
    # a written section keeps its hard rule as a stop
    with pytest.raises(StepError, match="S:results"):
        _show(ctx, feedback, "S:results", [_option("built", key="S:results", hard=1)])
    assert checkpoints.load_state(ctx, feedback)["S:results"]["status"] == "evaluated_fail"


@pytest.mark.parametrize("keep_failing", [True, False])
def test_the_argument_plan_goes_on_with_its_failing_rule_only_when_it_is_kept(
    tmp_path, keep_failing
):
    feedback = Feedback(tmp_path)
    ctx = Ctx(InteractionMode.auto)
    checkpoints.evaluated(ctx, feedback, "P1", _card("P1", hard=1), "d")
    assert checkpoints.answered(ctx, feedback, "P1", "agent", keep_failing=keep_failing) is (
        keep_failing
    )
    entry = checkpoints.load_state(ctx, feedback)["P1"]
    assert entry.get("accepted_hard") == (1 if keep_failing else None)


def test_only_the_researcher_approves_and_only_after_the_checkpoints_before(tmp_path):
    feedback = Feedback(tmp_path)
    ctx = Ctx(answers=[("A", "")])
    taken, decision = _show(ctx, feedback, "P2", [_option("built", soft_failed=1), _option("A")])
    # The cleaner other way is recommended, and the researcher took it.
    assert ctx.asked[0][2] == "A" and taken == "A" and decision.approved
    # Out of questions, the system takes the recommended way but approves nothing.
    _, decision = _show(ctx, feedback, "P3", [_option("built", key="P3")])
    assert not decision.approved and decision.by == "agent"
    ctx.answers = [("built", "")]
    _, decision = _show(ctx, feedback, "P4", [_option("built", key="P4")])
    assert not decision.approved  # P3 before it was never approved
    state = checkpoints.load_state(ctx, feedback)
    assert state["P4"]["waiting_for"] == ["P3"]
    assert checkpoints.open_checkpoints(state)[0].startswith("P3 (the sections)")


def test_a_plan_the_researcher_keeps_is_approved_with_its_failing_rules_recorded(tmp_path):
    feedback = Feedback(tmp_path)
    ctx = Ctx(answers=[("built", "")] * 3)
    for key in ("P2", "P3", "P4"):
        hard = 1 if key == "P4" else 0
        _, decision = _show(ctx, feedback, key, [_option("built", key=key, hard=hard)])
        assert decision.approved and decision.by == "researcher"
    entry = checkpoints.load_state(ctx, feedback)["P4"]
    assert entry["status"] == "approved" and entry["h_failed"] == 1 and entry["accepted_hard"] == 1
    assert feedback.load(ctx, "approvals")[-1]["accepted_hard"] == 1
    # A written section is not a plan: its hard rule still keeps it unapproved.
    _, section = _show(ctx, feedback, "S:results", [_option("built", key="S:results", hard=1)])
    assert not section.approved


def test_a_checkpoint_records_the_scorecard_of_the_way_taken_not_of_the_one_built(tmp_path):
    feedback = Feedback(tmp_path)
    ctx = Ctx(answers=[("A", "")])
    checkpoints.evaluated(ctx, feedback, "P3", _card("P3", hard=1), "x")
    built, other = _option("built", key="P4", hard=2), _option("A", key="P4", soft_failed=1)
    taken, decision = _show(ctx, feedback, "P4", [built, other])
    assert taken == "A" and not decision.approved  # P3 before it is not approved
    state = checkpoints.load_state(ctx, feedback)["P4"]
    assert state["status"] == "evaluated_pass" and state["h_failed"] == 0
    assert state["m_score"] == other.scorecard.m_score and state["waiting_for"] == ["P3"]
    assert decision.scorecard == other.scorecard.as_json()
    out = checkpoints.outputs(ctx, feedback, [decision])
    assert out["Scorecard_P4.json"]["h_failed"] == 0


def test_building_a_checkpoint_again_reopens_it_and_every_one_after_it(tmp_path):
    feedback = Feedback(tmp_path)
    ctx = Ctx(answers=[("built", ""), ("built", ""), ("built", "")])
    for key in ("P2", "P3"):
        _show(ctx, feedback, key, [_option("built", key=key)])
    _show(ctx, feedback, "P2", [_option("built")])
    state = checkpoints.load_state(ctx, feedback)
    assert state["P2"]["status"] == "approved" and state["P2"]["version"] == 2
    assert state["P3"]["status"] == "reopened"
    ledger = feedback.load(ctx, "approvals")
    assert {"gate": "P2", "action": "reopen"}.items() <= next(
        g for g in ledger if g["action"] == "reopen"
    ).items()
    assert "writing.gate_reopened" in ctx.events


def test_a_note_rebuilds_the_checkpoint_once_with_it(tmp_path):
    feedback = Feedback(tmp_path)
    ctx = Ctx(answers=[("other", "Name the tutoring team."), ("built", "")])
    notes = []

    def build(note):
        notes.append(note)
        return [(_option("built"), note or "first")], {}

    taken, decision = run_checkpoint(ctx, feedback, "P2", "Take it?", build)
    assert notes == [None, "Name the tutoring team."]
    assert taken == "Name the tutoring team." and decision.approved


def test_notes_rebuild_a_checkpoint_two_rounds_then_the_last_build_stands_unapproved(tmp_path):
    feedback = Feedback(tmp_path)
    ctx = Ctx(answers=[("other", "First note."), ("other", "Second note."), ("other", "Third.")])
    notes = []

    def build(note):
        notes.append(note)
        return [(_option("built"), note or "first")], {}

    taken, decision = run_checkpoint(ctx, feedback, "P2", "Take it?", build)
    # v141: a rebuild that read only the last note undid what the note before it had asked for.
    # Every note given at the checkpoint is handed on, in order.
    assert notes[:2] == [None, "First note."]
    assert "(1) First note. (2) Second note." in notes[2] and len(notes) == 3
    assert "where two disagree, follow the later one" in notes[2]
    assert taken == notes[2] and not decision.approved


def test_a_draft_is_written_only_from_a_plan_the_researcher_approved(tmp_path):
    feedback = Feedback(tmp_path)
    # The writing frame (F) comes before the argument plan, the join (J) after it.
    ctx = Ctx(answers=[("built", "")] * 6)
    for key in ("F", "P1", "J", "P2", "P3", "P4"):
        _show(ctx, feedback, key, [_option("built", key=key)])
    # Out of questions at P5: taken, but no one approved it, so no section is written from it.
    _show(ctx, feedback, "P5", [_option("built", key="P5")])
    assert checkpoints.unapproved_plan(ctx, feedback) == ["P5 (the sentences and words)"]
    ctx.answers = [("built", "")]
    _show(ctx, feedback, "P5", [_option("built", key="P5")])
    assert checkpoints.unapproved_plan(ctx, feedback) == []


def test_the_researchers_own_edits_are_scored_shown_again_and_then_approved(tmp_path):
    feedback = Feedback(tmp_path)
    edits = {"edits": [{"op": "remove", "paragraph": "results-2"}]}
    ctx = Ctx(answers=[("built", "", edits), ("edited", "")])
    seen = []

    def edit(held, params):
        seen.append((sorted(held), params))
        return _option("edited", key="P4"), "the edited plan", {}

    for key in ("P1", "P2", "P3"):
        ctx.answers.insert(0, ("built", ""))
        _show(ctx, feedback, key, [_option("built", key=key)])
    taken, decision = run_checkpoint(
        ctx,
        feedback,
        "P4",
        "Take it?",
        lambda note: ([(_option("built", key="P4"), "the plan")], {}),
        edit=edit,
    )
    assert seen == [(["built"], edits)]
    # The edited version is shown first and recommended; the researcher approves it.
    assert ctx.asked[-1][1][0] == "edited" and ctx.asked[-1][2] == "edited"
    assert taken == "the edited plan" and decision.approved
    ledger = feedback.load(ctx, "approvals")
    assert [e["action"] for e in ledger if e["gate"] == "P4"] == ["edit", "approve"]


def test_an_edit_sent_with_its_approval_is_approved_when_no_hard_rule_fails(tmp_path):
    feedback = Feedback(tmp_path)
    ctx = Ctx(answers=[("built", "")] * 3)
    for key in ("P1", "P2", "P3"):
        _show(ctx, feedback, key, [_option("built", key=key)])
    ctx.answers = [("built", "", {"edits": [{"op": "remove"}], "approve": True})]
    taken, decision = run_checkpoint(
        ctx,
        feedback,
        "P4",
        "Take it?",
        lambda note: ([(_option("built", key="P4"), "the plan")], {}),
        edit=lambda held, params: (_option("edited", key="P4"), "edited", {}),
    )
    assert taken == "edited" and decision.approved and len(ctx.asked) == 4


def test_when_every_way_breaks_a_hard_rule_code_recommends_building_it_again(tmp_path):
    feedback = Feedback(tmp_path)
    ctx = Ctx(answers=[("again", ""), ("built", "")])
    built = [_option("built", key="P4", hard=1), _option("A", key="P4", hard=2)]
    fixed = [_option("built", key="P4")]
    rounds = iter([built, fixed])
    taken, decision = run_checkpoint(
        ctx, feedback, "P4", "Take it?", lambda note: ([(o, o.option_id) for o in next(rounds)], {})
    )
    # The first round: "again" is offered and recommended, since neither way can be taken.
    assert ctx.asked[0][1][-1] == "again" and ctx.asked[0][2] == "again"
    # Built again, the plan holds its hard rules and is the one recommended.
    assert ctx.asked[1][2] == "built" and taken == "built" and decision.approved


def test_a_rebuild_that_breaks_the_same_rule_is_not_recommended_again_and_none_is_offered_last(
    tmp_path,
):
    feedback = Feedback(tmp_path)
    ctx = Ctx(answers=[("again", ""), ("built", "")])
    taken, decision = run_checkpoint(
        ctx,
        feedback,
        "P4",
        "Take it?",
        lambda note: ([(_option("built", key="P4", hard=1), "plan")], {}),
    )
    # The first round recommends a rebuild; the same failure again recommends keeping the way,
    # which the researcher's answer approves with the failing rule on record.
    assert ctx.asked[0][2] == "again" and ctx.asked[1][2] == "built"
    assert taken == "plan" and decision.approved
    assert checkpoints.load_state(ctx, feedback)["P4"]["accepted_hard"] == 1
    # With no rebuild left, "again" is not offered at all, and a note stops the stage at the
    # gate instead of leaving the plan unapproved for the draft to refuse.
    stuck = Ctx(answers=[("again", ""), ("other", "x"), ("other", "y")])
    with pytest.raises(StepError) as raised:
        run_checkpoint(
            stuck,
            Feedback(tmp_path / "other"),
            "P4",
            "Take it?",
            lambda note: ([(_option("built", key="P4", hard=1), "plan")], {}),
        )
    assert raised.value.code == "CHECKPOINT_UNAPPROVED"
    assert "again" not in stuck.asked[-1][1]
    # Leaving it unapproved, the one other choice then, stops the stage the same way.
    left = Ctx(answers=[("again", ""), ("again", ""), ("unapproved", "")])
    with pytest.raises(StepError) as raised:
        run_checkpoint(
            left,
            Feedback(tmp_path / "left"),
            "P4",
            "Take it?",
            lambda note: ([(_option("built", key="P4", hard=1), "plan")], {}),
        )
    assert raised.value.code == "CHECKPOINT_UNAPPROVED"
    assert left.asked[-1][1] == ["built", "unapproved"]
    # A plan that breaks no rule, with one way and no rebuild left, is offered "unapproved" as
    # its second choice, never a rebuild.
    clean = Ctx(answers=[("built", "")])
    checkpoints.checkpoint(
        clean,
        Feedback(tmp_path / "clean"),
        "P4",
        "Take it?",
        [_option("built", key="P4")],
        {},
        again="last",
    )
    assert clean.asked[-1][1] == ["built", "unapproved"]


def test_built_again_for_a_hard_rule_it_is_told_what_fails_and_mends_only_that(tmp_path):
    feedback = Feedback(tmp_path)
    ctx = Ctx(answers=[("again", ""), ("built", "")])
    failing = Row(rule="slot-coverage", kind="H", passed=False, locator="discussion", note="x")
    broken = Option(
        option_id="built",
        label="built",
        strategy="as planned",
        scorecard=Scorecard(checkpoint="P4", rows=[failing]),
    )
    built, told = [], []

    def build(note):
        built.append(note)
        return [(broken, "first")], {}

    def mend(rows):
        told.append(rows)
        return [(_option("built", key="P4"), "mended")], {}

    taken, decision = run_checkpoint(ctx, feedback, "P4", "Take it?", build, mend=mend)
    # Built once; the second build is the mend, given the rows of the rules that fail.
    assert built == [None]
    assert [r["rule"] for r in told[0]] == ["slot-coverage"]
    assert told[0][0]["locator"] == "discussion"
    assert taken == "mended" and decision.approved


def test_a_mend_that_cannot_place_what_fails_builds_it_again_as_before(tmp_path):
    feedback = Feedback(tmp_path)
    ctx = Ctx(answers=[("again", ""), ("built", "")])
    rounds = iter([[_option("built", key="P4", hard=1)], [_option("built", key="P4")]])
    built = []

    def build(note):
        built.append(note)
        return [(o, o.option_id) for o in next(rounds)], {}

    taken, _ = run_checkpoint(ctx, feedback, "P4", "Take it?", build, mend=lambda rows: None)
    assert built == [None, ""] and taken == "built"


def test_the_question_names_only_files_the_checkpoint_has(tmp_path):
    # v113: a stop with no file of its own asked "Read  and Scorecard_S:front.json".
    ctx = Ctx(answers=[("A", "")])
    _show(ctx, Feedback(tmp_path), "P2", [_option("A"), _option("B", soft_failed=1)])
    assert ctx.asked[0][0] == "Take it? Read Scorecard_P2.json."


@pytest.mark.parametrize(
    ("case", "key", "options", "policy", "asked"),
    [
        ("clean built way", "P2", [_option("built")], True, False),
        ("the lock is the researcher's", "P1", [_option("built", key="P1")], True, True),
        ("a hard rule fails", "P2", [_option("built", hard=1)], True, True),
        (
            "another way is recommended",
            "P2",
            [_option("built", soft_failed=1), _option("A")],
            True,
            True,
        ),
        ("the policy is off", "P2", [_option("built")], False, True),
        ("built again after the policy approved it", "P2", [_option("built")], True, True),
    ],
)
def test_the_light_policy_approves_only_a_clean_built_checkpoint_and_says_so(
    tmp_path, case, key, options, policy, asked
):
    feedback = Feedback(tmp_path)
    ctx = Ctx(answers=[("built", "")], policy=policy)
    if case.startswith("built again"):
        _show(ctx, feedback, key, options)
        ctx.answers = [("built", "")]
        ctx.asked.clear()
    _, decision = _show(ctx, feedback, key, options)
    assert bool(ctx.asked) is asked
    if asked:
        assert decision.by == "researcher"
        return
    assert decision.by == "policy" and decision.approved
    entry = checkpoints.load_state(ctx, feedback)[key]
    assert entry["by"] == "policy" and entry["reverse"]
    last = feedback.load(ctx, "approvals")[-1]
    assert last["by"] == "policy" and last["actor"] == "system" and last["action"] == "approve"
    assert "writing.policy_approved" in ctx.events
