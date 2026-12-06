"""confirm_timing: only the researcher's answer, or a confirmed timeline, confirms the timing; a
model's answer and auto mode confirm nothing."""

import pytest
from logos_contract.artifacts import PROJECT_VIEWS, carried_from
from logos_contract.handoff_decisions import COLUMN_TIME, in_force
from logos_engine.harness import Actor

from logos_experiment_design import ledger
from logos_experiment_design.plan import assemble, plan_program_hashes, program_hashes
from logos_experiment_design.workspace import mapping
from tests.support import world
from tests.support.world import call, input_file

#: The columns the screen relates to the exposure of both adjusting hypotheses, strongest first.
RANK = ["Country", "WorkExp", "Age", "EdLevel", "OrgSize"]


@pytest.fixture
def placed():
    """A workspace with every part of the plan written up to confirm_timing, on a timeline that
    places every column of the planned sets."""
    return world.filled("timing")


@pytest.fixture
def at_timing(placed):
    """The plan of ``placed`` on a timeline that no longer places the columns of ``RANK``."""
    ctx, ws = placed
    world.open_timeline(ws, *RANK)
    world.judge_unplaced(ws, *RANK)
    return ctx, ws


def script(ctx, *replies):
    """The researcher answers the questions in order; the last reply serves any question after."""
    queue = list(replies)
    real = ctx.ask

    def ask(question, options, recommended, why, **kwargs):
        ctx.reply = queue.pop(0) if len(queue) > 1 else queue[0]
        return real(question, options, recommended, why, **kwargs)

    ctx.ask = ask


def asked(ctx, ws, *replies):
    """Call confirm_timing; with no reply the researcher agrees with the plan on every column."""
    script(ctx, *(replies or [world.timing_reply(ws)]))
    return call(ctx, ws, "confirm_timing")


def entry_of(ws, hid="H1"):
    return assemble(ws).robustness[hid]


def fork_names(ws, hid="H1"):
    return [f["name"] for f in entry_of(ws, hid)["forks"]]


@pytest.mark.parametrize(
    ("how", "names_by_covariates"),
    [
        # an agent fork equal to the timing fork of the unconfirmed columns is that fork, which
        # keeps the kind execution finds it by
        ("agent_fork_like_timing", {"timing": {"timing_Country", "mine"}}),
        # an agent fork that adjusts for nothing equals no_adjustment: one program
        ("agent_fork_without_covariates", {(): {"no_adjustment", "mine"}}),
        # control: an agent fork that adjusts for another set stays beside the others
        ("agent_fork_with_another_set", {("Age",): {"mine"}}),
    ],
)
def test_forks_that_compute_the_same_are_one_program_that_answers_to_every_name(
    at_timing, how, names_by_covariates
):
    ctx, ws = at_timing
    program = next(f["program"] for f in entry_of(ws)["forks"] if f["name"] == "no_adjustment")
    asked(ctx, ws, ("agent", "approve", ""))  # a model's answer confirms nothing: forks open
    timing = next(f for f in entry_of(ws)["forks"] if f["name"] == "timing_Country")
    covariates = {
        "agent_fork_like_timing": timing["program"]["covariates"],
        "agent_fork_without_covariates": [],
    }.get(how, ["Age"])
    fork = {
        "name": "mine",
        "change": "the agent's fork",
        "program": {**program, "experiment_id": "H1-fork-mine", "covariates": covariates},
    }
    mapping(ws, "robustness")["H1"]["forks"].append(fork)
    forks = entry_of(ws)["forks"]
    by_covariates: dict[tuple, list[dict]] = {}
    for f in forks:
        by_covariates.setdefault(tuple(sorted(f["program"]["covariates"])), []).append(f)
    # no two forks compute the same thing
    assert all(len(same) == 1 for same in by_covariates.values())
    for covariates, names in names_by_covariates.items():
        like = tuple(sorted(timing["program"]["covariates"]))
        key = like if covariates == "timing" else covariates
        (kept,) = by_covariates[key]
        assert names <= {kept["name"], *kept.get("also", [])}
        if covariates == "timing":
            assert kept["comparison"] == "unconfirmed_timing_column"
    # every name still resolves to a program the plan holds
    resolved = {n for f in forks for n in (f["name"], *f.get("also", []))}
    assert {"no_adjustment", "wide_adjustment"} <= resolved
    # the lock pins every program the plan holds, none twice
    assert program_hashes(ws) == plan_program_hashes(assemble(ws))


@pytest.mark.parametrize(
    ("by", "option", "text"),
    [("agent", "approve", ""), ("agent", "other", "Age came first")],
)
def test_a_model_answer_and_auto_mode_confirm_nothing(at_timing, by, option, text):
    ctx, ws = at_timing
    assert asked(ctx, ws, (by, option, text))["status"] == "not_confirmed"
    # the gate names what it decides, so a client reads it in any language of the run
    assert all(q["action"] for q in ctx.questions)
    assert "experiment_design.confirm_timing" in {q["action"] for q in ctx.questions}
    for hid in ("H1", "H2"):
        entry = entry_of(ws, hid)
        assert entry["timing_confirmed"] is False and entry["timing_source"] == "not_confirmed"
        assert {f"timing_{c}" for c in RANK} <= set(fork_names(ws, hid))


TYPED = "Age was fixed long before anyone worked remotely; Country I cannot say."


AFTER_TYPED = "Age came after the remote work began; Country I cannot say."
OPEN_TYPED = "Age I cannot say."


@pytest.mark.parametrize(
    ("said", "item", "quote", "confirmed", "word"),
    [
        (
            TYPED,
            ("order", "before"),
            "Age was fixed long before anyone worked remotely",
            "record",
            "before",
        ),  # control
        (TYPED, ("order", "before"), "Age came first", "record", "unknown"),  # S4: no typed words
        # S4: what was read is the researcher's only on their yes
        (
            TYPED,
            ("order", "before"),
            "Age was fixed long before anyone worked remotely",
            "not_meant",
            "unknown",
        ),
        # one vocabulary: a column the exposure changed is placed after it, and recorded as such
        (
            AFTER_TYPED,
            ("order", "after"),
            "Age came after the remote work began",
            "record",
            "after",
        ),
        # a column the researcher cannot place stays open: shown, not recorded, no part unplaced
        (OPEN_TYPED, ("open", ""), "Age I cannot say", "not_meant", "unknown"),
    ],
)
def test_a_typed_reply_places_a_column_only_on_the_researchers_own_words(
    at_timing, monkeypatch, said, item, quote, confirmed, word
):
    from types import SimpleNamespace

    from logos_engine import statements

    def read(ctx, name, **kwargs):
        found = [statements._Item(kind=item[0], column="Age", value=item[1], quote=quote)]
        return SimpleNamespace(output=statements._Read(items=found))

    shown = []
    real_ask = statements._ask

    def spy(ctx, key, reading):
        shown.append(reading)
        return real_ask(ctx, key, reading)

    monkeypatch.setattr(statements, "run_call_blocking", read)
    monkeypatch.setattr(statements, "_ask", spy)
    ctx, ws = at_timing
    result = asked(ctx, ws, ("researcher", "other", said), ("researcher", confirmed, ""))
    assert result["answers"]["Age"] == word
    # a column the reply does not place stays unanswered, never placed with another
    assert result["answers"]["Country"] == "unknown"
    held = in_force(ledger.records(ws), COLUMN_TIME, "Age")
    assert (held is not None and held.by == "researcher") == (word != "unknown")
    if held is not None:
        assert held.value == word
    if item[0] == "open":
        assert [(r.open, r.unplaced) for r in shown] == [((("Age", quote),), ())]
    # S4: a typed reply that came to no answer is flagged unread, never recorded as "did not say"
    unread = {line["column"] for line in entry_of(ws)["code_decided"] if "unread" in line}
    assert ("Age" in unread) is (word == "unknown")


def test_the_word_of_an_order_line_is_the_time_the_reply_gives_the_outcome(placed, monkeypatch):
    """One vocabulary: "JobSat after RemoteWork" is the word ``after`` on the line that asks the
    order of RemoteWork and JobSat, and ``before`` is the word of the reverse."""
    from types import SimpleNamespace

    from logos_engine import statements
    from logos_engine.harness import bound_workspace

    from logos_experiment_design.timing import ranked_columns
    from logos_experiment_design.tools.timing import read_typed_reply

    ctx, ws = placed
    world.open_timeline(ws, "RemoteWork", "JobSat", "ConvertedCompYearly", "AISelect")
    line = next(r for r in ranked_columns(ws) if r.column == "RemoteWork before JobSat")
    for value in ("after", "before"):
        quote = f"JobSat {value} RemoteWork"

        def read(ctx, name, quote=quote, value=value, **kwargs):
            found = [statements._Item(kind="order", column="JobSat", value=value, quote=quote)]
            return SimpleNamespace(output=statements._Read(items=found))

        monkeypatch.setattr(statements, "run_call_blocking", read)
        script(ctx, ("researcher", "record", ""))
        with bound_workspace(ws):
            found = read_typed_reply(ctx, ws, [line], quote)
        assert found == {line.column: (value, quote)}


def test_what_the_researcher_types_in_each_round_joins_what_they_typed_before(
    at_timing, monkeypatch
):
    """Type, type again, then record: the round-one statement survives, and the union is asked."""
    import json
    from types import SimpleNamespace

    from logos_engine import statements

    reads = iter([[("Age", "before")], [("Country", "after")], []])

    def read(ctx, name, **kwargs):
        reply = json.loads(kwargs["task"])["reply"]
        found = [
            statements._Item(kind="order", column=c, value=v, quote=reply) for c, v in next(reads)
        ]
        return SimpleNamespace(output=statements._Read(items=found))

    shown = []
    real_ask = statements._ask

    def spy(ctx, key, reading):
        shown.append(sorted(s.subject for s in reading.statements))
        return real_ask(ctx, key, reading)

    monkeypatch.setattr(statements, "run_call_blocking", read)
    monkeypatch.setattr(statements, "_ask", spy)
    ctx, ws = at_timing
    result = asked(
        ctx,
        ws,
        ("researcher", "other", "Age before"),
        ("researcher", "other", "Country after"),
        ("researcher", "other", "nothing more"),
        ("researcher", "record", ""),
    )
    # the last typed words are followed by one question on everything said so far
    assert shown == [["Age"], ["Age", "Country"], ["Age", "Country"]]
    assert (result["answers"]["Age"], result["answers"]["Country"]) == ("before", "after")
    for column, tier in (("Age", "before"), ("Country", "after")):
        held = in_force(ledger.records(ws), COLUMN_TIME, column)
        assert (held.by, held.value) == ("researcher", tier)


def test_an_order_the_researcher_confirms_for_a_column_not_on_the_question_is_recorded(
    at_timing, monkeypatch
):
    """The echo shows every line the researcher confirmed, so a line for a column the question did
    not list is their decision too (S4), and it is recorded as theirs."""
    import json
    from types import SimpleNamespace

    from logos_engine import statements

    ctx, ws = at_timing
    ws.put("limits", {**(ws.get("limits") or {}), "max_questions": 1}, Actor.code)

    def read(ctx, name, **kwargs):
        reply = json.loads(kwargs["task"])["reply"]
        found = [
            statements._Item(kind="order", column=c, value="before", quote=reply)
            for c in ("Age", "Country", "EdLevel", "OrgSize", "WorkExp")
        ]
        return SimpleNamespace(output=statements._Read(items=found))

    monkeypatch.setattr(statements, "run_call_blocking", read)
    asked(
        ctx,
        ws,
        ("researcher", "other", "every one of them came before"),
        ("researcher", "record", ""),
    )
    for column in ("Age", "Country", "EdLevel", "OrgSize", "WorkExp"):
        held = in_force(ledger.records(ws), COLUMN_TIME, column)
        assert (held.by, held.value) == ("researcher", "before")


EARLIER_RUN = "run-earlier-0001"


def settled(column: str, exposure: str) -> dict:
    """An order the researcher settled in an earlier run by selecting an answer, against
    ``exposure``: its question is not the one this tool puts."""
    return {
        "record": {
            "id": f"column_time:{column}#sel@{EARLIER_RUN}",
            "kind": "column_time",
            "subject": column,
            "value": "before",
            "by": "researcher",
            "status": "confirmed",
            "stage": "platform",
            "at": "2026-11-18T10:00:00",
            "evidence_refs": [f"carried:{EARLIER_RUN}:rec-{column}"],
            "answer_ref": f"gate:{EARLIER_RUN}:{column}",
        },
        "run_id": EARLIER_RUN,
        "record_id": f"rec-{column}",
        "question": f"Was {column} recorded before {exposure}?",
        "settled_at": "2026-11-18T10:00:00",
        "exposure": [exposure],
    }


@pytest.mark.parametrize(
    ("exposure", "own_word", "asked_again"),
    [
        ("RemoteWork", None, []),  # the exposure of H1 and H2: settled, whatever question it was
        ("AISelect", None, RANK),  # another exposure: shown, never confirmed, asked
        ("RemoteWork", "changed", ["Age"]),  # this run's own answer wins over the earlier one
    ],
)
def test_an_order_settled_in_an_earlier_run_holds_only_for_its_exposure(
    at_timing, tmp_path, exposure, own_word, asked_again
):
    ctx, ws = at_timing
    views = {
        "schema": PROJECT_VIEWS,
        "run_id": ctx.run_id,
        "premises": [settled(c, exposure) for c in RANK],
    }
    ctx.inputs = [*ctx.inputs, input_file(tmp_path, PROJECT_VIEWS, "views.json", views)]
    if own_word:
        with world.researcher_gate(ws, "timing"):
            ledger.researcher_order(ws, "Age", own_word)
    script(ctx, world.timing_reply(ws, columns=list(asked_again)))
    before = len(ctx.asked)

    result = call(ctx, ws, "confirm_timing")

    assert (len(ctx.asked) > before) is bool(asked_again)
    assert sorted(result.get("carried", [])) == sorted(set(RANK) - set(asked_again))
    for column in RANK:
        record = in_force(ledger.records(ws), COLUMN_TIME, column)
        assert (record.by, record.status) == ("researcher", "confirmed")
        carried = column not in asked_again
        assert (carried_from(record) == EARLIER_RUN) is carried
        assert (column in result.get("carried", [])) is carried


def test_orders_the_researcher_wrote_as_records_are_read_by_the_premises_and_the_limits(at_timing):
    """A record written at the lock's "other" path, not by this question, settles the premise and
    places the column for the limit line."""
    from logos_engine.harness import Actor, bound_workspace

    from logos_experiment_design.timing import settled
    from logos_experiment_design.tools.dag import NOT_PLACED, barred_reason
    from logos_experiment_design.tools.lock import open_columns
    from logos_experiment_design.workspace import timeline_of

    ctx, ws = at_timing
    # a record names no exposure, so it is read against one only when every hypothesis has the
    # same: the world's third hypothesis has another exposure
    ws.put("hypotheses", [h for h in ws.get("hypotheses") if h["id"] != "H3"], Actor.code)
    with bound_workspace(ws):
        # positive control: with no record of the researcher the columns are open and unplaced
        assert {"Country", "WorkExp"} <= set(open_columns(ws, "H1"))
        # code's own default adds nothing unplaced; an agent's proposal on an open order stands
        assert barred_reason(ws, "H1", "Age", "JobSat", agent=False).startswith(NOT_PLACED)
        assert barred_reason(ws, "H1", "Age", "JobSat") is None
        for column, word in (("Country", "before"), ("WorkExp", "before"), ("Age", "after")):
            with world.researcher_gate(ws, "timing"):
                ledger.researcher_order(ws, column, word)
        assert {"Country", "WorkExp"} <= settled(ws, "H1")
        assert not {"Country", "WorkExp"} & set(open_columns(ws, "H1"))
        reason = barred_reason(ws, "H1", "Age", "JobSat")
        assert reason is not None and not reason.startswith(NOT_PLACED)
        assert timeline_of(ws).precedes("RemoteWork", "Age")
        assert timeline_of(ws).precedes("Country", "RemoteWork")


def test_a_column_the_researcher_called_a_common_cause_is_placed_before_the_exposure(at_timing):
    """A common cause of the pair came before the exposure, so the timing question does not ask
    its order and the column stays in the adjustment set; the researcher's own order wins."""
    from logos_contract.handoff_decisions import COVARIATE_ROLE, role_subject
    from logos_engine.decisions import note
    from logos_engine.harness import bound_workspace

    from logos_experiment_design.timing import planned_set, ranked_columns

    ctx, ws = at_timing
    with bound_workspace(ws):
        asked_before = {item.column for item in ranked_columns(ws)}
        assert {"Country", "WorkExp"} <= asked_before
        assert "Country" in planned_set(ws, "H1")
        note(
            ws,
            kind=COVARIATE_ROLE,
            subject=role_subject("RemoteWork", "JobSat", "Country"),
            value="common_cause",
            by="researcher",
            reason="Country drives both",
            stage="hypothesis",
            answer=world.researcher_answer(ws),
        )
        ledger.imply_orders(ws)
        implied = in_force(ledger.records(ws), COLUMN_TIME, "Country")
        assert (implied.by, implied.value, implied.status) == ("code", "before", "standing")
        assert implied.rests_on  # it stands only while the role does
        asked_now = {item.column for item in ranked_columns(ws)}
        assert "Country" not in asked_now and "WorkExp" in asked_now
        assert "Country" in planned_set(ws, "H1")
        # the researcher's own word on the order wins, and the disagreement is stated
        with world.researcher_gate(ws, "timing"):
            ledger.researcher_order(ws, "Country", "after")
        ledger.imply_orders(ws)
        assert in_force(ledger.records(ws), COLUMN_TIME, "Country").value == "after"
        assert "Country" in ledger.order_conflicts(ws)


def test_only_independently_supported_document_timing_is_left_out_of_the_question(at_timing):
    from logos_contract.handoff_decisions import TimeReading, grounded_time
    from logos_engine.decisions import note
    from logos_engine.harness import bound_workspace

    ctx, ws = at_timing
    with bound_workspace(ws):
        for column, agrees in (("Country", True), ("WorkExp", False)):
            note(
                ws,
                kind=COLUMN_TIME,
                subject=column,
                value="before",
                by="agent",
                stage="dataset",
                reason="The documentation places the measurement before the exposure.",
                evidence_refs=[f"codebook:{column}"],
                verified=True,
                time_reading=TimeReading(
                    ref=f"codebook:{column}",
                    tier="before" if agrees else "unknown",
                    sentence="The measurement was taken before exposure." if agrees else "",
                    agrees=agrees,
                ),
            )
        assert grounded_time(ledger.records(ws), "Country") is not None
        assert grounded_time(ledger.records(ws), "WorkExp") is None

    result = asked(ctx, ws, ("agent", "approve", ""))

    assert result["ok"]
    assert "Country" not in ws.get("timing")["asked"]
    assert "WorkExp" in ws.get("timing")["asked"]


@pytest.mark.parametrize(
    ("said", "stage", "in_force_by", "asked_again"),
    [
        # the tier the researcher confirmed is not asked again
        ("before", "dataset", "researcher", False),
        # the same for a tier the researcher stated in their own words in the hypothesis stage
        ("before", "hypothesis", "researcher", False),
        # "cannot tell" places nothing: the agent's argued order stays in force, the answer is
        # theirs, it is not asked again, and the plan states it as a limit
        ("unknown", "dataset", "agent", False),
        # the same answer given to this stage's own question holds after a redo
        ("unknown", "experiment_design", "agent", False),
        (None, None, "agent", True),  # the control: nothing said, it is asked
    ],
)
def test_a_tier_the_researcher_confirmed_in_an_earlier_stage_is_not_asked_again(
    at_timing, said, stage, in_force_by, asked_again
):
    from logos_engine.decisions import note, researcher_answer
    from logos_engine.harness import Actor, bound_workspace

    from logos_experiment_design.timing import KEY, ranked_columns

    ctx, ws = at_timing
    ledger.agent_order(ws, "Country", "Country is fixed at birth, before the work setting.")
    if stage == "experiment_design":
        reply = world.timing_reply(ws)
        reply[3]["Country"] = said
        asked(ctx, ws, reply)
        ws.put(KEY, None, Actor.code)  # a redo of the stage: the records stay, the question not
    elif said:
        note(
            ws,
            kind=COLUMN_TIME,
            subject="Country",
            value=said,
            by="researcher",
            reason=f"what the researcher said in the {stage} stage",
            stage=stage,
            answer=world.researcher_answer(ws),
            evidence_refs=["said:said:8806eccac99c"],  # the shape stored in run2a
        )
    held = ledger.records(ws)
    assert in_force(held, COLUMN_TIME, "Country").by == in_force_by
    answer = researcher_answer(held, COLUMN_TIME, "Country")
    assert (answer.value if answer else None) == said
    with bound_workspace(ws):
        ranked = {item.column for item in ranked_columns(ws)}
    assert ("Country" in ranked) is asked_again
    assert "WorkExp" in ranked

    asked(ctx, ws)

    assert ("Country" in ws.get(KEY)["asked"]) is asked_again
    assert "WorkExp" in ws.get(KEY)["asked"]
    limits = entry_of(ws).get("timing_cannot_tell") or []
    assert ("Country" in limits) is (said == "unknown")


def test_an_order_the_researcher_cannot_tell_is_not_asked_again_and_stays_open(at_timing):
    from logos_engine.harness import Actor, bound_workspace

    from logos_experiment_design.timing import KEY, open_orders, order_key, ranked_columns
    from logos_experiment_design.workspace import hypothesis_of

    ctx, ws = at_timing
    with bound_workspace(ws):
        hypothesis = hypothesis_of(ws, "H1")
        exposure, outcome = hypothesis["exposure"][0], hypothesis["outcome"][0]
    line = order_key(exposure, outcome)
    world.open_timeline(ws, exposure, outcome)

    asked(ctx, ws, ("researcher", "reject", "I do not know this."))
    assert line in ws.get(KEY)["asked"]  # positive control: an open order is asked

    ws.put(KEY, None, Actor.code)  # a redo of the stage: the records stay, the question not
    with bound_workspace(ws):
        assert line in {item.column for item in open_orders(ws)}  # nothing was confirmed
        assert line not in {item.column for item in ranked_columns(ws)}

    asked(ctx, ws)

    held = ws.get(KEY)
    assert line not in held["asked"]
    assert line in {entry["column"] for entry in held["decided_by_code"]}  # still a stated limit


def test_timing_is_confirmed_when_the_researcher_answered_even_if_the_plan_does_not_follow(
    at_timing,
):
    """The researcher's answer on every related column confirms the timing; a column the plan
    does not follow is named apart, so the record never says "not confirmed" over an answer."""
    from logos_experiment_design.timing import words_of
    from logos_experiment_design.tools.timing import _drop

    ctx, ws = at_timing
    asked(ctx, ws)
    assert entry_of(ws)["timing_confirmed"] is True
    assert "timing_plan_differs" not in entry_of(ws)  # control: the plan follows each answer
    # the plan moves a column off the researcher's answer (an agent's set the answer does not move)
    answered = [c for c, w in words_of(ws, "H1").items() if w == "before"]
    _drop(ws, "H1", answered[:1])
    entry = entry_of(ws)
    assert entry["timing_confirmed"] is True and entry["timing_source"] == "researcher"
    assert entry["timing_plan_differs"] == answered[:1]


def test_a_column_placed_before_that_the_set_leaves_out_is_reported(at_timing):
    from logos_experiment_design.tools.family import placed_before_left_out

    ctx, ws = at_timing
    asked(ctx, ws, world.timing_reply(ws))  # Country is in the planned set: its word is before
    assert ledger.researcher_tier(ws, "Country") == "before"

    assert "Country" in placed_before_left_out(ws, "H1", ["WorkExp"])
    assert "Country" not in placed_before_left_out(ws, "H1", ["Country", "WorkExp"])


@pytest.mark.parametrize("placed_by_researcher", [False, True])
def test_the_timing_gap_names_only_the_columns_nobody_placed(at_timing, placed_by_researcher):
    from logos_engine.decisions import note

    from logos_experiment_design.timing import ranked_columns
    from logos_experiment_design.workbench import state
    from logos_experiment_design.workbench.prelude import _note_open_timing

    ctx, ws = at_timing
    if placed_by_researcher:  # their words, given in the hypothesis stage, already place each one
        _, _, _, words = world.timing_reply(ws)
        for column, word in words.items():
            note(
                ws,
                kind=COLUMN_TIME,
                subject=column,
                value=ledger.TIER_OF_WORD[word],
                by="researcher",
                reason="what the researcher said in the hypothesis stage",
                stage="hypothesis",
                evidence_refs=["said:said:8806eccac99c"],
                answer=world.researcher_answer(ws),
            )
    open_ = [item.column for item in ranked_columns(ws)]
    _note_open_timing(ws)
    gaps = [g for g in state.gaps_of(ws) if g["kind"] == state.TIMING_NOT_ASKED]
    assert bool(gaps) is bool(open_)  # nothing left to ask: no gap
    assert [c for c in RANK if c in open_] == [c for c in RANK if gaps and c in gaps[0]["text"]]
    assert open_ == [] if placed_by_researcher else set(RANK) <= set(open_)


def test_a_column_the_dataset_proposed_after_the_exposure_stays_out_of_the_wide_set(placed):
    """A proposal never puts a column into a set, but it is enough to leave the column out of the
    comparison that adds every column that may adjust."""
    from logos_experiment_design import adjustment

    _, ws = placed
    program = {**mapping(ws, "programs")["H1"], "covariates": []}
    world.open_timeline(ws, "EdLevel")
    assert "EdLevel" in adjustment.wide_set(ws, program)  # positive control: nothing places it
    world._reclaim(ws, {"EdLevel": {"value": "after", "source": "model", "status": "proposed"}})
    assert "EdLevel" not in adjustment.wide_set(ws, program)


@pytest.mark.parametrize(
    ("design", "expected"),
    [("cross_section", 1), (None, 0)],  # the second row is the control: the same group, no fact
)
def test_columns_made_in_different_ways_are_no_fact_about_when_one_was_fixed(
    placed, design, expected
):
    """A measurement group says how columns were made, not when: only the design is a fact."""
    _, ws = placed
    attributes = {"design": design, "measurement_groups": [{"columns": ["Age", "WorkExp"]}]}
    ws.update("snapshot", lambda _: {"sources": [{"attributes": attributes}]}, Actor.code)
    assert len(ledger.order_facts(ws, "WorkExp")) == expected


def test_an_open_order_of_an_exposure_and_its_outcome_is_asked_as_a_line_of_the_question(placed):
    """The timeline places neither the exposure nor the outcome, so the order of the pair is a line
    of the question: it is written, and the reply is recorded as an order."""
    ctx, ws = placed
    world.open_timeline(ws, "RemoteWork", "JobSat")
    script(ctx, world.timing_reply(ws))

    result = call(ctx, ws, "confirm_timing")

    assert "error" not in result, result
    assert any("RemoteWork" in str(q) and "JobSat" in str(q) for q in ctx.asked)


def test_an_order_the_researcher_told_the_data_stage_they_cannot_tell_is_not_asked_again(at_timing):
    """The data stage asked the order of the pair against a reference and the researcher answered
    "unknown": the timeline of the hand-off holds it, so the design stage lists the order as a
    stated limit and puts no line for it."""
    from logos_engine.harness import bound_workspace

    from logos_experiment_design.timing import (
        cannot_place_orders,
        open_orders,
        order_key,
        ranked_columns,
    )
    from logos_experiment_design.workspace import hypothesis_of

    ctx, ws = at_timing
    with bound_workspace(ws):
        hypothesis = hypothesis_of(ws, "H1")
        exposure, outcome = hypothesis["exposure"][0], hypothesis["outcome"][0]
    line = order_key(exposure, outcome)
    world.open_timeline(ws, exposure, outcome)
    with bound_workspace(ws):
        # positive control: with no answer of the data stage the order is a line of the question
        assert line in {item.column for item in ranked_columns(ws)}

    told = {"source": "researcher", "status": "unknown"}
    inquiry = {"reference": exposure, "columns": {outcome: told}, "asked": True}

    def hold(snapshot):
        timeline = {**snapshot["timeline"], "measurement_timing": [inquiry]}
        return {**snapshot, "timeline": timeline}

    ws.update("snapshot", hold, Actor.code)
    with bound_workspace(ws):
        assert line in cannot_place_orders(ws)
        assert line in {item.column for item in open_orders(ws)}  # still open: a stated limit
        assert line not in {item.column for item in ranked_columns(ws)}
