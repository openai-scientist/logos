"""A passage backs a rule of the column it speaks of; only the researcher confirms a time tier."""

import pytest
from logos_contract.artifacts import PRIOR_CONFIRMATIONS_PARAM
from logos_contract.handoff_decisions import (
    COLUMN_TIME,
    COLUMN_UNIT,
    RELATIVE_TIME,
    TimeReading,
    in_force,
)
from logos_engine.context import Answer
from logos_engine.decisions import researcher_answer
from logos_engine.harness import requests
from logos_engine.testing.gate import answered

from logos_dataset import confirmations, documents, ledger
from logos_dataset.handoff import build_snapshot
from logos_dataset.workspace import put, row_of
from tests.support import call, mapped, one_check, one_row, prepared, with_row

AT_INTAKE = "RemoteWork was recorded at intake, before any exposure could act."
COVARIATE = "WorkExp was recorded at intake, before any exposure could act."
AFTER = "JobSat was asked in the closing survey, after the work setting."
NO_NAME = "Everything here was asked at intake, before any exposure could act."
SCALE = "JobSat: job satisfaction, 1 to 5"


@pytest.mark.parametrize("by", ["researcher", "agent", "away"])
def test_open_timing_keeps_a_reference_and_only_a_researcher_answer_is_confirmed(tmp_path, by):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", away=by == "away")
    ctx.ask = lambda *args, **kwargs: Answer(
        option_id="other", label="Other", text="WorkExp: before", by=by
    )
    read = call(ctx, ws, "confirm_timing", reference="RemoteWork", columns=["WorkExp", "JobSat"])
    assert read["ok"]
    snapshot = build_snapshot(ws)
    (timing,) = snapshot.timeline.measurement_timing
    assert timing.reference == "RemoteWork"
    assert timing.asked is (by == "researcher")
    assert timing.columns["JobSat"].status == "unknown"
    claim = timing.columns["WorkExp"]
    assert (claim.source, claim.status, claim.value) == (
        ("researcher", "confirmed", "before") if by == "researcher" else ("code", "unknown", None)
    )
    assert not snapshot.question_map and snapshot.timeline.columns["WorkExp"].status == "unknown"


def test_one_timing_answer_carries_several_comparisons_into_the_snapshot(tmp_path):
    ctx, ws = prepared(tmp_path, kind="explore_dataset")
    ctx.ask = lambda *args, **kwargs: Answer(
        option_id="other",
        label="Other",
        text="WorkExp @ RemoteWork: before\nJobSat @ WorkExp: after",
        by="researcher",
    )
    found = call(
        ctx,
        ws,
        "confirm_timing",
        comparisons=[
            {"reference": "RemoteWork", "columns": ["WorkExp", "JobSat"]},
            {"reference": "WorkExp", "columns": ["JobSat"]},
        ],
    )
    assert found.get("ok")
    timeline = build_snapshot(ws).timeline
    first, second = timeline.measurement_timing
    assert first.answer_ref == second.answer_ref
    assert timeline.precedes("WorkExp", "RemoteWork")
    assert timeline.precedes("WorkExp", "JobSat")
    assert timeline.relative_time("JobSat", "RemoteWork") is None


def test_a_chain_of_typed_orders_is_the_researchers_and_orders_the_two_ends(tmp_path):
    ctx, ws = prepared(tmp_path, kind="explore_dataset")
    ctx.ask = lambda *args, **kwargs: Answer(
        option_id="other",
        label="Other",
        text="WorkExp: before\nJobSat: after",
        by="researcher",
        gate_id="ask_user-1",
    )
    assert call(
        ctx,
        ws,
        "confirm_timing",
        reference="RemoteWork",
        columns=["WorkExp", "JobSat"],
    )["ok"]
    snapshot = build_snapshot(ws)
    assert snapshot.timeline.precedes("WorkExp", "JobSat")
    assert not snapshot.timeline.precedes("JobSat", "WorkExp")
    told = {
        (d.subject, d.value, d.by, d.status) for d in ledger.held(ws) if d.kind == RELATIVE_TIME
    }
    assert told == {
        ("WorkExp@RemoteWork", "before", "researcher", "confirmed"),
        ("JobSat@RemoteWork", "after", "researcher", "confirmed"),
    }


def _top(ws):
    """A bound that only the largest pay fails, so a rule on it can cut and a model may state it."""
    pay = next(v for v in ws.get("data_card")["variables"] if v["name"] == "Pay")
    return pay["summary"]["max"] - 1


def _about(column, top):
    return f"{column}: yearly money in USD, valid up to {top} in every wave."


def _other_first(top):
    return f"JobSat: valid up to {top}. Pay: valid up to 5."


def _own_first(top):
    return f"JobSat: valid up to 5. Pay: valid up to {top}."


def _two_columns(top):
    return f"Bonus, unlike Pay, ranges up to {top} in every wave."


def _with_guide(ws, kind="document"):
    top = _top(ws)
    lines = [_about("Pay", top), _about("Bonus", top), AT_INTAKE, COVARIATE, AFTER, NO_NAME, SCALE]
    text = "\n".join([*lines, _other_first(top), _own_first(top), _two_columns(top)])
    records, _ = documents.stored([documents.Member("guide.txt", kind, text.encode())], 9999)
    put(ws, documents.DOCUMENTS, records)


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    _with_guide(ws)
    return ctx, ws


def _researcher_answers(ws, *columns):
    """What the timing question of a later stage records: the researcher's answer on each column."""
    for column in columns:
        claim = row_of(ws, column).get("time_claim") or {}
        with_row(ws, column, time_claim={**claim, "source": "researcher"})


def _failing_rule(quote, top):
    return {
        "kind": "range",
        "columns": ["Pay"],
        "params": {"max": top},
        "id": "pay_range",
        "source_mark": "codebook",
        "quote": quote,
    }


def _cut(ctx, ws):
    return call(
        ctx,
        ws,
        "write_recipe_step",
        kind="set_invalid_missing",
        column="Pay",
        cites="check:pay_range",
        check_id="pay_range",
    )


def test_a_real_quote_about_another_column_cuts_nothing_and_is_a_finding(state):
    ctx, ws = state
    before = ws.get("cleaning_recipe")["hash"]
    top = _top(ws)
    outcome = one_check(ctx, ws, **_failing_rule(_about("Bonus", top), top))
    assert outcome["ok"] and "does not name Pay" in outcome["accepted"][0]["note"]
    stored = next(c for c in ws.get("data_checks")["checks"] if c["id"] == "pay_range")
    assert stored["source_mark"] == "model" and "evidence" not in stored
    assert next(a for a in ws.get("anomalies") if a["id"] == "check:pay_range")["kind"] == (
        "plausibility"
    )
    assert "check:pay_range" in [f["id"] for f in ws.get("findings")]
    assert "the values stay" in _cut(ctx, ws)["error"]
    assert ws.get("cleaning_recipe")["hash"] == before


def test_a_time_quote_that_is_not_in_the_documents_is_refused(state):
    ctx, ws = state
    invented = "RemoteWork was fixed long before every exposure could act."
    result = one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=invented)
    assert "not in the documentation" in result["error"]
    assert row_of(ws, "RemoteWork").get("time_axis") is None


def test_a_unit_quote_follows_its_own_column_in_the_snapshot(state):
    ctx, ws = state
    own = _about("Pay", _top(ws))
    other = _about("Bonus", _top(ws))
    assert "error" in one_row(ctx, ws, column="Pay", unit="USD", unit_quote=other)
    assert "error" in one_row(ctx, ws, column="Pay", unit="USD", unit_quote=own + " invented")
    assert one_row(ctx, ws, column="Pay", unit="USD", unit_quote=own)["ok"]
    assert one_row(ctx, ws, column="Pay", unit="USD")["ok"]
    published = in_force(build_snapshot(ws).decisions, COLUMN_UNIT, "Pay")
    assert published is not None
    assert (published.value, published.by) == ("USD", "agent")
    assert published.evidence_refs == ["passage:document:guide.txt"]


def test_a_document_search_passage_near_a_page_edge_can_back_a_unit(state):
    ctx, ws = state
    pay = "Pay: yearly money in USD for each respondent."
    text = documents.PAGE_BREAK.join(["Survey documentation for the first wave.", pay, AFTER])
    records, _ = documents.stored([documents.Member("guide.txt", "document", text.encode())], 9999)
    put(ws, documents.DOCUMENTS, records)

    (quote,) = call(ctx, ws, "read_document", query="Pay")["passages"]
    stored = one_row(ctx, ws, column="Pay", unit="USD", unit_quote=quote)
    assert stored.get("ok"), stored
    published = in_force(build_snapshot(ws).decisions, COLUMN_UNIT, "Pay")
    assert published is not None and published.value == "USD"
    assert published.evidence_refs == ["passage:document:guide.txt, page 2"]


def test_a_series_and_an_occasion_are_stored_marked_model_and_published_on_the_row(state):
    ctx, ws = state
    one_row(ctx, ws, column="JobSat", series="quantity", occasion=2)
    row = row_of(ws, "JobSat")
    assert (row["series"], row["occasion"]) == ("quantity", 2)
    assert row["source_marks"]["series"] == row["source_marks"]["occasion"] == "model"
    published = {r["column"]: r for r in build_snapshot(ws).dictionary}["JobSat"]
    assert (published["series"], published["occasion"]) == ("quantity", 2)
    # control: an occasion is a positive integer
    with pytest.raises(ValueError, match="occasion"):
        one_row(ctx, ws, column="JobSat", occasion=0)


def test_only_confirmed_claims_order_columns_and_the_snapshot_publishes_them(state):
    ctx, ws = state
    mapped(ctx, ws)
    with_row(ws, "RemoteWork", time_axis="before")
    with_row(ws, "JobSat", time_axis="after")
    proposed = build_snapshot(ws)
    assert proposed.timeline.precedes("RemoteWork", "JobSat") is False
    assert proposed.pair_fitness[0].timing.status == "unknown"

    one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=AT_INTAKE)
    one_row(ctx, ws, column="JobSat", time_axis="after", time_quote=AFTER)
    quoted = build_snapshot(ws)
    assert quoted.timeline.precedes("RemoteWork", "JobSat") is False
    assert quoted.pair_fitness[0].timing.status == "unknown"

    _researcher_answers(ws, "RemoteWork", "JobSat")
    snapshot = build_snapshot(ws)  # the order is asked after the hypotheses, in a later stage
    assert snapshot.timeline.precedes("RemoteWork", "JobSat") is False
    assert snapshot.pair_fitness[0].timing.status == "unknown"
    assert ctx.assumed == []  # the stage asks the researcher nothing about the order of the table


def _dated(ctx, ws):
    """The question map and a proposed tier with its passage for the exposure and the outcome."""
    mapped(ctx, ws)
    one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=AT_INTAKE)
    one_row(ctx, ws, column="WorkExp", time_axis="before", time_quote=COVARIATE)
    one_row(ctx, ws, column="JobSat", time_axis="after", time_quote=AFTER)


def _researcher(ctx, cards, option=confirmations.TIME_ACCEPT, typed="", shown=None):
    """A researcher who answers every card with ``option`` and ``typed``, counting the cards and
    keeping in ``shown`` the data each card carried."""

    def ask(question, options, recommended, why, **given):
        assert 2 <= len(options) <= 3  # the bound ``ctx.ask`` enforces
        cards.append([o.id for o in options])
        if shown is not None:
            shown.append(given.get("data"))
        return answered(
            ctx, option_id=option, label=option, text=typed, by="researcher", gate_id="g-test"
        )

    return ask


@pytest.mark.parametrize(
    ("say", "tier"),
    [("time_say_before", "before"), ("time_say_unknown", "unknown")],  # unknown: no tier to place
)
def test_an_owed_outcome_is_asked_alone_before_the_other_proposals(state, say, tier):
    ctx, ws = state
    mapped(ctx, ws)  # no passage dates JobSat: its order against the exposure is owed
    one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=AT_INTAKE)
    one_row(ctx, ws, column="WorkExp", time_axis="before", time_quote=COVARIATE)
    cards = []
    answers = iter([say, confirmations.TIME_ACCEPT])

    def ask(question, options, recommended, why, **_):
        assert 2 <= len(options) <= 3
        cards.append([o.id for o in options])
        option = next(answers)
        return answered(
            ctx, option_id=option, label=option, text="", by="researcher", gate_id="g-test"
        )

    ctx.ask = ask
    confirmations.ask_timing(ctx, ws)

    assert [len(c) for c in cards] == [3, 2]
    # the researcher's own word, an unknown included, is their record, so the design stage finds
    # it and does not ask again
    record = researcher_answer(ledger.held(ws), COLUMN_TIME, "JobSat")
    assert (record.by, record.status, record.value) == ("researcher", "confirmed", tier)
    record = ledger.in_force(ledger.held(ws), COLUMN_TIME, "WorkExp")
    assert (record.by, record.status, record.value) == ("researcher", "confirmed", "before")


@pytest.mark.parametrize(
    ("explicit", "researchers"),
    [(False, 0), (True, 2)],  # True: the positive control
)
def test_a_timing_card_answered_with_its_own_default_confirms_nothing_for_the_researcher(
    state, explicit, researchers
):
    """S4: the default of the outcome card is unknown and of the grouped card is leave; taking the
    default records no time as the researcher's, while an explicit accept does."""
    ctx, ws = state
    mapped(ctx, ws)
    one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=AT_INTAKE)
    one_row(ctx, ws, column="WorkExp", time_axis="before", time_quote=COVARIATE)
    chosen = iter(["time_say_before", confirmations.TIME_ACCEPT])

    def ask(question, options, recommended, why, **_):
        option = next(chosen) if explicit else recommended
        # an unanswered card falls to its default, which no researcher gave
        by = "researcher" if explicit else "code"
        return answered(ctx, option_id=option, label=option, text="", by=by, gate_id="g-test")

    ctx.ask = ask
    confirmations.ask_timing(ctx, ws)

    held = [
        r
        for r in ledger.held(ws)
        if r.kind == COLUMN_TIME and r.by == "researcher" and r.status == "confirmed"
    ]
    assert len(held) == researchers


@pytest.mark.parametrize(
    ("option", "typed", "remote_work", "file_states"),
    [
        (confirmations.TIME_ACCEPT, "", "before", False),  # every tier shown becomes theirs
        ("other", "WorkExp: after", "after", False),  # an exception is recorded as typed
        # a bad line never voids a good one, and a column the card did not list is read too
        ("other", "RemoteWork: after\nNoSuch: after\nWorkExp: sau", "after", False),
        # a tier whose passage the file itself states is still theirs once they accept it
        (confirmations.TIME_ACCEPT, "", "before", True),
    ],
)
def test_the_grouped_timing_card_makes_the_tiers_the_researchers(
    state, option, typed, remote_work, file_states
):
    ctx, ws = state
    _dated(ctx, ws)
    if file_states:
        with_row(ws, "JobSat", time_claim={**row_of(ws, "JobSat")["time_claim"], "source": "file"})
    cards, shown = [], []
    ctx.ask = _researcher(ctx, cards, option, typed, shown)
    confirmations.ask_timing(ctx, ws)
    confirmations.ask_timing(ctx, ws)  # asked once

    assert len(cards) == 1
    # the card carries every time it asks about as data, so an approval confirms what was shown
    rows = {r["column"]: r["tier"] for r in shown[0]["rows"] if r["tier"] != "unknown"}
    assert rows == {"WorkExp": "before", "JobSat": "after"}
    snapshot = build_snapshot(ws)
    for column, tier in (("WorkExp", remote_work), ("JobSat", "after")):
        record = ledger.in_force(ledger.held(ws), COLUMN_TIME, column)
        assert (record.by, record.status, record.value) == ("researcher", "confirmed", tier)
        claim = snapshot.timeline.columns[column]
        assert (claim.source, claim.status, claim.value) == ("researcher", "confirmed", tier)
    assert snapshot.timeline.precedes("WorkExp", "JobSat") is (remote_work == "before")


@pytest.mark.parametrize(
    ("by", "theirs"),
    [("researcher", True), ("agent", False)],  # True: the positive control
)
def test_times_a_send_back_note_sets_are_the_researchers_only_when_they_sent_it(state, by, theirs):
    """S4: the time lines of a note sent back at the stage review, a numbered line and a group
    line included, are the researcher's answer citing their gate; any other line is not read. A
    request of the note made only of times so written is done; any other stays open."""
    ctx, ws = state
    _dated(ctx, ws)
    note = "1) WorkExp: after\n2) unknown: JobSat\n3) Please also shorten the summary."
    made = requests.add(ws, requests.split(note), "dataset")
    answer = answered(ctx, option_id="other", label="other", text=note, by=by, gate_id="g-review")

    assert confirmations.read_note_times(ws, note, answer) is theirs

    states = {r["id"]: r["state"] for r in requests.held(ws)}
    times_done = requests.DONE if theirs else requests.OPEN
    assert [states[r["id"]] for r in made] == [times_done, times_done, requests.OPEN]

    for column, tier in (("WorkExp", "after"), ("JobSat", "unknown")):
        record = researcher_answer(ledger.held(ws), COLUMN_TIME, column)
        assert (
            record is not None and (record.status, record.value) == ("confirmed", tier)
        ) is theirs
        assert (record is not None and record.answer_ref == "gate:g-review") is theirs
    # a tier they set places the column; an unknown places nothing
    claim = build_snapshot(ws).timeline.columns["WorkExp"]
    assert (claim.source == "researcher" and claim.value == "after") is theirs


@pytest.mark.parametrize(("agrees", "shown"), [(True, "before"), (False, "unknown")])
def test_a_tier_its_second_reading_disputed_is_proposed_unknown(state, agrees, shown):
    ctx, ws = state
    _dated(ctx, ws)
    record = ledger.in_force(ledger.held(ws), COLUMN_TIME, "WorkExp")
    reading = TimeReading(ref="passage", tier="before" if agrees else "unknown", agrees=agrees)
    ledger.reread(ws, record, reading)
    tiers = {i["column"]: i["tier"] for i in confirmations.time_items(ws)}
    assert tiers["WorkExp"] == shown
    assert "RemoteWork" not in tiers  # the exposure is the reference, not a column to date


def test_a_later_unknown_of_the_agent_replaces_its_earlier_tier_in_the_snapshot(state):
    ctx, ws = state
    mapped(ctx, ws)
    one_row(ctx, ws, column="WorkExp", time_axis="before", time_quote=COVARIATE)
    assert build_snapshot(ws).timeline.columns["WorkExp"].value == "before"  # control: it is read
    ledger.left_open(ws, "WorkExp", "the documents do not say when it was fixed")
    claim = build_snapshot(ws).timeline.columns["WorkExp"]
    assert (claim.value, claim.status) == (None, "unknown")


@pytest.mark.parametrize("same_file", [True, False])  # False: the control, another file asks again
def test_a_later_run_on_the_same_file_reuses_the_timing_answers(state, tmp_path, same_file):
    ctx, ws = state
    _dated(ctx, ws)
    ctx.ask = _researcher(ctx, [])
    confirmations.ask_timing(ctx, ws)
    given = [c.model_dump(mode="json") for c in confirmations.snapshot(ws)]
    assert {"WorkExp", "JobSat"} <= {c["column"] for c in given if c["kind"] == "column_time"}
    if not same_file:
        given = [{**c, "sha256": "0" * 64} for c in given]  # the answers of another file

    later = tmp_path / "later"
    later.mkdir()
    ctx, ws = prepared(later, fresh=True)
    _with_guide(ws)
    _dated(ctx, ws)
    ctx.params = {**ctx.params, PRIOR_CONFIRMATIONS_PARAM: given}
    cards = []
    ctx.ask = _researcher(ctx, cards, confirmations.TIME_LEAVE)
    confirmations.ask_timing(ctx, ws)

    assert (cards == []) is same_file
    record = ledger.in_force(ledger.held(ws), COLUMN_TIME, "JobSat")
    # a reused answer names no gate of this run and no words of theirs, so it is not recorded as
    # the researcher's; with another file nothing was reused and the card was asked again
    assert record.by != "researcher"


def test_a_reference_given_beside_comparisons_is_asked_on_the_same_card(tmp_path):
    ctx, ws = prepared(tmp_path, kind="explore_dataset")
    cards = []

    def ask(question, *args, **kwargs):
        cards.append(question)
        return Answer(option_id="timing_unknown", label="x", text="", by="researcher")

    ctx.ask = ask
    found = call(
        ctx,
        ws,
        "confirm_timing",
        reference="RemoteWork",
        columns=["WorkExp"],
        comparisons=[{"reference": "WorkExp", "columns": ["JobSat"]}],
    )
    assert found.get("ok") and len(cards) == 1
    asked = {t.reference: set(t.columns) for t in build_snapshot(ws).timeline.measurement_timing}
    assert asked == {"RemoteWork": {"WorkExp"}, "WorkExp": {"JobSat"}}
