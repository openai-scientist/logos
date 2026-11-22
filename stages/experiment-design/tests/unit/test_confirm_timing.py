"""confirm_timing: only the researcher's answer, or a confirmed timeline, confirms the timing; a
model's answer and auto mode confirm nothing."""

import pytest
from logos_contract.artifacts import PROJECT_VIEWS, carried_from
from logos_contract.handoff_decisions import COLUMN_TIME, in_force

from logos_experiment_design import ledger
from logos_experiment_design.plan import assemble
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
    ("by", "option", "text"),
    [("agent", "approve", ""), ("agent", "other", "Age came first")],
)
def test_a_model_answer_and_auto_mode_confirm_nothing(at_timing, by, option, text):
    ctx, ws = at_timing
    assert asked(ctx, ws, (by, option, text))["status"] == "not_confirmed"
    for hid in ("H1", "H2"):
        entry = entry_of(ws, hid)
        assert entry["timing_confirmed"] is False and entry["timing_source"] == "not_confirmed"
        assert {f"timing_{c}" for c in RANK} <= set(fork_names(ws, hid))


TYPED = "Age was fixed long before anyone worked remotely; Country I cannot say."


@pytest.mark.parametrize(
    ("quote", "confirmed", "word"),
    [
        ("Age was fixed long before anyone worked remotely", "record", "before"),  # control
        ("Age came first", "record", "unknown"),  # S4: words never typed place nothing
        # S4: what was read is the researcher's only on their yes
        ("Age was fixed long before anyone worked remotely", "not_meant", "unknown"),
    ],
)
def test_a_typed_reply_places_a_column_only_on_the_researchers_own_words(
    at_timing, monkeypatch, quote, confirmed, word
):
    from types import SimpleNamespace

    from logos_engine import statements

    def read(ctx, name, **kwargs):
        found = [statements._Item(kind="order", column="Age", value="before", quote=quote)]
        return SimpleNamespace(output=statements._Read(items=found))

    monkeypatch.setattr(statements, "run_call_blocking", read)
    ctx, ws = at_timing
    result = asked(ctx, ws, ("researcher", "other", TYPED), ("researcher", confirmed, ""))
    assert result["answers"]["Age"] == word
    # a column the reply does not place stays unanswered, never placed with another
    assert result["answers"]["Country"] == "unknown"
    held = in_force(ledger.records(ws), COLUMN_TIME, "Age")
    assert (held is not None and held.by == "researcher") == (word == "before")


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
