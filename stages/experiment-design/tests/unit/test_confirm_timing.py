"""confirm_timing: only the researcher's answer, or a confirmed timeline, confirms the timing; a
model's answer and auto mode confirm nothing."""

import pytest

from logos_experiment_design.plan import assemble
from tests.support import world
from tests.support.world import call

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
