"""Each change whose gain is a hypothesis has a switch, on by default, so its effect is measured
by turning it off alone on the same record."""

from __future__ import annotations

from logos_writing.settings import WritingSettings

SWITCHES = ("discussion_alternatives", "discussion_theories", "plan_by_moves")


def test_each_switch_is_on_by_default_and_turns_off_alone():
    on = WritingSettings()
    assert all(getattr(on, k) is True for k in SWITCHES)
    for k in SWITCHES:
        off = WritingSettings(**{k: False})
        assert [s for s in SWITCHES if getattr(off, s) is False] == [k]


def test_the_planner_reads_each_switch():
    import inspect

    from logos_writing.steps import contracts

    source = inspect.getsource(contracts.Planner)
    assert all(f"ctx.settings.{k}" in source for k in SWITCHES)
