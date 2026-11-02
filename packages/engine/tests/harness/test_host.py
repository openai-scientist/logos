import inspect
import typing

from logos_engine.context import RunContext
from logos_engine.harness import HarnessHost


def _members() -> list[str]:
    hints = typing.get_type_hints(HarnessHost)
    methods = [n for n, v in vars(HarnessHost).items() if inspect.isfunction(v)]
    return [*hints, *methods]


def test_a_run_context_has_every_member_of_the_harness_host():
    members = _members()
    assert {"engine_key", "write", "emit", "ask_async"} <= set(members)
    assert [m for m in members if not hasattr(RunContext, m)] == []


def test_the_methods_of_the_host_take_the_arguments_a_run_context_takes():
    for name in ("write", "load_step_state", "save_agent_state", "emit", "ask_async"):
        wanted = inspect.signature(getattr(HarnessHost, name)).parameters
        have = inspect.signature(getattr(RunContext, name)).parameters
        assert set(wanted) <= set(have), name
