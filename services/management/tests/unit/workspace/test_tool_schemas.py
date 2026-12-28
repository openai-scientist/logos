"""Every parameter of a tool names its JSON type: a model API refuses the whole turn otherwise.
The labels of a data tool say what waits for the researcher and what is a look at the outcome."""

from types import SimpleNamespace
from uuid import uuid4

from agents.function_schema import function_schema

import management.workspace.every_kind  # noqa: F401 - registers the kinds
from management.workspace import configuration_proposal, kinds
from management.workspace.data.tools import data_toolkit


def _untyped(schema, path="") -> list[str]:
    found = []
    if isinstance(schema, dict):
        for name, prop in (schema.get("properties") or {}).items():
            if not any(k in prop for k in ("type", "anyOf", "oneOf", "allOf", "$ref", "enum")):
                found.append(f"{path}/{name}")
        for key, value in schema.items():
            found += _untyped(value, f"{path}/{key}")
    elif isinstance(schema, list):
        for item in schema:
            found += _untyped(item, path)
    return found


def test_every_parameter_of_the_workspace_tools_names_its_type():
    context = SimpleNamespace(
        app_state=None, workspace_id=uuid4(), study_id=uuid4(), user_id=uuid4(),
        role="assistant", model="m", kind="data",
    )  # fmt: skip
    specs = [*configuration_proposal.toolkit(context), *data_toolkit(context)]
    untyped = {spec.name: _untyped(function_schema(spec.fn).params_json_schema) for spec in specs}
    assert {name: paths for name, paths in untyped.items() if paths} == {}


def test_a_card_reads_what_its_tool_is_given():
    """A card whose parameter had another type than its tool's was lost without a word."""
    context = SimpleNamespace(
        app_state=None, workspace_id=uuid4(), study_id=uuid4(), user_id=uuid4(), design_id=None,
        session_id=uuid4(), role="assistant", model="m", kind="data", reading="each",
    )  # fmt: skip
    specs = [*configuration_proposal.toolkit(context)]
    specs += [spec for toolkit in kinds.toolkits().values() for spec in toolkit(context)]
    cards = [spec for spec in specs if spec.preview is not None]
    assert len(cards) > 5
    for spec in cards:
        given, read = (
            function_schema(fn).params_json_schema["properties"] for fn in (spec.fn, spec.preview)
        )
        typed = {name: shape for name, shape in read.items() if shape.keys() - {"title", "default"}}
        assert typed == {name: given.get(name) for name in typed}, spec.name


def test_an_open_question_needs_no_options():
    from management.workspace.data.agent import agent_toolkit
    from management.workspace.design import researcher
    from management.workspace.question import agent as question

    context = SimpleNamespace(
        app_state=None, workspace_id=uuid4(), study_id=uuid4(), user_id=uuid4(),
        role="assistant", model="m", kind="data", reading="each",
    )  # fmt: skip
    for specs in (agent_toolkit(context), question.question_toolkit(context),
                  researcher.toolkit(context, None, None)):  # fmt: skip
        (ask,) = [spec for spec in specs if spec.name == "ask_researcher"]
        schema = function_schema(ask.fn, strict_json_schema=False).params_json_schema
        assert "options" not in schema["required"]


def test_every_tool_the_phases_name_is_given_to_the_data_agent():
    """A phase that asks for a tool (in what its exit says to do) the agent was
    never given cannot be left: the agent can only say the tool is missing."""
    import re

    from logos_dataset import phases

    from management.workspace import review as reviews
    from management.workspace.data.agent import agent_toolkit

    context = SimpleNamespace(
        app_state=None, workspace_id=uuid4(), study_id=uuid4(), user_id=uuid4(),
        role="assistant", model="m", kind="data",
    )  # fmt: skip
    specs = [*data_toolkit(context), *agent_toolkit(context), *reviews.toolkit(context)]
    given = {spec.name for spec in specs} | {"data_load_outcome"}  # the sandbox's own
    named = {n for text in phases.HINTS.values() for n in re.findall(r"\bdata_\w+", text)}
    assert named - given == set()


def test_the_labels_say_what_waits_and_what_reads_the_outcome():
    context = SimpleNamespace(
        app_state=None, workspace_id=uuid4(), user_id=uuid4(), role="assistant", model="m"
    )
    labels = {spec.name: spec.labels for spec in data_toolkit(context)}
    assert labels["data_decide"].decision is True
    assert labels["data_decide"].changes_data == "value"
    assert labels["data_look_at_outcome"].reads_outcome is True
    assert labels["data_seal"].decision is True


async def test_an_unknown_limit_is_refused_with_those_there_are():
    from management.workspace.data.agent import agent_toolkit

    context = SimpleNamespace(
        app_state=None, workspace_id=uuid4(), user_id=uuid4(), role="assistant", model="m"
    )
    (tool,) = [t for t in agent_toolkit(context) if t.name == "data_propose_params"]
    assert "min_cell" in await tool.refuses({"field": "none_such"})
    assert await tool.refuses({"field": "min_cell"}) is None
