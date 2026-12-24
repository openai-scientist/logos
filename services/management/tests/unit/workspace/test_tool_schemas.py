"""Every parameter of a tool names its JSON type: a model API refuses the whole turn otherwise.
The labels of a data tool say what waits for the researcher and what is a look at the outcome."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from agents.function_schema import function_schema
from logos_agent.events import with_why

from management.workspace import configuration_proposal, final_review, kinds, phases, tutor
from management.workspace.configuration_proposal import ProposedValue
from management.workspace.context import context_toolkit
from management.workspace.data.agent import agent_toolkit
from management.workspace.data.tools import data_toolkit
from management.workspace.turns import read_input_tool


def _check(schema, path):
    assert {"type", "anyOf", "oneOf", "$ref"} & schema.keys(), path
    for group in ("properties", "$defs"):
        for name, child in schema.get(group, {}).items():
            _check(child, f"{path}.{group}.{name}")
    if "items" in schema:
        _check(schema["items"], f"{path}.items")
    for group in ("anyOf", "oneOf", "allOf"):
        for i, child in enumerate(schema.get(group, [])):
            _check(child, f"{path}.{group}[{i}]")


@pytest.mark.parametrize("kind", kinds.NAMES)
def test_workspace_tool_schemas_have_typed_parameters(kind):
    context = SimpleNamespace(
        app_state=None, workspace_id=uuid4(), study_id=uuid4(), user_id=uuid4(),
        kind=kind, role="assistant", model="test", design_id=None, session_id=uuid4(),
    )
    tools = [read_input_tool(context)]
    declared = kinds.kind_of(kind)
    if declared.toolkit:
        tools += declared.toolkit(context)
    tools += context_toolkit(context)
    tools += configuration_proposal.toolkit(context)
    tools += final_review.toolkit(context)
    tools += phases.toolkit(context)
    tools += [tutor.review_tool(context)]
    if kind == "data":
        tools += agent_toolkit(context)
    for tool in tools:
        schema = function_schema(tool.fn, name_override=tool.name).params_json_schema
        _check(with_why(schema), f"{kind}.{tool.name}")


@pytest.mark.parametrize("value", ["guided", 3, 0.05, True, ["arxiv", "crossref"], None])
def test_proposed_values_keep_their_json_type(value):
    option = ProposedValue(label="Choice", value=value, consequence="Change", recommended=False)
    assert option.value == value
    assert type(option.value) is type(value)


def test_proposed_values_refuse_free_form_objects():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ProposedValue(label="Choice", value={"unknown": 1}, consequence="Change", recommended=False)


def test_every_tool_the_phases_name_is_given_to_the_data_agent():
    """A phase that asks for a tool (in what its exit says to do) the agent was never given cannot
    be left: the agent can only say the tool is missing."""
    import re

    from logos_dataset import phases

    from management.workspace import final_review
    from management.workspace.data.agent import agent_toolkit

    context = SimpleNamespace(
        app_state=None, workspace_id=uuid4(), study_id=uuid4(), user_id=uuid4(),
        role="assistant", model="m", kind="data",
    )  # fmt: skip
    specs = [*data_toolkit(context), *agent_toolkit(context), *final_review.toolkit(context)]
    given = {spec.name for spec in specs} | {"data_load_outcome"}  # the sandbox's own
    named = {n for text in phases.HINTS.values() for n in re.findall(r"\bdata_\w+", text)}
    assert named - given == set()


def test_the_labels_say_what_waits_and_what_reads_the_outcome():
    context = SimpleNamespace(
        app_state=None, workspace_id=uuid4(), user_id=uuid4(), role="assistant", model="m"
    )
    labels = {spec.name: spec.labels for spec in data_toolkit(context)}
    assert labels["data_approve_step"].decision is True
    assert labels["data_approve_step"].changes_data == "value"
    assert labels["data_label_issues"].reads_outcome is True
    assert labels["data_seal"].decision is True
