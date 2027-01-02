"""Every parameter of a tool names its JSON type: a model API refuses the whole turn otherwise."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from agents.function_schema import function_schema
from logos_agent.events import with_why

import management.workspace.every_kind  # noqa: F401 - registers the kinds
from management.workspace import configuration_proposal, kinds, phases
from management.workspace.configuration_proposal import ProposedValue
from management.workspace.context import search_tool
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


@pytest.mark.parametrize("kind", kinds.NAMES)
def test_workspace_tool_schemas_have_typed_parameters(kind):
    context = SimpleNamespace(
        app_state=None,
        workspace_id=uuid4(),
        study_id=uuid4(),
        user_id=uuid4(),
        kind=kind,
        role="assistant",
        model="test",
        design_id=None,
        session_id=uuid4(),
        reading="each",
    )
    tools = [read_input_tool(context)]
    declared = kinds.kind_of(kind)
    if declared.toolkit:
        tools += declared.toolkit(context)
    tools += [search_tool(context)]
    tools += configuration_proposal.toolkit(context)
    tools += phases.toolkit(context)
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
