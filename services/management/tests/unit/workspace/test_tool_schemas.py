"""Every parameter of a tool names its JSON type: a model API refuses the whole turn otherwise."""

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
