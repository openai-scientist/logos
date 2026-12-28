"""The words the agent is given for the kind of a finding of its own."""

from types import SimpleNamespace
from uuid import uuid4

from agents.function_schema import function_schema
from logos_dataset.explain import SENTENCES

from management.workspace.data.agent import agent_toolkit


def _kind_schema() -> dict:
    context = SimpleNamespace(
        app_state=None, workspace_id=uuid4(), user_id=None, role="assistant", model="m"
    )
    (add,) = [t for t in agent_toolkit(context) if t.name == "data_add_findings"]
    schema = function_schema(add.fn, name_override=add.name).params_json_schema
    return schema["$defs"]["FindingItem"]["properties"]["kind"]


def test_the_kind_of_a_finding_names_every_kind_of_the_library_and_stays_free():
    kind = _kind_schema()
    assert kind["type"] == "string" and "enum" not in kind  # a kind of its own is still taken
    words = kind["description"]
    assert [k for k in SENTENCES if k not in ("clear", "skipped") and k not in words] == []
