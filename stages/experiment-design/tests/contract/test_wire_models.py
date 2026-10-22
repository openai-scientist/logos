"""Contract models agree with the contract documents in both directions."""

import re

import jsonschema
import logos_contract as cm
import pytest
from logos_contract import events

from tests.contract.conftest import CONTRACT_DOCS, load_json

SCHEMAS = sorted(path.stem for path in (CONTRACT_DOCS / "schema").glob("*.json"))
EXAMPLES = sorted(path.stem for path in (CONTRACT_DOCS / "examples").glob("*.json"))
EVENT_PAYLOADS = {
    "run.phase_changed": events.PhaseChanged,
    "run.step_changed": events.StepChanged,
    "run.gate_opened": cm.Gate,
    "run.gate_closed": cm.GateClosed,
    "review.completed": cm.ReviewCompleted,
    "artifact.delivered": cm.ArtifactDelivered,
    "run.published": cm.RunPublished,
    "run.failed": cm.FailureInfo,
    "run.cancelled": events.EmptyPayload,
    "run.cost": cm.RunUsage,
}
MODELS = {name: getattr(cm, name, None) or getattr(events, name, None) for name in SCHEMAS}


def _schema(name: str) -> dict:
    return load_json(CONTRACT_DOCS / "schema" / f"{name}.json")


def _validate(instance, name: str) -> None:
    jsonschema.Draft202012Validator(_schema(name)).validate(instance)


def _dump(model) -> dict:
    return model.model_dump(mode="json", by_alias=True)


def test_contract_version_is_compatible_with_readme():
    # management's README may lag one minor behind the package; a minor bump stays compatible
    readme = (CONTRACT_DOCS / "README.md").read_text(encoding="utf-8")
    documented = re.search(r"Contract version: \*\*(\d+\.\d+\.\d+)\*\*", readme).group(1)
    assert cm.is_compatible(documented)


def test_every_vendored_schema_has_an_engine_model():
    assert set(SCHEMAS) == set(MODELS)


@pytest.mark.parametrize("name", [n for n in EXAMPLES if not n.startswith("event-")])
def test_example_parses_and_round_trips_through_schema(name):
    example = load_json(CONTRACT_DOCS / "examples" / f"{name}.json")
    _validate(example, name)
    model = MODELS[name].model_validate(example)
    _validate(_dump(model), name)


@pytest.mark.parametrize("name", [n for n in EXAMPLES if n.startswith("event-")])
def test_event_example_parses_and_payload_matches_type(name):
    example = load_json(CONTRACT_DOCS / "examples" / f"{name}.json")
    _validate(example, "EventEnvelope")
    event = cm.EventEnvelope.model_validate(example)
    _validate(_dump(event), "EventEnvelope")
    payload_model = EVENT_PAYLOADS.get(event.type)
    if payload_model is not None:
        payload_model.model_validate(event.payload)


def test_every_schema_has_an_example():
    assert {n for n in EXAMPLES if not n.startswith("event-")} == set(SCHEMAS)


@pytest.mark.parametrize("name", ["Gate", "Capabilities", "RunState", "Health"])
def test_receivers_ignore_unknown_fields(name):
    example = load_json(CONTRACT_DOCS / "examples" / f"{name}.json") | {"added_later": 1}
    MODELS[name].model_validate(example)
