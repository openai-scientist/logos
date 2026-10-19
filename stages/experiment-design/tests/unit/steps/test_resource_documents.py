"""Every drafting and checking role reads the resource register, with its verified records."""

from logos_experiment_design.agents.prompts import prompt
from logos_experiment_design.agents.resources.models import Resource, ResourcesDoc
from logos_experiment_design.agents.resources.step import render
from logos_experiment_design.steps.common import with_resources
from tests.support.stores import store_for

REVISION = "78edba255941a9f67828b606e79a08e497c9298f"


def _doc() -> ResourcesDoc:
    return ResourcesDoc(
        resources=[
            Resource(
                resource_id="benchmark:beir",
                kind="benchmark",
                name="BEIR",
                origin="evidence_card",
                status="verified",
                revision=REVISION,
                license="cc-by-sa-4.0",
                contamination_risk="low",
                source_url="https://huggingface.co/datasets/BeIR/beir",
            )
        ],
        minimums={},
        shortfalls=[],
    )


def test_the_rendered_register_has_id_revision_license_contamination_and_url():
    text = render(_doc())
    for expected in (
        "benchmark:beir",
        "BEIR",
        REVISION,
        "cc-by-sa-4.0",
        "low",
        "https://huggingface.co/datasets/BeIR/beir",
    ):
        assert expected in text


def test_the_workspace_document_holds_the_revision_and_license(tmp_path):
    store = store_for(tmp_path)
    store.write(3, "resources.md", render(_doc()))
    workspace: dict[str, str] = {}
    assert with_resources(store, workspace) == ["resources"]
    assert REVISION in workspace["resources"]
    assert "cc-by-sa-4.0" in workspace["resources"]


def test_no_register_adds_no_required_document(tmp_path):
    workspace: dict[str, str] = {}
    assert with_resources(store_for(tmp_path), workspace) == []
    assert workspace == {}


def test_prompts_tell_roles_to_use_the_register_and_pin_baselines():
    design = prompt("design")
    assert "revision, license, contamination label" in design
    assert "package and exact version" in design
    assert "missing when it holds them" in prompt("methodologist")
    assert "PyPI" in prompt("surveyor")
