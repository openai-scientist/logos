from logos_experiment_design.agents.resources.models import Resource, ResourcesDoc


def test_resource_document_preserves_unknown_and_cited_statuses():
    resource = Resource(
        resource_id="r",
        kind="baseline",
        name="Baseline",
        origin="registry",
        source_url="https://example.test/paper",
        status="cited",
    )
    doc = ResourcesDoc(
        resources=[resource], minimums={"benchmark": 1, "baseline": 2}, shortfalls=[]
    )
    restored = ResourcesDoc.model_validate_json(doc.model_dump_json(by_alias=True))
    assert restored.resources[0].status == "cited"
    assert restored.resources[0].revision is None
