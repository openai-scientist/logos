"""The first stage of a run on a version published from a data Workspace gets the research
contract frozen with that version; a version from anywhere else gets none."""

from types import SimpleNamespace
from uuid import uuid4

from management.research.orchestrator import first_stage_inputs

CONTRACT = {"schema_version": "1.3", "constraints": [{"kind": "forbidden_column"}]}


class Db:
    def __init__(self, version, dataset):
        self.version, self.dataset = version, dataset

    async def get(self, model, key):
        return self.version if model.__name__ == "DatasetVersion" else self.dataset


def _version(details):
    return SimpleNamespace(
        id=uuid4(), dataset_id=uuid4(), version_number=2, original_filename="v2.parquet",
        sha256="a" * 64, size_bytes=10, row_count=3, source_type="upload", storage="local",
        disclosure="standard", source_details=details,
    )  # fmt: skip


async def _params(details):
    run = SimpleNamespace(
        dataset_version_id=uuid4(), pipeline_key="research", validation_dataset_version_id=None,
        documentation_file_ids=[],
    )  # fmt: skip
    app_state = SimpleNamespace(
        settings=SimpleNamespace(pipelines={"research": [SimpleNamespace(engine="dataset")]})
    )
    db = Db(_version(details), SimpleNamespace(name="bank", description=None))
    return (await first_stage_inputs(db, app_state, run)).params["dataset"]


async def test_a_published_version_hands_its_contract_to_the_first_stage():
    assert (await _params({"research_contract": CONTRACT}))["research_contract"] == CONTRACT


async def test_a_version_from_no_workspace_hands_no_contract():
    assert "research_contract" not in await _params({})
