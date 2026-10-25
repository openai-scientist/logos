import pytest
from pydantic import ValidationError

from logos_contract import IMPORT_HOSTS, DatasetImport
from logos_contract.artifacts import DATASET_CANDIDATES, Candidate, Candidates, SearchBrief
from logos_contract.paths import CALLBACK_DATASET_IMPORT

BRIEF = {
    "concepts": [{"name": "job satisfaction", "synonyms": ["work satisfaction"]}],
    "queries": ["job satisfaction survey"],
}
CANDIDATE = {
    "candidate_id": "C1",
    "source": "dataverse",
    "repository": "Harvard Dataverse",
    "record_id": "doi:10.7910/DVN/X",
    "title": "Workplace survey",
    "source_url": "https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/X",
    "access": "open",
    "fit": "strong",
    "why": "It measures job satisfaction.",
}


def test_candidates_round_trip_with_their_schema_id():
    doc = Candidates.model_validate({"brief": BRIEF, "candidates": [CANDIDATE]})
    dumped = doc.model_dump(mode="json", by_alias=True)
    assert dumped["schema"] == DATASET_CANDIDATES == "dataset.candidates/v1"
    assert dumped["purpose"] == "primary"
    assert Candidates.model_validate(dumped) == doc


def test_a_search_brief_needs_a_query_and_a_synonym_per_concept():
    with pytest.raises(ValidationError):
        SearchBrief.model_validate(BRIEF | {"queries": []})
    with pytest.raises(ValidationError):
        SearchBrief.model_validate(BRIEF | {"concepts": [{"name": "x", "synonyms": []}]})


def test_a_candidate_access_and_fit_are_closed_sets():
    with pytest.raises(ValidationError):
        Candidate.model_validate(CANDIDATE | {"access": "login"})
    with pytest.raises(ValidationError):
        Candidate.model_validate(CANDIDATE | {"fit": "great"})


def test_import_hosts_cover_every_downloading_source_and_the_route_is_named():
    assert set(IMPORT_HOSTS) == {"openml", "dataverse", "ckan", "zenodo", "dryad", "figshare"}
    assert "dataverse.harvard.edu" in IMPORT_HOSTS["dataverse"]
    assert CALLBACK_DATASET_IMPORT == "/dataset-import"
    body = DatasetImport(
        source="zenodo",
        record_id="1",
        file_url="https://zenodo.org/records/1/files/a.csv",
        filename="a.csv",
        title="A",
        source_url="https://zenodo.org/records/1",
    )
    assert body.license is None
