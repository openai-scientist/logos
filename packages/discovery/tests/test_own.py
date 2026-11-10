import pytest
from logos_contract.artifacts.discovery import Candidate

from logos_discovery.own import is_own_dataset


def candidate(title: str, doi: str | None = None) -> Candidate:
    return Candidate.model_validate(
        {
            "candidate_id": "C1",
            "source": "dataverse",
            "repository": "Harvard Dataverse",
            "record_id": "r1",
            "doi": doi,
            "title": title,
            "source_url": "https://example.org/1",
            "access": "manual",
            "fit": "strong",
            "why": "x.",
        }
    )


@pytest.mark.parametrize(
    ("title", "doi", "own"),
    [
        ("Other survey", "10.5281/ZENODO.123", True),  # its DOI is in the citation, in any case
        ("Other survey", "https://doi.org/10.5281/zenodo.123", True),
        ("Other survey", "doi:10.5281/zenodo.123", True),
        ("  remote WORK survey!! ", None, True),  # same title ignoring case and punctuation
        ("Other survey", "10.5281/zenodo.999", False),
        ("Other survey", "10.5281/zenodo.12", False),  # a prefix of the cited DOI is another one
        ("Other survey", None, False),
        ("", None, False),
    ],
)
def test_a_candidate_is_the_run_dataset_by_doi_in_the_citation_or_by_title(title, doi, own):
    found = is_own_dataset(
        candidate(title, doi),
        title="Remote work survey",
        citation="Smith. Remote work. https://doi.org/10.5281/zenodo.123.",
    )
    assert found is own


def test_a_dataset_without_a_citation_matches_by_title_only():
    assert not is_own_dataset(
        candidate("Other", "10.5281/zenodo.123"), title="Remote", citation=None
    )
    assert is_own_dataset(candidate("remote"), title="Remote", citation=None)
