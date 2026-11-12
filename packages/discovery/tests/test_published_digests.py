"""The digest a repository publishes for a file, carried as far as the candidate.

A repository that states a digest is stating what the file is. Keeping it on the candidate is what
lets the Platform refuse a download that turned out to be something else, so the reading of it is
held to the shapes the repositories actually publish rather than to one tidy shape.
"""

import httpx
import pytest
from logos_contract.artifacts.discovery import CandidateFile

from logos_discovery.sources import dataverse, figshare, zenodo
from logos_discovery.sources.base import Hit, published_digests
from logos_discovery.sources.ckan import Ckan
from tests.conftest import json_response

SHA = "a" * 64
MD5 = "b" * 32


def _hit(doi: str, url: str = "https://example.org/record") -> Hit:
    return Hit(
        source="datacite",
        repository="r",
        record_id=doi,
        doi=doi,
        title="t",
        description="d",
        source_url=url,
        access="manual",
        access_note=None,
        license=None,
        files=(),
        n_rows=None,
        n_columns=None,
        columns=(),
    )


@pytest.mark.parametrize(
    ("value", "algorithm", "expected"),
    [
        (f"md5:{MD5}", None, (None, MD5)),
        (f"sha256:{SHA}", None, (SHA, None)),
        (MD5, "md5", (None, MD5)),
        (SHA, "SHA-256", (SHA, None)),
        (MD5, None, (None, MD5)),  # length alone names md5
        (SHA, None, (SHA, None)),  # length alone names sha256
        ({"type": "SHA-256", "value": SHA}, None, (SHA, None)),
        ({"type": "MD5", "value": MD5}, None, (None, MD5)),
        (f"  MD5:{MD5.upper()}  ", None, (None, MD5)),
        (f"sha1:{'c' * 40}", None, (None, None)),  # an algorithm nothing compares against
        (f"md5:{SHA}", None, (None, None)),  # the stated length disagrees with the algorithm
        ("not-a-digest", "md5", (None, None)),
        (None, "md5", (None, None)),
        ("", None, (None, None)),
        (12345, None, (None, None)),
    ],
)
def test_the_shapes_repositories_publish_a_digest_in(value, algorithm, expected):
    assert published_digests(value, algorithm) == expected


def test_an_unreadable_digest_yields_none_rather_than_a_guess():
    """A wrong digest refuses a good file, so nothing is inferred from a shape not recognised."""
    assert published_digests({"type": "crc32", "value": "deadbeef"}) == (None, None)


def test_a_zenodo_file_carries_the_md5_the_record_publishes(make_client):
    client, _ = make_client(
        {"https://zenodo.org/api/records/23642614": json_response("zenodo/record.json")}
    )
    hit = zenodo.resolve(client, _hit("10.5281/zenodo.23642614"))
    (file,) = hit.files
    assert file.published_md5 == "8f8306ee62689b232599a56727d8ee66"
    assert file.published_sha256 is None


def test_a_figshare_file_prefers_the_digest_figshare_computed(make_client):
    article = {
        "id": 42,
        "license": {"name": "CC BY 4.0"},
        "files": [
            {
                "id": 7,
                "name": "wages.csv",
                "download_url": "https://ndownloader.figshare.com/files/7",
                "size": 10,
                "supplied_md5": "d" * 32,
                "computed_md5": MD5,
            }
        ],
    }
    client, _ = make_client(
        {"https://api.figshare.com/v2/articles/42": httpx.Response(200, json=article)}
    )
    hit = figshare.resolve(client, _hit("10.6084/m9.figshare.42"))
    (file,) = hit.files
    assert file.published_md5 == MD5


def test_a_dataverse_file_carries_the_sha256_the_installation_publishes(make_client):
    host = "dataverse.harvard.edu"
    version = {
        "data": {
            "license": {"name": "CC0 1.0"},
            "files": [
                {
                    "dataFile": {
                        "id": 9,
                        "filename": "panel.tab",
                        "contentType": "text/tab-separated-values",
                        "tabularData": True,
                        "filesize": 20,
                        "checksum": {"type": "SHA-256", "value": SHA},
                    }
                }
            ],
        }
    }
    url = f"https://{host}/api/datasets/:persistentId/versions/:latest-published"
    client, _ = make_client({url: httpx.Response(200, json=version)})
    filled = dataverse.Dataverse(host).fill_files(client, _hit("10.7910/DVN/1"))
    assert filled is not None
    (file,) = filled.files
    assert (file.published_sha256, file.published_md5) == (SHA, None)


def test_a_ckan_resource_carries_the_hash_under_the_algorithm_it_names(make_client):
    package = {
        "success": True,
        "result": {
            "results": [
                {
                    "id": "p1",
                    "name": "wages",
                    "title": "Wages",
                    "notes": "n",
                    "license_title": "CC BY 4.0",
                    "resources": [
                        {
                            "name": "wages",
                            "url": "https://data.gov.au/data/dataset/wages.csv",
                            "format": "CSV",
                            "size": 30,
                            "hash": SHA,
                            "hash_algorithm": "sha256",
                        }
                    ],
                }
            ]
        },
    }
    api = "https://data.gov.au/data/api/3/action"
    client, _ = make_client({f"{api}/package_search": httpx.Response(200, json=package)})
    (hit,) = Ckan("data.gov.au", "data.gov.au", api).search(client, "wages", 5)
    (file,) = hit.files
    assert (file.published_sha256, file.published_md5) == (SHA, None)


def test_a_resource_stating_no_hash_leaves_the_candidate_without_one():
    """Most portals publish none, and that must stay a candidate the Platform can still import."""
    file = CandidateFile(url="https://example.org/a.csv", filename="a.csv", format="csv")
    assert (file.published_sha256, file.published_md5) == (None, None)
