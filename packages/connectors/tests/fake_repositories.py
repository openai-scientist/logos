"""The six public repositories, answering from their own documented shapes, with no network.

Each entry serves what that repository's API really returns for a record, trimmed to the fields a
reader looks at, plus the file itself. The canary lives in the file body — a repository's cell
value is inside its data file and nowhere else — so the conformance suite proves a describe card
never reaches it.

A digest is served where the real repository publishes one, and it is the true digest of the body,
so the verified path is exercised rather than only the unverifiable one.
"""

import hashlib
import json

import httpx
from fake_source import CANARY

from logos_connectors.kinds import repository

#: One row of data per repository, carrying the canary a card must never show.
BODY = f"name,note\nada,{CANARY}\ngrace,plain\n".encode()
MD5 = hashlib.md5(BODY, usedforsecurity=False).hexdigest()
SHA256 = hashlib.sha256(BODY).hexdigest()

RECORD_ID = {
    "zenodo": "23642614",
    "figshare": "42",
    "dryad": "doi:10.5061/dryad.abc123",
    "openml": "61",
    "dataverse": "doi:10.7910/DVN/ABCDEF",
    "ckan": "wages",
}
HOST = {"ckan": "data.gov.au", "dataverse": "dataverse.harvard.edu"}

#: The id each repository answers with, which is not always the id a record is looked up by: a
#: CKAN package is addressed by its name and identified by its uuid.
CANONICAL = {**RECORD_ID, "ckan": "p1"}

#: What each repository calls the record. An OpenML dataset has a name, not a title.
TITLE = {key: "Wages of the public sector" for key in RECORD_ID} | {"openml": "wages"}
FILE = "https://files.example.org/wages.csv"

_PAYLOADS: dict[str, dict[str, object]] = {
    "zenodo": {
        "https://zenodo.org/api/records?size=1": {"hits": {"hits": []}},
        "https://zenodo.org/api/records/23642614": {
            "id": 23642614,
            "metadata": {
                "title": "Wages of the public sector",
                "description": "<p>One row per person.</p>",
                "access_right": "open",
                "license": {"id": "cc-by-4.0"},
            },
            "files": [
                {"key": "readme.txt", "size": 3, "links": {"self": "https://x/readme.txt"}},
                {
                    "key": "wages.csv",
                    "size": len(BODY),
                    "checksum": f"md5:{MD5}",
                    "links": {"self": FILE},
                },
            ],
        },
    },
    "figshare": {
        "https://api.figshare.com/v2/articles?page_size=1": [],
        "https://api.figshare.com/v2/articles/42": {
            "id": 42,
            "title": "Wages of the public sector",
            "description": "One row per person.",
            "license": {"name": "CC BY 4.0"},
            "url_public_html": "https://figshare.com/articles/42",
            "files": [
                {"id": 1, "name": "link", "is_link_only": True, "download_url": FILE},
                {
                    "id": 7,
                    "name": "wages.csv",
                    "size": len(BODY),
                    "download_url": FILE,
                    "computed_md5": MD5,
                },
            ],
        },
    },
    "dryad": {
        "https://datadryad.org/api/v2/datasets?per_page=1": {"_embedded": {}},
        "https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.abc123": {
            "title": "Wages of the public sector",
            "abstract": "One row per person.",
            "license": "https://creativecommons.org/publicdomain/zero/1.0/",
            "_links": {"stash:version": {"href": "/api/v2/versions/9"}},
        },
        "https://datadryad.org/api/v2/versions/9/files": {
            "_embedded": {
                "stash:files": [
                    {
                        "path": "wages.csv",
                        "size": len(BODY),
                        "mimeType": "text/csv",
                        "digest": MD5,
                        "digestType": "md5",
                        "_links": {"stash:file-download": {"href": "/api/v2/files/3/download"}},
                    }
                ]
            }
        },
    },
    "openml": {
        "https://www.openml.org/api/v1/json/data/list/limit/1": {"data": {"dataset": []}},
        "https://www.openml.org/api/v1/json/data/61": {
            "data_set_description": {
                "id": "61",
                "name": "wages",
                "description": "One row per person.",
                "licence": "Public",
                "url": "https://api.openml.org/data/v1/download/61/wages.arff",
            }
        },
    },
    "dataverse": {
        "https://dataverse.harvard.edu/api/info/version": {"data": {"version": "6.3"}},
        "https://dataverse.harvard.edu/api/datasets/:persistentId/versions/:latest-published": {
            "data": {
                "license": {"name": "CC0 1.0"},
                "metadataBlocks": {
                    "citation": [
                        {"typeName": "title", "value": "Wages of the public sector"},
                    ]
                },
                "files": [
                    {"restricted": True, "dataFile": {"id": 1, "filename": "secret.csv"}},
                    {
                        "dataFile": {
                            "id": 9,
                            "filename": "wages.csv",
                            "filesize": len(BODY),
                            "checksum": {"type": "SHA-256", "value": SHA256},
                        }
                    },
                ],
            }
        },
    },
    "ckan": {
        "https://data.gov.au/data/api/3/action/site_read": {"success": True},
        "https://data.gov.au/data/api/3/action/package_show": {
            "success": True,
            "result": {
                "id": "p1",
                "name": "wages",
                "title": "Wages of the public sector",
                "notes": "One row per person.",
                "license_title": "CC BY 4.0",
                "resources": [
                    {
                        "name": "wages",
                        "url": FILE,
                        "format": "CSV",
                        "size": len(BODY),
                        "hash": SHA256,
                        "hash_algorithm": "sha256",
                    }
                ],
            },
        },
    },
}

#: Where each repository's file is served from, once its record names it.
_DOWNLOADS = {
    "zenodo": FILE,
    "figshare": FILE,
    "dryad": "https://datadryad.org/api/v2/files/3/download",
    "openml": "https://www.openml.org/data/get_csv/61/wages.csv",
    "dataverse": "https://dataverse.harvard.edu/api/access/datafile/9",
    "ckan": FILE,
}


def source_for(key: str) -> object:
    """A repository source answering from the table above, with nothing reaching the network."""
    routes = dict(_PAYLOADS[key])
    download = _DOWNLOADS[key]

    def handler(request: httpx.Request) -> httpx.Response:
        address = str(request.url)
        if address == download:
            return httpx.Response(200, content=BODY, headers={"content-type": "text/csv"})
        # An empty list is a real answer from a repository, so absence is checked, not falsiness.
        bare = str(request.url.copy_with(query=None))
        if address in routes:
            payload = routes[address]
        elif bare in routes:
            payload = routes[bare]
        else:
            raise AssertionError(f"unexpected request: {request.method} {address}")
        return httpx.Response(
            200, content=json.dumps(payload).encode(), headers={"content-type": "application/json"}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return repository(key, client, host=HOST.get(key))
