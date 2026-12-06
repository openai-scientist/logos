"""DataCite: the index of dataset DOIs across repositories."""

from dataclasses import dataclass
from urllib.parse import quote

import httpx

from logos_discovery.sources.base import Hit, clean_text, get_json, plain_query

__all__ = ["DataCite", "Record", "lookup"]

_API = "https://api.datacite.org/dois"
_UNLISTED = "The files of the record have not been listed."


class DataCite:
    """Records found here carry no files until ``resolve`` reads them from their repository."""

    key = "datacite"

    def search(self, client: httpx.Client, query: str, limit: int) -> list[Hit]:
        found = get_json(
            client,
            _API,
            params={
                "query": plain_query(query),
                "resource-type-id": "dataset",
                "page[size]": limit,
            },
        )
        return [_hit(item["attributes"]) for item in found["data"]]

    def enrich(self, client: httpx.Client, hit: Hit) -> Hit:
        return hit


@dataclass(frozen=True)
class Record:
    """What DataCite states of one DOI: the fields a data citation is built from."""

    doi: str
    title: str
    creators: tuple[str, ...]
    year: int | None
    publisher: str
    version: str | None
    license: str | None
    url: str
    kind: str | None  # DataCite's resourceTypeGeneral: "Dataset" for a dataset


def lookup(client: httpx.Client, doi: str) -> Record | None:
    """The DataCite record of ``doi``, or None when DataCite has none. Only the DOI is sent.
    Raises ``httpx.HTTPError`` on a transport or other status error."""
    try:
        found = get_json(client, f"{_API}/{quote(doi.strip(), safe='/')}")
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 404:
            return None
        raise
    attributes = found["data"]["attributes"]
    rights = attributes.get("rightsList") or []
    licensed = next((r for r in rights if r.get("rightsIdentifier") or r.get("rights")), {})
    creators = tuple(
        clean_text(c.get("name")) for c in attributes.get("creators") or [] if c.get("name")
    )
    return Record(
        doi=attributes["doi"],
        title=clean_text((attributes.get("titles") or [{}])[0].get("title")),
        creators=creators,
        year=attributes.get("publicationYear"),
        publisher=clean_text(attributes.get("publisher")),
        version=attributes.get("version"),
        license=licensed.get("rightsIdentifier") or licensed.get("rights"),
        url=attributes.get("url") or f"https://doi.org/{attributes['doi']}",
        kind=(attributes.get("types") or {}).get("resourceTypeGeneral"),
    )


def _hit(attributes: dict) -> Hit:
    doi = attributes["doi"]
    titles = attributes.get("titles") or [{}]
    descriptions = attributes.get("descriptions") or [{}]
    rights = attributes.get("rightsList") or []
    licensed = next((r for r in rights if r.get("rightsIdentifier") or r.get("rights")), {})
    return Hit(
        source="datacite",
        repository=attributes.get("publisher") or "unknown",
        record_id=doi,
        doi=doi,
        title=clean_text(titles[0].get("title")),
        description=clean_text(descriptions[0].get("description")),
        source_url=attributes.get("url") or f"https://doi.org/{doi}",
        access="manual",
        access_note=_UNLISTED,
        license=licensed.get("rightsIdentifier") or licensed.get("rights"),
        files=(),
        n_rows=None,
        n_columns=None,
        columns=(),
    )
