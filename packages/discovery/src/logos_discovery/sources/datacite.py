"""DataCite: the index of dataset DOIs across repositories."""

import httpx

from logos_discovery.sources.base import Hit, clean_text, get_json, plain_query

__all__ = ["DataCite"]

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
        description=clean_text(descriptions[0].get("description"))[:2000],
        source_url=attributes.get("url") or f"https://doi.org/{doi}",
        access="manual",
        access_note=_UNLISTED,
        license=licensed.get("rightsIdentifier") or licensed.get("rights"),
        files=(),
        n_rows=None,
        n_columns=None,
        columns=(),
    )
