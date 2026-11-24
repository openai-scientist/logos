"""OpenML: machine-learning datasets, searched through the index that openml.org itself uses."""

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import httpx
from logos_contract.artifacts.discovery import CandidateColumn, CandidateFile

from logos_discovery.sources.base import TIMEOUT, Hit, clean_text, get_json, plain_query

__all__ = ["OpenML"]

_SEARCH = "https://www.openml.org/es/data/data/_search"
_API = "https://www.openml.org/api/v1/json"
_CSV = "https://www.openml.org/data/get_csv/{file_id}/{name}.csv"
_FILE_ID = re.compile(r"/download/(\d+)/")
_CHECKS = 4  # csv checks in flight at once, gentle on one host
_UNREADABLE = (
    "OpenML publishes this dataset only as ARFF or Parquet, which the Platform does not take. "
    "Download it from OpenML and convert it to csv."
)


class OpenML:
    """OpenML has no free-text search in its JSON API, so this asks the search index behind the
    openml.org site (an Elasticsearch ``_search``) for active datasets, ranked by text match."""

    key = "openml"

    def search(self, client: httpx.Client, query: str, limit: int) -> list[Hit]:
        body = {
            "query": {
                "bool": {
                    "must": {
                        "simple_query_string": {
                            "query": plain_query(query),
                            "fields": ["name^3", "description", "tags.tag"],
                        }
                    },
                    "filter": [{"term": {"status": "active"}}],
                }
            },
            "size": limit,
            "_source": [
                "data_id",
                "name",
                "description",
                "url",
                "licence",
                "qualities.NumberOfInstances",
                "qualities.NumberOfFeatures",
            ],
        }
        response = client.post(_SEARCH, json=body, timeout=TIMEOUT)
        response.raise_for_status()
        docs = [item["_source"] for item in response.json()["hits"]["hits"]]
        # One csv check per hit; they run together, the hits keep the index's order.
        with ThreadPoolExecutor(max_workers=_CHECKS) as pool:
            return list(pool.map(lambda doc: self._hit(client, doc), docs))

    def _hit(self, client: httpx.Client, doc: dict) -> Hit:
        data_id = str(doc["data_id"])
        name = str(doc["name"])
        qualities = doc.get("qualities") or {}
        match = _FILE_ID.search(doc.get("url") or "")
        files: tuple[CandidateFile, ...] = ()
        if match:
            url = _CSV.format(file_id=match.group(1), name=re.sub(r"[^\w.\-]", "_", name))
            if self._csv_exists(client, url):
                files = (CandidateFile(url=url, filename=f"{name}.csv", format="csv"),)
        return Hit(
            source="openml",
            repository="OpenML",
            record_id=data_id,
            doi=None,
            title=name,
            description=clean_text(doc.get("description")),
            source_url=f"https://www.openml.org/search?type=data&id={data_id}",
            access="open" if files else "manual",
            access_note=None if files else _UNREADABLE,
            license=doc.get("licence"),
            files=files,
            n_rows=_count(qualities.get("NumberOfInstances")),
            n_columns=_count(qualities.get("NumberOfFeatures")),
            columns=(),
        )

    @staticmethod
    def _csv_exists(client: httpx.Client, url: str) -> bool:
        """Whether OpenML serves this dataset as csv. Older uploads have a csv, newer ones do
        not. Only the response headers are read. A probe that fails leaves this hit to be
        requested by hand instead of failing every hit of the search."""
        try:
            with client.stream("GET", url, timeout=TIMEOUT) as response:
                if response.status_code == 404:
                    return False
                response.raise_for_status()
                return "html" not in response.headers.get("content-type", "")
        except httpx.HTTPError:
            return False

    def enrich(self, client: httpx.Client, hit: Hit) -> Hit:
        features = get_json(client, f"{_API}/data/features/{hit.record_id}")
        columns = tuple(
            CandidateColumn(
                name=str(feature["name"]),
                type=feature.get("data_type"),
                n_missing=_count(feature.get("number_of_missing_values")),
                n_distinct=len(feature["nominal_value"]) if feature.get("nominal_value") else None,
            )
            for feature in features["data_features"]["feature"]
        )
        n_rows, n_columns = hit.n_rows, hit.n_columns
        if n_rows is None or n_columns is None:
            listed = get_json(client, f"{_API}/data/qualities/{hit.record_id}")
            values = {q["name"]: q["value"] for q in listed["data_qualities"]["quality"]}
            n_rows = n_rows if n_rows is not None else _count(values.get("NumberOfInstances"))
            n_columns = (
                n_columns if n_columns is not None else _count(values.get("NumberOfFeatures"))
            )
        return replace(
            hit, columns=columns, n_rows=n_rows, n_columns=n_columns or len(columns) or None
        )


def _count(value: object) -> int | None:
    try:
        number = int(float(str(value)))
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None
