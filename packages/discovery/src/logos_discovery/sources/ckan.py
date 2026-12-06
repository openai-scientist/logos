"""CKAN open-data portals run by governments."""

from dataclasses import replace

import httpx
from logos_contract.artifacts.discovery import CandidateColumn, CandidateFile
from logos_contract.imports import IMPORT_HOSTS

from logos_discovery.sources.base import (
    TIMEOUT,
    Hit,
    clean_text,
    file_format,
    get_json,
    host_of,
    named_with_format,
    plain_query,
    published_digests,
)

__all__ = ["Ckan", "portals"]

#: Portal host -> (name, base of the CKAN action API). catalog.data.gov is not here: it left CKAN
#: and has no ``package_search``.
_PORTALS = {
    "data.gov.au": ("data.gov.au", "https://data.gov.au/data/api/3/action"),
    "data.gov.uk": ("data.gov.uk", "https://data.gov.uk/api/3/action"),
    "open.canada.ca": ("Open Government Canada", "https://open.canada.ca/data/api/3/action"),
}


class Ckan:
    """One CKAN portal."""

    def __init__(self, host: str, name: str, api: str) -> None:
        self.host = host
        self.key = f"ckan:{host}"
        self.repository = name
        self.api = api

    def search(self, client: httpx.Client, query: str, limit: int) -> list[Hit]:
        found = get_json(
            client, f"{self.api}/package_search", params={"q": plain_query(query), "rows": limit}
        )
        if not found.get("success"):
            raise httpx.HTTPError(f"{self.host} answered package_search with success=false")
        hits = []
        for package in found["result"]["results"]:
            hit = self._hit(package)
            if hit is not None:
                hits.append(hit)
        return hits

    def _hit(self, package: dict) -> Hit | None:
        """None when the dataset has no resource in a format the Platform reads: there is
        nothing a researcher could import or request."""
        readable = []
        for resource in package.get("resources", []):
            url = resource.get("url") or ""
            fmt = file_format(url, resource.get("format"))
            if fmt is not None and url.startswith("https://"):  # the client refuses plain http
                readable.append((resource, url, fmt))
        if not readable:
            return None
        files = tuple(
            CandidateFile(
                url=url,
                filename=named_with_format(url, fmt, resource.get("name") or package["name"]),
                format=fmt,
                size_bytes=_size(resource.get("size")),
                published_sha256=_digests(resource)[0],
                published_md5=_digests(resource)[1],
            )
            for resource, url, fmt in readable
            if host_of(url) in IMPORT_HOSTS["ckan"]
        )[:20]
        if files:
            access, note = "open", None
        else:
            hosts = sorted({host_of(url) for _, url, _ in readable})
            access = "manual"
            note = (
                f"The data files are hosted on {', '.join(hosts)}, which the Platform cannot "
                f"import from. Download them from {self.repository} and upload them."
            )
        return Hit(
            source="ckan",
            repository=self.repository,
            record_id=package["id"],
            doi=None,
            title=clean_text(package.get("title")),
            description=clean_text(package.get("notes")),
            source_url=f"https://{self.host}/dataset/{package['name']}",
            access=access,
            access_note=note,
            license=package.get("license_title") or package.get("license_id"),
            files=files,
            n_rows=None,
            n_columns=None,
            columns=(),
        )

    def enrich(self, client: httpx.Client, hit: Hit) -> Hit:
        """Read the data dictionary of a file that the portal loaded into its datastore."""
        if not hit.files:
            return hit
        package = get_json(client, f"{self.api}/package_show", params={"id": hit.record_id})
        resource = next(
            (
                r
                for r in package["result"].get("resources", [])
                if r.get("url") == hit.files[0].url and r.get("datastore_active")
            ),
            None,
        )
        if resource is None:
            return hit
        response = client.get(
            f"{self.api}/datastore_search",
            params={"resource_id": resource["id"], "limit": 0},
            timeout=TIMEOUT,
            follow_redirects=True,
        )
        if response.status_code in (403, 404):
            return hit
        response.raise_for_status()
        result = response.json()["result"]
        columns = tuple(
            CandidateColumn(name=field["id"], type=field.get("type"))
            for field in result.get("fields", [])
            if field["id"] != "_id"
        )
        if not columns:
            return hit
        return replace(
            hit,
            columns=columns,
            n_rows=result.get("total") if isinstance(result.get("total"), int) else hit.n_rows,
            n_columns=len(columns),
        )


def portals() -> tuple[Ckan, ...]:
    return tuple(
        Ckan(host, *_PORTALS[host]) for host in sorted(IMPORT_HOSTS["ckan"]) if host in _PORTALS
    )


def _digests(resource: dict) -> tuple[str | None, str | None]:
    return published_digests(resource.get("hash"), resource.get("hash_algorithm") or "md5")


def _size(value: object) -> int | None:
    return value if isinstance(value, int) and value >= 0 else None
