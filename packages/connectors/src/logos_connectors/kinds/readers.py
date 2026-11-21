"""One reader per public repository: how a record is addressed, and how its JSON is shaped.

Nothing here connects, streams, digests or refuses: a reader turns a record id into a ``Record``
and leaves the rest to ``RepositorySource``. That is the whole point of the split — a repository
is added by describing its JSON, not by writing a connector.

The addresses are each repository's documented public API. Where a repository publishes a digest
with a file it is read here, because it is the only thing that lets a download be held to what the
record says it is.
"""

from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from logos_connectors.errors import ConnectorError
from logos_connectors.kinds.repository import Get, Record, readable

__all__ = [
    "Ckan",
    "Dataverse",
    "Dryad",
    "Figshare",
    "OpenMl",
    "Zenodo",
]

#: Files of one record a reader hands on at most. A record with hundreds of files is a collection,
#: and a researcher picks from a list, not from all of them.
MAX_FILES = 20


def _entries(payload: Any, *path: str) -> list[Any]:
    """A list at ``path`` of a JSON document, or empty. A payload shaped otherwise is malformed."""
    if not isinstance(payload, dict):
        raise ConnectorError("source_malformed")
    found: Any = payload
    for step in path:
        if not isinstance(found, dict):
            return []
        found = found.get(step)
    return [item for item in found if isinstance(item, dict)] if isinstance(found, list) else []


def _text(value: Any, *keys: str) -> str | None:
    """A string under the first of ``keys`` that holds one, reading through a nested object."""
    if isinstance(value, dict):
        for key in keys:
            found = value.get(key)
            if isinstance(found, str) and found.strip():
                return found
        return None
    return value if isinstance(value, str) and value.strip() else None


@dataclass(frozen=True)
class Zenodo:
    """Zenodo records. Every file entry states ``md5:<hex>``, so every fetch is verifiable."""

    key: str = "zenodo"
    probe_url: str = "https://zenodo.org/api/records?size=1"

    async def read(self, get: Get, record_id: str) -> Record:
        record = await get(f"https://zenodo.org/api/records/{quote(record_id, safe='')}")
        if not isinstance(record, dict):
            raise ConnectorError("source_malformed")
        metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        if metadata.get("access_right", "open") != "open":
            raise ConnectorError("permission_denied")
        identifier = str(record.get("id") or record_id)
        files = []
        for entry in _entries(record, "files"):
            links = entry.get("links") if isinstance(entry.get("links"), dict) else {}
            file = readable(
                filename=entry.get("key"),
                url=links.get("self"),
                size=entry.get("size"),
                digest=entry.get("checksum"),
                fallback=f"zenodo-{identifier}",
            )
            if file is not None:
                files.append(file)
        return Record(
            record_id=identifier,
            title=_text(metadata, "title"),
            description=_text(metadata, "description"),
            licence=_text(metadata.get("license"), "id", "name"),
            source_url=f"https://zenodo.org/records/{identifier}",
            files=tuple(files[:MAX_FILES]),
        )


@dataclass(frozen=True)
class Figshare:
    """Figshare articles. ``computed_md5`` is Figshare's own digest of the stored file; the
    depositor's ``supplied_md5`` is used only when Figshare states none."""

    key: str = "figshare"
    probe_url: str = "https://api.figshare.com/v2/articles?page_size=1"

    async def read(self, get: Get, record_id: str) -> Record:
        article = await get(
            f"https://api.figshare.com/v2/articles/{quote(record_id, safe='')}"
        )
        if not isinstance(article, dict):
            raise ConnectorError("source_malformed")
        if article.get("is_embargoed") or article.get("is_confidential"):
            raise ConnectorError("permission_denied")
        identifier = str(article.get("id") or record_id)
        files = []
        for entry in _entries(article, "files"):
            if entry.get("is_link_only"):
                continue
            file = readable(
                filename=entry.get("name"),
                url=entry.get("download_url"),
                size=entry.get("size"),
                digest=entry.get("computed_md5") or entry.get("supplied_md5"),
                algorithm="md5",
                fallback=f"figshare-{identifier}",
            )
            if file is not None:
                files.append(file)
        return Record(
            record_id=identifier,
            title=_text(article, "title"),
            description=_text(article, "description"),
            licence=_text(article.get("license"), "name", "url"),
            source_url=_text(article, "url_public_html", "url"),
            files=tuple(files[:MAX_FILES]),
        )


@dataclass(frozen=True)
class Dryad:
    """Dryad datasets, addressed by DOI. The files of a dataset are a second document, which is
    why a reader is given a reader of JSON rather than one URL."""

    key: str = "dryad"
    probe_url: str = "https://datadryad.org/api/v2/datasets?per_page=1"

    async def read(self, get: Get, record_id: str) -> Record:
        doi = record_id.removeprefix("doi:")
        quoted = quote(f"doi:{doi}", safe="")
        base = f"https://datadryad.org/api/v2/datasets/{quoted}"
        dataset = await get(base)
        if not isinstance(dataset, dict):
            raise ConnectorError("source_malformed")
        version = _version_path(dataset)
        listing = await get(f"https://datadryad.org{version}/files") if version else {}
        files = []
        for entry in _entries(listing, "_embedded", "stash:files"):
            links = entry.get("_links") if isinstance(entry.get("_links"), dict) else {}
            download = links.get("stash:file-download")
            href = download.get("href") if isinstance(download, dict) else None
            file = readable(
                filename=entry.get("path"),
                url=f"https://datadryad.org{href}" if isinstance(href, str) else None,
                declared=entry.get("mimeType"),
                size=entry.get("size"),
                digest=entry.get("digest"),
                algorithm=entry.get("digestType"),
                fallback="dryad-file",
            )
            if file is not None:
                files.append(file)
        licence = _licence_name(_text(dataset, "license"))
        return Record(
            record_id=f"doi:{doi}",
            title=_text(dataset, "title"),
            description=_text(dataset, "abstract"),
            licence=licence,
            source_url=f"https://datadryad.org/dataset/{doi}",
            files=tuple(files[:MAX_FILES]),
        )


def _licence_name(licence: str | None) -> str | None:
    """The name at the end of a licence URL. Dryad states terms as an address, and the addresses
    of the common licences end in a slash, so the last segment is taken after trimming them."""
    if not licence:
        return None
    name = licence.rstrip("/").rsplit("/", 1)[-1].removesuffix(".html")
    return name or None


def _version_path(dataset: Any) -> str | None:
    links = dataset.get("_links") if isinstance(dataset.get("_links"), dict) else {}
    version = links.get("stash:version")
    href = version.get("href") if isinstance(version, dict) else None
    return href if isinstance(href, str) and href.startswith("/") else None


@dataclass(frozen=True)
class Dataverse:
    """One Dataverse installation, addressed by persistent id. Newer installations publish
    ``checksum`` with its algorithm named; older ones a bare md5."""

    host: str
    key: str = "dataverse"

    @property
    def probe_url(self) -> str:
        return f"https://{self.host}/api/info/version"

    async def read(self, get: Get, record_id: str) -> Record:
        persistent = record_id if record_id.startswith("doi:") else f"doi:{record_id}"
        version = await get(
            f"https://{self.host}/api/datasets/:persistentId/versions/:latest-published"
            f"?persistentId={quote(persistent, safe='')}"
        )
        data = version.get("data") if isinstance(version, dict) else None
        if not isinstance(data, dict):
            raise ConnectorError("source_malformed")
        files = []
        for entry in _entries(data, "files"):
            if entry.get("restricted"):
                continue
            info = entry.get("dataFile") if isinstance(entry.get("dataFile"), dict) else {}
            tabular = bool(info.get("tabularData"))
            file = readable(
                filename=info.get("filename"),
                url=f"https://{self.host}/api/access/datafile/{info.get('id')}",
                declared=info.get("contentType") if tabular else None,
                size=info.get("filesize"),
                digest=info.get("checksum") or info.get("md5"),
                algorithm="md5",
                fallback=f"file-{info.get('id')}",
            )
            if file is not None:
                files.append(file)
        citation = _entries(data, "metadataBlocks", "citation")
        return Record(
            record_id=persistent,
            title=_dataverse_title(data, citation),
            description=None,
            licence=_text(data.get("license"), "name", "uri") or _text(data, "license"),
            source_url=f"https://{self.host}/dataset.xhtml?persistentId={persistent}",
            files=tuple(files[:MAX_FILES]),
        )


def _dataverse_title(data: Any, citation: list[Any]) -> str | None:
    """Dataverse keeps the title in the citation block, not beside the files."""
    for field in citation:
        if field.get("typeName") == "title":
            return _text(field, "value")
    return _text(data, "datasetPersistentId")


@dataclass(frozen=True)
class Ckan:
    """One CKAN portal. A resource states ``hash``, with ``hash_algorithm`` beside it when the
    portal uses anything other than md5."""

    host: str
    api: str
    key: str = "ckan"

    @property
    def probe_url(self) -> str:
        return f"{self.api}/site_read"

    async def read(self, get: Get, record_id: str) -> Record:
        found = await get(f"{self.api}/package_show?id={quote(record_id, safe='')}")
        package = found.get("result") if isinstance(found, dict) else None
        if not isinstance(package, dict):
            raise ConnectorError("source_malformed")
        files = []
        for resource in _entries(package, "resources"):
            file = readable(
                filename=resource.get("url"),
                url=resource.get("url"),
                declared=resource.get("format"),
                size=resource.get("size"),
                digest=resource.get("hash"),
                algorithm=resource.get("hash_algorithm") or "md5",
                fallback=_text(resource, "name") or _text(package, "name") or "resource",
            )
            if file is not None:
                files.append(file)
        name = _text(package, "name") or record_id
        return Record(
            record_id=str(package.get("id") or record_id),
            title=_text(package, "title") or name,
            description=_text(package, "notes"),
            licence=_text(package, "license_title", "license_id"),
            source_url=f"https://{self.host}/dataset/{name}",
            files=tuple(files[:MAX_FILES]),
        )


@dataclass(frozen=True)
class OpenMl:
    """OpenML datasets. The csv OpenML serves is generated from the stored ARFF, so no digest is
    published for it and a fetch of one is recorded as unverifiable rather than verified."""

    key: str = "openml"
    probe_url: str = "https://www.openml.org/api/v1/json/data/list/limit/1"

    async def read(self, get: Get, record_id: str) -> Record:
        payload = await get(
            f"https://www.openml.org/api/v1/json/data/{quote(record_id, safe='')}"
        )
        data = payload.get("data_set_description") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            raise ConnectorError("source_malformed")
        identifier = str(data.get("id") or record_id)
        name = _text(data, "name") or f"openml-{identifier}"
        file = readable(
            filename=f"{name}.csv",
            url=_csv_url(data, identifier, name),
            fallback=f"openml-{identifier}",
        )
        return Record(
            record_id=identifier,
            title=name,
            description=_text(data, "description"),
            licence=_text(data, "licence", "license"),
            source_url=f"https://www.openml.org/search?type=data&id={identifier}",
            files=(file,) if file is not None else (),
        )


def _csv_url(data: Any, identifier: str, name: str) -> str | None:
    """OpenML serves the csv of a dataset's file, whose id is in the ARFF download address."""
    url = _text(data, "url")
    if not url:
        return None
    parts = [part for part in url.split("/") if part.isdigit()]
    if not parts:
        return None
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
    return f"https://www.openml.org/data/get_csv/{parts[-1]}/{safe}.csv"
