"""Dataverse installations: research data deposited by universities and consortia."""

import re
import xml.etree.ElementTree as ET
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
    named_with_format,
    plain_query,
    published_digests,
)

__all__ = ["Dataverse", "installations"]

_NAMES = {
    "dataverse.harvard.edu": "Harvard Dataverse",
    "borealisdata.ca": "Borealis",
    "dataverse.nl": "DataverseNL",
    "data.aussda.at": "AUSSDA",
}
_MAX_FILES = 20
_DATAFILE_ID = re.compile(r"/api/access/datafile/(\d+)")
_DDI = "{http://www.icpsr.umich.edu/DDI}"


class Dataverse:
    """One Dataverse installation."""

    def __init__(self, host: str) -> None:
        self.host = host
        self.key = f"dataverse:{host}"
        self.repository = _NAMES.get(host, host)

    def search(self, client: httpx.Client, query: str, limit: int) -> list[Hit]:
        found = get_json(
            client,
            f"https://{self.host}/api/search",
            params={"q": plain_query(query), "type": "dataset", "per_page": limit},
        )
        hits = []
        for item in found["data"]["items"]:
            global_id = item["global_id"]
            base = Hit(
                source="dataverse",
                repository=self.repository,
                record_id=global_id,
                doi=global_id.removeprefix("doi:") if global_id.startswith("doi:") else None,
                title=clean_text(item["name"]),
                description=clean_text(item.get("description"))[:2000],
                source_url=item["url"],
                access="manual",
                access_note=None,
                license=None,
                files=(),
                n_rows=None,
                n_columns=None,
                columns=(),
            )
            filled = self.fill_files(client, base)
            if filled is not None:
                hits.append(filled)
        return hits

    def fill_files(self, client: httpx.Client, hit: Hit) -> Hit | None:
        """Set the files, license and access of a dataset from its latest published version.

        Return None when the dataset has no file in a format the Platform reads, or when the
        installation does not show it to an anonymous reader (unpublished, deaccessioned).
        """
        response = client.get(
            f"https://{self.host}/api/datasets/:persistentId/versions/:latest-published",
            params={"persistentId": hit.record_id},
            timeout=TIMEOUT,
            follow_redirects=True,
        )
        if response.status_code in (401, 403, 404):
            return None
        response.raise_for_status()
        version = response.json()["data"]
        license_ = version.get("license")
        license_name = license_.get("name") if isinstance(license_, dict) else license_
        open_files: list[CandidateFile] = []
        restricted = 0
        for entry in version.get("files", []):
            info = entry["dataFile"]
            tabular = bool(info.get("tabularData"))
            fmt = file_format(info.get("filename"), info.get("contentType") if tabular else None)
            if fmt is None:
                continue
            if entry.get("restricted"):
                restricted += 1
                continue
            if len(open_files) < _MAX_FILES:
                sha256, md5 = published_digests(info.get("checksum") or info.get("md5"), "md5")
                open_files.append(
                    CandidateFile(
                        url=f"https://{self.host}/api/access/datafile/{info['id']}",
                        filename=named_with_format(info["filename"], fmt, f"file-{info['id']}"),
                        format=fmt,
                        size_bytes=info.get("filesize"),
                        published_sha256=sha256,
                        published_md5=md5,
                    )
                )
        if open_files:
            return replace(
                hit, access="open", access_note=None, license=license_name, files=tuple(open_files)
            )
        if restricted:
            note = (
                f"The data files are restricted. Access needs a {self.repository} account and "
                "the owner's approval of an access request."
            )
            return replace(hit, access="manual", access_note=note, license=license_name, files=())
        return None

    def enrich(self, client: httpx.Client, hit: Hit) -> Hit:
        """Read the variable list from the file's DDI metadata, not from the file."""
        match = _DATAFILE_ID.search(hit.files[0].url) if hit.files else None
        if match is None:
            return hit
        response = client.get(
            f"https://{self.host}/api/access/datafile/{match.group(1)}/metadata/ddi",
            timeout=TIMEOUT,
            follow_redirects=True,
        )
        if response.status_code in (400, 403, 404):
            return hit  # not an ingested tabular file, so it has no variable metadata
        response.raise_for_status()
        return _with_ddi(hit, response.text)


def installations() -> tuple[Dataverse, ...]:
    return tuple(Dataverse(host) for host in sorted(IMPORT_HOSTS["dataverse"]))


def _with_ddi(hit: Hit, text: str) -> Hit:
    if "<!DOCTYPE" in text.upper():
        return hit
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return hit
    columns = []
    for var in root.iter(f"{_DDI}var"):
        stats = {s.get("type"): s.text for s in var.findall(f"{_DDI}sumStat")}
        fmt = var.find(f"{_DDI}varFormat")
        columns.append(
            CandidateColumn(
                name=var.get("name", ""),
                type=fmt.get("type") if fmt is not None else None,
                n_missing=_whole(stats.get("invd")),
                n_distinct=None,
            )
        )
    if not columns:
        return hit
    dims = root.find(f".//{_DDI}dimensns")
    n_rows = _whole(dims.findtext(f"{_DDI}caseQnty")) if dims is not None else None
    n_columns = _whole(dims.findtext(f"{_DDI}varQnty")) if dims is not None else None
    return replace(
        hit,
        columns=tuple(columns),
        n_rows=n_rows if n_rows is not None else hit.n_rows,
        n_columns=n_columns if n_columns is not None else len(columns),
    )


def _whole(value: str | None) -> int | None:
    try:
        number = int(float(value)) if value is not None else None
    except ValueError:
        return None
    return number if number is not None and number >= 0 else None
