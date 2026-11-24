"""Zenodo records reached through a DataCite DOI."""

from dataclasses import replace

import httpx
from logos_contract.artifacts.discovery import CandidateFile
from logos_contract.imports import IMPORT_HOSTS

from logos_discovery.sources.base import (
    Hit,
    file_format,
    get_json,
    host_of,
    named_with_format,
    published_digests,
)

__all__ = ["resolve"]

_PREFIX = "10.5281/zenodo."


def resolve(client: httpx.Client, hit: Hit) -> Hit:
    record_id = (hit.doi or "").lower().removeprefix(_PREFIX)
    if not record_id.isdigit():
        raise ValueError(f"{hit.doi!r} is not a Zenodo DOI")
    record = get_json(client, f"https://zenodo.org/api/records/{record_id}")
    metadata = record.get("metadata", {})
    license_ = metadata.get("license") or {}
    base = replace(
        hit,
        source="zenodo",
        repository="Zenodo",
        record_id=str(record["id"]),
        license=license_.get("id") or hit.license,
    )
    if metadata.get("access_right", "open") != "open":
        return replace(
            base,
            access="manual",
            access_note="Zenodo restricts these files. Access needs a request to the owner.",
        )
    files = []
    for entry in record.get("files", []):
        fmt = file_format(entry["key"])
        url = entry["links"]["self"]
        if fmt is not None and host_of(url) in IMPORT_HOSTS["zenodo"]:
            sha256, md5 = published_digests(entry.get("checksum"))
            files.append(
                CandidateFile(
                    url=url,
                    filename=named_with_format(entry["key"], fmt, f"zenodo-{record['id']}"),
                    format=fmt,
                    size_bytes=entry.get("size"),
                    published_sha256=sha256,
                    published_md5=md5,
                )
            )
    if not files:
        return replace(
            base,
            access="manual",
            access_note=(
                "The record has no file in a format the Platform reads (csv, tsv, xlsx, sav, "
                "zsav, dta). Open the record to see its files."
            ),
        )
    return replace(base, access="open", access_note=None, files=tuple(files))
