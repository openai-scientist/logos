"""Figshare articles reached through a DataCite DOI."""

import re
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

_DOI = re.compile(r"^10\.6084/m9\.figshare\.(\d+)(?:\.v(\d+))?$", re.IGNORECASE)


def resolve(client: httpx.Client, hit: Hit) -> Hit:
    match = _DOI.match(hit.doi or "")
    if match is None:
        raise ValueError(f"{hit.doi!r} is not a Figshare DOI")
    article_id, version = match.groups()
    path = f"articles/{article_id}" + (f"/versions/{version}" if version else "")
    article = get_json(client, f"https://api.figshare.com/v2/{path}")
    license_ = article.get("license") or {}
    base = replace(
        hit,
        source="figshare",
        repository="Figshare",
        record_id=str(article["id"]),
        license=license_.get("name") or hit.license,
    )
    if article.get("is_embargoed") or article.get("is_confidential"):
        return replace(
            base,
            access="manual",
            access_note="Figshare restricts these files. Access needs a request to the owner.",
        )
    files = []
    for entry in article.get("files", []):
        fmt = file_format(entry["name"])
        url = entry.get("download_url") or ""
        if (
            fmt is not None
            and not entry.get("is_link_only")
            and host_of(url) in IMPORT_HOSTS["figshare"]
        ):
            sha256, md5 = published_digests(
                entry.get("computed_md5") or entry.get("supplied_md5"), "md5"
            )
            files.append(
                CandidateFile(
                    url=url,
                    filename=named_with_format(entry["name"], fmt, f"figshare-{entry['id']}"),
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
                "The article has no file in a format the Platform reads (csv, tsv, xlsx, sav, "
                "zsav, dta). Open the article to see its files."
            ),
        )
    return replace(base, access="open", access_note=None, files=tuple(files))
