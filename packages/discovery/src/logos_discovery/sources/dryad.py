"""Dryad records reached through a DataCite DOI."""

from dataclasses import replace
from urllib.parse import quote

import httpx

from logos_discovery.sources.base import Hit, get_json

__all__ = ["resolve"]

_PREFIX = "10.5061/"


def resolve(client: httpx.Client, hit: Hit) -> Hit:
    """Dryad answers an anonymous file download with 401, so its records are always manual."""
    doi = hit.doi or ""
    if not doi.lower().startswith(_PREFIX):
        raise ValueError(f"{doi!r} is not a Dryad DOI")
    record = get_json(
        client, f"https://datadryad.org/api/v2/datasets/{quote(f'doi:{doi}', safe='')}"
    )
    license_ = record.get("license")
    return replace(
        hit,
        source="dryad",
        repository="Dryad",
        license=license_.rsplit("/", 1)[-1].removesuffix(".html") if license_ else hit.license,
        access="manual",
        access_note=(
            "Dryad lets only a signed-in user download files. Create a free Dryad account, "
            "download the files from the record and upload them."
        ),
    )
