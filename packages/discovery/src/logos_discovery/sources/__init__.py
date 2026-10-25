"""Source clients: search the public repositories and read the files of a record."""

from dataclasses import replace

import httpx

from logos_discovery.sources import dryad, figshare, zenodo
from logos_discovery.sources.base import OPEN_FORMATS, TIMEOUT, Hit, Source, host_of
from logos_discovery.sources.ckan import portals
from logos_discovery.sources.datacite import DataCite
from logos_discovery.sources.dataverse import installations
from logos_discovery.sources.openml import OpenML

__all__ = ["OPEN_FORMATS", "SEARCH_SOURCES", "TIMEOUT", "Hit", "Source", "resolve"]

_DATAVERSE = {installation.host: installation for installation in installations()}

SEARCH_SOURCES: tuple[Source, ...] = (
    DataCite(),
    OpenML(),
    *_DATAVERSE.values(),
    *portals(),
)

_BY_PREFIX = {"10.5281": zenodo.resolve, "10.5061": dryad.resolve, "10.6084": figshare.resolve}


def resolve(client: httpx.Client, hit: Hit) -> Hit:
    """Fill the files of a DataCite hit from the repository that holds the record.

    A hit from any other source is returned unchanged. A record in a repository this package
    cannot read becomes a manual hit that names the repository.
    """
    if hit.source != "datacite":
        return hit
    prefix = (hit.doi or "").split("/", 1)[0]
    by_prefix = _BY_PREFIX.get(prefix)
    if by_prefix is not None:
        return by_prefix(client, hit)
    installation = _DATAVERSE.get(host_of(hit.source_url))
    if installation is not None and hit.doi:
        filled = installation.fill_files(
            client,
            replace(
                hit,
                source="dataverse",
                repository=installation.repository,
                record_id=f"doi:{hit.doi}",
            ),
        )
        if filled is not None:
            return filled
        return replace(
            hit,
            access="manual",
            access_note=(
                f"{installation.repository} shows no data file in a format the Platform reads "
                "(csv, tsv, xlsx, sav, zsav, dta) to an anonymous reader. Open the record to see "
                "its files or to request access."
            ),
            files=(),
        )
    return replace(
        hit,
        access="manual",
        access_note=(
            f"The record is held by {hit.repository}, which needs a registration or a data use "
            "agreement before it gives out files. Request the data from the repository."
        ),
        files=(),
    )
