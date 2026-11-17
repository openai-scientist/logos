"""The source kinds the core implements, and how a caller gets one.

A caller names a kind and hands over the client it already owns; it never constructs a reader. The
indirection is what lets a kind be implemented, moved or split without the Platform or a node
changing, and it is the only place that knows a CKAN portal and a Dataverse installation are one
kind each rather than one kind per host.
"""

import httpx

from logos_connectors.errors import ConnectorError
from logos_connectors.kinds.readers import Ckan, Dataverse, Dryad, Figshare, OpenMl, Zenodo
from logos_connectors.kinds.repository import (
    Reader,
    Record,
    RecordRef,
    RepositoryFile,
    RepositorySource,
)

__all__ = [
    "CKAN_PORTALS",
    "DATAVERSE_HOSTS",
    "Reader",
    "Record",
    "RecordRef",
    "RepositoryFile",
    "RepositorySource",
    "repository",
]

#: CKAN portals this core reads, host -> action API base. A portal that has left CKAN is not here.
CKAN_PORTALS = {
    "data.gov.au": "https://data.gov.au/data/api/3/action",
    "data.gov.uk": "https://data.gov.uk/api/3/action",
    "open.canada.ca": "https://open.canada.ca/data/api/3/action",
}

#: Dataverse installations this core reads.
DATAVERSE_HOSTS = (
    "dataverse.harvard.edu",
    "borealisdata.ca",
    "dataverse.nl",
    "data.aussda.at",
)


def repository(key: str, client: httpx.AsyncClient, *, host: str | None = None) -> RepositorySource:
    """A source for one public repository.

    ``host`` names the installation of a kind that has more than one. A host that is not read by
    this core is refused here rather than at the first request, because the alternative is a
    connector pointed at an address nobody checked.
    """
    if key == "ckan":
        api = CKAN_PORTALS.get((host or "").lower())
        if api is None:
            raise ConnectorError("host_not_allowed")
        return RepositorySource(Ckan(host=(host or "").lower(), api=api), client)
    if key == "dataverse":
        if (host or "").lower() not in DATAVERSE_HOSTS:
            raise ConnectorError("host_not_allowed")
        return RepositorySource(Dataverse(host=(host or "").lower()), client)
    simple: dict[str, Reader] = {
        "zenodo": Zenodo(),
        "figshare": Figshare(),
        "dryad": Dryad(),
        "openml": OpenMl(),
    }
    reader = simple.get(key)
    if reader is None:
        raise ConnectorError("unsupported_source")
    return RepositorySource(reader, client)
