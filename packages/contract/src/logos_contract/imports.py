"""Import of a public dataset file into the Platform, asked by an engine for its run."""

from logos_contract.base import ContractModel

__all__ = ["IMPORT_HOSTS", "DatasetImport"]

#: Hosts the Platform may download a public dataset file from, per source key. A download may
#: follow up to three https redirects to a storage host outside this list only when that host
#: resolves to public addresses.
IMPORT_HOSTS: dict[str, frozenset[str]] = {
    "openml": frozenset({"www.openml.org", "openml.org", "api.openml.org"}),
    "dataverse": frozenset(
        {"dataverse.harvard.edu", "borealisdata.ca", "dataverse.nl", "data.aussda.at"}
    ),
    "ckan": frozenset({"catalog.data.gov", "data.gov.uk", "open.canada.ca", "data.gov.au"}),
    "zenodo": frozenset({"zenodo.org"}),
    "dryad": frozenset({"datadryad.org"}),
    "figshare": frozenset({"figshare.com", "ndownloader.figshare.com"}),
}


class DatasetImport(ContractModel):
    source: str  # a key of IMPORT_HOSTS
    record_id: str
    doi: str | None = None
    file_url: str
    filename: str
    title: str
    license: str | None = None
    citation: str | None = None
    source_url: str
