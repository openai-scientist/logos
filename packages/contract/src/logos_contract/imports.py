"""Import of a public dataset file into the Platform, asked by an engine for its run."""

__all__ = [
    "IMPORT_HOSTS",
]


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
