"""Import of a public dataset file into the Platform, asked by an engine for its run."""

from typing import Literal

from pydantic import Field

from logos_contract.base import ContractModel

__all__ = ["EXTRA_SOURCES_PARAM", "IMPORT_HOSTS", "DatasetImport", "ExtraSource"]

#: The key of ``inputs.params`` that lists the sources of a dataset run besides the primary one.
EXTRA_SOURCES_PARAM = "extra_sources"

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
    # The digests the repository publishes for ``file_url``, from the candidate file the engine
    # chose. Most repositories publish md5 only (Zenodo, Dataverse, Figshare, CKAN), so without
    # it nearly every download would go unchecked. None when the repository publishes none.
    published_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    published_md5: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    # The researcher's record that they read terms the Platform does not recognise and that the
    # terms allow a copy. It answers an ``unknown`` licence only. Terms that already forbid
    # redistribution are refused whatever this says: the researcher is not a party to them and
    # cannot waive them.
    licence_confirmed: bool = False


class ExtraSource(ContractModel):
    """A source of a dataset run besides the primary one. It arrives as another
    ``platform.dataset/v1`` input with this ``artifact_id``. A ``documentation`` source is a text
    about the data, never read as a table."""

    artifact_id: str
    role: Literal["enrichment", "validation", "documentation"]
    filename: str
    licence: str | None = None
