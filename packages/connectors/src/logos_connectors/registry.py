"""The kinds of source the core knows, and what each one can do.

The registry answers two questions before anything connects: may this kind run where the caller
is, and does the caller have to collect a credential first. A kind is listed as running somewhere
only once something there implements it, so the table describes the system rather than a plan for
it: a kind gains a place the day its implementation arrives.

``checksum`` is what the kind lets a fetch be verified against. ``none`` is a fact about the
source, not a shortcoming of the connector: a database answers a query, and there is no published
digest of an answer to compare with. PostgreSQL and MySQL can run on either the Platform or a Local
Node; the Node implementation keeps database credentials on the researcher's machine.
"""

from logos_contract.connectors import ChecksumAlgorithm, RunsOn, SourceFamily, SourceKind

from logos_connectors.errors import ConnectorError

__all__ = ["KINDS", "kinds_for", "lookup", "register"]


def _kind(
    key: str,
    family: SourceFamily,
    runs_on: RunsOn,
    *,
    credential: bool,
    checksum: ChecksumAlgorithm = "none",
) -> SourceKind:
    return SourceKind(
        key=key,
        family=family,
        runs_on=runs_on,
        needs_credential=credential,
        checksum=checksum,
    )


#: Public repositories. None needs a credential, which is why the Platform can download from them
#: on a researcher's behalf at all. Those that publish a digest publish md5.
_REPOSITORIES = (
    _kind("zenodo", "repository", "platform", credential=False, checksum="md5"),
    _kind("dataverse", "repository", "platform", credential=False, checksum="md5"),
    _kind("figshare", "repository", "platform", credential=False, checksum="md5"),
    _kind("dryad", "repository", "platform", credential=False, checksum="md5"),
    _kind("ckan", "repository", "platform", credential=False, checksum="md5"),
    _kind("openml", "repository", "platform", credential=False),
)

#: Databases and query engines. A fetch is the answer to a query, so nothing publishes a digest of
#: it beforehand; the snapshot's own digest is what later jobs are held to.
_DATABASES = (
    # PostgreSQL and MySQL are one kind: they are reached the same way and differ only in the
    # driver the connection names in its own config.
    _kind("database", "database", "both", credential=True),
    _kind("bigquery", "database", "platform", credential=True),
)

#: Google's file and sheet sources. The Platform flow keeps the researcher's authorization on the
#: Platform. A Local Node can also sign in to Google itself and save the chosen file on its own
#: computer (the Platform then gets metadata and a manifest only), so these two run on both. The
#: bare ``google`` account kind has no file to fetch and stays on the Platform.
_FILE_STORAGE = (
    _kind("google_drive", "file_storage", "both", credential=True),
    _kind("google_sheets", "file_storage", "both", credential=True),
    _kind("google", "file_storage", "platform", credential=True),
)

_TIME_SERIES = (
    _kind("prometheus", "time_series", "platform", credential=True),
    _kind("influxdb", "time_series", "platform", credential=True),
)

KINDS: dict[str, SourceKind] = {
    kind.key: kind for kind in (*_REPOSITORIES, *_DATABASES, *_FILE_STORAGE, *_TIME_SERIES)
}


def register(kind: SourceKind) -> None:
    """Add a kind, or fail when the key is taken.

    Replacing a registered kind silently would let a test or an import order change what the
    Platform offers, so it is refused rather than allowed.
    """
    if kind.key in KINDS:
        raise ValueError(f"the source kind {kind.key} is already registered")
    KINDS[kind.key] = kind


def lookup(key: str) -> SourceKind:
    """The registered kind, or a refusal in the shared vocabulary."""
    try:
        return KINDS[key]
    except KeyError:
        raise ConnectorError("unsupported_source") from None


def kinds_for(where: RunsOn) -> list[SourceKind]:
    """The kinds that can run where the caller is, in registration order.

    A caller offering a researcher a choice of source asks this rather than filtering the table
    itself, so a kind that cannot run where the caller is never appears in a form.
    """
    return [kind for kind in KINDS.values() if kind.runs_on in (where, "both")]
