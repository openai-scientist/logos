"""The failure vocabulary every source shares.

A reason is stable and machine-readable; the message is fixed text that is safe to show a
researcher. A driver's own message is never forwarded, because it echoes credentials, host names
and server banners. The text here matches the Platform's connector errors word for word, so the
Platform can hand its callers the core's errors without any of them changing.
"""

__all__ = ["REASON_MESSAGES", "ConnectorError"]

REASON_MESSAGES = {
    "host_not_allowed": "The host is not allowed",
    "unreachable": "The server could not be reached or refused the connection",
    "timeout": "The server did not answer in time",
    "auth_failed": "The user name or password was rejected",
    "permission_denied": "The database does not exist or the user has no access to it",
    "tls_unavailable": "The server does not support an encrypted connection",
    "tls_verify_failed": "The server certificate could not be verified",
    "source_not_found": "The table does not exist or this database user cannot read it",
    "query_failed": "The database rejected the query",
    "query_timeout": "The query did not finish in time",
    "scan_limit_exceeded": "The query would scan more data than this server allows",
    "access_revoked": "Google no longer accepts the stored access. Reauthorize the connection",
    "rate_limited": "Google is limiting requests for this account. Try again shortly",
    "unsupported_source": "This kind of connection cannot read that kind of source",
    "source_malformed": "The first row must name every column that holds values, each name once",
    "source_too_large": "The file is larger than a dataset may be",
    "too_many_points": (
        "The span holds more buckets than the server answers at once. "
        "Choose a larger bucket or a shorter span"
    ),
    # The core's own reasons. A fetch that cannot be trusted is refused rather than labelled.
    "checksum_mismatch": (
        "The downloaded file is not the file the source published. Nothing was stored"
    ),
    "licence_not_redistributable": (
        "The terms of this dataset forbid copying it to shared storage. If you hold a copy you "
        "may use, upload that file to the project yourself"
    ),
    "licence_unconfirmed": (
        "The terms of this dataset are not recorded. Confirm that they allow redistribution, "
        "or upload a copy you may use to the project yourself"
    ),
}


class ConnectorError(Exception):
    """Reading an external data source failed.

    ``reason`` is a stable machine-readable value; ``message`` is fixed text safe to show a user.
    """

    def __init__(self, reason: str, message: str | None = None) -> None:
        self.reason = reason
        self.message = message or REASON_MESSAGES[reason]
        super().__init__(self.message)
