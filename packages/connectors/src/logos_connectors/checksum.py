"""Digests computed while the bytes stream past, and what their comparison means.

The digest is taken during the single pass that writes the file: a second pass over a dataset-sized
file costs as much as the download. Nothing here decides what to do about a mismatch — that is the
caller's, because only the caller knows what it has already written and must now remove.
"""

import hashlib

from logos_contract.connectors import ChecksumState

from logos_connectors.errors import ConnectorError

__all__ = ["Digests", "Hashing", "compare"]


class Digests:
    """The digests of the bytes that went past, once the stream has ended."""

    __slots__ = ("md5", "sha256", "size_bytes")

    def __init__(self, sha256: str, md5: str, size_bytes: int) -> None:
        self.sha256 = sha256
        self.md5 = md5
        self.size_bytes = size_bytes


class Hashing:
    """Both digests of one stream, updated chunk by chunk as the chunks are written."""

    def __init__(self) -> None:
        # md5 is here only because some repositories publish nothing else. It is never the
        # identity of anything; it answers "is this the file they published".
        self._sha256 = hashlib.sha256()
        self._md5 = hashlib.md5(usedforsecurity=False)
        self._size = 0

    def update(self, chunk: bytes) -> None:
        self._sha256.update(chunk)
        self._md5.update(chunk)
        self._size += len(chunk)

    def done(self) -> Digests:
        return Digests(self._sha256.hexdigest(), self._md5.hexdigest(), self._size)


def compare(
    digests: Digests,
    *,
    published_sha256: str | None = None,
    published_md5: str | None = None,
) -> ChecksumState:
    """What the download turned out to be, against what the source published.

    Raises on a mismatch rather than returning one: a file that is not what it claims to be must
    not reach a caller that might store it anyway. ``unverifiable`` is returned, not raised, since
    many sources publish no digest at all and their data is still usable — labelled, not refused.
    """
    for published, actual in ((published_sha256, digests.sha256), (published_md5, digests.md5)):
        if published and published.lower() != actual:
            raise ConnectorError("checksum_mismatch")
    if published_sha256 or published_md5:
        return "verified"
    return "unverifiable"
