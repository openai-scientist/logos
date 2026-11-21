"""The words a dataset version's provenance uses for its terms and its digest.

Both are written by the Platform into the ``source`` of a dataset version read from a public
repository, beside the licence text and the digest the repository published.
"""

from typing import Literal

__all__ = ["ChecksumState", "LicenceClass"]

#: What the terms of a dataset allow. ``open`` and ``attribution`` may be redistributed, the second
#: with a credit; ``no_redistribution`` may not be copied to shared storage at all;
#: ``unknown`` means nobody has read the terms yet.
LicenceClass = Literal["open", "attribution", "no_redistribution", "unknown"]
#: Whether a stored file matches what its source published. ``unverifiable`` is a state, not a
#: failure: the source published no digest, so there was nothing to compare.
ChecksumState = Literal["verified", "unverifiable", "mismatch"]
