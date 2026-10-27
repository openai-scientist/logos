"""Rounding of counts for strict disclosure."""

_ROUND_TO = 10


def round_count(n: int) -> int:
    """The nearest multiple of 10, halves up, so a count of 5 or more never shows as 0."""
    return (n + _ROUND_TO // 2) // _ROUND_TO * _ROUND_TO
