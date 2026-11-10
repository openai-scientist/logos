"""Rounding of counts for strict disclosure."""

_ROUND_TO = 10


def round_count(n: int) -> int:
    """The nearest multiple of 10, halves up, so a count of 5 or more never shows as 0."""
    return (n + _ROUND_TO // 2) // _ROUND_TO * _ROUND_TO


def round_levels(n: int | None, filled: int) -> int | None:
    """A number of distinct values as strict disclosure shows it. Rounded to 10, two levels would
    read as none, so a number under 10 stays exact while the column has ten filled rows for each
    level: then it says nothing about how few rows are filled. With fewer rows it is not shown.
    From 10 up it is rounded like a count of rows."""
    if n is None:
        return None
    if n >= _ROUND_TO:
        return round_count(n)
    return n if n * _ROUND_TO <= filled else None
