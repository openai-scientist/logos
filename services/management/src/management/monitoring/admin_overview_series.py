"""Bucket lengths of the Admin Overview charts."""

import math
from datetime import datetime

SERIES_INTERVALS = (60, 300, 900, 3600, 21_600, 86_400)
MAX_SERIES_POINTS = 500


def series_interval(start: datetime, end: datetime) -> int:
    """Pick the shortest interval that keeps the window within the point limit."""
    seconds = (end - start).total_seconds()
    return next(
        (i for i in SERIES_INTERVALS if math.ceil(seconds / i) <= MAX_SERIES_POINTS),
        SERIES_INTERVALS[-1],
    )
