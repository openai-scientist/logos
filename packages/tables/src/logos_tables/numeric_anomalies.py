"""Moved to ``logos_data.numeric_anomalies``; the names stay importable from here."""

from logos_data.numeric_anomalies import (
    NEAR_COPY_ROWS,
    _group_stats,
    extreme_values,
    far_from_middle,
    holds_suspect_code,
    mixed_units,
    near_copies,
    scale_shifts,
    suspect_codes,
    unit_breaks,
)

__all__ = [
    "NEAR_COPY_ROWS",
    "_group_stats",
    "extreme_values",
    "far_from_middle",
    "holds_suspect_code",
    "mixed_units",
    "near_copies",
    "scale_shifts",
    "suspect_codes",
    "unit_breaks",
]
