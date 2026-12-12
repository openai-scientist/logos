"""Bounded, explicitly sampled column summaries for raw CSV and TSV sources."""

import csv
import io
import math
import re
from collections import Counter

from management.core.errors import APIError
from management.datasets.preview import guess_personal_column, is_masked_value

MAX_BYTES = 8 * 1024 * 1024
MAX_ROWS = 10_000
MAX_COLUMNS = 100


def summarize(
    content: bytes,
    *,
    truncated: bool,
    delimiter: str,
    total_rows: int,
    masking: bool = False,
    decided: dict[str, bool] | None = None,
) -> dict:
    if truncated:
        cut = content.rfind(b"\n")
        if cut < 0:
            raise APIError(
                422, "PROFILE_SAMPLE_UNREADABLE", "The first record exceeds the sample limit."
            )
        content = content[: cut + 1]
    try:
        reader = csv.reader(
            io.StringIO(content.decode("utf-8-sig"), newline=""), delimiter=delimiter, strict=True
        )
        columns = next(reader)
        if not columns or len(columns) > MAX_COLUMNS:
            raise APIError(
                422, "PROFILE_TOO_MANY_COLUMNS", "The table has too many columns to profile."
            )
        values = [[] for _ in columns]
        count = 0
        row_limit_hit = False
        for row in reader:
            if not row:
                continue
            if count >= MAX_ROWS:
                row_limit_hit = True
                break
            if len(row) != len(columns):
                raise APIError(
                    422, "PROFILE_SAMPLE_UNREADABLE", "The sample contains an invalid row."
                )
            for index, cell in enumerate(row):
                values[index].append(cell)
            count += 1
    except (UnicodeDecodeError, csv.Error, StopIteration) as error:
        raise APIError(
            422, "PROFILE_SAMPLE_UNREADABLE", "The table sample could not be read."
        ) from error
    result = []
    overrides = decided or {}
    for name, cells in zip(columns, values, strict=True):
        if masking and (
            overrides.get(name, guess_personal_column(name))
            or any(is_masked_value(name, cell, overrides) for cell in cells)
        ):
            result.append(
                {
                    "name": name,
                    "availability": "masked",
                    "reason": "personal_data",
                    "null_count": None,
                    "valid_count": None,
                    "distinct_count": None,
                    "kind": "unknown",
                    "numeric": None,
                    "categories": [],
                }
            )
            continue
        valid = [cell for cell in cells if cell.strip()]
        entry = {
            "name": name,
            "availability": "available",
            "reason": None,
            "null_count": count - len(valid),
            "valid_count": len(valid),
            "distinct_count": len(set(valid)),
            "kind": "categorical",
            "numeric": None,
            "categories": [],
        }
        numbers = []
        for value in valid:
            if re.match(r"^[+-]?0[0-9]", value.strip()):
                break
            try:
                number = float(value)
                if not math.isfinite(number):
                    break
                numbers.append(number)
            except ValueError:
                break
        if numbers and len(numbers) == len(valid):
            entry["kind"] = "unknown"
            low, high = min(numbers), max(numbers)
            bins = 1 if low == high else 10
            width = (high - low) / bins if bins > 1 else 0
            if width == 0:
                bins = 1
            if math.isfinite(width) and math.isfinite(sum(numbers)):
                counts = [0] * bins
                for number in numbers:
                    index = min(int((number - low) / width), bins - 1) if width else 0
                    counts[index] += 1
                entry["kind"] = "numeric"
                entry["numeric"] = {
                    "min": low,
                    "max": high,
                    "mean": sum(numbers) / len(numbers),
                    "histogram": [
                        {
                            "lower": low + index * width,
                            "upper": high if index == bins - 1 else low + (index + 1) * width,
                            "count": n,
                        }
                        for index, n in enumerate(counts)
                    ],
                }
        if entry["kind"] == "categorical":
            entry["categories"] = [
                {"value": value, "count": n} for value, n in Counter(valid).most_common(10)
            ]
        result.append(entry)
    return {
        "method": "prefix",
        "sample_rows": count,
        "total_rows": total_rows,
        "sampled": truncated or row_limit_hit or count != total_rows,
        "null_definition": "empty_or_whitespace",
        "masking_applied": masking,
        "classification_stored": bool(overrides),
        "columns": result,
    }
