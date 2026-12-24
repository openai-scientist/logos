"""Run the data integrity checks of Deepchecks on CSV files, in the words of the mapping.

A process of its own, called as ``profile_alerts.py`` is. The checks run with their defaults; a
check reports when it finds anything, before any table was read with it."""

from __future__ import annotations

import json
import sys


def findings(file: str, frame) -> list[dict]:
    from deepchecks.tabular import Dataset, checks

    data = Dataset(frame, cat_features=list(frame.select_dtypes(exclude="number").columns))
    out: list[dict] = []

    def say(kind: str, columns: list[str], numbers: dict) -> None:
        out.append({"kind": kind, "file": file, "columns": columns, "numbers": numbers})

    share = checks.DataDuplicates().run(data).value
    if share:
        say("exact_duplicates", [],
            {"n_duplicates": int(round(share * len(frame))), "n_rows": len(frame)})  # fmt: skip
    for column, forms in checks.StringMismatch().run(data).value["columns"].items():
        for spellings in forms.values():
            # the rows written another way than the most common spelling of the same label
            counts = sorted(int(s["count"]) for s in spellings)
            say("label_variant", [str(column)], {"n_in_variants": sum(counts[:-1])})
    for column, found in checks.StringLengthOutOfBounds().run(data).value.items():
        if odd := sum(int(o["n_samples"]) for o in (found or {}).get("outliers") or []):
            say("odd_length", [str(column)], {"n_rows": odd})
    for column, kinds in checks.MixedDataTypes().run(data).value.items():
        if kinds and 0 < kinds.get("numbers", 0) < 1:
            say("mixed_types", [str(column)], {})
    for column, nulls in checks.MixedNulls().run(data).value["columns"].items():
        words = {str(k).strip("'\""): int(v["count"]) for k, v in nulls.items() if v["count"]}
        if len(words) > 1:
            say("missing_word", [str(column)], {"levels": words})
    return out


def main(argv: list[str]) -> None:
    import pandas as pd

    out, *given = argv
    found: list[dict] = []
    for pair in given:
        file, path = pair.split("=", 1)
        found += findings(file, pd.read_csv(path))
    with open(out, "w", encoding="utf-8") as sink:
        json.dump(found, sink)


if __name__ == "__main__":
    main(sys.argv[1:])
