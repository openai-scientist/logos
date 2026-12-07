"""Run ydata-profiling on CSV files and print its alerts in the words of the mapping.

Run as a process of its own with its own environment (``library`` in ``adapters``):
``python -I profile_alerts.py out.json file=path.csv ...``. The profiler takes no numpy of the
workspace, so it is not a dependency of this project."""

from __future__ import annotations

import json
import sys

#: alert of the profiler -> (kind of the mapping, numbers: name of the mapping -> of the alert).
#: An alert not listed keeps its own name and states no number.
ALERTS = {
    "MISSING": ("missing_values", {"n_missing": "n_missing"}),
    "DUPLICATES": ("exact_duplicates", {"n_duplicates": "n_duplicates", "n_rows": "n"}),
    "UNIQUE": ("key_candidate", {"n_rows": "n"}),
    "ZEROS": ("zeros", {"n_rows": "n_zeros"}),
    "IMBALANCE": ("outcome_profile", {}),
}


def findings(file: str, frame, alerts) -> list[dict]:
    out = []
    for alert in alerts:
        name = alert.alert_type.name
        kind, wanted = ALERTS.get(name, (name.lower(), {}))
        column = alert.column_name
        values = alert.values or {}
        numbers = {ours: int(values[theirs]) for ours, theirs in wanted.items() if theirs in values}
        if name == "IMBALANCE":
            # the report shows the counts of each class of the column it warns about
            tally = frame[column].value_counts()
            numbers = {
                "levels": {str(k): int(v) for k, v in tally.items()},
                "shares": {str(k): round(float(v) / int(tally.sum()), 6) for k, v in tally.items()},
            }
        out.append(
            {
                "kind": kind,
                "file": file,
                "columns": [] if column is None else [str(column)],
                "numbers": numbers,
            }
        )
    return out


def main(argv: list[str]) -> None:
    import pandas as pd
    from ydata_profiling import ProfileReport

    out, *given = argv
    found: list[dict] = []
    for pair in given:
        file, path = pair.split("=", 1)
        frame = pd.read_csv(path)
        report = ProfileReport(
            frame,
            progress_bar=False,
            correlations=None,
            interactions=None,
            missing_diagrams=None,
            samples=None,
        )
        found += findings(file, frame, report.get_description().alerts)
    with open(out, "w", encoding="utf-8") as sink:
        json.dump(found, sink)


if __name__ == "__main__":
    main(sys.argv[1:])
