"""The detection of the library floor: ydata-profiling's alerts on one CSV, as JSON.

Run in a process and environment of its own (``arms.library``):
``python -I library_profile.py data.csv out.json``. It reads only the file it is given."""

from __future__ import annotations

import json
import sys


def main(argv: list[str]) -> None:
    import pandas as pd
    from ydata_profiling import ProfileReport

    path, out = argv
    frame = pd.read_csv(path)
    report = ProfileReport(frame, minimal=True, progress_bar=False)
    alerts = [
        {"alert": a.alert_type.name, "column": a.column_name}
        for a in report.get_description().alerts
    ]
    with open(out, "w", encoding="utf-8") as file:
        json.dump(alerts, file)


if __name__ == "__main__":
    main(sys.argv[1:])
