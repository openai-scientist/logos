"""Run PyOD's MAD detector on every numeric column of CSV files, in the words of the mapping.

A process of its own, called as ``profile_alerts.py`` is. MAD is the detector of PyOD for one
column; its threshold is the default (3.5), so it may find nothing: the detectors that take a
share of outliers to find would report on every table."""

from __future__ import annotations

import json
import sys


def findings(file: str, frame) -> list[dict]:
    from pyod.models.mad import MAD

    out: list[dict] = []
    for column in frame.select_dtypes(include="number").columns:
        values = frame[column].dropna().to_numpy(dtype=float).reshape(-1, 1)
        if len(values) < 10 or len(set(values.ravel()[:1000])) < 3:
            continue
        detector = MAD().fit(values)
        beyond = int((detector.decision_scores_ > detector.threshold).sum())
        if beyond:
            out.append({"kind": "extreme_values", "file": file, "columns": [str(column)],
                        "numbers": {"n_beyond": beyond}})  # fmt: skip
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
