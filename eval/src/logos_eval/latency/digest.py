"""A digest of what the table computations answer on a fixed table.

    python -m logos_eval.latency.digest [rows] [columns]

A speed-up must leave it as it was: run it before and after and compare the line it prints."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

from logos_contract.jobs import ProfileOptions, TableCall
from logos_dataset import screen
from logos_dataset.settings import DatasetSettings
from logos_tables import ops
from logos_tables.masks import as_missing
from logos_tables.profiling import profile
from logos_tables.reading import read_dataset

from logos_eval.latency.table import survey_table


def digest(rows: int = 3000, columns: int = 60) -> str:
    """The SHA-256 of the answers of every operation of the prelude and of the screening, with and
    without an outcome, over ``survey_table(rows, columns)``."""
    settings = DatasetSettings()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "survey.csv"
        survey_table(rows, columns).to_csv(path, index=False)
        loaded = read_dataset(path, "survey.csv")
    options = ProfileOptions.model_validate(
        {n: getattr(settings, n) for n in ProfileOptions.model_fields}
    )
    variables = profile(loaded.frame, loaded, options)
    frame = as_missing(ops.stored(loaded.frame))
    identifiers = ["respondent_id"]
    numeric = [v.name for v in variables if v.type == "numeric"]
    codes = {v.name: v.missing_values for v in variables if v.missing_values}
    calls = [
        TableCall(op="quality", args={"min_cell": settings.min_cell, "identifiers": identifiers}),
        TableCall(op="keys", args={"columns": identifiers}),
        TableCall(op="hash", args={}),
        TableCall(
            op="missingness",
            args={
                "numeric": numeric,
                "min_cell": settings.min_cell,
                "identifiers": identifiers,
                "missing_codes": codes,
                "max_columns": settings.numeric_compare_max,
                "outlier_distance": settings.outlier_distance,
                "skew_max": settings.skew_max,
                "threads": settings.screening_threads,
            },
        ),
        TableCall(op="text_variants", args={}),
        screen.screening_call(settings, numeric, [], identifiers, codes),
        screen.screening_call(settings, numeric, [], identifiers, codes, outcomes=[numeric[1]]),
    ]
    answers = ops.answer_calls(frame, calls)
    text = json.dumps(answers, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:3]]
    print(digest(*args))
