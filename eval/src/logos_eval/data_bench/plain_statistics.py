"""What a careful person gets from a few lines of pandas, in the words of the mapping.

The rules of a statistics course, with their usual settings: repeated rows, Tukey's far-out values
(three times the middle half away) of numbers and dates, the well-known missing codes at either
end of a column, one label written in several ways, and labels under one row in a hundred."""

from __future__ import annotations

import re
import warnings

import pandas as pd

CODES = {s * int("9" * k) for k in range(1, 7) for s in (1, -1)} | {-1}
FAR = 3.0
RARE = 0.01
MOST_LEVELS = 50
DATE = re.compile(r"^\d{1,4}[-/]\d{1,2}[-/]\d{1,4}")


def findings(frame: pd.DataFrame) -> list[dict]:
    out: list[dict] = []

    def say(kind: str, columns: list[str], **numbers: float) -> None:
        out.append({"kind": kind, "columns": columns, "numbers": numbers})

    if repeated := int(frame.duplicated().sum()):
        say("exact_duplicates", [], n_duplicates=repeated)
    for column in frame.columns:
        values = frame[column].dropna()
        if values.empty:
            continue
        text = not pd.api.types.is_numeric_dtype(values)
        if text and values.astype(str).head(200).map(lambda v: bool(DATE.match(v))).mean() > 0.9:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                values = pd.to_datetime(values, errors="coerce", format="mixed").dropna()
            text = False
        elif not text and not pd.api.types.is_bool_dtype(values):
            for end in {values.min(), values.max()}:
                if end in CODES and (n := int((values == end).sum())) > 1:
                    say("end_code", [column], n_rows=n, value=float(end))
        if text:
            values = values.astype(str)
            counts = values.value_counts()
            if len(counts) <= MOST_LEVELS:
                forms = counts.groupby(counts.index.str.strip().str.lower())
                if odd := int((forms.sum() - forms.max()).sum()):
                    say("label_variant", [column], n_in_variants=odd)
                if rare := int(counts[counts < RARE * len(values)].sum()):
                    say("sparse_levels", [column], n_in_sparse=rare)
        elif not pd.api.types.is_bool_dtype(values):
            first, third = values.quantile(0.25), values.quantile(0.75)
            reach = FAR * (third - first)
            if beyond := int(((values < first - reach) | (values > third + reach)).sum()):
                say("extreme_values", [column], n_beyond=beyond)
    return out
