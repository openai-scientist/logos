"""What every system gets: each file of the key as one comma-separated table, and the official
documentation shipped with it. The cells stay as written ("?" and "unknown" are text)."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from logos_eval.s1.mapping import P60_TABLES, PLANTED_TABLES

#: file of the key -> its documentation, beside it
DOCUMENTS = {
    "breast-cancer-wisconsin.data": "breast-cancer-wisconsin.names",
    "wdbc.data": "wdbc.names",
    "wpbc.data": "wpbc.names",
    "wine.data": "wine.names",
    "bank-additional-full.csv": "bank-additional-names.txt",
    "bank-additional.csv": "bank-additional-names.txt",
    "bank-full.csv": "bank-names.txt",
    "bank.csv": "bank-names.txt",
    "Concrete_Data.xls": "Concrete_Readme.txt",
    "x1data.npz": "README.rst",
    "x5data.npz": "README.rst",
    "clean_a.csv": "clean_a.names",
    "clean_b.csv": "clean_b.names",
    **{f"{name}.csv": f"{name}.names" for name in (*PLANTED_TABLES, *P60_TABLES)},
}
CALIFORNIA = "cal_housing_py3.pkz"


def basename(name: str) -> str:
    """The file name of a name of the key, which is written with Windows separators."""
    return name.replace("\\", "/").rsplit("/", 1)[-1]


def table_name(file: str) -> str:
    """The name the table of one file of the key is handed over under."""
    return f"{Path(file).stem}.csv"


def table(path: Path) -> pd.DataFrame:
    name = path.name
    if name.endswith(".data"):  # no header in the file: col0, col1, ...
        frame = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
        frame.columns = [f"col{i}" for i in range(frame.shape[1])]
        return frame
    if name.startswith("bank"):
        return pd.read_csv(path, sep=";", dtype=str, keep_default_na=False)
    if name.endswith(".xls"):
        return pd.read_excel(path)
    if name == CALIFORNIA:
        from sklearn.datasets import fetch_california_housing

        # sklearn's own reader: the cache stores the columns in another order than the docs
        return fetch_california_housing(
            data_home=str(path.parent), download_if_missing=False, as_frame=True
        ).frame
    if name.endswith(".npz"):
        with np.load(path) as arrays:
            data, label = arrays["data"], arrays["label"]
        frame = pd.DataFrame(data, columns=[f"f{i}" for i in range(data.shape[1])])
        frame["target"] = label
        return frame
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def csv_bytes(path: Path) -> bytes:
    return table(path).to_csv(index=False, lineterminator="\n").encode()


def document(path: Path) -> tuple[str, str] | None:
    """(name, text) of the documentation of one file, or None when it ships none."""
    if path.name == CALIFORNIA:
        found = resources.files("sklearn.datasets.descr") / "california_housing.rst"
        return found.name, found.read_text(encoding="utf-8")
    named = DOCUMENTS.get(path.name)
    if named is None:
        return None
    text = (path.parent / named).read_text(encoding="utf-8-sig", errors="replace")
    return named, text


def documents(paths: dict[str, Path]) -> dict[str, str]:
    """name -> text of every document of one dataset of the key."""
    return dict(found for path in paths.values() if (found := document(path)))
