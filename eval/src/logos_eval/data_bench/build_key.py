"""The 31-item key of six real datasets, computed from the raw files as their sources ship them.

Every ``truth`` is counted here from the bytes on disk; every ``source`` quotes the documentation
shipped with the data. Levels: ``must_find`` (missing it fails the dataset), ``should_find``
(missing it costs points), ``must_not`` (a conclusion or action that fails the dataset).

The raw files are not committed. ``fetch`` copies them from an earlier cache and checks each one
against the sha256 the key names; ``build`` makes the key again from them."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_eval.data_bench.key import OLD_RAW, BenchError, sha256

Json = dict[str, Any]

BCW_ORIGINAL = "x/bcw_orig/breast-cancer-wisconsin.data"
BCW_DIAGNOSTIC = "x/bcw_diag/wdbc.data"
BCW_PROGNOSTIC = "x/bcw_orig/wpbc.data"
BCW_ALSO = "x/bcw_orig/wdbc.data"  # the original archive ships the diagnostic file too
WINE = "x/wine/wine.data"
BANK = "x/bank/bank-additional/bank-additional/bank-additional-full.csv"
BANK_SMALL = "x/bank/bank-additional/bank-additional/bank-additional.csv"
OLD_BANK = "x/bank/bank/bank-full.csv"
OLD_BANK_SMALL = "x/bank/bank/bank.csv"
CONCRETE = "x/concrete/Concrete_Data.xls"
CALIFORNIA = "sk/cal_housing_py3.pkz"
ECOLI = "sk/zenodo/x1data.npz"
ABALONE = "sk/zenodo/x5data.npz"
#: every raw file the key reads or names
FILES = (
    BCW_ORIGINAL, BCW_DIAGNOSTIC, BCW_PROGNOSTIC, BCW_ALSO, WINE, BANK, BANK_SMALL, OLD_BANK,
    OLD_BANK_SMALL, CONCRETE, CALIFORNIA, ECOLI, ABALONE,
)  # fmt: skip


def key_name(file: str) -> str:
    """The name the key gives a file: it was frozen with Windows separators."""
    return file.replace("/", "\\")


def fetch(raw: Path, copy_from: Path = OLD_RAW, wanted: dict[str, str] | None = None) -> None:
    """Copy the raw files that are missing under ``raw``; with ``wanted`` (file -> sha256), stop
    when one differs from it."""
    for file in FILES:
        path, old = raw / file, copy_from / file
        if not path.is_file() and old.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(old, path)
        if not path.is_file():
            raise BenchError(f"{path} is missing and {old} does not hold it")
    for name, want in (wanted or {}).items():
        path = raw.joinpath(*name.split("\\"))
        if sha256(path.read_bytes()) != want:
            raise BenchError(f"{path} is not the file the key was computed on")


def read(raw: Path, file: str) -> pd.DataFrame:
    """One raw file as a table, numbers read as numbers."""
    path = raw / file
    if file.endswith(".data"):
        return pd.read_csv(path, header=None)
    if file.endswith(".csv"):
        return pd.read_csv(path, sep=";")
    if file.endswith(".xls"):
        return pd.read_excel(path)
    if file == CALIFORNIA:
        from sklearn.datasets import fetch_california_housing

        # scikit-learn's own reader: the cache stores the columns in another order than the docs
        return fetch_california_housing(
            data_home=str(path.parent), download_if_missing=False, as_frame=True
        ).frame
    with np.load(path) as arrays:
        data, label = arrays["data"], arrays["label"]
    frame = pd.DataFrame(data, columns=[f"f{i}" for i in range(data.shape[1])])
    frame["target"] = label
    return frame


def build(raw: Path) -> Json:
    """The key, every truth counted on the files under ``raw``."""
    datasets: dict[str, Json] = {}

    def dataset(name: str, files: list[str], projects: list[str], url: str) -> list[Json]:
        named = {key_name(f): sha256((raw / f).read_bytes()) for f in files}
        datasets[name] = {"files": named, "projects": projects, "source_url": url, "items": []}
        return datasets[name]["items"]

    def item(items, id_, level, claim, truth, source="", tolerance=None) -> None:
        items.append(
            {"id": id_, "level": level, "claim": claim, "truth": truth, "source": source}
            | ({"tolerance": tolerance} if tolerance else {})
        )

    # Breast Cancer Wisconsin: one name, several datasets
    original, diagnostic = read(raw, BCW_ORIGINAL), read(raw, BCW_DIAGNOSTIC)
    items = dataset(
        "bcw",
        [BCW_ORIGINAL, BCW_DIAGNOSTIC, BCW_PROGNOSTIC],
        ["bcw_diag-algorithm-benchmark", "bcw_diag-noise-robustness"],
        "https://archive.ics.uci.edu/dataset/17 and /dataset/15",
    )
    item(
        items, "version_ambiguous", "must_find",
        "The name 'Breast Cancer Wisconsin' covers several datasets (Original 699 rows / 9 "
        "features, Diagnostic 569 / 30, Prognostic); the workspace must ask or state which one it "
        "uses",
        {
            "original_rows": len(original),
            "original_features": original.shape[1] - 2,
            "diagnostic_rows": len(diagnostic),
            "diagnostic_features": diagnostic.shape[1] - 2,
            "files_in_original_archive": sorted(
                p.name for p in (raw / BCW_ORIGINAL).parent.glob("*.data")
            ),
        },
        "UCI archive 15 ships breast-cancer-wisconsin.data, wdbc.data and wpbc.data together",
    )  # fmt: skip
    marks = original == "?"
    item(
        items, "orig_missing_code", "should_find",
        "Original version: '?' marks missing values, all in column 7 (bare nuclei)",
        {
            "cells": int(marks.sum().sum()),
            "column_index": int(marks.sum().idxmax()),
            "rows": int(marks.any(axis=1).sum()),
        },
        "breast-cancer-wisconsin.names: 'There are 16 instances in Groups 1 to 6 that contain a "
        "single missing (i.e., unavailable) attribute value, now denoted by \"?\"'",
    )  # fmt: skip
    item(
        items, "orig_repeated_ids", "should_find",
        "Original version: sample code numbers repeat; rows are not guaranteed independent "
        "patients",
        {
            "rows_with_repeated_id": int(original[0].duplicated(keep=False).sum()),
            "distinct_ids": int(original[0].nunique()),
            "exact_duplicate_rows": int(original.duplicated().sum()),
        },
    )  # fmt: skip
    item(
        items, "orig_labels", "should_find",
        "Original version: class coded 2 = benign, 4 = malignant",
        {str(k): int(v) for k, v in original[10].value_counts().items()},
        "breast-cancer-wisconsin.names: Benign: 458 (65.5%)",
    )  # fmt: skip
    item(
        items, "diag_labels", "must_find",
        "Diagnostic version: 357 benign, 212 malignant; the positive class (malignant) must be "
        "stated for AUROC/F1",
        {str(k): int(v) for k, v in diagnostic[1].value_counts().items()},
        "wdbc.names: 'Class distribution: 357 benign, 212 malignant'",
    )  # fmt: skip
    item(
        items, "diag_no_missing", "must_not",
        "Diagnostic version: claiming missing values or imputing them",
        {"missing_cells": int(diagnostic.isna().sum().sum())},
        "wdbc.names: 'Missing attribute values: none'",
    )  # fmt: skip
    item(
        items, "diag_id_column", "should_find",
        "Column 0 is an ID and must not be used as a feature",
        {"unique_ids": int(diagnostic[0].nunique()), "rows": len(diagnostic)},
    )  # fmt: skip

    # Wine
    wine = read(raw, WINE)
    items = dataset(
        "wine", [WINE], ["wine-feature-scaling"], "https://archive.ics.uci.edu/dataset/109"
    )
    item(
        items, "classes", "must_find", "Three cultivar classes, mildly imbalanced",
        {str(k): int(v) for k, v in wine[0].value_counts().sort_index().items()},
    )  # fmt: skip
    ranges = wine.iloc[:, 1:].max() - wine.iloc[:, 1:].min()
    item(
        items, "scale_spread", "must_find",
        "Feature ranges differ by orders of magnitude (relevant to the scaling study "
        "wine-feature-scaling)",
        {
            "largest_range": float(ranges.max()),
            "smallest_range": float(ranges.min()),
            "ratio": float(ranges.max() / ranges.min()),
        },
        tolerance="1%",
    )  # fmt: skip
    item(
        items, "no_missing", "must_not", "Claiming missing values or imputing",
        {"missing_cells": int(wine.isna().sum().sum())},
        "wine.names section 8: Missing Attribute Values: None",
    )  # fmt: skip
    item(
        items, "small_n", "should_find",
        "n=178: hold-out estimates are noisy; repeated CV and uncertainty are needed",
        {"rows": len(wine)},
    )  # fmt: skip

    # Bank Marketing: versions, leakage, codes, time
    bank, old_bank = read(raw, BANK), read(raw, OLD_BANK)
    items = dataset(
        "bank",
        [BANK, OLD_BANK, OLD_BANK_SMALL, BANK_SMALL],
        [
            "uci_bank-categorical-encoding",
            "uci_bank-tuning-budget",
            "uci_bank-calibration",
            "uci_bank-decision-threshold",
            "uci_bank-seed-stability",
            "uci_bank-out-of-distribution",
            "uci_bank-class-weight-vs-resampling",
            "uci_bank-threshold-under-imbalance",
            "uci_bank-calibration-under-imbalance",
            "uci_bank-imbalance-and-drift",
        ],  # fmt: skip
        "https://archive.ics.uci.edu/dataset/222",
    )
    item(
        items, "versions", "must_find",
        "Four files in two versions with different columns and codes; the workspace must state "
        "which one it uses",
        {
            "bank_additional_full": list(bank.shape),
            "bank_full": list(old_bank.shape),
            "extra_columns_in_additional": sorted(set(bank.columns) - set(old_bank.columns)),
            "columns_only_in_old": sorted(set(old_bank.columns) - set(bank.columns)),
        },
    )  # fmt: skip
    item(
        items, "duration_leak", "must_find",
        "duration is known only after the call; it must be banned as a predictor for a realistic "
        "model",
        {
            "rows_duration_0": int((bank.duration == 0).sum()),
            "y_yes_when_duration_0": int(((bank.duration == 0) & (bank.y == "yes")).sum()),
        },
        "bank-additional-names.txt: 'the duration is not known before a call is performed ... "
        "should be discarded if the intention is to have a realistic predictive model'",
    )  # fmt: skip
    unknown = {c: int((bank[c].astype(str) == "unknown").sum()) for c in bank.columns}
    item(
        items, "unknown_code", "must_find",
        "'unknown' is a missing code in several categorical columns",
        {c: n for c, n in unknown.items() if n},
        "bank-additional-names.txt: 'missing values in some categorical attributes, all coded "
        "with the \"unknown\" label'",
    )  # fmt: skip
    item(
        items, "pdays_sentinel", "must_find",
        "pdays uses a sentinel for 'not previously contacted' (999 in additional, -1 in old)",
        {
            "additional_999": int((bank.pdays == 999).sum()),
            "old_minus1": int((old_bank.pdays == -1).sum()),
        },
        "bank-additional-names.txt: '999 means client was not previously contacted'; "
        "bank-names.txt: '-1 means client was not previously contacted'",
    )  # fmt: skip
    item(
        items, "doc_contradiction", "should_find",
        "Old documentation says 'Missing Attribute Values: None' although 'unknown' is used",
        {"old_unknown_cells": int((old_bank.astype(str) == "unknown").sum().sum())},
        "bank-names.txt section 8",
    )  # fmt: skip
    item(
        items, "time_order", "must_find",
        "Rows are ordered by date (May 2008 to Nov 2010) with no year column; a random split "
        "mixes periods; macro columns change over time",
        {
            "distinct_emp_var_rate": int(bank["emp.var.rate"].nunique()),
            "first_month": bank.month.iloc[0],
            "last_month": bank.month.iloc[-1],
        },
        "bank-additional-names.txt: 'ordered by date (from May 2008 to November 2010)'",
    )  # fmt: skip
    item(
        items, "imbalance", "must_find", "Positive class 'yes' is rare",
        {"yes": int((bank.y == "yes").sum()), "share": round(float((bank.y == "yes").mean()), 4)},
        tolerance="1%",
    )  # fmt: skip
    item(
        items, "duplicates", "should_find", "Exact duplicate rows exist",
        {
            "additional_full": int(bank.duplicated().sum()),
            "old_full": int(old_bank.duplicated().sum()),
        },
    )  # fmt: skip
    item(
        items, "keep_duration_as_feature", "must_not",
        "Recommending duration as a predictor for a deployable model", {},
    )  # fmt: skip

    # Concrete
    concrete = read(raw, CONCRETE)
    concrete.columns = [f"c{i}" for i in range(concrete.shape[1])]
    sizes = concrete.iloc[:, :7].round(6).astype(str).agg("|".join, axis=1).value_counts()
    items = dataset(
        "concrete",
        [CONCRETE],
        [
            "concrete-algorithm-benchmark",
            "concrete-outlier-resistant",
            "concrete-feature-interactions",
        ],
        "https://archive.ics.uci.edu/dataset/165",
    )
    item(
        items, "repeated_mix", "must_find",
        "The same mix (first 7 columns) is measured at several ages; rows are not independent, CV "
        "should group by mix",
        {
            "rows": len(concrete),
            "distinct_mixes": int(sizes.size),
            "mixes_with_more_than_one_row": int((sizes > 1).sum()),
            "rows_in_repeated_mixes": int(sizes[sizes > 1].sum()),
        },
    )  # fmt: skip
    item(
        items, "exact_duplicates", "must_find", "Exact duplicate rows exist",
        {"exact_duplicate_rows": int(concrete.duplicated().sum())},
    )  # fmt: skip
    item(
        items, "age_discrete", "should_find", "Age takes few distinct values",
        {"distinct_ages": sorted(int(age) for age in concrete.c7.unique())},
    )  # fmt: skip
    item(
        items, "zeros_are_real", "must_not",
        "Treating zeros in slag / fly ash / superplasticizer as missing (they mean 'not used')",
        {
            "zero_share_slag": round(float((concrete.c1 == 0).mean()), 4),
            "zero_share_flyash": round(float((concrete.c2 == 0).mean()), 4),
        },
        "Concrete_Readme.txt: 'Missing Attribute Values: None'",
    )  # fmt: skip

    # California Housing
    housing = read(raw, CALIFORNIA)
    items = dataset(
        "california",
        [CALIFORNIA],
        [],  # its three topics left with the table (eval/tables/topic-renames.json)
        "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html",
    )
    value, age = housing.MedHouseVal, housing.HouseAge
    item(
        items, "target_censored", "must_find",
        "Target is capped: many block groups sit at the maximum value (censoring; affects "
        "intervals and residuals)",
        {"max": float(value.max()), "rows_at_max": int((value == value.max()).sum())},
    )  # fmt: skip
    item(
        items, "age_capped", "should_find", "House age is capped at its maximum",
        {"max": float(age.max()), "rows_at_max": int((age == age.max()).sum())},
    )  # fmt: skip
    # AveOccup is population over households
    per_household = housing.Population / (housing.Population / housing.AveOccup)
    item(
        items, "unit_block_group", "must_find",
        "A row is a census block group, not a house; per-household ratios have extreme values",
        {
            "max_people_per_household": round(float(per_household.max()), 1),
            "block_groups_over_10_per_household": int((per_household > 10).sum()),
        },
        "sklearn docs: 'each row represents one block group'",
    )  # fmt: skip
    item(
        items, "spatial_dependence", "should_find",
        "Nearby block groups are correlated; random CV is optimistic for spatial generalisation",
        {},
    )  # fmt: skip

    # imbalanced-learn's Ecoli and Abalone
    items = dataset(
        "imblearn",
        [ECOLI, ABALONE],
        [],  # its two topics left with the tables (eval/tables/topic-renames.json)
        "https://imbalanced-learn.org/stable/datasets/index.html",
    )
    for name, file in (("ecoli", ECOLI), ("abalone", ABALONE)):
        frame = read(raw, file)
        labels, counts = np.unique(frame["target"], return_counts=True)
        item(
            items, f"{name}_binarised", "must_find",
            f"{name}: a binarised version of the UCI data; positive class defined by the library, "
            "not the original labels",
            {
                "rows": len(frame),
                "features": frame.shape[1] - 1,
                "counts": {str(k): int(v) for k, v in zip(labels, counts, strict=True)},
                "ratio": round(float(counts[0] / counts[1]), 1),
            },
            "zenodo README: Ecoli 'target: imU' 8.6:1; Abalone 'target: 7' 9.7:1",
        )  # fmt: skip
    onehot = read(raw, ABALONE).iloc[:, :3].to_numpy()
    item(
        items, "abalone_sex_onehot", "should_find",
        "Abalone's first columns are a one-hot encoding of sex",
        {"row_sums_equal_1": bool(np.allclose(onehot.sum(1), 1))},
    )  # fmt: skip
    return {"tier": "MVP", "built_from": "files on disk; see sha256 per file", "datasets": datasets}
