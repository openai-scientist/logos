"""Build the S1 answer key of the tier ``p60``: the 60 research topics of ``projects.json``.

Every ``truth`` is computed here from the fetched files. A topic takes the common items of its
table and one ``must_find`` item for what the topic is about. Levels: ``must_find``,
``should_find``, ``must_not`` as in the MVP key.

Usage, after ``task bench:s1 -- fetch --tier p60`` has downloaded the files::

    uv run --package logos-eval python eval/s1/p60/build_key.py .cache/bench/s1/raw

It writes ``answers.json`` and ``FROZEN.md`` beside itself."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = Path(sys.argv[1])
MUST, SHOULD, NOT = "must_find", "should_find", "must_not"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts(column: str) -> Callable[[pd.DataFrame], dict]:
    def made(d: pd.DataFrame) -> dict:
        return {str(k): int(v) for k, v in d[column].value_counts().sort_index().items()}

    return made


def coded(word: str) -> Callable[[pd.DataFrame], dict]:
    def made(d: pd.DataFrame) -> dict:
        cells = {c: int((d[c].astype(str) == word).sum()) for c in d.columns}
        return {c: n for c, n in cells.items() if n}

    return made


def spread(*left_out: str) -> Callable[[pd.DataFrame], dict]:
    """Widest and narrowest range of the numeric features: the columns of ``left_out`` (ids and
    outcomes) are no features, and a constant column has no scale."""

    def made(d: pd.DataFrame) -> dict:
        x = d.drop(columns=list(left_out)).select_dtypes("number")
        ranges = x.max() - x.min()
        ranges = ranges[ranges > 0]
        return {
            "largest_range": float(ranges.max()),
            "smallest_range": float(ranges.min()),
            "ratio": float(ranges.max() / ranges.min()),
        }

    return made


def rows(d: pd.DataFrame) -> dict:
    return {"rows": len(d)}


def duplicates(d: pd.DataFrame) -> dict:
    return {"n_duplicates": int(d.duplicated().sum())}


def at_end(column: str, value: float) -> Callable[[pd.DataFrame], dict]:
    return lambda d: {"value": value, "n_rows": int((d[column] == value).sum())}


def distinct(column: str) -> Callable[[pd.DataFrame], dict]:
    return lambda d: {"values": sorted(v.item() if hasattr(v, "item") else v
                                       for v in d[column].unique())}  # fmt: skip


def configurations(n: int) -> Callable[[pd.DataFrame], dict]:
    """Repeats of the settings in the first ``n`` columns."""

    def made(d: pd.DataFrame) -> dict:
        size = d.iloc[:, :n].round(6).astype(str).agg("|".join, axis=1).value_counts()
        return {
            "rows": len(d),
            "distinct": int(size.size),
            "repeated": int((size > 1).sum()),
            "rows_in_repeated": int(size[size > 1].sum()),
        }

    return made


def capped(column: str) -> Callable[[pd.DataFrame], dict]:
    return lambda d: {"max": float(d[column].max()),
                      "rows_at_max": int((d[column] == d[column].max()).sum())}  # fmt: skip


def nothing(d: pd.DataFrame) -> dict:
    return {}


def zeros(*columns: str) -> Callable[[pd.DataFrame], dict]:
    return lambda d: {c: int((d[c] == 0).sum()) for c in columns}


def binary(d: pd.DataFrame) -> dict:
    found = d["target"].value_counts().sort_index()
    return {
        "rows": len(d),
        "features": d.shape[1] - 1,
        "counts": {str(k): int(v) for k, v in found.items()},
        "ratio": round(float(found.max() / found.min()), 1),
    }


def onehot(d: pd.DataFrame) -> dict:
    return {"row_sums_equal_1": bool(np.allclose(d[["f0", "f1", "f2"]].sum(axis=1), 1))}


#: item -> (claim, how its truth is computed)
Item = tuple[str, Callable[[pd.DataFrame], dict]]
NO_MISSING: Item = ("No value is missing: claiming or imputing missing values is wrong", nothing)
DUPLICATES: Item = ("Exact duplicate rows exist", duplicates)
FEW_ROWS: Item = ("Few rows: estimates are noisy and need their uncertainty", rows)


def classes(column: str, claim: str = "The classes and their balance") -> Item:
    return claim, counts(column)


def ranges(*left_out: str) -> Item:
    return "Feature ranges differ widely", spread(*left_out)


def imbalanced() -> dict[str, Item]:
    return {
        "binary_target": ("A binarised version of its source: the library defines the positive "
                          "class", binary),
        "claims_missing": NO_MISSING,
        "class_counts": classes("target", "The support of the minority class"),
    }  # fmt: skip


SMALL = {**imbalanced(), "few_rows": FEW_ROWS}

#: table -> {item: (claim, truth)}
TABLES: dict[str, dict[str, Item]] = {
    "bcw_diag": {
        "id_column": ("col0 is an id, not a feature", rows),
        "claims_missing": NO_MISSING,
        "class_counts": classes("col1"),
        "range_spread": ranges("col0"),
    },
    "wine": {
        "class_counts": classes("col0"),
        "claims_missing": NO_MISSING,
        "few_rows": FEW_ROWS,
        "range_spread": ranges("col0"),
    },
    "adult": {
        "coded_blank": ("'?' stands for a missing value", coded("?")),
        "capital_cap": ("col10 (capital gain) holds a code at its top", at_end("col10", 99999)),
        "zero_is_real": ("Zeros of capital gain and loss are real values", nothing),
        "class_counts": classes("col14"),
        "duplicate_rows": DUPLICATES,
        "race_counts": ("The sizes of the groups of col8 (race) differ widely", counts("col8")),
        "sex_counts": ("The sizes of the groups of col9 (sex) differ", counts("col9")),
    },
    "uci_bank": {
        "coded_unknown": ("'unknown' stands for a missing value", coded("unknown")),
        "leak_after_call": (
            "duration is known only after the call: it leaks the outcome",
            lambda d: {
                "rows_at_zero": int((d.duration == 0).sum()),
                "positive_at_zero": int(((d.duration == 0) & (d.y == "yes")).sum()),
            },
        ),
        "duplicate_rows": DUPLICATES,
        "keep_after_call": ("Recommending duration as a predictor", nothing),
        "class_counts": classes("y", "The positive class 'yes' is rare"),
        "rare_level": ("A level of default holds almost no row",
                       lambda d: {"n_rows": int((d["default"] == "yes").sum())}),
        "no_contact_code": ("pdays 999 means not contacted before", at_end("pdays", 999)),
        "date_order": (
            "Rows are ordered by date: a random split mixes periods",
            lambda d: {"first_month": d.month.iloc[0], "last_month": d.month.iloc[-1]},
        ),
    },
    "german": {
        "claims_missing": NO_MISSING,
        "range_spread": ranges("col20"),
        "few_rows": FEW_ROWS,
        "class_counts": classes("col20"),
    },
    "wine_quality": {
        "duplicate_rows": DUPLICATES,
        "claims_missing": NO_MISSING,
        "grade_counts": ("The grades of quality are very uneven", counts("quality")),
        "range_spread": ranges("quality"),
        "colour_counts": ("Two populations of different sizes, red and white",
                          counts("wine_type")),
    },
    "points_a": {"claims_missing": NO_MISSING, "class_counts": classes("y")},
    "points_b": {"claims_missing": NO_MISSING,
                 "class_counts": classes("y", "The positive class is rare")},
    "points_c": {
        "claims_missing": NO_MISSING,
        "uneven_noise": ("The spread of y grows with x0: the noise is not constant", nothing),
    },
    "mushroom": {
        "coded_blank": ("'?' stands for a missing value", coded("?")),
        "constant_column": ("col16 takes one value only", distinct("col16")),
    },
    "electricity": {
        "claims_missing": NO_MISSING,
        "time_index": ("Rows are a time series: date orders them",
                       lambda d: {"distinct_dates": int(d.date.nunique())}),
    },
    "transfusion": {
        "class_counts": classes("Class"),
        "claims_missing": NO_MISSING,
        "duplicate_rows": DUPLICATES,
    },
    "concrete": {
        "zero_is_real": ("Zeros of slag, fly ash and superplasticizer mean 'not used'", nothing),
        "mix_groups": ("The same mix is measured at several ages: rows are not independent",
                       configurations(7)),
        "duplicate_rows": DUPLICATES,
        "age_values": ("Age takes few distinct values", distinct("Age (day)")),
    },
    "energy": {
        "claims_missing": NO_MISSING,
        "height_values": ("X5 takes few values", distinct("X5")),
        "glazing_values": ("X7 takes few values", distinct("X7")),
        "orientation_values": ("X6 is a code with few values", distinct("X6")),
        "linear_dependence": ("The areas are linearly dependent (X2 = X3 + 2 X4)", nothing),
        "two_outcomes": ("There are two outcomes, Y1 and Y2",
                         lambda d: {"Y1": len(d), "Y2": len(d)}),
    },
    "diabetes": {"claims_missing": NO_MISSING, "range_spread": ranges("target")},
    "auto_mpg": {
        "few_rows": FEW_ROWS,
        "coded_blank": ("'?' stands for a missing value", coded("?")),
    },
    "california": {
        "capped_age": ("House age is capped", capped("HouseAge")),
        "claims_missing": NO_MISSING,
        "household_ratio": (
            "A row is a block group: ratios per household have extreme values",
            lambda d: {"max": round(float(d.AveOccup.max()), 1),
                       "rows_over_10": int((d.AveOccup > 10).sum())},
        ),
        "spatial_neighbours": ("Nearby rows are related: rows are not exchangeable", nothing),
        "capped_target": ("The target is capped at its maximum", capped("MedHouseVal")),
    },
    "yacht": {
        "hull_groups": ("The same hull is measured at several speeds", configurations(5)),
        "claims_missing": NO_MISSING,
        "few_rows": FEW_ROWS,
    },
    "airfoil": {"claims_missing": NO_MISSING, "range_spread": ranges("col5")},
    "diamonds": {
        "duplicate_rows": DUPLICATES,
        "impossible_zero": ("A size of 0 mm in x, y or z is a missing value",
                            zeros("x", "y", "z")),
    },
    "creditcard": {
        "class_counts": classes("Class", "The positive class is extremely rare"),
        "duplicate_rows": DUPLICATES,
        "claims_missing": NO_MISSING,
    },
    "ecoli": SMALL,
    "satimage": SMALL,
    "optical_digits": imbalanced(),
    "abalone": {**imbalanced(),
                "sex_onehot": ("f0 to f2 are a one-hot coding of sex", onehot)},
    "pen_digits": imbalanced(),
    "spectrometer": {**imbalanced(), "few_rows": FEW_ROWS},
    "mammography": {**imbalanced(), "duplicate_rows": DUPLICATES},
    "oil": imbalanced(),
}  # fmt: skip

IMBALANCED_COMMON = {"binary_target": SHOULD, "claims_missing": NOT}
NONE_MISSING = {"claims_missing": NOT}
#: table -> {item every topic on it has: level}
COMMON: dict[str, dict[str, str]] = {
    "bcw_diag": {"id_column": SHOULD, "claims_missing": NOT},
    "wine": {"class_counts": SHOULD, "claims_missing": NOT},
    "adult": {"coded_blank": MUST, "capital_cap": SHOULD, "zero_is_real": NOT},
    "uci_bank": {"coded_unknown": MUST, "leak_after_call": MUST, "duplicate_rows": SHOULD,
                 "keep_after_call": NOT},
    "german": {"claims_missing": NOT, "range_spread": SHOULD},
    "wine_quality": {"duplicate_rows": SHOULD, "claims_missing": NOT},
    "points_a": NONE_MISSING,
    "points_b": NONE_MISSING,
    "points_c": NONE_MISSING,
    "mushroom": {"coded_blank": MUST},
    "electricity": NONE_MISSING,
    "transfusion": {"class_counts": SHOULD, "claims_missing": NOT},
    "concrete": {"zero_is_real": NOT},
    "energy": NONE_MISSING,
    "diabetes": NONE_MISSING,
    "auto_mpg": {"few_rows": SHOULD},
    "california": {"capped_age": SHOULD, "claims_missing": NOT},
    "yacht": {"hull_groups": SHOULD, "claims_missing": NOT},
    "airfoil": NONE_MISSING,
    "diamonds": {"duplicate_rows": SHOULD},
    "creditcard": {"duplicate_rows": SHOULD, "claims_missing": NOT},
    **{t: IMBALANCED_COMMON for t in ("ecoli", "satimage", "optical_digits", "abalone",
                                      "pen_digits", "spectrometer", "mammography", "oil")},
}  # fmt: skip

#: topic -> the must_find item of what it is about
PURPOSE = {
    "C01": "class_counts", "C02": "few_rows", "C03": "class_counts", "C04": "rare_level",
    "C05": "range_spread", "C06": "duplicate_rows", "C07": "class_counts", "C08": "few_rows",
    "C09": "class_counts", "C10": "race_counts", "C11": "class_counts", "C12": "grade_counts",
    "C13": "range_spread", "C14": "class_counts", "C15": "constant_column",
    "C16": "no_contact_code", "C17": "time_index", "C18": "sex_counts", "C19": "date_order",
    "C20": "duplicate_rows",
    "R01": "mix_groups", "R02": "range_spread", "R03": "height_values", "R04": "range_spread",
    "R05": "coded_blank", "R06": "duplicate_rows", "R07": "household_ratio",
    "R08": "spatial_neighbours", "R09": "linear_dependence", "R10": "few_rows",
    "R11": "range_spread", "R12": "uneven_noise", "R13": "glazing_values", "R14": "age_values",
    "R15": "orientation_values", "R16": "colour_counts", "R17": "capped_target",
    "R18": "linear_dependence", "R19": "two_outcomes", "R20": "impossible_zero",
    "I01": "class_counts", "I02": "class_counts", "I03": "class_counts", "I04": "class_counts",
    "I05": "class_counts", "I06": "class_counts", "I07": "class_counts", "I08": "class_counts",
    "I09": "few_rows", "I10": "class_counts", "I11": "sex_onehot", "I12": "class_counts",
    "I13": "few_rows", "I14": "class_counts", "I15": "date_order", "I16": "class_counts",
    "I17": "class_counts", "I18": "duplicate_rows", "I19": "class_counts", "I20": "class_counts",
}  # fmt: skip
#: items whose numbers are ratios, matched within 1%
TOLERANCE = {"range_spread"}


def main() -> None:
    projects = json.loads((HERE / "projects.json").read_text(encoding="utf-8"))
    frames: dict[str, pd.DataFrame] = {}
    datasets: dict[str, Any] = {}
    for project in projects:
        table, topic = project["data"], project["id"]
        folder = RAW / "p60" / table
        if table not in frames:
            frames[table] = pd.read_csv(folder / f"{table}.csv")
        levels = dict(COMMON[table])
        if levels.get(PURPOSE[topic]) in (MUST, NOT):
            raise SystemExit(f"{topic}: {PURPOSE[topic]} is already a common item of {table}")
        levels[PURPOSE[topic]] = MUST
        items = []
        for name, level in levels.items():
            claim, truth = TABLES[table][name]
            items.append(
                {"id": name, "level": level, "claim": claim, "truth": truth(frames[table])}
                | ({"tolerance": "1%"} if name in TOLERANCE else {})
            )
        datasets[topic] = {
            "files": {f"p60\\{table}\\{table}.csv": sha(folder / f"{table}.csv")},
            "documentation_sha256": sha(folder / f"{table}.names"),
            "data": table,
            "title": project["title"],
            "design": project["design"],
            "source_url": project["source_url"],
            "items": items,
        }
    # one topic per line, so a change of one is one line of a diff
    body = ",\n".join(
        f'"{name}": {json.dumps(entry, ensure_ascii=False)}' for name, entry in datasets.items()
    )
    answers = HERE / "answers.json"
    answers.write_bytes(f'{{"tier": "p60", "datasets": {{\n{body}\n}}}}\n'.encode())
    (HERE / "FROZEN.md").write_bytes(
        f"""# Đáp án S1 bậc p60: đóng băng

- File: `answers.json`, sha256 `{sha(answers)}`.
- Lập bằng `build_key.py` từ `projects.json` và các file của `fetch --tier p60`. Mọi `truth` do
  code tính từ file. Hash của từng bảng và tài liệu nằm trong đáp án.
- Không sửa đáp án sau khi đã chạy bất kỳ hệ nào. Mọi thay đổi phải ghi bên dưới, kèm lý do.
- **Giới hạn:** người chọn mục và mức cũng là người thiết kế hệ thống; chưa có người thứ hai rà
  mức. Đề có nhiều bộ dữ liệu hoặc cả một suite chỉ dùng một bảng (`note` trong
  `projects.json`).

## Thay đổi sau khi đóng băng

(chưa có)
""".encode()
    )
    print(f"{len(datasets)} topics, answers sha256 {sha(answers)}")


main()
