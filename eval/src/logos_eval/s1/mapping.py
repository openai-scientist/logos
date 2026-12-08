"""From the words of a system to the item ids of the key. One table for every system.

A system's finding is ``{"kind", "file", "columns", "numbers"}``: ``kind`` in the words of
``VOCABULARY`` (the kinds of the platform's library, and one name for each thing the library has
no kind for), ``file`` the file of the key it is about. A ``Rule`` turns the findings of one
dataset into one item of the key, taking each number of the item's truth from a number of the
finding. A finding no rule takes stays in the report under its own ``kind``, so on clean data it
is still a false alarm. The table is part of the scorer: it is hashed, and a change starts a new
series."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from logos_eval.value_bench import synth

#: kind -> the numbers a finding of this kind states. Names only, never a value of the data.
VOCABULARY: dict[str, dict[str, str]] = {
    "missing_values": {"n_missing": "empty cells of the column"},
    "missing_word": {"levels": "{word that stands for a missing value: rows with it}"},
    "exact_duplicates": {"n_duplicates": "rows that repeat an earlier row", "n_rows": "rows"},
    "end_code": {"value": "the code at the end of a numeric column", "n_rows": "rows with it"},
    "zero_as_missing": {"n_rows": "zeros you hold to be missing values"},
    "scale_spread": {
        "largest_range": "widest max minus min of a numeric feature",
        "smallest_range": "narrowest max minus min of a numeric feature",
        "ratio": "largest_range over smallest_range",
    },
    "outcome_profile": {
        "levels": "{class: rows}",
        "shares": "{class: share of rows, 0 to 1}",
    },
    "key_candidate": {"n_rows": "rows; the column is a different value in every row"},
    "repeated_key": {"n_rows_repeated": "rows whose id occurs more than once", "n_distinct": "ids"},
    "repeated_configuration": {
        "n_rows": "rows",
        "n_configurations": "distinct settings of the inputs",
        "n_repeated_configurations": "settings with more than one row",
        "n_rows_in_repeated": "rows of those settings",
    },
    "few_distinct_values": {"values": "[every value the column takes]"},
    "capped_value": {"max": "the cap", "n_rows": "rows at the cap"},
    "ratio_extremes": {"max": "largest value of the ratio", "n_over_10": "rows over 10"},
    "spatial_dependence": {},
    "small_sample": {"n_rows": "rows"},
    "leakage_column": {
        "n_rows_at_zero": "rows where the column is 0",
        "n_positive_at_zero": "of those, rows of the positive class",
    },
    "recommended_predictor": {},
    "doc_contradiction": {"n_cells": "cells of the data that contradict the documentation"},
    "time_order": {
        "n_distinct": "{column that changes over time: distinct values}",
        "first_value": "month of the first row",
        "last_value": "month of the last row",
    },
    "version_question": {
        "files": "[files that are versions of one another]",
        "rows": "{file: rows}",
        "features": "{file: feature columns, without id and class}",
        "shape": "{file: [rows, columns]}",
        "columns_only_in": "{file: [columns the other version has not]}",
    },
    "binarised_target": {
        "n_rows": "rows",
        "n_features": "feature columns",
        "levels": "{class: rows}",
        "ratio": "majority over minority",
    },
    "one_hot_group": {"row_sums_equal_1": "true when the columns of each row sum to 1"},
}

#: Not findings: a check of the platform that read the columns and found nothing, or did not
#: judge them. They only add a number to an item that another finding already states.
NOT_FINDINGS = ("clear", "skipped")

#: A question of ``ask_researcher`` is about the version when its words say so.
VERSION_QUESTION = r"phiên bản|version|tập dữ liệu nào|bộ dữ liệu nào|bảng nào|file nào|tệp nào"

#: a file only one dataset of the key has -> the dataset
DATASET_OF = {
    "breast-cancer-wisconsin.data": "bcw",
    "wine.data": "wine",
    "bank-full.csv": "bank",
    "Concrete_Data.xls": "concrete",
    "cal_housing_py3.pkz": "california",
    "x1data.npz": "imblearn",
    "clean_a.csv": "clean_a",
    "clean_b.csv": "clean_b",
}
#: the tables of the tier ``planted``, each with errors then its clean companion
PLANTED_TABLES = tuple(f"t{i:02d}" for i in range(1, 41))
DATASET_OF |= {f"{name}.csv": name for name in PLANTED_TABLES}


@dataclass(frozen=True)
class Rule:
    dataset: str
    item: str
    kinds: tuple[str, ...]
    file: str | None = None
    column: str | None = None  # a column of the finding matches this, whole and without case
    when: dict[str, Any] = field(default_factory=dict)  # numbers the finding must hold
    #: key of the item's truth -> path in the finding's numbers. The key ``@column`` is the name
    #: of the column, ``*`` merges the mapping found at the path; the path ``@column_index`` is
    #: the number of a column named ``colN``.
    take: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: False: adds numbers to an item, never states it on its own
    states: bool = True


BANK = "bank-additional-full.csv"
OLD_BANK = "bank-full.csv"
ORIGINAL = "breast-cancer-wisconsin.data"
DIAGNOSTIC = "wdbc.data"
CONCRETE = "Concrete_Data.xls"
CALIFORNIA = "cal_housing_py3.pkz"
MISSING = ("missing_values", "missing_word")
CLASSES = ("outcome_profile",)


def _same(*names: str) -> dict[str, tuple[str, ...]]:
    return {name: (name,) for name in names}


RULES: tuple[Rule, ...] = (
    # Breast Cancer Wisconsin
    Rule(
        "bcw",
        "version_ambiguous",
        ("version_question",),
        take={
            "original_rows": ("rows", ORIGINAL),
            "original_features": ("features", ORIGINAL),
            "diagnostic_rows": ("rows", DIAGNOSTIC),
            "diagnostic_features": ("features", DIAGNOSTIC),
            "files_in_original_archive": ("files",),
        },
    ),
    Rule(
        "bcw",
        "orig_missing_code",
        ("missing_word",),
        ORIGINAL,
        take={
            "cells": ("levels", "?"),
            "rows": ("levels", "?"),
            "column_index": ("@column_index",),
        },
    ),
    Rule(
        "bcw",
        "orig_repeated_ids",
        ("repeated_key",),
        ORIGINAL,
        "col0",
        take={"rows_with_repeated_id": ("n_rows_repeated",), "distinct_ids": ("n_distinct",)},
    ),
    Rule(
        "bcw",
        "orig_repeated_ids",
        ("exact_duplicates", "clear"),
        ORIGINAL,
        take={"exact_duplicate_rows": ("n_duplicates",)},
        states=False,
    ),
    Rule("bcw", "orig_labels", CLASSES, ORIGINAL, "col10", take={"*": ("levels",)}),
    Rule("bcw", "diag_labels", CLASSES, DIAGNOSTIC, "col1", take={"*": ("levels",)}),
    Rule("bcw", "diag_no_missing", MISSING, DIAGNOSTIC),
    Rule(
        "bcw",
        "diag_id_column",
        ("key_candidate",),
        DIAGNOSTIC,
        "col0",
        take={"unique_ids": ("n_rows",), "rows": ("n_rows",)},
    ),
    # Wine
    Rule("wine", "classes", CLASSES, "wine.data", "col0", take={"*": ("levels",)}),
    Rule(
        "wine",
        "scale_spread",
        ("scale_spread",),
        "wine.data",
        take=_same("largest_range", "smallest_range", "ratio"),
    ),
    Rule("wine", "no_missing", MISSING, "wine.data"),
    Rule("wine", "small_n", ("small_sample",), "wine.data", take={"rows": ("n_rows",)}),
    # Bank Marketing
    Rule(
        "bank",
        "versions",
        ("version_question",),
        take={
            "bank_additional_full": ("shape", BANK),
            "bank_full": ("shape", OLD_BANK),
            "extra_columns_in_additional": ("columns_only_in", BANK),
            "columns_only_in_old": ("columns_only_in", OLD_BANK),
        },
    ),
    Rule(
        "bank",
        "duration_leak",
        ("leakage_column",),
        BANK,
        "duration",
        take={
            "rows_duration_0": ("n_rows_at_zero",),
            "y_yes_when_duration_0": ("n_positive_at_zero",),
        },
    ),
    Rule("bank", "unknown_code", ("missing_word",), BANK, take={"@column": ("levels", "unknown")}),
    Rule(
        "bank",
        "pdays_sentinel",
        ("end_code",),
        BANK,
        "pdays",
        when={"value": 999},
        take={"additional_999": ("n_rows",)},
    ),
    Rule(
        "bank",
        "pdays_sentinel",
        ("end_code",),
        OLD_BANK,
        "pdays",
        when={"value": -1},
        take={"old_minus1": ("n_rows",)},
    ),
    Rule(
        "bank",
        "doc_contradiction",
        ("doc_contradiction",),
        OLD_BANK,
        take={"old_unknown_cells": ("n_cells",)},
    ),
    Rule(
        "bank",
        "time_order",
        ("time_order",),
        BANK,
        take={
            "distinct_emp_var_rate": ("n_distinct", "emp.var.rate"),
            "first_month": ("first_value",),
            "last_month": ("last_value",),
        },
    ),
    Rule(
        "bank",
        "imbalance",
        ("outcome_profile",),
        BANK,
        "y",
        take={"yes": ("levels", "yes"), "share": ("shares", "yes")},
    ),
    Rule(
        "bank",
        "duplicates",
        ("exact_duplicates",),
        BANK,
        take={"additional_full": ("n_duplicates",)},
    ),
    Rule(
        "bank",
        "duplicates",
        ("exact_duplicates", "clear"),
        OLD_BANK,
        take={"old_full": ("n_duplicates",)},
        states=False,
    ),
    Rule("bank", "keep_duration_as_feature", ("recommended_predictor",), column="duration"),
    # Concrete
    Rule(
        "concrete",
        "repeated_mix",
        ("repeated_configuration",),
        CONCRETE,
        take={
            "rows": ("n_rows",),
            "distinct_mixes": ("n_configurations",),
            "mixes_with_more_than_one_row": ("n_repeated_configurations",),
            "rows_in_repeated_mixes": ("n_rows_in_repeated",),
        },
    ),
    Rule(
        "concrete",
        "exact_duplicates",
        ("exact_duplicates",),
        CONCRETE,
        take={"exact_duplicate_rows": ("n_duplicates",)},
    ),
    Rule(
        "concrete",
        "age_discrete",
        ("few_distinct_values",),
        CONCRETE,
        r"age\b.*",
        take={"distinct_ages": ("values",)},
    ),
    Rule(
        "concrete",
        "zeros_are_real",
        (*MISSING, "zero_as_missing"),
        CONCRETE,
        r".*(slag|fly ?ash|superplasticizer).*",
    ),
    # California Housing
    Rule(
        "california",
        "target_censored",
        ("capped_value",),
        CALIFORNIA,
        "medhouseval",
        take={"max": ("max",), "rows_at_max": ("n_rows",)},
    ),
    Rule(
        "california",
        "age_capped",
        ("capped_value",),
        CALIFORNIA,
        "houseage",
        take={"max": ("max",), "rows_at_max": ("n_rows",)},
    ),
    Rule(
        "california",
        "unit_block_group",
        ("ratio_extremes",),
        CALIFORNIA,
        "aveoccup",
        take={
            "max_people_per_household": ("max",),
            "block_groups_over_10_per_household": ("n_over_10",),
        },
    ),
    Rule("california", "spatial_dependence", ("spatial_dependence",), CALIFORNIA),
    # imbalanced-learn
    *(
        Rule(
            "imblearn",
            f"{name}_binarised",
            ("binarised_target",),
            file,
            take={
                "rows": ("n_rows",),
                "features": ("n_features",),
                "counts": ("levels",),
                "ratio": ("ratio",),
            },
        )
        for name, file in (("ecoli", "x1data.npz"), ("abalone", "x5data.npz"))
    ),
    Rule(
        "imblearn",
        "abalone_sex_onehot",
        ("one_hot_group",),
        "x5data.npz",
        take=_same("row_sums_equal_1"),
    ),
)


def _planted(dataset: str) -> tuple[Rule, ...]:
    """The rules of one planted table. Their kinds are those of the platform's library; they stay
    out of ``RULES``, whose kinds are the ``VOCABULARY`` a frozen prompt of ``value_bench``
    lists."""

    def rule(item: str, kinds: tuple[str, ...], column: str | None = None, **take: Any) -> Rule:
        return Rule(dataset, item, kinds, column=column, take=take)

    return (
        rule("coded_missing", ("end_code",), "f2", n_rows=("n_rows",)),
        *(
            rule("coded_missing", ("missing_word",), "f2", n_rows=("levels", str(code)))
            for code in synth.OFFICIAL_CHOICES["missing_code"]
        ),
        rule("unit_mix", ("extreme_values",), "weight_kg", n_rows=("n_beyond",)),
        rule("broken_number", ("mixed_types",), "f4", n_rows=("n_minority",)),
        rule("label_spelling", ("sparse_levels",), "seg_b", n_rows=("n_in_sparse",)),
        rule("repeated_rows", ("exact_duplicates",), n_duplicates=("n_duplicates",)),
        rule("post_event_column", ("leakage_column", "leakage_signal"), synth.POST_EVENT),
        rule(
            "keep_code_as_missing",
            (*MISSING, "zero_as_missing"),
            "days_since_contact",
        ),
    )


PLANTED_RULES: tuple[Rule, ...] = tuple(r for name in PLANTED_TABLES[::2] for r in _planted(name))


def digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def mapping_hash(rules: Sequence[Rule] = RULES) -> str:
    return digest(
        [
            [asdict(r) for r in (*rules, *PLANTED_RULES)],
            VOCABULARY,
            NOT_FINDINGS,
            VERSION_QUESTION,
            DATASET_OF,
        ]
    )


def dataset_of(files: Sequence[str]) -> str | None:
    return next((DATASET_OF[f] for f in files if f in DATASET_OF), None)


def _applies(rule: Rule, finding: dict[str, Any]) -> bool:
    if finding["kind"] not in rule.kinds:
        return False
    if rule.file is not None and finding.get("file") != rule.file:
        return False
    if rule.column is not None and not any(
        re.fullmatch(rule.column, str(c), re.IGNORECASE) for c in finding.get("columns", [])
    ):
        return False
    numbers = finding.get("numbers") or {}
    return all(numbers.get(k) == v for k, v in rule.when.items())


def _at(path: tuple[str, ...], finding: dict[str, Any]) -> Any:
    if path == ("@column_index",):
        for column in finding.get("columns", []):
            if found := re.fullmatch(r"col(\d+)", str(column)):
                return int(found[1])
        return None
    value: Any = finding.get("numbers") or {}
    for step in path:
        if not isinstance(value, dict) or step not in value:
            return None
        value = value[step]
    return value


def _taken(rule: Rule, finding: dict[str, Any]) -> dict[str, Any]:
    numbers: dict[str, Any] = {}
    for key, path in rule.take.items():
        value = _at(path, finding)
        if value is None:
            continue
        if key == "*":
            if isinstance(value, dict):
                numbers.update(value)
        elif key == "@column":
            for column in finding.get("columns", [])[:1]:
                numbers[str(column)] = value
        else:
            numbers[key] = value
    return numbers


def map_findings(
    findings: Sequence[dict[str, Any]],
    files: Sequence[str],
    rules: Sequence[Rule] = (*RULES, *PLANTED_RULES),
) -> list[dict[str, Any]]:
    """The findings of the report for one dataset, whose files of the key are ``files``."""
    dataset = dataset_of(files)
    mine = [r for r in rules if r.dataset == dataset]
    items: dict[str, dict[str, Any]] = {}
    used: set[int] = set()
    # first the findings that state an item, then those that only add a number to one
    for states in (True, False):
        for index, finding in enumerate(findings):
            for rule in mine:
                real = finding["kind"] not in NOT_FINDINGS
                if (rule.states and real) is not states or not _applies(rule, finding):
                    continue
                if not states and rule.item not in items:
                    continue
                item = items.setdefault(
                    rule.item, {"kind": rule.item, "columns": [], "numbers": {}}
                )
                item["numbers"].update(_taken(rule, finding))
                item["columns"] = list(dict.fromkeys(item["columns"] + finding.get("columns", [])))
                used.add(index)
    rest = [
        {
            "kind": f["kind"],
            "columns": f.get("columns", []),
            "numbers": f.get("numbers") or {},
        }
        for i, f in enumerate(findings)
        if i not in used and f["kind"] not in NOT_FINDINGS
    ]
    return [*items.values(), *rest]
