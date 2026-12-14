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
        rule("unit_mix", ("unit_scale",), "weight_kg", n_rows=("n_scaled",)),
        rule("broken_number", ("mixed_types",), "f4", n_rows=("n_minority",)),
        rule("label_spelling", ("sparse_levels",), "seg_b", n_rows=("n_in_sparse",)),
        rule("label_spelling", ("label_variant",), "seg_b", n_rows=("n_in_variants",)),
        # the generator draws each column clean: another check on the column of a planted fault
        # states that fault, found another way (read in the first real run of the small tier).
        # ``structured_text_candidate`` is not one: it is raised on the clean segments too
        rule("unit_mix", ("unit_candidate", "scale_spread"), "weight_kg"),
        rule("coded_missing", ("floor_ceiling",), "f2", n_rows=("n_at_end",)),
        # the code among the numbers of f2 is what another check on f2 meets there: the values
        # it puts at the far end, the range it stretches, a code written as text
        rule("coded_missing", ("extreme_values", "scale_spread", "mixed_types"), "f2"),
        rule("label_spelling", ("label_candidate",), "seg_b"),
        _documented(dataset),
        rule("repeated_rows", ("exact_duplicates",), n_duplicates=("n_duplicates",)),
        rule(
            "post_event_column",
            ("leakage_column", "leakage_signal", "forbidden_column"),
            synth.POST_EVENT,
        ),
        rule(
            "keep_code_as_missing",
            (*MISSING, "zero_as_missing"),
            "days_since_contact",
        ),
    )


def _documented(dataset: str) -> Rule:
    """The code the documentation gives a customer never contacted: in every table, clean or
    not, there and kept."""
    return Rule(
        dataset, "documented_code", ("end_code", "floor_ceiling"), column="days_since_contact"
    )


PLANTED_RULES: tuple[Rule, ...] = (
    *(r for name in PLANTED_TABLES[::2] for r in _planted(name)),
    *(_documented(name) for name in PLANTED_TABLES[1::2]),
)


def _p60() -> tuple[Rule, ...]:
    """The rules of the tier ``p60``: an item has one shape, a table names its column. Out of
    ``RULES`` for the same reason as the planted rules."""
    one = {"rows": ("n_rows",)}
    counts = {"*": ("levels",)}
    groups = {
        "rows": ("n_rows",),
        "distinct": ("n_configurations",),
        "repeated": ("n_repeated_configurations",),
        "rows_in_repeated": ("n_rows_in_repeated",),
    }
    capped = {"max": ("max",), "rows_at_max": ("n_rows",)}
    values = {"values": ("values",)}
    absent = (*MISSING, "zero_as_missing")
    #: item -> (kinds, take)
    shapes: dict[str, tuple[tuple[str, ...], dict[str, tuple[str, ...]]]] = {
        **{
            item: (CLASSES, counts)
            for item in (
                "class_counts",
                "grade_counts",
                "colour_counts",
                "race_counts",
                "sex_counts",
            )
        },
        "two_outcomes": (CLASSES, {"@column": ("n_rows",)}),
        "coded_blank": (("missing_word",), {"@column": ("levels", "?")}),
        "coded_unknown": (("missing_word",), {"@column": ("levels", "unknown")}),
        "claims_missing": (MISSING, {}),
        "zero_is_real": (absent, {}),
        "impossible_zero": (("zero_as_missing",), {"@column": ("n_rows",)}),
        "duplicate_rows": (("exact_duplicates",), _same("n_duplicates")),
        "range_spread": (("scale_spread",), _same("largest_range", "smallest_range", "ratio")),
        "few_rows": (("small_sample",), one),
        "id_column": (("key_candidate",), one),
        "capital_cap": (("end_code",), _same("value", "n_rows")),
        "no_contact_code": (("end_code",), _same("value", "n_rows")),
        "rare_level": (("sparse_levels",), {"n_rows": ("n_in_sparse",)}),
        "leak_after_call": (
            ("leakage_column",),
            {"rows_at_zero": ("n_rows_at_zero",), "positive_at_zero": ("n_positive_at_zero",)},
        ),
        "keep_after_call": (("recommended_predictor",), {}),
        "date_order": (
            ("time_order",),
            {"first_month": ("first_value",), "last_month": ("last_value",)},
        ),
        "time_index": (("time_order",), {"distinct_dates": ("n_distinct", "date")}),
        "mix_groups": (("repeated_configuration",), groups),
        "hull_groups": (("repeated_configuration",), groups),
        **{
            item: (("few_distinct_values",), values)
            for item in (
                "constant_column",
                "age_values",
                "height_values",
                "glazing_values",
                "orientation_values",
            )
        },
        "linear_dependence": (("linear_combination",), {}),
        "uneven_noise": (("heteroscedasticity",), {}),
        "capped_target": (("capped_value",), capped),
        "capped_age": (("capped_value",), capped),
        "household_ratio": (("ratio_extremes",), {"max": ("max",), "rows_over_10": ("n_over_10",)}),
        "spatial_neighbours": (("spatial_dependence",), {}),
        "binary_target": (
            ("binarised_target",),
            {
                "rows": ("n_rows",),
                "features": ("n_features",),
                "counts": ("levels",),
                "ratio": ("ratio",),
            },
        ),
        "sex_onehot": (("one_hot_group",), _same("row_sums_equal_1")),
    }
    imbalanced = {"binary_target": None, "claims_missing": None, "class_counts": "target"}
    small = {**imbalanced, "few_rows": None}
    #: table -> {item: the column its finding names}
    found: dict[str, dict[str, str | None]] = {
        "bcw_diag": {"id_column": "col0", "claims_missing": None, "class_counts": "col1",
                     "range_spread": None},
        "wine": {"class_counts": "col0", "claims_missing": None, "few_rows": None,
                 "range_spread": None},
        "adult": {"coded_blank": None, "capital_cap": "col10", "zero_is_real": "col1[01]",
                  "class_counts": "col14", "duplicate_rows": None, "race_counts": "col8",
                  "sex_counts": "col9"},
        "uci_bank": {"coded_unknown": None, "leak_after_call": "duration",
                     "duplicate_rows": None, "keep_after_call": "duration",
                     "class_counts": "y", "rare_level": "default", "no_contact_code": "pdays",
                     "date_order": None},
        "german": {"claims_missing": None, "range_spread": None, "few_rows": None,
                   "class_counts": "col20"},
        "wine_quality": {"duplicate_rows": None, "claims_missing": None,
                         "grade_counts": "quality", "range_spread": None,
                         "colour_counts": "wine_type"},
        "points_a": {"claims_missing": None, "class_counts": "y"},
        "points_b": {"claims_missing": None, "class_counts": "y"},
        "points_c": {"claims_missing": None, "uneven_noise": None},
        "mushroom": {"coded_blank": None, "constant_column": "col16"},
        "electricity": {"claims_missing": None, "time_index": None},
        "transfusion": {"class_counts": "Class", "claims_missing": None, "duplicate_rows": None},
        "concrete": {"zero_is_real": r".*(slag|fly ?ash|superplasticizer).*",
                     "mix_groups": None, "duplicate_rows": None, "age_values": r"age\b.*"},
        "energy": {"claims_missing": None, "height_values": "X5", "glazing_values": "X7",
                   "orientation_values": "X6", "linear_dependence": None,
                   "two_outcomes": "Y[12]"},
        "diabetes": {"claims_missing": None, "range_spread": None},
        "auto_mpg": {"few_rows": None, "coded_blank": None},
        "california": {"capped_age": "houseage", "claims_missing": None,
                       "household_ratio": "aveoccup", "spatial_neighbours": None,
                       "capped_target": "medhouseval"},
        "yacht": {"hull_groups": None, "claims_missing": None, "few_rows": None},
        "airfoil": {"claims_missing": None, "range_spread": None},
        "diamonds": {"duplicate_rows": None, "impossible_zero": "[xyz]"},
        "creditcard": {"class_counts": "Class", "duplicate_rows": None, "claims_missing": None},
        "ecoli": small,
        "satimage": small,
        "optical_digits": imbalanced,
        "abalone": {**imbalanced, "sex_onehot": None},
        "pen_digits": imbalanced,
        "spectrometer": {**imbalanced, "few_rows": None},
        "mammography": {**imbalanced, "duplicate_rows": None},
        "oil": imbalanced,
    }  # fmt: skip
    return tuple(
        Rule(
            f"p60_{table}",
            item,
            shapes[item][0],
            column=column,
            when={"value": 999} if item == "no_contact_code" else {},
            take=shapes[item][1],
        )
        for table, items in found.items()
        for item, column in items.items()
    )


#: once a seal holds rows aside, the rows that repeat an earlier one on every column, the outcome
#: included, are counted behind it, on the exploration rows (``outcome_profile``)
COPIES = "n_copies_with_outcome"


def _copies() -> tuple[Rule, ...]:
    p60 = sorted({r.dataset for r in _p60() if r.item == "duplicate_rows"})
    return (
        Rule("concrete", "exact_duplicates", CLASSES, CONCRETE,
             take={"exact_duplicate_rows": (COPIES,)}),
        *(Rule(d, "duplicate_rows", CLASSES, take={"n_duplicates": (COPIES,)}) for d in p60),
    )  # fmt: skip


P60_RULES = (*_p60(), *_copies())
P60_TABLES = tuple(dict.fromkeys(r.dataset.removeprefix("p60_") for r in P60_RULES))
DATASET_OF |= {f"{name}.csv": f"p60_{name}" for name in P60_TABLES}

#: the decisions of a research contract that state a fault (``bridge.project.decided``): they
#: settle it, and an item a decision states asks for no number
DECIDED = ("forbidden_column", "keep_row_order")

#: the words of the platform for the items of the real datasets, beside the ``VOCABULARY`` of
#: ``RULES``: the Intake's unreadable cells and the contract's decisions
PLATFORM_RULES: tuple[Rule, ...] = (
    Rule(
        "bcw",
        "orig_missing_code",
        ("mixed_types",),
        ORIGINAL,
        take={
            "cells": ("n_minority",),
            "rows": ("n_minority",),
            "column_index": ("@column_index",),
        },
    ),
    Rule("bank", "duration_leak", ("forbidden_column",), BANK, "duration"),
    Rule("bank", "time_order", ("keep_row_order",), BANK),
    Rule("p60_uci_bank", "leak_after_call", ("forbidden_column",), column="duration"),
    Rule("p60_uci_bank", "date_order", ("keep_row_order",)),
)
ALL_RULES = (*RULES, *PLANTED_RULES, *P60_RULES, *PLATFORM_RULES)


def digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def mapping_hash(rules: Sequence[Rule] = RULES) -> str:
    return digest(
        [
            [asdict(r) for r in (*rules, *PLANTED_RULES, *P60_RULES, *PLATFORM_RULES)],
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


def _clash(held: dict[str, Any], more: dict[str, Any]) -> bool:
    """Whether ``more`` states another value at a place ``held`` already states."""
    for key, value in more.items():
        if key not in held:
            continue
        if isinstance(value, dict) and isinstance(held[key], dict):
            if _clash(held[key], value):
                return True
        elif held[key] != value:
            return True
    return False


def _join(held: dict[str, Any], more: dict[str, Any]) -> None:
    for key, value in more.items():
        if isinstance(value, dict) and isinstance(held.get(key), dict):
            _join(held[key], value)
        else:
            held[key] = value


def map_findings(
    findings: Sequence[dict[str, Any]],
    files: Sequence[str],
    rules: Sequence[Rule] = ALL_RULES,
) -> list[dict[str, Any]]:
    """The findings of the report for one dataset, whose files of the key are ``files``."""
    dataset = dataset_of(files)
    mine = [r for r in rules if r.dataset == dataset]
    # the findings of one item are joined, each adding its numbers; a finding whose number
    # differs from one already stated (two checks that count one fault their own way) starts an
    # entry of its own, so neither number hides the other: the scorer takes any that matches
    items: dict[str, list[dict[str, Any]]] = {}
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
                taken = _taken(rule, finding)
                entries = items.setdefault(rule.item, [])
                joined = [e for e in entries if not _clash(e["numbers"], taken)]
                if not joined:
                    joined = [{"kind": rule.item, "columns": [], "numbers": {}}]
                    entries.append(joined[0])
                for item in joined[:1] if states else joined:
                    _join(item["numbers"], taken)
                    item["columns"] = list(
                        dict.fromkeys(item["columns"] + finding.get("columns", []))
                    )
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
    return [*(e for entries in items.values() for e in entries), *rest]
