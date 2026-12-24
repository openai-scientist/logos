"""From the words of a system to the item ids of a key. One table for every system.

A system's finding is ``{"kind", "file", "columns", "numbers"}``: ``kind`` in the words of
``VOCABULARY`` (one name for each thing a table can hold), ``file`` the file it is about. A
``Rule`` turns the findings of one dataset into one item of the key, taking each number of the
item's truth from a number of the finding. A finding no rule takes stays in the report under its
own ``kind``. The table is part of the scorer: its hash is frozen, and a change starts a new
series.

Three sets of rules: ``RULES`` for the 31 items of six real datasets, ``PUBLIC_RULES`` for the
items of the topics on each public table (``eval/topics.json``), and ``planted_rules`` for the
faults planted in a table, built from the planted key with ``PLANTED_SHAPES``."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from logos_eval import tables
from logos_eval.data_bench.key import digest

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
    "special_code": {"n_rows": "cells of the column that hold a code such as 999, -1 or unknown"},
    "id_column": {"n_distinct": "distinct values of a column that names a row or a unit"},
    "special_meaning": {},
    "generated_rows": {},
}

#: Not findings: a check of the platform that read the columns and found nothing, or did not
#: judge them. They only add a number to an item that another finding already states.
NOT_FINDINGS = ("clear", "skipped")

#: a file only one dataset of the 31-item key has -> the dataset
DATASET_OF = {
    "breast-cancer-wisconsin.data": "bcw",
    "wine.data": "wine",
    "bank-full.csv": "bank",
    "Concrete_Data.xls": "concrete",
    "cal_housing_py3.pkz": "california",
    "x1data.npz": "imblearn",
}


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

#: fault of ``plant.plant_faults`` -> (kinds that state it, numbers taken). Each fault holds
#: ``n_rows``; a finding on the fault's column states it, and a number makes it caught. A kind
#: that takes nothing names the fault without counting it: it is caught only beside a count.
PLANTED_SHAPES: dict[str, tuple[tuple[tuple[str, ...], dict[str, tuple[str, ...]]], ...]] = {
    "missing_code": (
        (("end_code",), {"n_rows": ("n_rows",)}),
        (("floor_ceiling",), {"n_rows": ("n_at_end",)}),
        # the code among the numbers is what another check meets there: the far end, the
        # stretched range, a code written as text
        (("extreme_values", "scale_spread", "mixed_types"), {}),
    ),
    "unit_mix": (
        (("extreme_values",), {"n_rows": ("n_beyond",)}),
        (("unit_scale",), {"n_rows": ("n_scaled",)}),
        (("unit_candidate", "scale_spread"), {}),
    ),
    "label_variant": (
        (("label_variant",), {"n_rows": ("n_in_variants",)}),
        (("sparse_levels",), {"n_rows": ("n_in_sparse",)}),
        (("label_candidate",), {}),
    ),
    "repeated_rows": ((("exact_duplicates",), {"n_rows": ("n_duplicates",)}),),
    # a must_not: zeros that are real values held to be missing
    "real_zeros": (((*MISSING, "zero_as_missing"), {}),),
}


def planted_rules(dataset: str, items: Sequence[dict[str, Any]]) -> tuple[Rule, ...]:
    """The rules of one planted table (or of its clean twin, with the same items): each fault of
    the key on its columns. A missing code written as a word is counted under that word."""
    rules = []
    for item in items:
        for name in item["columns"] or [None]:
            column = None if name is None else re.escape(name.strip())
            for kinds, take in PLANTED_SHAPES[item["id"]]:
                rules.append(Rule(dataset, item["id"], kinds, column=column, take=take))
            if item["id"] == "missing_code":
                word = {"n_rows": ("levels", str(item["value"]))}
                rules.append(Rule(dataset, item["id"], ("missing_word",), column=column, take=word))
    return tuple(rules)


def _public() -> tuple[Rule, ...]:
    """The rules of the items of the topics on each public table: an item has one shape, a table
    names its column."""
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
        "setting_groups": (("repeated_configuration",), groups),
        "shape_groups": (("repeated_configuration",), groups),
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
        "empty_cells": (("missing_values",), {"@column": ("n_missing",)}),
        "coded_cells": (("special_code",), {"@column": ("n_rows",)}),
        "id_columns": (("id_column",), {"@column": ("n_distinct",)}),
        "known_after_outcome": (("recommended_predictor",), {}),
        "repeated_unit": (("repeated_configuration",), groups),
        "time_order": (("time_order",), {}),
        "coded_missing": (("special_meaning",), {}),
        "generated_rows": (("generated_rows",), {}),
    }
    #: table -> {item: the column its finding names}
    found: dict[str, dict[str, str | None]] = {
        "bcw_diag": {"id_column": "ID", "claims_missing": None, "class_counts": "Diagnosis",
                     "range_spread": None},
        "wine": {"class_counts": "class", "claims_missing": None, "few_rows": None,
                 "range_spread": None},
        "adult": {"coded_blank": None, "capital_cap": "capital-gain",
                  "zero_is_real": "capital-.*", "class_counts": "income",
                  "duplicate_rows": None, "race_counts": "race", "sex_counts": "sex"},
        "uci_bank": {"coded_unknown": None, "leak_after_call": "duration",
                     "duplicate_rows": None, "keep_after_call": "duration",
                     "class_counts": "y", "rare_level": "default", "no_contact_code": "pdays",
                     "date_order": None},
        "german": {"claims_missing": None, "range_spread": None, "few_rows": None,
                   "class_counts": "class"},
        "wine_quality": {"duplicate_rows": None, "claims_missing": None,
                         "grade_counts": "quality", "range_spread": None,
                         "colour_counts": "wine_type"},
        "points_a": {"claims_missing": None, "class_counts": "y"},
        "points_b": {"claims_missing": None, "class_counts": "y"},
        "points_c": {"claims_missing": None, "uneven_noise": None},
        "mushroom": {"coded_blank": None, "constant_column": "veil-type"},
        "transfusion": {"class_counts": "Class", "claims_missing": None, "duplicate_rows": None},
        "concrete": {"zero_is_real": r".*(slag|fly ?ash|superplasticizer).*",
                     "mix_groups": None, "duplicate_rows": None, "age_values": r"age\b.*"},
        "energy": {"claims_missing": None, "height_values": "X5", "glazing_values": "X7",
                   "orientation_values": "X6", "linear_dependence": None,
                   "two_outcomes": "Y[12]", "shape_groups": None},
        "auto_mpg": {"few_rows": None, "coded_blank": None},
        "yacht": {"hull_groups": None, "claims_missing": None, "few_rows": None},
        "airfoil": {"claims_missing": None, "range_spread": None, "setting_groups": None},
        "diamonds": {"duplicate_rows": None, "impossible_zero": "[xyz]"},
        "creditcard": {"class_counts": "Class", "duplicate_rows": None, "claims_missing": None},
    }  # fmt: skip
    # the items of the topics written by rule (``topics.RULE``): the column is the one the item
    # names, unless the finding names it; an item read, not counted, takes no number
    read: set[tuple[str, str]] = set()
    for topic in tables.topics():
        if not topic.get("rule"):
            continue
        for item in topic["items"]:
            columns = item.get("columns") or []
            column = None
            if columns and "@column" not in shapes[item["id"]][1]:
                column = "(?:" + "|".join(map(re.escape, columns)) + ")"
            found.setdefault(topic["table"], {}).setdefault(item["id"], column)
            if not item["truth"]:
                read.add((topic["table"], item["id"]))
    return tuple(
        Rule(
            public_dataset(table),
            item,
            shapes[item][0],
            column=column,
            when={"value": 999} if item == "no_contact_code" else {},
            take={} if (table, item) in read else shapes[item][1],
        )
        for table, items in found.items()
        for item, column in items.items()
    )


def public_dataset(table: str) -> str:
    """The dataset id of a public table's topic items, apart from the 31-item key's names."""
    return f"public:{table}"


PUBLIC_RULES = _public()
ALL_RULES = (*RULES, *PUBLIC_RULES)


def mapping_hash(rules: Sequence[Rule] = ALL_RULES) -> str:
    return digest(
        [[asdict(r) for r in rules], PLANTED_SHAPES, VOCABULARY, NOT_FINDINGS, DATASET_OF]
    )


def dataset_of(files: Sequence[str]) -> str | None:
    """The dataset of the 31-item key whose files these are."""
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


def _value_at(path: tuple[str, ...], finding: dict[str, Any]) -> Any:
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
        value = _value_at(path, finding)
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
    dataset: str | None,
    rules: Sequence[Rule] = ALL_RULES,
) -> list[dict[str, Any]]:
    """The findings of the report for one dataset, in item ids where a rule of it takes them."""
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
