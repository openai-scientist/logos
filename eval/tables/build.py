"""The 45 tables of the bench: pick the public tables, split development from held-out, and write
the spec sheet and the sources.

    python eval/tables/build.py candidates   # snapshot OpenML metadata to candidates.json
    python eval/tables/build.py pages        # snapshot the UCI pages to uci_pages.json
    python eval/tables/build.py              # build every table, write spec, split and sources

``candidates.json`` is the frozen input of the pick: the rule below runs on it, offline, so a
rerun gives the same 16 tables. The rule only reads OpenML's metadata (size, columns, classes,
missing values, licence, date), never the rows, and was written before it was applied.

The input audit (plans/benchmark/history/input-audit.md, 2026-12-21) then failed some tables.
REMOVED and LEFT_45 say which and why, with the evidence; the UCI tables of ``tables.UCI_NEW``
(the audit's section 7, then tables of clear licence that pass every check) take their place.
Every table is built again from the files kept in ``.cache/bench/raw``: a second run downloads
nothing and writes the same bytes."""

from __future__ import annotations

import csv
import hashlib
import inspect
import io
import json
import random
import re
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from logos_eval import tables

HERE = Path(__file__).resolve().parent
CANDIDATES = HERE / "candidates.json"
SPEC = HERE / "spec.json"
SPLIT = HERE / "split.json"
SOURCES = HERE / "sources.json"

API = "https://www.openml.org/api/v1/json/{}"
SUITES = {"OpenML-CC18": 99, "OpenML-CTR23": 353, "AutoML-Regression": 269}


def get(path: str) -> Any:
    request = urllib.request.Request(API.format(path), headers={"User-Agent": tables.AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def snapshot() -> None:
    """Every dataset of the two suites with the metadata the rule reads."""
    found: dict[int, dict[str, Any]] = {}
    for suite, number in SUITES.items():
        for did in get(f"study/{number}")["study"]["data"]["data_id"]:
            found.setdefault(int(did), {"suite": suite})
    ids = sorted(found)
    for start in range(0, len(ids), 50):
        chunk = ",".join(map(str, ids[start : start + 50]))
        for row in get(f"data/list/data_id/{chunk}")["data"]["dataset"]:
            q = {x["name"]: float(x["value"]) for x in row.get("quality", []) if x["value"]}
            found[int(row["did"])]["qualities"] = q
    for did in ids:
        d = get(f"data/{did}")["data_set_description"]
        found[did].update(
            id=did,
            name=d["name"],
            version=int(d["version"]),
            licence=d.get("licence"),
            upload_date=d.get("upload_date"),
            format=d.get("format"),
            target=d.get("default_target_attribute"),
            url=d.get("url"),
            original_data_url=d.get("original_data_url"),
        )
    rows = [found[d] for d in ids]
    CANDIDATES.write_text(
        json.dumps(rows, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"{len(rows)} candidates -> {CANDIDATES}")


# --- the pick -------------------------------------------------------------------------------
# Rule, fixed before it was applied to candidates.json:
#  1. Eligible: a dataset of OpenML-CC18, OpenML-CTR23 or the AutoML regression suite that
#     a. is not a table of the bench, nor a near-duplicate of one (EXCLUDED);
#     b. has a licence OpenML states (anything but empty or "NA"): every licence stated in the
#        suites allows research use;
#     c. is a dense ARFF file of 300 rows or more and at most 15 million cells (rows x columns),
#        so the bench can hold it in memory;
#     d. belongs to one of the five domains of the spec (DOMAIN; the rest is "other").
#  2. Pick 16, one at a time. Each candidate has six facets: domain, rows band, columns band,
#     outcome type, missingness and column types. Its score is the sum, over the facets, of
#     1 / (1 + number already picked with the same value), so a value not yet covered counts
#     most. Take the highest score; ties go to the later OpenML upload, then the lower id. A
#     domain holds at most 4 tables, and of a group of near-duplicates (SAME) only one is taken.
SIZE = 15_000_000
TAKE = 16
DOMAIN_CAP = 4

#: the bench's tables on OpenML, and near-duplicates of them
EXCLUDED = {
    28: "optical_digits",
    32: "pen_digits",
    151: "electricity",
    182: "satimage",
    1461: "uci_bank",
    1464: "transfusion",
    1510: "bcw_diag",
    15: "bcw_diag (the original Wisconsin study)",
    1590: "adult",
    31: "german",
    287: "wine_quality",
    44971: "wine_quality (white)",
    44972: "wine_quality (red)",
    42726: "abalone",
    44956: "abalone",
    44957: "airfoil",
    44959: "concrete",
    44960: "energy",
    44977: "california",
    42225: "diamonds",
    44979: "diamonds",
    # handwritten digits, as optical_digits and pen_digits
    12: "digits",
    14: "digits",
    16: "digits",
    18: "digits",
    22: "digits",
    40979: "digits",
    1501: "digits",
    554: "digits",
    # scikit-learn withdrew it for a variable built on race
    531: "boston (withdrawn)",
}
#: one of a group of near-duplicates at most
SAME = {
    46: "splice",
    40670: "splice",
    44989: "king_county",
    42731: "king_county",
    44990: "brazil",
    42688: "brazil",
    44987: "socmob",
    541: "socmob",
    45402: "space_ga",
    507: "space_ga",
}
#: the domain of each candidate in the spec's five domains; any other is "other"
DOMAIN = {
    **dict.fromkeys([23, 37, 38, 469, 1480], "health"),
    **dict.fromkeys(
        [
            29,
            574,
            23381,
            23517,
            40701,
            41540,
            42563,
            42571,
            42572,
            42688,
            42731,
            44983,
            44989,
            44990,
            44994,
        ],
        "finance",
    ),
    **dict.fromkeys(
        [
            201,
            216,
            1049,
            1050,
            1053,
            1063,
            1067,
            1068,
            1462,
            1475,
            1478,
            1497,
            4534,
            6332,
            40982,
            40983,
            41980,
            42570,
            43071,
            44958,
            44964,
            44969,
            44973,
            44974,
            44975,
            44976,
            44978,
            44980,
            44981,
            44992,
        ],
        "engineering",
    ),
    **dict.fromkeys(
        [
            507,
            541,
            4549,
            41021,
            42724,
            42729,
            42730,
            44965,
            44967,
            44984,
            44987,
            44993,
            45012,
            45402,
        ],
        "social",
    ),
    **dict.fromkeys([46, 188, 416, 422, 1494, 4134, 40670, 40966, 44963, 44970], "biology"),
}


def band(value: float, edges: list[int], names: list[str]) -> str:
    return next((n for e, n in zip(edges, names, strict=False) if value < e), names[-1])


def facets(c: dict[str, Any]) -> dict[str, str]:
    q = c["qualities"]
    rows, columns = q["NumberOfInstances"], q["NumberOfFeatures"]
    symbolic = q.get("NumberOfSymbolicFeatures", 0)
    classes = int(q.get("NumberOfClasses", 0))
    if classes == 0:
        outcome = "continuous"
    elif classes > 2:
        outcome = "multiclass"
        symbolic -= 1  # the outcome
    else:
        minority = q["MinorityClassSize"] / rows
        outcome = "imbalanced" if minority < 0.15 else "binary"
        symbolic -= 1
    gaps = q.get("NumberOfInstancesWithMissingValues", 0) / rows
    return {
        "domain": DOMAIN.get(c["id"], "other"),
        "rows": band(rows, [1000, 10_000, 100_000], ["<1k", "1k-10k", "10k-100k", ">=100k"]),
        "columns": band(columns, [10, 30, 100], ["<10", "10-29", "30-99", ">=100"]),
        "outcome": outcome,
        "missing": "heavy" if gaps >= 0.05 else "light",
        "types": "mixed" if symbolic > 0 else "numeric",
    }


def eligible(c: dict[str, Any]) -> bool:
    q = c.get("qualities", {})
    rows, columns = q.get("NumberOfInstances", 0), q.get("NumberOfFeatures", 0)
    return (
        c["id"] not in EXCLUDED
        and (c["licence"] or "NA").strip() not in ("", "NA")
        and (c["format"] or "").lower() == "arff"
        and rows >= 300
        and rows * columns <= SIZE
        and DOMAIN.get(c["id"], "other") != "other"
    )


def key(c: dict[str, Any], taken: set[str]) -> str:
    """The table name: the OpenML name in snake case, kept apart from the bench's names."""
    name = "".join(ch if ch.isalnum() else "_" for ch in c["name"].lower()).strip("_")
    name = "_".join(p for p in name.split("_") if p)
    return f"{name}_openml" if name in taken else name


def pick(candidates: list[dict[str, Any]], taken: set[str]) -> list[dict[str, Any]]:
    pool = [c for c in candidates if eligible(c)]
    seen: dict[str, dict[str, int]] = {}
    chosen: list[dict[str, Any]] = []
    groups: set[str] = set()
    while len(chosen) < TAKE:

        def score(c: dict[str, Any]) -> float:
            return sum(1 / (1 + seen.get(f, {}).get(v, 0)) for f, v in facets(c).items())

        def allowed(c: dict[str, Any]) -> bool:
            domain = facets(c)["domain"]
            return (
                seen.get("domain", {}).get(domain, 0) < DOMAIN_CAP
                and SAME.get(c["id"]) not in groups
            )

        left = [c for c in pool if allowed(c) and c not in chosen]
        best = min(left, key=lambda c: (-score(c), _negdate(c["upload_date"]), c["id"]))
        chosen.append(best)
        if best["id"] in SAME:
            groups.add(SAME[best["id"]])
        for f, v in facets(best).items():
            seen.setdefault(f, {})[v] = seen.setdefault(f, {}).get(v, 0) + 1
    names: set[str] = set(taken)
    for c in chosen:
        c["table"] = key(c, names)
        names.add(c["table"])
    return chosen


def _negdate(date: str) -> str:
    """Sorts later dates first."""
    return "".join(chr(0x10FFFF - ord(ch)) for ch in date)


# --- what the input audit took out ---------------------------------------------------------
#: picked by the rule above, then failed by the input audit (section 4); not in the bench
REMOVED = {
    "numerai28_6": "encrypted columns with no meaning, documentation names columns the table "
    "does not have, licence of the source unknown",
    "black_friday": "34-character documentation, a software licence (GPL-1), and the customer "
    "and product ids removed, which hides that one customer buys many times",
    "diabetes_openml": "Pima Indians diabetes: UCI withdrew it, the right to use these patient "
    "records is not stated, and zeros stand for missing values without a note",
    # the second audit (2026-12-21): a licence no source states, or columns no document names
    "space_ga": "licence unclear: OpenML 45402 only says 'Public'; StatLib "
    "http://lib.stat.cmu.edu/datasets/ is a bare file list with no terms, and the space_ga file "
    "itself gives only the paper (Pace and Barry 1997) and a contact; replaced by "
    "real_estate_valuation",
    "eucalyptus": "licence unclear: OpenML 188 only says 'Public'; the WEKA agricultural datasets "
    "page http://www.cs.waikato.ac.nz/ml/weka/datasets.html states no licence, and the mldata "
    "mirror lists the licence as unknown; replaced by dry_bean",
    "har": "OpenML 1478 names its 561 columns V1..V561 and its description names none of them; "
    "the UCI archive's features.txt repeats names (the bandsEnergy features), so no document "
    "gives each column one name; replaced by obesity_levels",
    "dna": "OpenML 40670 names its 180 indicator columns A0..A179 and no document says which "
    "position and base each one stands for; replaced by splice_junction, the UCI file it was "
    "made from, whose page names every column",
}
#: tables of the topics that left the 45 (eval/topics.json still names them, so they stay
#: loadable): the imbalanced-learn tables on Zenodo have columns f0..fN and one shared README;
#: three tables whose licence no source states (searched again on 2026-12-21)
LEFT_45 = {
    **{name: "no column names and no description of the columns" for name in tables.IMBLEARN},
    "california": "licence unclear: the StatLib index http://lib.stat.cmu.edu/datasets/ is a "
    "bare file list (houses.zip, no terms); the cadata.txt header in houses.zip gives only the "
    "paper and a contact; Torgo's page https://www.dcc.fc.up.pt/~ltorgo/Regression/"
    "cal_housing.html says 'obtained from the StatLib repository'; scikit-learn's description "
    "gives none; OpenML 44977 only says 'Public'; replaced by student_performance",
    "diabetes": "licence unclear: https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html "
    "(Efron et al. 2004) states no licence; the R lars package and scikit-learn ship the file "
    "under their own code licences (GPL, BSD-3-Clause), which cover the code, not the patient "
    "records; replaced by parkinsons_telemonitoring",
    "electricity": "licence unclear: OpenML 151 only says 'Public'; Harries' source (NSW "
    "electricity market data, redistributed from a UNSW server) and Gama's page "
    "http://www.inescporto.pt/~jgama/ales/ales_5.html state no licence; replaced by "
    "occupancy_detection",
}


# --- the tables of the bench ---------------------------------------------------------------
UCI_IDS = {
    "bcw_diag": 17,
    "wine": 109,
    "adult": 2,
    "german": 144,
    "mushroom": 73,
    "auto_mpg": 9,
    "yacht": 243,
    "airfoil": 291,
    "uci_bank": 222,
    "wine_quality": 186,
    "concrete": 165,
    "energy": 242,
}
OPENML_OLD = {"electricity": 151, "transfusion": 1464, "creditcard": 1597, "diamonds": 42225}
GENERATED = ["points_a", "points_b", "points_c"]
#: what the spec sheet says of a generated table: it is no public data
SYNTHETIC = {
    "synthetic": True,
    "synthetic_note": "a synthetic table generated in this repository by "
    "logos_eval.tables.points with a fixed seed (scikit-learn make_classification, or a "
    "formula with noise for points_c); it is not public data and has no source outside the "
    "repository",
}
#: the tables of the topics that stay among the 45
OLD = sorted(
    n for n in [*UCI_IDS, *OPENML_OLD, *GENERATED, "diabetes", "california"] if n not in LEFT_45
)
#: the UCI page an OpenML table was copied from: its licence is the table's licence
ORIGIN_UCI = {
    "transfusion": 176,
    "dresses_sales": 289,
    "sick": 102,
    "qsar_fish_toxicity": 504,
    "phishingwebsites": 327,
    "miceprotein": 342,
    "us_crime": 183,
    "wilt": 285,
}
UNCLEAR = "unclear"
#: the licence of a table whose source is not a UCI page with its own licence, as the original
#: source states it, and where. "unclear": no licence found; no paid batch runs on the table
LICENCES: dict[str, tuple[str, str]] = {
    "appendicitis": (
        "CC BY-NC 4.0",
        "https://zenodo.org/records/7669442, version 1.01 (the UCI page sends to it)",
    ),
    "support2": (
        "free use with citation",
        "https://hbiostat.org/data: 'Permission is granted to anyone wishing to use the data "
        "sets provided here.' (the UCI page sends to the linked dataset)",
    ),
    "cdc_diabetes": (
        "CC0 1.0",
        "https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset "
        "('CC0: Public Domain'), built from the CDC's BRFSS 2015 survey (the UCI page sends to "
        "the linked dataset)",
    ),
    "creditcard": (
        "DbCL 1.0",
        "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud: Database Contents License "
        "1.0; OpenML 1597 only says 'Public'",
    ),
    "diamonds": (
        "MIT",
        "the ggplot2 R package ships the table; https://cran.r-project.org/package=ggplot2 "
        "states 'MIT + file LICENSE'; OpenML 42225 says 'public domain'",
    ),
    "fps_benchmark": (
        "CC BY",
        "the author's upload, OpenML 42737, states CC BY (Peeters, Melnikov and Hullermeier, "
        "IDA 2021); OpenML 44992 copies it",
    ),
    "nyc_taxi_green_dec_2016": (
        "no restrictions on use",
        "OpenML 42729 only says 'Public'; the TLC publishes the 2016 green trip records on NYC "
        "Open Data (https://data.cityofnewyork.us/d/hvrh-b6nb, publisher data.cityofnewyork.us), "
        "and New York City Administrative Code section 23-502(d) says such public data sets "
        "'shall be made available without any registration requirement, license requirement "
        "or restrictions on their use' (https://nycadmincode.readthedocs.io/t23/c05/), the city "
        "only asking that a copy name its source and version",
    ),
    **{
        name: ("generated in this repository", "logos_eval.tables.points, fixed seed")
        for name in GENERATED
    },
}
#: table -> its outcome column (None: the last one) and whether it is a number to predict
OUTCOME: dict[str, tuple[str | None, bool]] = {
    "bcw_diag": ("Diagnosis", False),
    "wine": ("class", False),
    "adult": ("income", False),
    "german": ("class", False),
    "mushroom": ("poisonous", False),
    "auto_mpg": ("mpg", True),
    "yacht": ("Residuary resistance per unit weight of displacement", True),
    "airfoil": ("col5", True),
    "uci_bank": ("y", False),
    "wine_quality": ("quality", False),
    "concrete": (None, True),
    "energy": ("Y1", True),
    "transfusion": ("Class", False),
    "creditcard": ("Class", False),
    "diamonds": ("price", True),
    "points_a": ("y", False),
    "points_b": ("y", False),
    "points_c": ("y", True),
    "appendicitis": ("Diagnosis", False),
    "support2": ("hospdead", False),
    "beijing_air": ("PM2.5", True),
    "student_dropout": ("Target", False),
    "thyroid_recurrence": ("Recurred", False),
    "cdc_diabetes": ("Diabetes_binary", False),
    "rt_iot2022": ("Attack_type", False),
    "tetouan_power": ("Zone 1 Power Consumption", True),
    "seoul_bike": ("Rented Bike Count", True),
    "cirrhosis": ("Status", False),
    "garment_productivity": ("actual_productivity", True),
    "student_performance": ("G3", True),
    "parkinsons_telemonitoring": ("total_UPDRS", True),
    "occupancy_detection": ("Occupancy", False),
    "dry_bean": ("Class", False),
    "real_estate_valuation": ("Y house price of unit area", True),
    "obesity_levels": ("NObeyesdad", False),
    "splice_junction": ("class", False),
}
#: the domain of every table (the audit's section 6 left it empty for the old ones)
DOMAINS = {
    **dict.fromkeys(
        ["bcw_diag", "transfusion", "sick", "appendicitis", "support2", "obesity_levels"],
        "health",
    ),
    **dict.fromkeys(
        ["thyroid_recurrence", "cdc_diabetes", "cirrhosis", "parkinsons_telemonitoring"], "health"
    ),
    **dict.fromkeys(["german", "creditcard"], "finance"),
    **dict.fromkeys(["uci_bank", "diamonds", "dresses_sales", "garment_productivity"], "business"),
    **dict.fromkeys(
        ["airfoil", "auto_mpg", "concrete", "energy", "yacht", "fps_benchmark"],
        "engineering",
    ),
    **dict.fromkeys(
        ["phishingwebsites", "rt_iot2022", "tetouan_power", "occupancy_detection"], "engineering"
    ),
    **dict.fromkeys(
        ["adult", "us_crime", "student_performance", "real_estate_valuation"], "social"
    ),
    **dict.fromkeys(["nyc_taxi_green_dec_2016", "student_dropout", "seoul_bike"], "social"),
    **dict.fromkeys(
        ["mushroom", "qsar_fish_toxicity", "miceprotein", "dry_bean", "splice_junction"],
        "biology",
    ),
    **dict.fromkeys(["wine", "wine_quality"], "food"),
    **dict.fromkeys(["wilt", "beijing_air"], "environment"),
    **dict.fromkeys(GENERATED, "generated"),
}
#: what a person must know of a table's rows beyond its columns' types: the unit that repeats,
#: the time order, id columns, columns known only after the outcome or with it, columns left out
STRUCTURE: dict[str, dict[str, Any]] = {
    "concrete": {"repeated_unit": "one mixture is tested at several ages (428 mixtures)"},
    "uci_bank": {
        "time_order": "rows run from May 2008 to November 2010 (the documentation says so)",
        "known_after_outcome": ["duration"],
        "coded_missing": "'unknown' in six text columns; pdays = 999: not contacted before",
    },
    "energy": {"known_with_outcome": ["Y2"]},
    "creditcard": {"time_order": "Time: seconds since the first transaction"},
    "miceprotein": {
        "id_columns": ["MouseID"],
        "repeated_unit": "the mouse: MouseID is the mouse number, an underscore and the "
        "measurement; 72 mice with 15 measurements each",
        "dropped": {
            "Genotype": "the outcome class is made of it (OpenML ignore_attribute)",
            "Treatment": "the outcome class is made of it (OpenML ignore_attribute)",
            "Behavior": "the outcome class is made of it (OpenML ignore_attribute)",
        },
    },
    "nyc_taxi_green_dec_2016": {
        "time_order": "pickup and dropoff day, hour and minute in December 2016",
        "dropped": {"total_amount": "it holds tip_amount, the outcome (OpenML's description)"},
    },
    "us_crime": {
        "id_columns": ["state", "county", "community"],
        "dropped": {
            "communityname": "a name, one per row (OpenML ignore_attribute)",
            "fold": "the cross-validation fold of the original study",
        },
    },
    "appendicitis": {
        "known_after_outcome": ["Management", "Severity", "Length_of_Stay"],
    },
    "support2": {
        "id_columns": ["id"],
        "known_after_outcome": ["death", "d.time", "slos", "sfdm2", "charges", "totcst", "totmcst"],
        "outcome_kind": "also a survival outcome: d.time days to death or last follow-up",
    },
    "beijing_air": {
        "time_order": "year, month, day, hour, March 2013 to February 2017",
        "repeated_unit": "station: 12 monitoring sites, one row an hour each",
        "id_columns": ["No"],
    },
    "student_dropout": {
        "known_after_outcome": [
            "Curricular units 2nd sem (credited)",
            "Curricular units 2nd sem (enrolled)",
            "Curricular units 2nd sem (evaluations)",
            "Curricular units 2nd sem (approved)",
            "Curricular units 2nd sem (grade)",
            "Curricular units 2nd sem (without evaluations)",
        ],
    },
    "thyroid_recurrence": {"known_after_outcome": ["Response"]},
    "cdc_diabetes": {"id_columns": ["ID"]},
    "rt_iot2022": {"dropped": {"": "the row number pandas wrote, no name"}},
    "tetouan_power": {
        "time_order": "DateTime, every 10 minutes in 2017",
        "known_with_outcome": ["Zone 2  Power Consumption", "Zone 3  Power Consumption"],
    },
    "seoul_bike": {
        "time_order": "Date and Hour, December 2017 to November 2018",
        "outcome_kind": "a count of bikes rented in the hour",
        "coded_missing": "Functioning Day = No: no service, the count is 0",
    },
    "cirrhosis": {
        "id_columns": ["ID"],
        "known_after_outcome": ["N_Days"],
        "outcome_kind": "survival: Status (C censored, CL transplant, D death) at N_Days",
    },
    "garment_productivity": {
        "time_order": "date, January to March 2015",
        "repeated_unit": "team: the same teams on many days",
    },
    "student_performance": {
        "outcome_kind": "G3, the final grade from 0 to 20; G1 and G2 are the first and second "
        "period grades of the same school year",
        "file": "student-por.csv only (Portuguese); student-mat.csv holds many of the same "
        "students in mathematics",
    },
    "parkinsons_telemonitoring": {
        "repeated_unit": "subject#: 42 people, about 200 recordings each over six months",
        "time_order": "test_time: days since the person was recruited",
        "known_with_outcome": ["motor_UPDRS"],
    },
    "occupancy_detection": {
        "time_order": "date, one row a minute in February 2015; the three files (datatest, "
        "datatest2, datatraining) are joined in name order, so the rows are not in time order",
        "dropped": {
            "id": "the row number each file writes first, under no header name; it "
            "starts again in each file"
        },
    },
    "real_estate_valuation": {
        "id_columns": ["No"],
        "time_order": "X1 transaction date, a year with its fraction (2012.667 to 2013.583)",
    },
    "obesity_levels": {
        "generated_rows": "77% of the rows were generated with the SMOTE filter and 23% "
        "collected from people (the UCI page)",
    },
    "splice_junction": {"id_columns": ["instancename"]},
}


def page_licence(html: str) -> str:
    for licence in ("CC BY-NC 4.0", "CC BY 4.0", "CC0"):
        if licence in html:
            return licence
    return "see the linked dataset" if "See linked dataset" in html else UNCLEAR


def uci_ids() -> list[int]:
    ids = [*UCI_IDS.values(), *ORIGIN_UCI.values(), *tables.OPENML_UCI_PAGE.values()]
    return sorted({*ids, *(t["id"] for t in tables.UCI_NEW.values())})


def snapshot_pages() -> None:
    """The UCI page of every UCI table, and of the UCI source of an OpenML copy: what the UCI
    API gives, with the licence and the donation date the page shows. Only pages not yet in the
    snapshot are fetched."""
    found: dict[str, Any] = (
        json.loads(tables.UCI_PAGES.read_text(encoding="utf-8"))
        if tables.UCI_PAGES.is_file()
        else {}
    )
    for number in uci_ids():
        if str(number) in found:  # a page snapshot is kept: the documents rest on it
            continue
        url = f"https://archive.ics.uci.edu/api/dataset?id={number}"
        request = urllib.request.Request(url, headers={"User-Agent": tables.AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.load(response)["data"]
        request = urllib.request.Request(data["repository_url"], headers=request.headers)
        with urllib.request.urlopen(request, timeout=120) as response:
            html = response.read().decode("utf-8", errors="replace")
        donated = re.search(r'DateDonated\\?":\\?"(\d{4}-\d\d-\d\d)', html)
        found[str(number)] = {
            **data,
            "licence": page_licence(html),
            "date_donated": donated[1] if donated else None,
        }
    tables.UCI_PAGES.write_text(
        json.dumps(found, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{len(found)} UCI pages -> {tables.UCI_PAGES}")


# --- the split ------------------------------------------------------------------------------
#: the spec's held-out tables among the old ones (section 3); wine_quality and airfoil move
#: back, optical_digits and pen_digits left the 45 with the imbalanced-learn tables, and
#: diabetes left it for its licence
HELD_OLD = [
    "adult",
    "german",
    "points_a",
    "points_b",
    "points_c",
    "mushroom",
    "auto_mpg",
    "creditcard",
]
SEED = 20261221
HELD = 19
SPLIT_RULE = (
    "held_out = the spec's held-out tables still in the bench + "
    "random.Random(seed).sample(sorted(new), 19 - their number) over the new table names; "
    "development = every other table of the 45"
)


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def split(old: list[str], new: list[str]) -> dict[str, Any]:
    held_new = sorted(random.Random(SEED).sample(sorted(new), HELD - len(HELD_OLD)))
    held = sorted(HELD_OLD + held_new)
    body = {
        "development": sorted(n for n in old + new if n not in held),
        "held_out": held,
        "held_out_new": held_new,
        "rule": SPLIT_RULE,
        "seed": SEED,
    }
    return {**body, "sha256": hashlib.sha256(canonical(body)).hexdigest()}


# --- the spec sheet and the intake checks ---------------------------------------------------
MISSING = {"", "?", "NA", "NaN", "nan"}
#: codes that often stand for a missing or special value (the spec's intake list)
CODES = {"unknown", "999", "-999", "-1", "99", "none", "None"}


def shape(path: Path) -> tuple[int, int, float]:
    """Rows, columns and the share of cells written as missing, read one row at a time."""
    rows = gaps = 0
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        columns = len(next(reader))
        for row in reader:
            rows += 1
            gaps += sum(cell.strip() in MISSING for cell in row)
    return rows, columns, round(gaps / (rows * columns), 6)


def outcome_type(values: pd.Series, regression: bool) -> str:
    """Only the outcome column is read, and only its class shares."""
    if regression:
        return "continuous"
    counts = values[~values.str.strip().isin(MISSING)].value_counts()
    if len(counts) > 2:
        return "multiclass"
    return "imbalanced" if counts.min() / counts.sum() < 0.15 else "binary"


def documented(columns: list[str], document: str) -> float:
    """Share of the columns whose name the documentation spells (case and spacing aside)."""

    def plain(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", text.lower())

    text = plain(document)
    named = [c for c in columns if plain(c) and plain(c) in text]
    return round(len(named) / len(columns), 4)


def intake(frame: pd.DataFrame, document: str, expected_rows: int | None) -> dict[str, Any]:
    """The checks of the spec's intake that code can make on the table and its document."""
    kinds = {"number": 0, "text": 0}
    coded: dict[str, int] = {}
    unique_text: list[str] = []
    for name in frame.columns:
        cells = frame[name].str.strip()
        filled = cells[~cells.isin(MISSING)]
        numbers = pd.to_numeric(filled, errors="coerce")
        kinds["number" if numbers.notna().all() else "text"] += 1
        hits = int(filled.isin(CODES).sum())
        if hits:
            coded[name] = hits
        if len(filled) == len(frame) and filled.nunique() == len(frame) and numbers.isna().any():
            unique_text.append(name)
    return {
        "rows_on_source": expected_rows,
        "rows_match_source": expected_rows is None or expected_rows == len(frame),
        "column_types": kinds,
        "duplicate_rows": int(frame.duplicated().sum()),
        "coded_cells": coded,
        "text_columns_unique_per_row": unique_text,
        "documentation_characters": len(document),
        "columns_named_in_documentation": documented(list(frame.columns), document),
    }


def row(name: str, about: dict[str, Any], expected_rows: int | None) -> dict[str, Any]:
    table, document = tables.paths(name)
    rows, columns, missing = shape(table)
    frame = pd.read_csv(table, dtype=str, keep_default_na=False)
    text = document.read_text(encoding="utf-8")
    column, regression = OUTCOME[name]
    column = column if column is not None else list(frame.columns)[-1]
    return {
        "table": name,
        **about,
        **(SYNTHETIC if name in GENERATED else {}),
        "domain": DOMAINS[name],
        "rows": rows,
        "columns": columns,
        "outcome": column,
        "outcome_type": outcome_type(frame[column], regression),
        "missing_share": missing,
        "structure": STRUCTURE.get(name, {}),
        "intake": intake(frame, text, expected_rows),
        "sha256": tables.sha256(table.read_bytes()),
        "documentation_sha256": tables.sha256(document.read_bytes()),
    }


# --- the sources ----------------------------------------------------------------------------
#: a table built from another file than the one its UCI page counts: the rows of that file, the
#: document that says so and its words (or None: counted below), and which file it is
FILE_ROWS: dict[str, tuple[int, str | None, str | None, str]] = {
    "uci_bank": (
        41188,
        "bank-additional-names.txt",
        "5. Number of Instances: 41188 for bank-additional-full.csv",
        "bank-additional-full.csv of bank-additional.zip inside bank+marketing.zip; the page "
        "counts bank-full.csv (45211 rows), the older file without the economic columns",
    ),
    "wine_quality": (
        1599 + 4898,
        "winequality.names",
        "5. Number of Instances: red wine - 1599; white wine - 4898.",
        "winequality-red.csv and winequality-white.csv joined, red first, the colour in "
        "wine_type; the page counts the white file only (4898)",
    ),
    "adult": (
        32561,
        "adult.names",
        "48842 instances, mix of continuous and discrete    (train=32561, test=16281)",
        "adult.data only; the page counts adult.data and adult.test (48842). adult.test opens "
        "with a line that is no row ('|1x3 Cross validator') and writes the class with a full "
        "stop ('>50K.'), so joining the two would mean editing cells, and the topics' truths "
        "rest on adult.data",
    ),
    "tetouan_power": (
        52416,
        None,
        None,
        "Tetuan City power consumption.csv: 52417 lines, one header and 52416 rows, one every "
        "10 minutes from 1/1/2017 0:00 to 12/30/2017 23:50 with no gap and no repeat (364 days "
        "of 144); the page's 52417 counts the header line. 31 December is not in the file.",
    ),
}


def file_rows(name: str) -> int:
    """The rows FILE_ROWS gives, checked against the document's words or the file itself."""
    rows, document, words, _ = FILE_ROWS[name]
    if words is not None:
        text = tables.paths(name)[1].read_text(encoding="utf-8")
        if words not in text:
            raise SystemExit(f"{name}: {document} no longer says {words!r}")
        return rows
    url = tables.uci_files(name)[0]
    with zipfile.ZipFile(io.BytesIO(tables.download(url))) as packed:
        data = packed.read(tables.UCI_NEW[name]["file"])
    lines = data.rstrip(b"\r\n").split(b"\n")
    times = pd.to_datetime([line.split(b",", 1)[0].decode() for line in lines[1:]])
    steps = pd.Series(times).diff().dropna()
    if len(lines) != rows + 1 or not steps.eq(pd.Timedelta(minutes=10)).all():
        raise SystemExit(f"{name}: the file no longer holds {rows} rows 10 minutes apart")
    return rows


def raw(url: str) -> dict[str, Any]:
    """A downloaded file as the raw cache holds it."""
    known = tables.raw_index()[url]
    return {"url": url, "sha256": known["sha256"], "bytes": known["bytes"]} | {
        "downloaded": known["downloaded"]
    }


def openml(number: int) -> dict[str, Any]:
    described = json.loads(tables.download(tables.OPENML.format(number)))
    return described["data_set_description"]


def openml_rows(number: int) -> int:
    url = f"https://www.openml.org/api/v1/json/data/qualities/{number}"
    found = json.loads(tables.download(url))["data_qualities"]["quality"]
    return int(float(next(q["value"] for q in found if q["name"] == "NumberOfInstances")))


def source(name: str, pages: dict[str, Any]) -> tuple[dict[str, Any], int | None]:
    """Where the table comes from, its licence, the files it is built from, and the number of
    rows its source page gives."""
    if name in UCI_IDS or name in tables.UCI_NEW:
        number = UCI_IDS.get(name) or tables.UCI_NEW[name]["id"]
        page = pages[str(number)]
        if name in UCI_IDS:
            spot = (
                tables.UCI_SETS.get(name, (None,))[0]
                or {
                    "uci_bank": "222/bank+marketing",
                    "wine_quality": "186/wine+quality",
                    "concrete": "165/concrete+compressive+strength",
                    "energy": "242/energy+efficiency",
                }[name]
            )
            files = [tables.UCI.format(spot)]
        else:
            files = tables.uci_files(name)
        licence, evidence = LICENCES.get(name, (page["licence"], page["repository_url"]))
        out = {
            "source": "UCI Machine Learning Repository",
            "url": page["repository_url"],
            "id": f"UCI {number}",
            "doi": page.get("dataset_doi"),
            "version": f"UCI page last updated {page.get('last_updated')}",
            "published": page.get("date_donated") or str(page["year_of_dataset_creation"]),
            "files": [raw(u) for u in files],
        }
        rows = page.get("num_instances")
        if name in FILE_ROWS:
            rows = file_rows(name)
            out["rows_on_page"] = page.get("num_instances")
            out["file_used"] = FILE_ROWS[name][3]
            if FILE_ROWS[name][1]:
                out["rows_from"] = f"{FILE_ROWS[name][1]}: '{FILE_ROWS[name][2]}'"
    elif name in tables.OPENML_SETS:
        number = tables.OPENML_SETS[name]
        described = openml(number)
        origin = ORIGIN_UCI.get(name)
        if origin:
            page = pages[str(origin)]
            licence, evidence = page["licence"], f"the source, {page['repository_url']}"
            evidence += f"; OpenML {number} says '{described.get('licence')}'"
        else:
            licence, evidence = LICENCES[name]
        out = {
            "source": "OpenML",
            "url": f"https://www.openml.org/d/{number}",
            "id": f"OpenML {number}",
            "doi": pages[str(origin)].get("dataset_doi") if origin else None,
            "version": f"OpenML version {described['version']}, file {described['file_id']}, "
            f"md5 {described['md5_checksum']}",
            "published": described["upload_date"][:10],
            "files": [raw(tables.OPENML.format(number)), raw(described["url"])],
        }
        if origin:
            out["copied_from"] = f"UCI {origin}"
        if name in tables.OPENML_NAMES:
            out["columns_renamed"] = tables.OPENML_NAMES[name]["names"]
        if name in tables.OPENML_UCI_PAGE:
            out["documentation_adds"] = f"the UCI page {pages[str(origin)]['repository_url']}"
        if name in tables.OPENML_RUNS:
            out["documentation_adds"] = (
                f"the run of names written out: {tables.OPENML_RUNS[name][1]}"
            )
        if name == "nyc_taxi_green_dec_2016":
            out["documentation_adds"] = f"the text of the TLC data dictionary {tables.TLC_GREEN}"
            out["files"].append(raw(tables.TLC_GREEN))
        rows = openml_rows(number)
    else:  # generated: the code and its seed are the source
        licence, evidence = LICENCES[name]
        code = inspect.getsource(tables.points).encode()
        out = {
            "source": "generated (logos_eval.tables.points, fixed seed)",
            "url": f"{GENERATOR} (this repository)",
            "id": f"logos_eval.tables.points('{name}'), seed {SEEDS[name]}",
            "doi": None,
            "version": f"numpy {np.__version__}, scikit-learn {sklearn.__version__}",
            "published": None,
            "files": [
                {
                    "url": f"{GENERATOR}: the source of points()",
                    "sha256": tables.sha256(code),
                    "bytes": len(code),
                    "downloaded": None,
                }
            ],
        }
        rows = POINTS_ROWS[name]
    out |= {"licence": licence, "licence_evidence": evidence, "paid_batches": licence != UNCLEAR}
    return out, rows


GENERATOR = "eval/src/logos_eval/tables.py"
#: the seed and the rows ``tables.points`` gives each generated table
SEEDS = {"points_a": 61, "points_b": 62, "points_c": 60}
POINTS_ROWS = {"points_a": 1000, "points_b": 4000, "points_c": 1000}


# --- the build ------------------------------------------------------------------------------
def build() -> None:
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    pages = json.loads(tables.UCI_PAGES.read_text(encoding="utf-8"))
    chosen = pick(candidates, set(OLD) | set(LEFT_45))
    picked = {c["table"]: c["id"] for c in chosen if c["table"] not in REMOVED}
    for c in chosen:  # an OpenML table's outcome is OpenML's default target
        regression = int(c["qualities"].get("NumberOfClasses", 0)) == 0
        OUTCOME.setdefault(c["table"], (c["target"], regression))
    registered = {n: i for n, i in tables.OPENML_SETS.items() if n not in OPENML_OLD}
    if registered != picked or set(REMOVED) - {c["table"] for c in chosen}:
        raise SystemExit(f"register these in tables.OPENML_SETS: {picked}")
    new = sorted([*picked, *tables.UCI_NEW])
    tables.download_all()  # every table again, from the raw cache
    # the tables of the topics outside the 45 are frozen by eval/topics.json alone
    if wrong := {
        n: why
        for n in sorted({t["table"] for t in tables.topics()} - set(OLD + new))
        if (why := tables.problem(n))
    }:
        raise SystemExit(f"a table of the topics came out different: {wrong}")
    rows, sources = [], {}
    for name in sorted(OLD + new):
        about, expected = source(name, pages)
        sources[name] = {**about, "sha256": None, "documentation_sha256": None}
        spec = {k: about[k] for k in ("source", "id", "url", "licence", "published")}
        rows.append(row(name, spec, expected))
        sources[name]["sha256"] = rows[-1]["sha256"]
        sources[name]["documentation_sha256"] = rows[-1]["documentation_sha256"]
    built_with = {"pandas": pd.__version__, "scikit-learn": sklearn.__version__}
    built_with["python"] = sys.version.split()[0]
    removed = {**REMOVED, **LEFT_45}
    SPEC.write_text(
        json.dumps({"tables": rows}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    SPLIT.write_text(json.dumps(split(OLD, new), indent=1) + "\n", encoding="utf-8", newline="\n")
    SOURCES.write_text(
        json.dumps(
            {"built_with": built_with, "removed": removed, "tables": sources},
            indent=1,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{len(rows)} tables -> {SPEC}\nsplit -> {SPLIT}\nsources -> {SOURCES}")
    built = {r["table"]: (r["sha256"], r["documentation_sha256"]) for r in rows}
    stale = sorted(
        {t["table"] for t in tables.topics()
         if t["table"] in built and (t["sha256"], t["documentation_sha256"]) != built[t["table"]]}
    )  # fmt: skip
    if stale:
        print(f"eval/topics.json names an older file of {stale}: build the topics again")


if __name__ == "__main__":
    command = sys.argv[1:]
    if command == ["candidates"]:
        snapshot()
    elif command == ["pages"]:
        snapshot_pages()
    else:
        build()
