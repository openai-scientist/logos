"""Pinned Stack Overflow Developer Survey files and the facts measured on them.

The files are downloaded on demand into a directory outside the repository and checked
against a SHA-256 hash, so every acceptance run compares against the same bytes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, NamedTuple

import httpx
import pandas as pd

_BASE = "https://github.com/StackExchange/Survey/raw/refs/heads/main/packages/archive"
_REMOTE_VALUES = ("Remote", "In-person")


class Source(NamedTuple):
    url: str
    sha256: str
    rows: int


SOURCES: dict[str, Source] = {
    "2025": Source(
        f"{_BASE}/2025/results.csv",
        "2d1f65308877282edfb4470520eabbc08cb499118432a3dcec6a66c086aa2baa",
        49191,
    ),
    "2026": Source(
        f"{_BASE}/2026/survey_results_public.csv",
        "ad520b4d5d71f240141e63f0d6f81a3b1898cbdc69efe9ea985496533b15fc2c",
        30903,
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(dest: Path, year: str) -> Path:
    """Return the pinned file for `year` in `dest`, downloading it when missing."""
    source = SOURCES[year]
    path = dest / f"so{year}.csv"
    if not path.exists():
        dest.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with httpx.stream("GET", source.url, follow_redirects=True, timeout=120) as response:
            response.raise_for_status()
            with part.open("wb") as handle:
                for chunk in response.iter_bytes():
                    handle.write(chunk)
        part.replace(path)
    actual = _sha256(path)
    if actual != source.sha256:
        raise ValueError(f"so{year}.csv hash mismatch: expected {source.sha256}, got {actual}")
    return path


def facts(df: pd.DataFrame) -> dict[str, int]:
    """Counts the acceptance scenarios compare against (2025 column names)."""
    pro = df[
        (df["MainBranch"] == "I am a developer by profession") & (df["Employment"] == "Employed")
    ]
    located = pro[pro["RemoteWork"].isin(_REMOTE_VALUES)]
    h1 = located[located["JobSat"].notna()]
    pay = df["ConvertedCompYearly"]
    h2 = located[located["ConvertedCompYearly"].between(1000, 1_000_000)]
    per_country = df["Country"].dropna().value_counts()
    return {
        "rows": len(df),
        "pro_employed": len(pro),
        "h1_rows": len(h1),
        "h1_remote": int((h1["RemoteWork"] == "Remote").sum()),
        "h1_in_person": int((h1["RemoteWork"] == "In-person").sum()),
        "h2_rows": len(h2),
        "workexp_gt_yearscode": int((df["WorkExp"] > df["YearsCode"]).sum()),
        "pay_under_1000": int((pay < 1000).sum()),
        "pay_over_1m": int((pay > 1_000_000).sum()),
        "countries": len(per_country),
        "countries_under_10": int((per_country < 10).sum()),
    }


# -- the DatasetSnapshot fixture the hypothesis stage is accepted on -----------------------------

QUESTION = (
    "How do work setting and yearly pay relate to job satisfaction among employed professional "
    "developers?"
)
_LICENCE = "ODbL-1.0"
_TIME_AXIS = "cross-sectional: one answer per respondent, survey of 2025"
#: Column -> (meaning, type, unit, role). Meanings follow the survey questionnaire.
_DICTIONARY: dict[str, tuple[str, str, str, str]] = {
    "ResponseId": ("respondent number within the 2025 file", "integer", "", "key"),
    "MainBranch": (
        "how the respondent describes their relation to coding",
        "category",
        "",
        "filter",
    ),
    "Employment": ("employment status", "category", "", "filter"),
    "RemoteWork": ("current work setting: remote, hybrid or in-person", "category", "", "exposure"),
    "JobSat": ("satisfaction with the current job", "ordinal", "0-10 scale", "outcome"),
    "ConvertedCompYearly": (
        "yearly pay converted to US dollars",
        "number",
        "USD per year",
        "exposure",
    ),
    "YearsCode": ("years since the respondent learned to code", "number", "years", "covariate"),
    "WorkExp": ("years of professional work experience", "number", "years", "covariate"),
    "OrgSize": ("number of employees of the organisation", "category", "", "covariate"),
    "EdLevel": ("highest level of formal education", "category", "", "covariate"),
    "Age": ("age band", "category", "", "covariate"),
    "DevType": ("main developer role", "category", "", "covariate"),
    "ICorPM": ("individual contributor or people manager", "category", "", "covariate"),
    "Country": ("country of residence", "category", "", "covariate"),
}
#: Requirement of the question -> (columns, coverage).
_REQUIREMENTS: list[tuple[str, list[str], str]] = [
    ("population: employed professional developers", ["MainBranch", "Employment"], "derived"),
    ("work setting", ["RemoteWork"], "exact"),
    ("job satisfaction", ["JobSat"], "exact"),
    ("yearly pay", ["ConvertedCompYearly"], "exact"),
    ("professional experience", ["WorkExp"], "exact"),
    ("organisation size", ["OrgSize"], "exact"),
    ("seniority", ["ICorPM", "DevType"], "proxy"),
    ("working hours", [], "gap"),
    ("commute time", [], "gap"),
]


def _completeness(df: pd.DataFrame, column: str) -> float:
    return round(float(df[column].notna().mean()), 4)


def snapshot(df: pd.DataFrame) -> dict[str, Any]:
    """The 2025 file as a DatasetSnapshot for the hypothesis stage: aggregates only, no row."""
    f = facts(df)
    columns = list(_DICTIONARY)
    profile = {
        "rows": f["rows"],
        "columns": {
            c: {"completeness": _completeness(df, c), "distinct": int(df[c].nunique())}
            for c in columns
        },
        "quality": {
            "completeness": "RemoteWork is missing by design for respondents not employed",
            "validity": (
                f"ConvertedCompYearly has {f['pay_under_1000']} values under 1,000 and "
                f"{f['pay_over_1m']} over 1,000,000"
            ),
            "consistency": f"{f['workexp_gt_yearscode']} rows have WorkExp greater than YearsCode",
            "uniqueness": "ResponseId is unique within the file and not a key across years",
            "timeliness": "fielded in 2025; one wave",
        },
        "disclosure": {"countries": f["countries"], "countries_under_10": f["countries_under_10"]},
    }
    population = f["h1_rows"]
    question_map = [
        {
            "question": QUESTION,
            "population_rows": population,
            "limits": ["self-reported answers", "one cross-section", "self-selected sample"],
            "requirements": [
                {"requirement": need, "columns": cols, "coverage": coverage}
                for need, cols, coverage in _REQUIREMENTS
            ],
        }
    ]
    return {
        "id": "so2025-snapshot",
        "version": 1,
        "sources": [
            {
                "id": f"so{year}",
                "url": src.url,
                "sha256": src.sha256,
                "rows": src.rows,
                "licence": _LICENCE,
                "location": "platform",
            }
            for year, src in SOURCES.items()
        ],
        "source_roles": {"so2025": "primary", "so2026": "validation"},
        "table_model": {
            "tables": [
                {"name": "so2025", "unit": "respondent", "key": "ResponseId", "rows": f["rows"]}
            ],
            "joins": [],
        },
        "profile": profile,
        "dictionary": [
            {
                "column": c,
                "meaning": meaning,
                "type": kind,
                "unit": unit,
                "role": role,
                "time_axis": _TIME_AXIS,
                "source_mark": "survey questionnaire",
            }
            for c, (meaning, kind, unit, role) in _DICTIONARY.items()
        ],
        "cleaning_recipe": {"steps": []},
        "question_map": question_map,
        "split": {"kind": "none"},  # the dataset stage decides the split; none is needed here
        "fitness": "fit_with_limits",
        "data_checks": [],
    }
