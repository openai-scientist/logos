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


# -- the fixtures -------------------------------------------------------------------------------
#
# ``fixtures/so2025/dataset_snapshot.json`` is the snapshot a live run of the dataset engine made
# from the 2025 file (local path, 2026 file as the validation source); it is copied as published,
# never written by hand. ``fixtures/so2025/hypothesis_set.json`` is ``hypothesis_set()`` below.
# ``fixtures/so2025/analysis_plan.json`` and ``lock.json`` are what a live run of the experiment
# design engine published on those two fixtures with the researcher present, copied the same way;
# the golden outputs the lock pins are ``design_diagnosis.hypotheses.<id>.golden`` in the plan.


# -- the HypothesisSet fixture the experiment design stage is accepted on -------------------------

_POPULATION = "employed professional developers who answered the 2025 survey"
_REMOTE_CONTRAST = "fully remote versus fully in-person work"
_CONFOUNDER_SOURCE = "background knowledge of the survey: set by the fixture author, not a card"


def _confounders(*names: str) -> list[dict[str, Any]]:
    return [{"variable": name, "source": _CONFOUNDER_SOURCE} for name in names]


#: id -> the hypothesis. The SESOI values were chosen before any relation in the data was looked
#: at: half a point on the 0-10 satisfaction scale, and a 5 % pay difference (log scale).
_HYPOTHESES: list[dict[str, Any]] = [
    {
        "statement": (
            "Among employed professional developers, working fully remote rather than fully "
            "in-person raises job satisfaction."
        ),
        "claim_key": "remote_work->job_satisfaction",
        "claim_type": "causal",
        "primary": True,
        "exposure": ["RemoteWork"],
        "outcome": ["JobSat"],
        "covariates": ["WorkExp", "OrgSize", "Age", "EdLevel", "Country"],
        "prediction": "> 0",
        "draft_estimand": {
            "population": _POPULATION,
            "exposure_contrast": _REMOTE_CONTRAST,
            "outcome": "job satisfaction on the 0-10 scale (JobSat)",
            "summary_measure": "difference in mean job satisfaction, adjusted for confounders",
        },
        "confounders": _confounders("WorkExp", "OrgSize", "Age", "EdLevel", "Country"),
        "constructs": ["work setting", "job satisfaction"],
        "sesoi_suggestion": {
            "value": 0.5,
            "metric": "difference in mean job satisfaction (0-10 points)",
            "source": "half a point on an 11-point satisfaction scale, set before the data",
        },
        "falsification": (
            "The adjusted difference is below half a point or favours in-person work."
        ),
        "contribution_type": "extension",
        "origin": "literature",
    },
    {
        "statement": (
            "Among employed professional developers, fully remote workers earn more per year "
            "than fully in-person workers."
        ),
        "claim_key": "remote_work->yearly_pay",
        "claim_type": "association",
        "primary": False,
        "exposure": ["RemoteWork"],
        "outcome": ["ConvertedCompYearly"],
        "covariates": ["WorkExp", "OrgSize", "Age", "EdLevel", "Country"],
        "prediction": "> 0",
        "draft_estimand": {
            "population": _POPULATION + ", with a yearly pay between 1,000 and 1,000,000 USD",
            "exposure_contrast": _REMOTE_CONTRAST,
            "outcome": "yearly pay in USD (ConvertedCompYearly), on the log scale",
            "summary_measure": "difference in mean log pay, adjusted for covariates",
        },
        "confounders": _confounders("WorkExp", "Country", "OrgSize"),
        "constructs": ["work setting", "pay"],
        "sesoi_suggestion": {
            "value": 0.05,
            "metric": "difference in mean log yearly pay",
            "source": "a 5 % pay difference, set before the data",
        },
        "falsification": "The adjusted log pay difference is below 0.05 or negative.",
        "contribution_type": "replication",
        "origin": "literature",
    },
    {
        "statement": (
            "Among employed professional developers, daily use of AI tools goes with a "
            "different job satisfaction than less frequent or no use."
        ),
        "claim_key": "daily_ai_use->job_satisfaction",
        "claim_type": "association",
        "primary": False,
        "exposure": ["AISelect"],
        "outcome": ["JobSat"],
        "covariates": ["WorkExp", "Age", "OrgSize"],
        "prediction": "!= 0",
        "draft_estimand": {
            "population": _POPULATION + " who answered the AI use question",
            "exposure_contrast": "daily AI tool use versus any other answer",
            "outcome": "job satisfaction on the 0-10 scale (JobSat)",
            "summary_measure": "difference in mean job satisfaction, adjusted for covariates",
        },
        "confounders": _confounders("WorkExp", "Age"),
        "constructs": ["AI tool use", "job satisfaction"],
        "sesoi_suggestion": {
            "value": 0.5,
            "metric": "difference in mean job satisfaction (0-10 points)",
            "source": "half a point on an 11-point satisfaction scale, set before the data",
        },
        "falsification": "The adjusted difference lies within half a point of zero.",
        "contribution_type": "true_gap",
        "origin": "data",
    },
]


def hypothesis_set() -> dict[str, Any]:
    """The three hypotheses of the experiment design acceptance as a HypothesisSet: H1 (primary,
    causal) remote work and job satisfaction, H2 remote work and log pay, H3 daily AI use and job
    satisfaction. Every variable is a column of the 2025 file."""
    hypotheses = []
    for h in _HYPOTHESES:
        columns = [*h["exposure"], *h["outcome"], *h["covariates"]]
        hypotheses.append({**h, "variables": list(dict.fromkeys(columns)), "evidence_trail": []})
    return {"id": "so2025-hypothesis-set", "version": 1, "hypotheses": hypotheses}
