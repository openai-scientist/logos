"""Pinned Stack Overflow Developer Survey files and the facts measured on them.

The files are downloaded on demand into a directory outside the repository and checked
against a SHA-256 hash, so every acceptance run compares against the same bytes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import NamedTuple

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
