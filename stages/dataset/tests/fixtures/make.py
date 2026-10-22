"""Fixture builders: small files made in code, never committed."""

import io
import zipfile
from pathlib import Path

import pandas as pd
import pyreadstat

LANGUAGES = ["Python", "SQL", "Rust", "Go", "Java", "C#", "Kotlin", "Ruby"]
REMOTE = ["Remote", "Hybrid", "In-person", "Flexible"]


def so_frame(n: int = 200) -> pd.DataFrame:
    """A Stack Overflow-like survey; every cell is text, as a CSV reader gives it."""
    rows = []
    for i in range(1, n + 1):
        years = str(i % 30 + 1)
        if i == 40:
            years = "Less than 1 year"
        if i == 80:
            years = "More than 50 years"
        if i % 20 == 0 and i not in (40, 80):
            years = "NA"
        rows.append(
            {
                "ResponseId": str(i),
                "JobSat": "NA" if i % 20 == 0 else str(i % 10 + 1),
                "YearsCode": years,
                "LanguageHaveWorkedWith": ";".join(
                    LANGUAGES[(i + k) % len(LANGUAGES)] for k in range(1 + i % 3)
                ),
                "RemoteWork": "NA" if i % 25 == 0 else REMOTE[i % 4],
                "Comment": f"free text {i} about topic {i * 7} and thing {i * 13}",
                "Email": f"user{i}@example.com",
                "Constant": "x",
            }
        )
    return pd.DataFrame(rows)


def so_csv_bytes(n: int = 200) -> bytes:
    return so_frame(n).to_csv(index=False).encode("utf-8")


def codebook_csv_bytes() -> bytes:
    """Covers half of the columns of ``so_frame``."""
    book = pd.DataFrame(
        {
            "qname": ["ResponseId", "JobSat", "YearsCode", "RemoteWork"],
            "question": [
                "Respondent number",
                "How satisfied are you",
                "Years of coding",
                "Where do you work",
            ],
            "sub": ["", "with your job", "", ""],
        }
    )
    return book.to_csv(index=False).encode("utf-8")


def so_zip_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("survey/so_survey.csv", so_csv_bytes())
        archive.writestr("survey/codebook.csv", codebook_csv_bytes())
    return buffer.getvalue()


def write_sav(path: Path) -> Path:
    n = 60
    frame = pd.DataFrame(
        {
            "age": [20.0 + i % 40 for i in range(n)],
            "sat": [float(i % 5 + 1) if i % 12 else -99.0 for i in range(n)],
            "group": [float(i % 2 + 1) for i in range(n)],
        }
    )
    pyreadstat.write_sav(
        frame,
        str(path),
        column_labels=["Age in years", "Satisfaction", "Group"],
        variable_value_labels={
            "sat": {1: "very low", 2: "low", 3: "mid", 4: "high", 5: "very high", -99: "no answer"},
            "group": {1: "control", 2: "treated"},
        },
        missing_ranges={"sat": [-99]},
        variable_measure={"age": "scale", "sat": "ordinal", "group": "nominal"},
    )
    return path


def write_xlsx(path: Path) -> Path:
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"note": ["a", "b"]}).to_excel(writer, sheet_name="Notes", index=False)
        pd.DataFrame({"x": range(1, 31), "y": ["u", "v"] * 15}).to_excel(
            writer, sheet_name="Data", index=False
        )
    return path
