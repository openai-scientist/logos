"""A pair of small survey files with known flaws, made in code, for the engine flow tests.

The primary file (2025, 600 rows) holds: a 1..N ``ResponseId``; ``RemoteWork`` that is empty by
skip logic for everyone who is not employed; ``WorkExp`` above ``YearsCode`` in every seventh row;
``Pay`` under 1000 in 12 rows and over 1,000,000 in 6; ``Bonus``, with a long right tail;
``Education`` spelled with a curly apostrophe in some rows; and ``Comment``, free text with one
distinct value per row. The validation file (2026, 400 rows) renames ``RemoteWork`` to
``WorkSetting`` and spells ``Education`` with a straight apostrophe."""

from __future__ import annotations

from functools import cache

import pandas as pd

PRIMARY_ROWS = 600
VALIDATION_ROWS = 400
SETTINGS = ["Remote", "Hybrid", "In-person"]
FAULTY = {
    "work_exp_above_years_code": len(range(7, PRIMARY_ROWS + 1, 7)),
    "pay_under_1000": len(range(50, PRIMARY_ROWS + 1, 50)),
    "pay_over_1000000": len(range(100, PRIMARY_ROWS + 1, 100)),
}


def primary_frame() -> pd.DataFrame:
    rows = []
    for i in range(1, PRIMARY_ROWS + 1):
        employed = i % 5 != 0
        years = i % 25 + 1
        pay = str(30_000 + (i * 137) % 90_000)
        if i % 50 == 0:
            pay = "500"
        if i % 100 == 0:
            pay = "2000000"
        rows.append(
            {
                "ResponseId": str(i),
                "Employment": "Employed" if employed else "Not employed",
                "RemoteWork": SETTINGS[i % 3] if employed else "",
                "JobSat": "" if i % 17 == 0 else str((i * 3 + i // 7) % 10 + 1),
                "YearsCode": str(years),
                "WorkExp": str(years + 3 if i % 7 == 0 else years - 1),
                "Pay": pay,
                "Bonus": str(int(2000 * 1.015 ** (i % 400))),
                "Education": [
                    "Bachelor’s degree",
                    "Bachelor's degree",
                    "Master’s degree",
                    "Other",
                ][i % 4],
            }
        )
    return pd.DataFrame(rows)


def validation_frame() -> pd.DataFrame:
    rows = []
    for i in range(1, VALIDATION_ROWS + 1):
        years = i % 20 + 1
        rows.append(
            {
                "ResponseId": str(i),
                "WorkSetting": SETTINGS[(i + 1) % 3],
                "JobSat": str((i * 3 + i // 7) % 10 + 1),
                "YearsCode": str(years),
                "WorkExp": str(years - 1),
                "Education": ["Bachelor's degree", "Master's degree", "Other", "Doctorate"][i % 4],
            }
        )
    return pd.DataFrame(rows)


@cache
def primary_csv() -> bytes:
    return primary_frame().to_csv(index=False).encode("utf-8")


@cache
def validation_csv() -> bytes:
    return validation_frame().to_csv(index=False).encode("utf-8")
