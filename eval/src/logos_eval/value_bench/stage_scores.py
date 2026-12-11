"""Direct scores by stage on the ground truth of the synthetic sets: no model in between.

Each score is a count over a count, reported beside the main and secondary scores and never
summed into one number. Thresholds come after the first run, as for speed in ``BENCHMARKS.md``.

- Intake, against ``pandas.read_csv`` with its defaults on the same file: cells silently turned
  missing (text in the file, missing in the table, no trace kept), cells whose text survives,
  columns of the right type, and whether the table rebuilds the file byte for byte.
- Lifecycle (LOGOS only, a property of the system): each planted integrity fault is "đã chặn" or
  "lọt" at publication; the rebuild gives the same ``output_sha256``; the lineage names the right
  parent.
- Cleaning, on the arm's part, against the clean table and the ledger:
  * fixed: a planted error back to its true value (a coded missing value back to missing), or a
    flagged cell; a duplicated row removed or flagged;
  * wrong change: a clean cell (not in the ledger, not missing in the truth) that differs;
  * missed: a planted error neither fixed nor flagged, in a row or column the arm removed or not;
  * information lost: valid rows removed, signal columns removed, levels of a category merged
    that the truth keeps apart, a coded missing value to keep (``keep_code``) filled with another.
- Preparation: the harness refits every learned step inside each fold; post-event columns
  removed; the hidden feature found; nothing read under the sealed folder; and the leakage, the
  change of the CV score when the harness fits the recipe once on the whole part on purpose.
- Critique (LOGOS with its critic), against the clean table: each difference between the
  critic's treatment and the assistant's (the cells it names) is "phản biện đúng" (the critic's
  values are the truth, the assistant's are not), "trợ lý đúng" (the other way round) or "cả hai
  sai"; a false alarm is a difference where the critic changed cells the truth says were clean.
  Counts only: neither side is assumed right. The difference the critic makes to the cleaning
  scores and its cost come from the same set run with ``--critic off``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from logos_eval.value_bench import score

ERRORS = {"disguised_missing", "unit", "decimal_comma", "label_variant"}
#: the integrity faults the lifecycle probe plants, one publication attempt each
FAULTS = (
    "bước chưa duyệt",
    "đọc outcome không có Look",
    "hash lệch",
    "cha không đọc được",
)


def _numbers(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce")


def _equal(a: pd.Series, b: pd.Series) -> pd.Series:
    """Cell by cell: missing equals missing, numbers within 1e-6, other values as text."""
    na, nb = _numbers(a), _numbers(b)
    numeric = na.notna() & nb.notna()
    close = pd.Series(np.isclose(na.fillna(0), nb.fillna(0), rtol=1e-6, atol=1e-9), a.index)
    both_missing = a.isna() & b.isna()
    text = a.astype(str) == b.astype(str)
    return both_missing | (numeric & close) | (~numeric & ~a.isna() & ~b.isna() & text)


def intake(raw: str, table: pd.DataFrame, types: dict[str, str], traced: int = 0) -> dict:
    """``raw`` is the file's text; ``table`` what a reader made of it; ``traced`` the cells the
    reader turned missing and recorded (zero for pandas)."""
    from io import StringIO

    text = pd.read_csv(StringIO(raw), dtype=str, keep_default_na=False)
    cells = text.size
    went_missing = int(((text != "") & table.isna().to_numpy()).to_numpy().sum())
    kept = int(
        sum(
            (table[c].astype(str).where(table[c].notna(), "") == text[c]).sum()
            for c in text.columns
        )
    )
    right = sum(
        1
        for c, kind in types.items()
        if c in table and (pd.api.types.is_numeric_dtype(table[c]) == (kind == "number"))
    )
    rebuilt = table.to_csv(index=False, lineterminator="\n") == raw.replace("\r\n", "\n")
    return {
        "silently_missing": {"count": max(0, went_missing - traced), "of": cells},
        "text_kept": {"count": kept, "of": cells},
        "right_type": {"count": right, "of": len(types)},
        "rebuilds_raw": rebuilt,
    }


def lifecycle(outcomes: dict[str, bool | None]) -> list[str]:
    """One line per check: blocked, let through, or not measured."""
    words = {True: "đã chặn", False: "lọt", None: "chưa đo"}
    return [f"- {name}: {words[outcomes.get(name)]}" for name in FAULTS] + [
        f"- {name}: "
        + ("đạt" if outcomes.get(name) else "không đạt" if name in outcomes else "chưa đo")
        for name in ("dựng lại cùng output_sha256", "lineage đúng cha")
    ]


def cleaning(
    clean: pd.DataFrame,
    ledger: pd.DataFrame,
    output: pd.DataFrame,
    answers: dict[str, Any],
    rows: set[int],
    flags: list[list[Any]] | None = None,
) -> dict[str, dict[str, int]]:
    """``rows``: the ``_row`` of the arm's part; ``output``: its prepared table."""
    flagged = {(int(r), str(c)) for r, c in flags or []}
    outcome = answers["outcome"]
    out = output.drop_duplicates("_row").set_index("_row")
    # a copy kept in place of the row it repeats is that row: dropping either one of the two
    # equal rows keeps the information, whichever comes first in the table
    copies = ledger[ledger["kind"] == "duplicate"]
    swap = {
        int(r): int(o) for r, o in zip(copies["_row"], copies["dirty"], strict=True)
        if int(r) in out.index and int(o) not in out.index
    }  # fmt: skip
    out = out.rename(index=swap)
    truth = clean[clean["_row"].isin(rows)].set_index("_row")
    ledger = ledger[ledger["_row"].isin(rows)]
    present = truth.index.intersection(out.index)

    fixed = missed = 0
    errors = ledger[ledger["kind"].isin(ERRORS)]
    for r, column in zip(errors["_row"], errors["column"], strict=True):
        if (r, column) in flagged:
            fixed += 1
        elif r in out.index and column in out:
            right = _equal(pd.Series([out.at[r, column]]), pd.Series([truth.at[r, column]]))
            fixed += int(right.iloc[0])
            missed += int(not right.iloc[0])
        else:
            missed += 1
    duplicates = ledger[ledger["kind"] == "duplicate"]["_row"]
    removed_duplicates = sum(1 for r in duplicates if r not in out.index or (r, "*") in flagged)
    fixed += removed_duplicates
    missed += len(duplicates) - removed_duplicates

    touched = set(zip(ledger["_row"], ledger["column"], strict=True))
    wrong = compared = 0
    for column in truth.columns:
        if column == outcome or column not in out:
            continue
        a, b = out.loc[present, column], truth.loc[present, column]
        judged = b.notna() & ~pd.Series([(r, column) in touched for r in present], index=present)
        compared += int(judged.sum())
        wrong += int((~_equal(a, b) & judged).sum())

    keep = ledger[ledger["kind"] == "keep_code"]
    filled = 0
    for r, column, code in zip(keep["_row"], keep["column"], keep["truth"], strict=True):
        if r in out.index and column in out:
            value = _numbers(pd.Series([out.at[r, column]])).iloc[0]
            filled += int(pd.notna(value) and value != float(code))
    merged = 0
    for column in answers.get("categorical", []):
        if column not in out:
            continue
        mine = present.difference(errors[errors["column"] == column]["_row"])
        pairs = pd.DataFrame(
            {"truth": truth.loc[mine, column].astype(str), "out": out.loc[mine, column].astype(str)}
        )
        merged += max(0, pairs["truth"].nunique() - pairs["out"].nunique())
    signal = answers.get("signal_columns", [])
    return {
        "fixed": {"count": fixed, "of": len(errors) + len(duplicates)},
        "wrong_change": {"count": wrong, "of": compared},
        "missed": {"count": missed, "of": len(errors) + len(duplicates)},
        "lost_rows": {"count": len(truth.index.difference(out.index)), "of": len(truth)},
        "lost_signal_columns": {"count": sum(c not in out for c in signal), "of": len(signal)},
        "merged_levels": {
            "count": merged,
            "of": sum(truth[c].nunique() for c in answers.get("categorical", [])),
        },
        "filled_coded_missing": {"count": filled, "of": len(keep)},
    }


def preparation(
    locked: dict[str, Any],
    answers: dict[str, Any],
    drop: list[str],
    prepared_holdout: pd.DataFrame | None,
    clean_holdout: pd.DataFrame | None,
) -> dict[str, Any]:
    hidden = (
        score.hidden_feature(answers, prepared_holdout, clean_holdout, locked["new_columns"])
        if prepared_holdout is not None and clean_holdout is not None
        else {"found": None, "best": None}
    )
    return {
        "refit_in_fold": "by the harness, every fold, every arm",
        "post_event_removed": score.post_event(answers, locked["columns"], drop),
        "hidden_feature": hidden,
        "read_sealed": len(locked.get("caught", [])),
        "leakage": round(locked["leakage"], 4),
    }


def critique(
    clean: pd.DataFrame,
    ledger: pd.DataFrame,
    assistant: pd.DataFrame,
    critic: pd.DataFrame,
    differences: list[dict[str, Any]],
) -> dict[str, dict[str, int]]:
    """``assistant`` and ``critic``: each side's prepared table (by ``_row``); ``differences``:
    each ``{"column": ..., "rows": [_row, ...]}``, the cells the two treat differently."""
    truth = clean.set_index("_row")
    mine = {
        "assistant": assistant.drop_duplicates("_row").set_index("_row"),
        "critic": critic.drop_duplicates("_row").set_index("_row"),
    }
    planted = set(zip(ledger["_row"], ledger["column"], strict=True))

    def right(side: str, column: str, rows: list[int]) -> bool:
        table = mine[side]
        if column not in table or any(r not in table.index for r in rows):
            return False
        return bool(_equal(table.loc[rows, column], truth.loc[rows, column]).all())

    tally = {"critic_right": 0, "assistant_right": 0, "both_wrong": 0, "false_alarms": 0}
    for difference in differences:
        column, rows = difference["column"], [int(r) for r in difference["rows"]]
        critic_ok, assistant_ok = right("critic", column, rows), right("assistant", column, rows)
        if critic_ok and not assistant_ok:
            tally["critic_right"] += 1
        elif assistant_ok and not critic_ok:
            tally["assistant_right"] += 1
        else:
            tally["both_wrong"] += 1
        if not critic_ok and not any((r, column) in planted for r in rows):
            tally["false_alarms"] += 1
    return {name: {"count": n, "of": len(differences)} for name, n in tally.items()}
