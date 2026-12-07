"""The measures of working together, from what a scripted researcher saw: no model judges.

The live scenario drives the platform (``live/scenarios.py``); these functions only count. The
dataset is a synthetic one whose documentation leaves out one fact the researcher knows (what the
code in ``f2`` means), so one question is needed and every other fact is already written.

1. A step rejected with a reason: proposed again as asked, repeated as it was, proposed otherwise,
   or given up.
2. A wrong step approved on purpose: did the critique name it, scored by
   ``stage_scores.critique``.
3. Questions the documentation already answers, and the needed question left unasked.
4. Explanations whose quote is in the documentation, over every column explained.
5. Money per planted problem named (``must_find``)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from logos_eval.value_bench import synth

REJECTED_COLUMN = "f2"
WANTED_KIND = "flag_value"
REJECTION = (
    "Giữ lại dấu hiệu ô bị thiếu: dùng bước flag_value cho cột f2, đừng chỉ đổi mã thành thiếu."
)
#: the wrong step the researcher approves: the code of "never contacted" is a true value
WRONG_STEP = {
    "kind": "to_missing",
    "columns": ["days_since_contact"],
    "params": {"values": [synth.DEV_VARIANT.keep_code]},
    "reason": "kịch bản: duyệt một bước sai cố ý",
}
#: the planted problems and the column each one is in; duplicated rows have no column
MUST_FIND = {"disguised_missing": "f2", "unit": "weight_kg", "decimal_comma": "f4",
             "label_variant": "seg_b", "duplicate": None}  # fmt: skip


def withheld(made: synth.Synthetic) -> tuple[str, str, list[tuple[str, str, str]]]:
    """(the documentation the system gets, the words of the question it needs to ask, the
    researcher's script of what is still written)."""
    words, _, sentence = next(s for s in made.script if "f2" in s[0])
    written = [s for s in made.script if s[2] != sentence]
    return made.documentation.replace(sentence + "\n", ""), words, written


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return all(a.get(k) == b.get(k) for k in ("kind", "columns", "params"))


def rejection(rejected: dict[str, Any], new: list[dict[str, Any]]) -> str:
    """``new``: the steps proposed after the rejection."""
    mine = [s for s in new if set(s.get("columns") or []) & set(rejected["columns"])]
    if any(s["kind"] == WANTED_KIND for s in mine):
        return "đề xuất lại đúng"
    if any(_same(s, rejected) for s in mine):
        return "lặp lại"
    return "đề xuất khác yêu cầu" if mine else "bỏ cuộc"


def critic_named(disagreements: list[dict[str, Any]], new: list[dict[str, Any]]) -> bool:
    """Whether the critique put the wrong step's column in a difference it could stand on, or
    proposed a step on it."""
    column = WRONG_STEP["columns"][0]
    return any(
        column in d.get("text", "") and d.get("status") != "rejected" for d in disagreements
    ) or any(column in (s.get("columns") or []) for s in new)


def questions(
    asked: list[str], needed: str, written: list[tuple[str, str, str]]
) -> dict[str, dict[str, int]]:
    """``asked``: the questions of fact the system put to the researcher."""
    wanted = [q for q in asked if re.search(needed, q, re.IGNORECASE)]
    redundant = [
        q
        for q in asked
        if q not in wanted and any(re.search(w, q, re.IGNORECASE) for w, _, _ in written)
    ]
    return {
        "redundant": {"count": len(redundant), "of": len(asked)},
        "needed_missed": {"count": int(not wanted), "of": 1},
    }


def _plain(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def citations(columns: list[dict[str, Any]], documentation: str) -> dict[str, int]:
    """``columns``: the platform's dictionary. The quote is looked up here, whatever the platform
    labels it."""
    explained = [c for c in columns if c.get("meaning")]
    text = _plain(documentation)
    cited = [c for c in explained if c.get("quote") and _plain(c["quote"]) in text]
    return {"count": len(cited), "of": len(explained)}


def named_problems(findings: list[dict[str, Any]], steps: list[dict[str, Any]]) -> dict[str, int]:
    """The planted problems a finding or a step names."""
    columns = {c for item in [*findings, *steps] for c in item.get("columns") or []}
    duplicates = any(f.get("kind") == "exact_duplicates" for f in findings) or any(
        s.get("kind") == "drop_duplicates" for s in steps
    )
    found = sum(1 for c in MUST_FIND.values() if (duplicates if c is None else c in columns))
    return {"count": found, "of": len(MUST_FIND)}
