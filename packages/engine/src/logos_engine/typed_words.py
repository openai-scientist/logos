"""The words a researcher types in a line that code reads, in English and Vietnamese, in one table.

Every stage that reads a typed line (``margin H1: 0.3``, ``G3: after``, ``split: keep``) reads it
through this table, so the words the researcher is shown and the words code accepts are the same
list in each language. A word matches without its accents and without regard to case.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping

__all__ = [
    "ASSIGNMENT_VALUES",
    "ECHO_APPLIED",
    "ECHO_HEAD",
    "ECHO_NOT_READ",
    "ECHO_TIME_APPLIED",
    "ECHO_TIME_NOT_READ",
    "NOT_A_LOCK_LINE",
    "NOT_A_TIME_COLUMN",
    "NOT_A_TIME_LINE",
    "NOT_A_TIME_WORD",
    "INTENTS",
    "intent_of",
    "prior_look_of",
    "KEYS",
    "NO_MARGIN_WORDS",
    "PRIOR_LOOK_VALUES",
    "SHOWN_KEYS",
    "SPLIT_VALUES",
    "TIMES",
    "canonical",
    "canonical_line",
    "plain",
]


def plain(text: str) -> str:
    """``text`` without accents (``đ`` is ``d``), in lower case."""
    text = text.replace("đ", "d").replace("Đ", "D")
    stripped = unicodedata.normalize("NFD", text)
    return "".join(c for c in stripped if not unicodedata.combining(c)).casefold()


#: The key of a line, to the words that name it (plain).
KEYS: Mapping[str, tuple[str, ...]] = {
    "margin": ("margin", "nguong"),
    "forecast": ("forecast", "du doan"),
    "split": ("split", "chia"),
    "assignment": ("assignment", "gan"),
    "prior_look": ("prior_look", "prior look", "da xem du lieu ket qua"),
    "floor": ("floor", "cot san"),
}
#: The key of a typed line as the researcher is shown it in Vietnamese (accents kept), for the
#: rewrite that must leave such a line as it is.
SHOWN_KEYS = ("đã xem dữ liệu kết quả", "cột sàn")
#: What a ``prior_look`` line may say: whether the researcher looked at the outcome data.
PRIOR_LOOK_VALUES: Mapping[str, tuple[str, ...]] = {
    "yes": ("yes", "co"),
    "no": ("no", "chua"),
    "unknown": ("unknown", "khong ro", "chua khai bao"),
}
#: What a ``split`` line may say.
SPLIT_VALUES: Mapping[str, tuple[str, ...]] = {
    "every row": ("every row", "moi dong", "tat ca cac dong"),
    "keep": ("keep", "giu"),
}
#: What an ``assignment`` line may say.
ASSIGNMENT_VALUES: Mapping[str, tuple[str, ...]] = {
    "by_measured": ("by_measured", "by measured", "theo do"),
}
#: The words that state no margin: the result then reads a direction only.
NO_MARGIN_WORDS = (
    "not set",
    "none",
    "unknown",
    "direction only",
    "direction_only",
    "khong co",
    "chua dat",
    "chua ro",
    "chi huong",
)
#: The line the lock reply is echoed with, for each typed line: read and applied, or not read.
ECHO_HEAD = 'You wrote "'
ECHO_APPLIED = " in the lock reply: applied."
ECHO_NOT_READ = " in the lock reply: not read, "
NOT_A_LOCK_LINE = "it is not a lock line; answer it at the timing question"
#: The line the timing answer is echoed with, for each typed line: applied as a time, or not read.
ECHO_TIME_APPLIED = " in the timing answer: applied as "
ECHO_TIME_NOT_READ = " in the timing answer: not read, "
NOT_A_TIME_LINE = 'it is not a "column: time" line'
NOT_A_TIME_COLUMN = "it names no column of the timeline"
NOT_A_TIME_WORD = "it names no time (before, concurrent, after or unknown)"
#: When a column was recorded against the exposure, and the words that say it.
TIMES: Mapping[str, tuple[str, ...]] = {
    "before": ("before", "truoc"),
    "concurrent": ("concurrent", "dong thoi"),
    "after": ("after", "sau"),
    "unknown": ("unknown", "chua ro"),
}


#: What a researcher says the analysis is for, and the phrases that say it (plain).
INTENTS: Mapping[str, tuple[str, ...]] = {
    "confirmatory": (
        "confirmatory",
        "phan tich xac nhan",
        "nghien cuu xac nhan",
        "phan tich kiem dinh",
    ),
    "exploratory": (
        "exploratory",
        "phan tich kham pha",
        "nghien cuu kham pha",
    ),
    "descriptive": (
        "descriptive",
        "phan tich mo ta",
        "nghien cuu mo ta",
    ),
}
#: Words that turn a phrase around ("this is not an exploratory analysis"): a unit that holds one
#: states no intent, since code cannot tell what it affirms.
_NEGATIONS = ("not", "no", "isnt", "khong", "chua", "chang", "dau phai")
#: How many words a key may take, longest first, so a long key is not read as its first words.
_SIZES = sorted({len(name.split()) for names in KEYS.values() for name in names}, reverse=True)


def _squeeze(word: str) -> str:
    return " ".join(plain(word).split())


def intent_of(text: str) -> str | None:
    """The intent the researcher's ``text`` states, by code: one of ``INTENTS``, or None when it
    states none, states two, or turns the phrase around. Each line and sentence is read alone."""
    found: set[str] = set()
    for unit in re.split(r"[\n.;!?]+", text):
        said = f" {_squeeze(unit)} "
        if any(f" {n} " in said for n in _NEGATIONS):
            continue
        found |= {k for k, names in INTENTS.items() if any(f" {n} " in said for n in names)}
    return next(iter(found)) if len(found) == 1 else None


#: Phrases (plain) that say the researcher has looked at the data: ``da xem du lieu``, or a looking
#: verb with a first-person subject. Each is read in one sentence, with the negation check below.
_LOOKED = re.compile(
    r"\bda (?:xem|nhin|chay thu)\b.{0,30}\b(?:du lieu|bang|ket qua|outcome)\b"
    r"|\b(?:em|toi|minh|con) da (?:xem|nhin)\b"
)
#: "I have not looked at all of it" still says some looking: read as looked, the cautious side.
_LOOKED_PART = re.compile(r"\bchua (?:xem|nhin) het\b")
_NOT_LOOKED = re.compile(r"\b(?:chua|khong|chang)(?: (?:tung|he))? (?:xem|nhin)\b")


def prior_look_of(text: str) -> str | None:
    """``yes`` when the researcher's ``text`` says they looked at the data, by code; None when it
    says nothing of it or says they did not look. A part of the data seen counts as looked. Each
    sentence is read alone; a summary of the data (``mo ta``) is no look at the outcome."""
    for unit in re.split(r"[\n.;!?]+", text):
        said = f" {_squeeze(unit)} "
        if "mo ta" in said:
            continue
        if _LOOKED_PART.search(said):
            return "yes"
        if _NOT_LOOKED.search(said):
            continue
        if _LOOKED.search(said):
            return "yes"
    return None


def canonical(table: Mapping[str, tuple[str, ...]], word: str) -> str | None:
    """The key of ``table`` that ``word`` names, or None."""
    said = _squeeze(word)
    for key, names in table.items():
        if said in names:
            return key
    return None


def canonical_line(line: str) -> str:
    """``line`` with the key and the value of a typed ``key[ H1]: value`` line in English, as the
    readers of such lines expect them; any other line is returned as it is."""
    head, colon, rest = line.partition(":")
    words = head.split()
    if not colon:
        return line
    for size in _SIZES:
        key = canonical(KEYS, " ".join(words[:size]))
        if key is not None and len(words) - size <= 1:
            ids = words[size:]
            break
    else:
        return line
    value = rest.strip()
    if key == "margin" and _squeeze(value) in NO_MARGIN_WORDS:
        value = "not set"
    elif key == "split" and (found := canonical(SPLIT_VALUES, value)) is not None:
        value = found
    elif key == "assignment" and (found := canonical(ASSIGNMENT_VALUES, value)) is not None:
        value = found
    elif key == "prior_look" and (found := canonical(PRIOR_LOOK_VALUES, value)) is not None:
        value = found
    return f"{' '.join([key, *ids])}: {value}"
