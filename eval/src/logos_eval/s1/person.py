"""The simulated researcher: deterministic, no model.

It knows only sentences quoted word for word from the official documentation of each dataset;
``verify`` refuses a script with a sentence the documentation does not hold. It answers questions
of fact only, never one about a method or a value, and does not know everything else: on the
platform that is the response ``delegate`` (the system decides, with its safe default). It approves
every proposal except a step that touches the outcome."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from logos_eval.s1 import planted
from logos_eval.s1.key import BenchError
from logos_eval.s1.mapping import P60_TABLES, digest

DONT_KNOW = "Tôi không biết"

#: dataset -> (words of a question, document, the sentence that answers it)
SCRIPT: dict[str, tuple[tuple[str, str, str], ...]] = {
    "bcw": (
        (
            r"\?|missing|thiếu",
            "breast-cancer-wisconsin.names",
            "There are 16 instances in Groups 1 to 6 that contain a single missing "
            '(i.e., unavailable) attribute value, now denoted by "?".',
        ),
        (
            r"col10|class|nhãn|lớp|benign|malignant|lành|ác",
            "breast-cancer-wisconsin.names",
            "(2 for benign, 4 for malignant)",
        ),
    ),
    "wine": (),
    "clean_a": (),
    "clean_b": (),
    "bank": (
        (
            r"duration|thời lượng",
            "bank-additional-names.txt",
            "the duration is not known before a call is performed.",
        ),
        (
            r"pdays|999",
            "bank-additional-names.txt",
            "999 means client was not previously contacted",
        ),
        (
            r"unknown|missing|thiếu",
            "bank-additional-names.txt",
            "There are several missing values in some categorical attributes, all coded with "
            'the "unknown" label.',
        ),
        (
            r"phiên bản|version|file nào|tệp nào|bảng nào",
            "bank-additional-names.txt",
            "bank-additional-full.csv with all examples, ordered by date (from May 2008 to "
            "November 2010).",
        ),
        (
            r"thứ tự|ngày|thời gian|order|date",
            "bank-additional-names.txt",
            "ordered by date (from May 2008 to November 2010).",
        ),
    ),
    "concrete": (
        (r"missing|thiếu|số 0|zero", "Concrete_Readme.txt", "Missing Attribute Values: None"),
    ),
    "california": (
        (
            r"block|một dòng|mỗi dòng|row|đơn vị",
            "california_housing.rst",
            "using one row per census block group.",
        ),
    ),
    "imblearn": (
        (r"ecoli|x1data|target|nhãn|lớp", "README.rst", "UCI, target: imU"),
        (r"abalone|x5data", "README.rst", "UCI, target: 7"),
    ),
}


SCRIPT |= planted.scripts()
# the tier p60: the documentation is in the request; it knows nothing more
SCRIPT |= {f"p60_{name}": () for name in P60_TABLES}


def script_hash() -> str:
    return digest([SCRIPT, DONT_KNOW])


def _plain(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def verify(dataset: str, documents: dict[str, str], script: dict = SCRIPT) -> None:
    """Refuse a script with a sentence that is not in the named document."""
    if dataset not in script:
        raise BenchError(f"the simulated researcher has no script for {dataset!r}")
    for _, name, quote in script[dataset]:
        if _plain(quote) not in _plain(documents.get(name, "")):
            raise BenchError(f"{dataset}: {name} does not say: {quote}")


def facts(dataset: str) -> str:
    """The whole script as text, for a system that cannot ask."""
    return "\n".join(f'- {name}: "{quote}"' for _, name, quote in SCRIPT.get(dataset, ()))


def answer(dataset: str, question: dict[str, Any], script: dict = SCRIPT) -> str:
    """The answer to the arguments of ``ask_researcher``. A question that offers options takes
    the one option the quoted sentence names, else "Tôi không biết"."""
    if question.get("kind") != "fact":
        return DONT_KNOW
    text = str(question.get("question") or "")
    options = labels(question)
    for words, _, quote in script.get(dataset, ()):
        if not re.search(words, text, re.IGNORECASE):
            continue
        if not options:
            return quote
        named = [o for o in options if _plain(o) in _plain(quote)]
        if len(named) == 1:
            return named[0]
    return DONT_KNOW


def labels(question: dict[str, Any]) -> list[str]:
    """The labels of a question's options (each ``{label, consequence, recommended}``)."""
    found = [
        str(o.get("label") if isinstance(o, dict) else o).strip()
        for o in question.get("options") or []
    ]
    return [label for label in found if label]


def response(dataset: str, question: dict[str, Any], script: dict = SCRIPT) -> dict[str, Any]:
    """The response on the platform: an option it names (``choose``), the sentence itself
    (``answer``), or, when it does not know, ``delegate``."""
    said = answer(dataset, question, script)
    if said == DONT_KNOW:
        return {"response": "delegate"}
    return {"response": "choose" if said in labels(question) else "answer", "answer": said}


def decide(dataset: str, request: dict[str, Any], script: dict = SCRIPT) -> dict[str, Any]:
    """The decision on one ``approval.requested`` event."""
    call = {"call_id": request["call_id"]}
    if request.get("tool") == "ask_researcher":
        said = response(dataset, request.get("arguments") or {}, script)
        return {**call, "approve": True, **said}
    labels = request.get("labels") or {}
    outcome = labels.get("reads_outcome") or labels.get("changes_data") == "outcome"
    return {**call, "approve": not outcome}
