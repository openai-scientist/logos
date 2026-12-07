"""The column dictionary: what each column means, with a quote of a source document that code
checks.

A document (a codebook, the official description, a file the researcher gave) is kept by the
sha256 of its text. A meaning names the document by that hash and quotes it; the quote is checked
(``quotes.quoted``) and the column is "chưa có nguồn" when it is not found word for word. Every
number of the meaning and the unit must be one of the document or of the column's profile. The
researcher confirms a column's role (a new version); nothing is rewritten.
"""

from __future__ import annotations

import hashlib

from logos_data.cleaning import Cleaning, CleaningError, current
from logos_data.numbers import unknown
from logos_data.objects import Column, ColumnMeaning, Document
from logos_data.quotes import quoted
from logos_data.record import StudyRecord

UNSOURCED = "chưa có nguồn"
SOURCED = "có nguồn"
#: The longest document text kept, in characters.
MAX_DOCUMENT = 2_000_000


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def add_document(record: StudyRecord, name: str, text: str, source: str) -> Document:
    """Keep a document by the sha256 of its text, once."""
    if len(text) > MAX_DOCUMENT:
        raise CleaningError("the document is too long to keep")
    sha = text_sha256(text)
    for item in record.items(Document):
        if item.sha256 == sha:  # type: ignore[attr-defined]
            return item  # type: ignore[return-value]
    return record.append(Document(name=name, source=source, sha256=sha, text=text))  # type: ignore[return-value]


def document(record: StudyRecord, sha256: str) -> Document | None:
    for item in record.items(Document):
        if item.sha256 == sha256:  # type: ignore[attr-defined]
            return item  # type: ignore[return-value]
    return None


def _profile(cleaning: Cleaning, column: str) -> Column | None:
    for item in cleaning.record.items(Column):
        if item.name == column and cleaning.version.id in item.based_on:  # type: ignore[attr-defined]
            return item  # type: ignore[return-value]
    return None


def propose_meaning(
    cleaning: Cleaning,
    *,
    column: str,
    meaning: str,
    role: str,
    by: str,
    unit: str | None = None,
    document_sha256: str | None = None,
    quote: str | None = None,
) -> ColumnMeaning:
    """A meaning of ``column`` from ``by``. A quote not found in the document leaves the column
    unsourced; a number neither the document nor the column's profile gives refuses it."""
    if column not in cleaning.frame.columns:
        raise CleaningError(f"no column {column}")
    if not meaning.strip():
        raise CleaningError("a meaning needs words")
    doc = document(cleaning.record, document_sha256) if document_sha256 else None
    if document_sha256 and doc is None:
        raise CleaningError(f"no document {document_sha256} in the study record")
    profile = _profile(cleaning, column)
    sources = [doc.text if doc else "", profile.model_dump(mode="json") if profile else {}]
    strange = unknown(f"{meaning} {unit or ''}", *sources)
    if strange:
        raise CleaningError(
            "numbers neither the document nor the column's profile gives: " + ", ".join(strange[:5])
        )
    made = ColumnMeaning(
        column=column,
        meaning=meaning,
        unit=unit,
        role=role,
        document=document_sha256,
        quote=quote,
        sourced=doc is not None and quoted(quote, doc.text),
        proposed_by=by,
        based_on=[cleaning.version.id, *([doc.id] if doc else [])],
    )
    return cleaning.record.append(made)  # type: ignore[return-value]


def meanings(cleaning: Cleaning) -> list[ColumnMeaning]:
    """The latest meaning of each column of the data version, in the table's order."""
    own = [m for m in cleaning.record.items(ColumnMeaning) if cleaning.version.id in m.based_on]
    latest: dict[str, ColumnMeaning] = {}
    for m in current(own):
        latest[m.column] = m  # type: ignore[attr-defined,assignment]
    order = [str(c) for c in cleaning.frame.columns]
    return [latest[c] for c in order if c in latest]


def confirm_role(cleaning: Cleaning, column: str, role: str, by: str) -> ColumnMeaning:
    """The researcher confirms the role of a column: a new version of its meaning."""
    found = [m for m in meanings(cleaning) if m.column == column]
    if not found:
        raise CleaningError(f"no meaning of {column} yet")
    old = found[0]
    content = old.model_dump(exclude={"id"})
    content.update(
        role=role,
        confirmed_by=by,
        version=old.version + 1,
        based_on=[*old.based_on, old.id],
    )
    return cleaning.record.append(ColumnMeaning(**content))  # type: ignore[return-value]


def label(meaning: ColumnMeaning) -> str:
    return SOURCED if meaning.sourced else UNSOURCED
