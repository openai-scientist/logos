"""The column dictionary: what each column means, with a quote of a source document that code
checks.

A document (a codebook, the official description, a file the researcher gave) is kept by the
sha256 of its text. A meaning names the document by that hash and quotes it; the quote is checked
(``quotes.quoted``) and the column is "no source" when it is not found word for word. A
number of the meaning or the unit that neither the document nor the column's profile gives is
warned about. The
researcher confirms a column's role (a new version); nothing is rewritten.

A role is one of ``ROLES``; the role a column holds now is that of its latest meaning
(``roles_of``). The structural roles (``unit``, ``time``, ``weight``, ``stratum``, ``cluster``) tell
the profile, the checks and the handoff how the rows depend on each other, with or without an
outcome.

A document's text comes from a TXT, Markdown, HTML or PDF file (``extract_text``; a scanned PDF
has no text and is refused). It is read by position and searched by phrase; a line that is a row
of the data is not shown. What the agent understands of it is kept as ``DocumentExtract`` entries,
each with a quote code found in the document.
"""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from html.parser import HTMLParser
from typing import Any, get_args

import pandas as pd
from charset_normalizer import from_bytes
from pypdf import PdfReader

from logos_data.objects import (
    Column,
    ColumnMeaning,
    Constraint,
    Document,
    DocumentExtract,
    ExtractKind,
    Finding,
    Limitation,
)
from logos_data.params import Params
from logos_data.reads import confirmed_roles, date_orders_of, roles_of  # noqa: F401 - read here
from logos_data.reads import latest_meanings as _latest
from logos_data.record import StudyRecord
from logos_dataset.cleaning import Cleaning, CleaningError
from logos_dataset.numbers import unknown, warn
from logos_dataset.quotes import quoted

UNSOURCED = "no source"
#: The roles a column can hold. ``measure``: a value measured on the unit, never part of what
#: names it; ``unit``: names the unit a row belongs to; ``time``: when the row was observed;
#: ``weight``, ``stratum``, ``cluster``: the survey's design; ``identifier``: names the row.
ROLES = (
    "outcome",
    "measure",
    "unit",
    "time",
    "weight",
    "stratum",
    "cluster",
    "identifier",
    "other",
)
SOURCED = "sourced"
#: The longest document text kept, in characters.
MAX_DOCUMENT = 2_000_000


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


SUFFIXES = (".txt", ".md", ".markdown", ".html", ".htm", ".pdf")
#: Tags that do not break a line of an HTML page.
_INLINE = frozenset(
    [
        "a",
        "abbr",
        "b",
        "code",
        "em",
        "font",
        "i",
        "mark",
        "small",
        "span",
        "strong",
        "sub",
        "sup",
        "u",
    ]
)
_UNSEEN = frozenset({"script", "style", "noscript", "template", "svg"})


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.unseen = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in _UNSEEN:
            self.unseen += 1
        elif tag not in _INLINE:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _UNSEEN:
            self.unseen = max(0, self.unseen - 1)
        elif tag not in _INLINE:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.unseen:
            self.parts.append(data)


def _decoded(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        best = from_bytes(data).best()
        return str(best) if best is not None else data.decode("utf-8", errors="replace")


def extract_text(filename: str, data: bytes) -> str:
    """The text of a TXT, Markdown, HTML or PDF file; refused, with why, when there is none."""
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix == ".pdf":
        try:
            pages = PdfReader(io.BytesIO(data)).pages
            text = "\n\n".join(page.extract_text() or "" for page in pages)
        except Exception as error:
            raise CleaningError("the PDF could not be read (damaged or encrypted)") from error
    else:
        text = _decoded(data)
        if suffix in (".html", ".htm"):
            page = _Page()
            page.feed(text)
            lines = (" ".join(line.split()) for line in "".join(page.parts).split("\n"))
            text = "\n".join(line for line in lines if line)
    text = unicodedata.normalize("NFC", text.replace("\x00", ""))
    if not text.strip():
        raise CleaningError(
            "the file holds no text that can be read (a scanned PDF, perhaps; there is no OCR): "
            "upload a text version"
        )
    return text


def add_document(
    record: StudyRecord, name: str, text: str, source: str, file_sha256: str | None = None
) -> Document:
    """Keep a document by the sha256 of its text, once."""
    if len(text) > MAX_DOCUMENT:
        raise CleaningError("the document is too long to keep")
    sha = text_sha256(text)
    for item in record.items(Document):
        if item.sha256 == sha:  # type: ignore[attr-defined]
            return item  # type: ignore[return-value]
    made = Document(name=name, source=source, sha256=sha, text=text, file_sha256=file_sha256)
    return record.append(made)  # type: ignore[return-value]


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


def _role(role: str) -> str:
    if role not in ROLES:
        raise CleaningError(f"no role {role!r}: a role is one of {', '.join(ROLES)}")
    return role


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
    day_first: bool | None = None,
    assumed: bool = False,
) -> ColumnMeaning:
    """A meaning of ``column`` from ``by``. A quote not found in the document leaves the column
    unsourced; a number neither the document nor the column's profile gives is warned about.
    ``assumed``: nobody says it, whatever words are quoted beside it. ``day_first``: of a date, an
    assumption where no source says it; left out, what was said before stands, and so do the
    source of a meaning given again and, with the same role, its confirmation."""
    if column not in cleaning.frame.columns:
        raise CleaningError(cleaning.no_column(column))
    if not meaning.strip():
        raise CleaningError("a meaning needs words")
    _role(role)
    old = _latest(cleaning.record, cleaning.version.id).get(column)
    same = old is not None and old.meaning == meaning
    kept = old if same and (document_sha256 is None or assumed) else None
    if kept is not None:
        document_sha256, quote = kept.document, kept.quote
    doc = document(cleaning.record, document_sha256) if document_sha256 else None
    if document_sha256 and doc is None:
        raise CleaningError(f"no document {document_sha256} in the study record")
    profile = _profile(cleaning, column)
    sources = [doc.text if doc else "", profile.model_dump(mode="json") if profile else {}]
    strange = unknown(f"{meaning} {unit or ''}", *sources)
    is_sourced = doc is not None and not assumed and quoted(quote, doc.text)
    order_assumed = day_first is not None and (kept is not None or not is_sourced)
    if old is not None and day_first in (None, old.day_first):
        order_assumed = old.order_assumed and (day_first is None or order_assumed)
        day_first = old.day_first
    made = ColumnMeaning(
        day_first=day_first,
        order_assumed=order_assumed,
        column=column,
        meaning=meaning,
        unit=unit,
        role=role,
        document=document_sha256,
        quote=quote,
        sourced=is_sourced if kept is None else kept.sourced,
        proposed_by=by,
        confirmed_by=old.confirmed_by if same and old and old.role == role else None,
        based_on=[cleaning.version.id, *([doc.id] if doc else [])],
    )
    stored = cleaning.record.append(made)
    warn(cleaning.record, stored, strange)
    day = date_orders_of(cleaning.record, cleaning.version.id).get(column)
    for f in cleaning.findings() if day is not None else ():
        if (f.kind, f.columns, f.status) == ("ambiguous_dates", [column], "unknown") and (
            len(f.statistics.get("formats") or []) > 1
        ):
            first = "day" if day else "month"
            cleaning.classify(f.id, "signal", f"its meaning says the {first} comes first", by)
    return stored  # type: ignore[return-value]


def meanings(cleaning: Cleaning) -> list[ColumnMeaning]:
    """The latest meaning of each column of the data version, in the table's order."""
    latest = _latest(cleaning.record, cleaning.version.id)
    order = [str(c) for c in cleaning.frame.columns]
    return [latest[c] for c in order if c in latest]


def role_meanings(record: StudyRecord, version_id: str) -> dict[str, ColumnMeaning]:
    """The latest meaning of each column of the data version, by column."""
    return _latest(record, version_id)


def confirm_role(
    cleaning: Cleaning, column: str, role: str, by: str, why: str = ""
) -> ColumnMeaning:
    """``by`` settles the role of a column: a new version of its meaning, or its first one in the
    words of ``why``. What was computed from the roles before is computed again by
    ``study.recheck``."""
    _role(role)
    old = _latest(cleaning.record, cleaning.version.id).get(column)
    if old is None:
        words = why or f"{role}; what it means is not written down"
        old = propose_meaning(cleaning, column=column, meaning=words, role=role, by=by)
    content = old.model_dump(exclude={"id"})
    content.update(
        role=role,
        confirmed_by=by,
        version=old.version + 1,
        based_on=[*old.based_on, old.id],
    )
    return cleaning.record.append(ColumnMeaning(**content))  # type: ignore[return-value]


#: The declaration that each row of a data version is one case: the unit is the row.
ONE_ROW_PER_CASE = "one_row_per_case"


def declare_one_row_per_case(cleaning: Cleaning, by: str) -> Constraint:
    """Someone settled that each row is one case, with no unit repeated: the unit of
    observation is the row, as a confirmed role ``unit`` would name it otherwise."""
    made = Constraint(kind=ONE_ROW_PER_CASE, value=by, based_on=[cleaning.version.id])
    if not any(c.id == made.id for c in cleaning.record.items(Constraint)):
        cleaning.record.append(made)
    return made


def one_row_per_case(record: StudyRecord, version_id: str) -> bool:
    return any(
        c.kind == ONE_ROW_PER_CASE and version_id in c.based_on  # type: ignore[attr-defined]
        for c in record.items(Constraint)
    )


#: The limitation a unit of observation nobody can establish leaves: the rows may repeat a case.
UNIT_UNKNOWN = "unit_unknown"


def declare_unit_unknown(cleaning: Cleaning, reason: str) -> Limitation:
    """Someone settled that what one row is cannot be established from the data or its sources:
    the understanding goes on, and every stage after reads that rows may repeat one case."""
    known = [x for x in cleaning.limitations() if x.kind == UNIT_UNKNOWN]
    if known:
        return known[-1]
    return cleaning.add_limitation(
        UNIT_UNKNOWN,
        f"the unit of observation is not established ({reason.strip()}): rows may repeat one "
        "case, so do not treat them as independent; split by group once the unit is known",
    )


def unit_unknown(cleaning: Cleaning) -> bool:
    return any(x.kind == UNIT_UNKNOWN for x in cleaning.limitations())


def declare_time_order(
    cleaning: Cleaning, reason: str, by: str, evidence: Sequence[Mapping[str, Any]] = ()
) -> Constraint:
    """Someone settled, from the data's sources, that the rows are in time order: the stages
    after keep it (validate on later rows only) and read why (``evidence``: refs with the passages
    quoted from them). A seal by order keeps the order without saying where it comes from, so its
    constraint does not stand for this one."""
    value: dict[str, Any] = {"reason": reason.strip(), "by": by}
    if evidence:
        value["evidence"] = [dict(e) for e in evidence]
    made = Constraint(kind="keep_row_order", columns=[], value=value,
                      based_on=[cleaning.version.id])  # fmt: skip
    if made.id not in {c.id for c in cleaning.record.items(Constraint)}:
        cleaning.record.append(made)
    return made


def label(meaning: ColumnMeaning) -> str:
    return SOURCED if meaning.sourced else UNSOURCED


# ---- reading a document ----------------------------------------------------------------------

#: What stands where a line of a document is a row of the data.
ROW_WITHHELD = "[line withheld: it holds a row of the data]\n"
_FIELDS = re.compile(r"[\s,;|]+")


def _tokens(text: str) -> list[str]:
    out = []
    for part in _FIELDS.split(text.casefold()):
        part = part.strip("\"'()[]{}")
        if not part:
            continue
        try:
            out.append(repr(float(part)))
        except ValueError:
            out.append(part)
    return out


class _Rows:
    """Whether a line of text is a row of ``frame``; the table is read once, when first asked."""

    def __init__(self, frame: pd.DataFrame | None, params: Params) -> None:
        self.frame = frame
        self.share = params.document_row_share
        width = 0 if frame is None else frame.shape[1]
        self.need = max(2, min(params.document_row_values, width))
        self._rows: list[Counter[str]] | None = None
        self._words: set[str] = set()

    def _read(self) -> list[Counter[str]]:
        if self._rows is None:
            seen: dict[str, list[str]] = {}
            self._rows = []
            for values in self.frame.itertuples(index=False, name=None):  # type: ignore[union-attr]
                row: Counter[str] = Counter()
                for value in values:
                    if pd.isna(value):
                        continue
                    key = str(value)
                    if key not in seen:
                        seen[key] = _tokens(key)
                    row.update(seen[key])
                self._rows.append(row)
            self._words = {t for tokens in seen.values() for t in tokens}
        return self._rows

    def holds(self, line: str) -> bool:
        if self.frame is None or self.frame.shape[1] < 2:
            return False
        found = _tokens(line)
        if len(found) < self.need:
            return False
        rows = self._read()
        known = sum(t in self._words for t in found)
        if known < self.need or known < self.share * len(found):
            return False
        mine = Counter(found)
        return any(sum((mine & row).values()) >= self.need for row in rows)


def _shown(text: str, start: int, end: int, rows: _Rows) -> tuple[str, int]:
    """``text[start:end]`` with each line that is a row of the data replaced (the whole line is
    judged, however little of it is asked), and how many were."""
    out, withheld, at = [], 0, 0
    for line in text.splitlines(keepends=True):
        first, at = at, at + len(line)
        if at <= start:
            continue
        if first >= end:
            break
        if rows.holds(line):
            out.append(ROW_WITHHELD)
            withheld += 1
        else:
            out.append(line[max(0, start - first) : end - first])
    return "".join(out), withheld


def read_passage(
    doc: Document, start: int, length: int, frame: pd.DataFrame | None, params: Params
) -> tuple[str, int, int, int]:
    """The text of ``doc`` from ``start``: (text, start, end, lines withheld). At most
    ``document_read_chars`` characters; ``length`` 0 asks for that many."""
    start = min(max(0, start), len(doc.text))
    most = params.document_read_chars
    end = min(len(doc.text), start + (min(length, most) if length > 0 else most))
    text, withheld = _shown(doc.text, start, end, _Rows(frame, params))
    return text, start, end, withheld


def _phrase(words: str) -> re.Pattern[str] | None:
    parts = unicodedata.normalize("NFC", words).split()
    return re.compile(r"\s+".join(map(re.escape, parts)), re.IGNORECASE) if parts else None


def search_document(
    doc: Document, query: str, frame: pd.DataFrame | None, params: Params
) -> tuple[list[tuple[int, str]], int, int]:
    """The passages of ``doc`` around ``query``: ([(position, passage)], phrases found, lines
    withheld). Case and spacing do not matter."""
    pattern = _phrase(query)
    if pattern is None:
        raise CleaningError("a search needs words")
    found = [m for m in pattern.finditer(doc.text)]
    rows = _Rows(frame, params)
    around = params.document_search_context
    passages, withheld = [], 0
    for match in found[: params.document_search_hits]:
        first = max(0, match.start() - around)
        text, held = _shown(doc.text, first, match.end() + around, rows)
        passages.append((match.start(), text))
        withheld += held
    return passages, len(found), withheld


# ---- what a document says --------------------------------------------------------------------

#: The finding kinds that ask what a value of a column stands for.
CODE_FINDINGS = ("end_code", "zero_at_end", "missing_word")


def extracts(record: StudyRecord) -> list[DocumentExtract]:
    return list(record.items(DocumentExtract))  # type: ignore[arg-type]


def explains(extract: DocumentExtract, finding: Finding) -> bool:
    """Whether a ``code`` entry is about the value of this finding."""
    if extract.kind != "code" or finding.kind not in CODE_FINDINGS:
        return False
    if not set(finding.columns) & set(extract.columns):
        return False
    code = _tokens(extract.code or "")
    if finding.kind == "missing_word":
        return any(_tokens(str(w)) == code for w in finding.statistics.get("words") or [])
    value = finding.statistics.get("value")
    return value is not None and _tokens(str(value)) == code


def add_extract(
    record: StudyRecord,
    cleaning: Cleaning | None,
    *,
    document_sha256: str,
    kind: str,
    content: str,
    quote: str,
    by: str,
    columns: list[str] | None = None,
    role: str | None = None,
    unit: str | None = None,
    code: str | None = None,
) -> tuple[DocumentExtract, list[ColumnMeaning]]:
    """Keep one thing a document says; refused when the quote is not in it. A ``column_meaning``
    also goes into the dictionary, sourced. ``cleaning``: the data version, when there is one."""
    kinds = get_args(ExtractKind)
    if kind not in kinds:
        raise CleaningError(f"a kind is one of {', '.join(kinds)}")
    doc = document(record, document_sha256)
    if doc is None:
        raise CleaningError(f"no document {document_sha256} in the study record")
    if not content.strip():
        raise CleaningError("an entry needs its content")
    if not quoted(quote, doc.text):
        raise CleaningError(f"the quote is not in the document {doc.name}")
    columns = list(columns or [])
    if columns and cleaning is not None:
        missing = [c for c in columns if c not in cleaning.frame.columns]
        if missing:
            raise CleaningError(f"no column {missing[0]}")
    if kind == "column_meaning" and (cleaning is None or not columns or not role):
        raise CleaningError("a column meaning needs the data, its columns and their role")
    if kind == "column_meaning":
        _role(role)  # type: ignore[arg-type]
    if kind == "code":
        if not columns or not (code or "").strip():
            raise CleaningError("a code needs its column and its value")
        if not quoted(code, quote):
            raise CleaningError("the quote does not hold the code")
    if kind == "timing" and not columns:
        raise CleaningError("a statement on timing needs its columns")
    # sampling and collection go into the data context, which knows only what the quote says
    if kind in ("sampling", "collection"):
        sources: list[Any] = [quote]
    else:
        profiles = [_profile(cleaning, c) for c in columns] if cleaning is not None else []
        sources = [doc.text, *(p.model_dump(mode="json") for p in profiles if p)]
    strange = unknown(content, *sources)
    meant = []
    if kind == "column_meaning":
        meant = [
            propose_meaning(
                cleaning,  # type: ignore[arg-type]
                column=column,
                meaning=content,
                role=role,  # type: ignore[arg-type]
                by=by,
                unit=unit,
                document_sha256=doc.sha256,
                quote=quote,
            )
            for column in columns
        ]
    pattern = _phrase(quote)
    where = pattern.search(doc.text) if pattern else None
    made = DocumentExtract(
        kind=kind,  # type: ignore[arg-type]
        columns=columns,
        content=content.strip(),
        code=(code or "").strip() or None,
        document=doc.sha256,
        quote=quote,
        start=where.start() if where else None,
        by=by,
        based_on=[doc.id, *([cleaning.version.id] if cleaning is not None else [])],
    )
    stored = record.append(made)
    warn(record, stored, strange)
    return stored, meant  # type: ignore[return-value]
