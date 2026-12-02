"""Whether a prior study's result can stand beside this study's, read from the Writing Bank's
metric entries instead of from the words two sentences share.

Two results agree or differ only on the same measure (The Craft of Research, 6.3). The words of
a metric say little of that: "recall" and "recall at 20% flagged" share a word and measure
different things, which the bank's own entry says (``met.recall`` does not support "performance
at another threshold" and is related to ``met.recall-at-k``). So each side is tied to an entry of
the bank, with the operating point and the scope its words give, and a pair is classed:

- ``size``: the same entry, at the same point and scope; for a coefficient of a model, only when
  the two adjust for the same set (odds ratios of models with different covariates do not
  compare in size);
- ``direction``: the same entry at another point, scope or adjustment; a related entry; or an
  entry the bank relates to one this study's entry is related to as well (the area under the
  ROC curve and recall at k, both related to recall): two readings of one performance that may
  agree in direction and never in size;
- ``none``: entries the bank relates neither to each other nor to a common entry;
- ``unclear``: a side the bank's entries do not name, or a frame without them.

The source's side is read from the source's own sentence (an atom's quote), never from the card's
summary of it. Code classes; nothing here is a model's judgement."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

Comparability = Literal["size", "direction", "none", "unclear"]
SameData = Literal["same", "different", "unclear"]

#: Results compared on these stand beside this study's.
COMPARED: tuple[Comparability, ...] = ("size", "direction")
#: The family of the bank whose entries are coefficients of a model or effect sizes, which compare
#: in size only under the same adjustment.
COEFFICIENT_FAMILY = "statistics_effect_size"

#: The point a metric is taken at: "at 20% flagged", "at 20%", "@10", "@k", "top-10", "top k".
_POINT = re.compile(
    r"\bat\s+(?P<pct>\d+(?:\.\d+)?)\s*%(?:\s+(?:flagged|of\b[^,.;)]*))?"
    r"|@\s*(?P<at>\d+|k)\b"
    r"|\btop[\s-]?(?P<top>\d+|k)\b",
    re.I,
)
#: What part of the data a metric is computed over.
_SCOPE = re.compile(
    r"\b(?:for|of|on)\s+the\s+(?P<cls>[\w-]+(?:\s[\w-]+)?)\s+class\b"
    r"|\b(?P<avg>macro|micro|weighted)(?:[\s-]averaged)?\b",
    re.I,
)


@dataclass(frozen=True)
class MetricRef:
    """One side of a comparison: the bank entry its words name, the operating point and the scope
    they give, and the words read."""

    entry_id: str | None
    point: str | None
    scope: str | None
    said: str


@dataclass(frozen=True)
class Classed:
    comparability: Comparability
    reason: str


def _plain(text: str) -> str:
    return re.sub(r"[_/]+", " ", text or "")


def _names(entry: dict[str, Any]) -> list[str]:
    return [n for n in [entry.get("name") or "", *(entry.get("aliases") or [])] if n.strip()]


def _says(name: str, text: str) -> bool:
    """Whether ``text`` names ``name`` as a whole phrase. A name in capitals ("OR", "AUC") is
    matched in capitals only, so the word "or" never names an odds ratio."""
    flags = 0 if name.isupper() else re.I
    return re.search(rf"(?<![\w@]){re.escape(name)}(?![\w])", text, flags) is not None


def _point(text: str) -> str | None:
    m = _POINT.search(text)
    if not m:
        return None
    if m["pct"]:
        return f"{float(m['pct']):g}%"
    return (m["at"] or m["top"] or "").lower() or None


def _scope(text: str) -> str | None:
    m = _SCOPE.search(text)
    if not m:
        return None
    return (m["cls"] or m["avg"] or "").lower() or None


def metric_ref(text: str, metrics: Iterable[dict[str, Any]]) -> MetricRef:
    """The bank entry ``text`` names, with its operating point and scope. The longest name wins
    ("recall at k" over "recall"); a point taken at a share or a rank moves a plain entry to its
    related ``-at-k`` entry when the bank has one."""
    words = _plain(text)
    entries = [m for m in metrics if isinstance(m.get("id"), str)]
    by_id = {m["id"]: m for m in entries}
    hits = [(len(n), m["id"]) for m in entries for n in _names(m) if _says(n, words)]
    point, scope = _point(words), _scope(words)
    if not hits:
        return MetricRef(None, point, scope, text)
    entry_id = max(hits)[1]
    if point and not entry_id.endswith("-at-k"):
        ranked = [r for r in by_id[entry_id].get("related") or [] if r.endswith("-at-k")]
        at_k = f"{entry_id}-at-k"
        if at_k in by_id:
            entry_id = at_k
        elif len(ranked) == 1 and ranked[0] in by_id:
            entry_id = ranked[0]
    return MetricRef(entry_id, point, scope, text)


def _related(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return b["id"] in (a.get("related") or []) or a["id"] in (b.get("related") or [])


def _beside(entry: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> list[str]:
    """The entries the bank relates ``entry`` to, either way round, in the bank's order."""
    told = [x for x in entry.get("related") or [] if x in by_id]
    back = [k for k, m in by_id.items() if entry["id"] in (m.get("related") or [])]
    return list(dict.fromkeys(told + back))


def _common(a: dict[str, Any], b: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> str | None:
    """An entry the bank relates to both, when it relates them to no common measure directly."""
    theirs = set(_beside(b, by_id))
    return next((x for x in _beside(a, by_id) if x in theirs), None)


def _named(ref: MetricRef, entry: dict[str, Any]) -> str:
    name = entry.get("name") or ref.entry_id or ""
    parts = [name]
    if ref.point:
        parts.append(f"at {ref.point}")
    if ref.scope:
        parts.append(f"for the {ref.scope} class" if ref.scope not in _AVERAGES else ref.scope)
    return " ".join(parts)


_AVERAGES = ("macro", "micro", "weighted")


def _limit(entry: dict[str, Any], words: tuple[str, ...]) -> str:
    """What the bank says the entry does not support, the first line on ``words``."""
    for line in entry.get("doesNotSupport") or []:
        if any(w in line.lower() for w in words):
            return line
    return ""


def classify(
    study: MetricRef,
    source: MetricRef,
    metrics: Iterable[dict[str, Any]],
    *,
    same_adjustment: bool | None = None,
) -> Classed:
    """How the source's result stands to this study's on the metric. ``same_adjustment``: whether
    two coefficients come from models with the same adjustment set; None when not known, which a
    coefficient takes as not the same."""
    by_id = {m["id"]: m for m in metrics if isinstance(m.get("id"), str)}
    if study.entry_id is None or source.entry_id is None:
        missing = "this study's metric" if study.entry_id is None else "the source's metric"
        return Classed("unclear", f"the bank's metric entries do not name {missing}")
    a, b = by_id[study.entry_id], by_id[source.entry_id]
    mine, theirs = _named(study, a), _named(source, b)
    if a["id"] == b["id"]:
        apart = []
        if study.point != source.point:
            apart.append("operating point")
        if study.scope and source.scope and study.scope != source.scope:
            apart.append("scope")
        if apart:
            limit = _limit(b, ("threshold", "other", "another", "different", "across"))
            return Classed(
                "direction",
                f"both report {a.get('name')}, but at another {' and '.join(apart)}: the source "
                f"{theirs}, this study {mine}"
                + (f"; it does not support {limit}" if limit else ""),
            )
        if a.get("family") == COEFFICIENT_FAMILY and same_adjustment is not True:
            return Classed(
                "direction",
                f"both report {a.get('name')}, from models whose adjustment differs or is not "
                "known, so the two compare in direction only",
            )
        return Classed("size", f"both report {mine}")
    if _related(a, b):
        limit = _limit(b, ("threshold", "other", "another", "different", "across"))
        return Classed(
            "direction",
            f"the source reports {theirs}, this study {mine}, a related measure"
            + (f"; {b.get('name')} does not support {limit}" if limit else ""),
        )
    if (via := _common(a, b, by_id)) is not None:
        return Classed(
            "direction",
            f"the source reports {theirs}, this study {mine}: different measures the bank "
            f"relates to {by_id[via].get('name') or via}, so the two compare in direction only "
            "and their values are never set against each other",
        )
    return Classed("none", f"the source reports {theirs}, this study {mine}, an unrelated measure")


def coefficient(entry_id: str | None, metrics: Iterable[dict[str, Any]]) -> bool:
    return any(m.get("id") == entry_id and m.get("family") == COEFFICIENT_FAMILY for m in metrics)


#: Words that are not a data set's name: a missing value as the record states it.
_NOT_A_NAME = re.compile(r"^\s*(?:none\b|n/?a\b|unknown\b|data\.csv$)", re.I)
#: The identifiers a data set goes by in a repository: a DOI, a UCI or Kaggle record number.
_IDENTIFIER = re.compile(r"\b10\.\d{4,9}/\S+|\bUCI(?:\s+(?:record|id|dataset))?\s*#?\s*\d+", re.I)


def _identifiers(text: str) -> set[str]:
    return {re.sub(r"\s+", " ", m[0].lower().rstrip(".,;)")) for m in _IDENTIFIER.finditer(text)}


def same_data(source_quotes: Iterable[str], data: Iterable[Any]) -> SameData:
    """Whether a source analysed this study's data set, read from the source's own sentences
    about its data. ``data``: the package's ``provenance.data``. The same name in full, or the same
    DOI or repository record, is ``same``; a name or identifier of the record that the source
    never gives is ``different`` only when the source names a data set of its own; with no usable
    name or identifier on either side the answer is ``unclear``."""
    quotes = [q for q in source_quotes if q and q.strip()]
    names: list[str] = []
    ids: set[str] = set()
    for d in data:
        for value in (getattr(d, "name", None), getattr(d, "citation", None)):
            if value and not _NOT_A_NAME.match(value) and len(value.split()) >= 3:
                names.append(value)
        for field_name in ("doi", "uri", "version"):
            value = getattr(d, field_name, None)
            if value and not _NOT_A_NAME.match(value):
                ids |= _identifiers(value)
                if value.startswith("10."):
                    ids.add(value.lower())
    if not quotes or not (names or ids):
        return "unclear"
    text = " ".join(quotes)
    plain = re.sub(r"[‘’“”\"']", "", text).lower()
    if any(re.sub(r"[‘’\"']", "", n).lower() in plain for n in names):
        return "same"
    if ids & _identifiers(text):
        return "same"
    names_own = _identifiers(text) or re.search(r"\bdata\s*set\b|\bdataset\b", text, re.I)
    return "different" if names_own else "unclear"
