"""What was known before: the studies the report cites, as a table and as a formatted reference
list, read from the literature base. The BibTeX of the base is parsed only for the fields it
holds (title, year, DOI today; authors, venue, volume, pages when the base carries them); a
field a source did not give stays absent."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from management.research.package.common import (
    HYPOTHESES,
    LITERATURE,
    as_dict,
    as_list,
    get,
    plain,
)

_ENTRY = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", re.DOTALL)
_FIELD = re.compile(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}\s*,?")


def parse_bibtex(text: Any) -> dict[str, dict[str, str]]:
    """The entries of a BibTeX text by key; each entry holds its type under ``type`` and the
    fields it states."""
    found: dict[str, dict[str, str]] = {}
    for kind, key, body in _ENTRY.findall(str(text or "")):
        fields = {name.lower(): " ".join(value.split()) for name, value in _FIELD.findall(body)}
        found[key] = {"type": kind.lower(), **fields}
    return found


def _authors(entry: Mapping[str, Any], base_entry: Mapping[str, Any]) -> str:
    listed = as_list(base_entry.get("authors"))
    names = [str(a.get("name") if isinstance(a, dict) else a) for a in listed]
    if not names and entry.get("author"):
        names = [n.strip() for n in str(entry["author"]).split(" and ") if n.strip()]
    if len(names) > 6:
        names = [*names[:6], "et al."]
    return ", ".join(names)


def _venue(entry: Mapping[str, Any]) -> str:
    return next(
        (str(entry[k]) for k in ("journal", "booktitle", "venue", "publisher") if entry.get(k)), ""
    )


def reference_key(card: Mapping[str, Any]) -> str:
    """The key of the card's reference: the one the card names, or its record id."""
    return str(card.get("reference_key") or card.get("record_id") or "")


def _cards(base: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(c.get("card_id")): c for c in as_list(base.get("evidence_cards"))}


def cited_card_ids(objects: Mapping[str, Any]) -> list[str]:
    """The cards the report cites: those of the evidence cells on the question, then those the
    rival explanations of the hypotheses cite."""
    base = get(objects, LITERATURE)
    ids: list[str] = []
    for cell in as_list(as_dict(base.get("evidence_map")).get("cells")):
        ids += [str(i) for i in as_list(cell.get("card_ids"))]
    for hypothesis in as_list(get(objects, HYPOTHESES).get("hypotheses")):
        for rival in as_list(as_dict(hypothesis.get("inquiry")).get("rivals")):
            ids += [str(i) for i in as_list(rival.get("card_ids"))]
    return list(dict.fromkeys(ids))


def _citation(entry: Mapping[str, Any], base_entry: Mapping[str, Any]) -> dict[str, str]:
    return {
        "authors": _authors(entry, base_entry),
        "year": str(entry.get("year") or ""),
        "title": str(entry.get("title") or ""),
        "venue": _venue(entry),
        "volume": str(entry.get("volume") or ""),
        "issue": str(entry.get("number") or entry.get("issue") or ""),
        "pages": str(entry.get("pages") or ""),
        "doi": str(entry.get("doi") or ""),
        "url": str(entry.get("url") or ""),
    }


def _study_name(citation: Mapping[str, str], key: str) -> str:
    first = citation["authors"].split(",")[0].strip()
    year = citation["year"]
    if first and year:
        return f"{first} ({year})"
    return citation["title"] or key


def reference_list(objects: Mapping[str, Any]) -> list[dict[str, str]]:
    """The formatted references of the studies the report cites, in citation order. A cited
    card with no entry in the base's BibTeX has no reference line."""
    base = get(objects, LITERATURE)
    entries = parse_bibtex(base.get("bibtex"))
    base_entries = {
        str(e.get("key") or e.get("id") or ""): e
        for e in as_list(base.get("references"))
        if isinstance(e, dict)
    }
    cards = _cards(base)
    found = []
    for card_id in cited_card_ids(objects):
        key = reference_key(cards.get(card_id, {"record_id": card_id.removeprefix("card-")}))
        if key in entries:
            found.append({"key": key, **_citation(entries[key], base_entries.get(key, {}))})
    return list({f["key"]: f for f in found}.values())


def reference_text(ref: Mapping[str, str]) -> str:
    """One reference as a line: authors, year, title, venue, volume(issue), pages."""
    title = ref["title"] if ref["title"].endswith(("?", "!", ".")) else ref["title"] + "."
    if ref["authors"]:
        head = ref["authors"] + (f" ({ref['year']})." if ref["year"] else ".")
    else:
        head = ""
        title = title.rstrip(".") + (f" ({ref['year']})." if ref["year"] else ".")
    parts = [head, title if ref["title"] else ""]
    where = ref["venue"]
    if ref["volume"]:
        where += f", {ref['volume']}" + (f"({ref['issue']})" if ref["issue"] else "")
    if ref["pages"]:
        where += f", {ref['pages']}"
    if where:
        parts.append(where.strip(", ") + ".")
    return " ".join(p for p in parts if p)


def doi_link(ref: Mapping[str, str]) -> str:
    doi = ref.get("doi", "").removeprefix("https://doi.org/")
    return f"https://doi.org/{doi}" if doi else ref.get("url", "")


def references_bib(objects: Mapping[str, Any]) -> str:
    """The whole BibTeX of the literature base, as the base holds it ('' when it holds none)."""
    text = str(get(objects, LITERATURE).get("bibtex") or "").strip()
    return text + "\n" if text else ""


def _effect_words(card: Mapping[str, Any]) -> str:
    said = []
    for effect in as_list(card.get("effects")):
        measure = effect.get("measure") or "effect"
        value = effect.get("value")
        if value is None:
            said.append(f"{measure}: no number quoted")
            continue
        low, high = effect.get("ci_low"), effect.get("ci_high")
        span = f" [{low}, {high}]" if low is not None and high is not None else ""
        said.append(f"{measure}: {value}{span}")
    return "; ".join(said) or "no effect quoted"


def evidence_rows(objects: Mapping[str, Any]) -> list[list[str]]:
    """One row per card of the evidence cells: study, design, direction, effect as quoted, risk
    of bias."""
    base = get(objects, LITERATURE)
    cards = _cards(base)
    entries = parse_bibtex(base.get("bibtex"))
    appraisals = {str(a.get("card_id")): a for a in as_list(base.get("appraisals"))}
    rows = []
    for cell in as_list(as_dict(base.get("evidence_map")).get("cells")):
        for card_id in as_list(cell.get("card_ids")):
            card = cards.get(str(card_id))
            if not card:
                continue
            key = reference_key(card)
            citation = _citation(entries.get(key, {}), {})
            appraisal = appraisals.get(str(card_id), {})
            directions = sorted(
                {
                    str(e.get("direction"))
                    for e in as_list(card.get("effects"))
                    if e.get("direction")
                }
            )
            design = appraisal.get("design")
            stated = str(as_dict(card.get("design")).get("value") or "")
            if design in (None, "", "other") and stated:
                design = stated if len(stated) <= 70 else stated[:69].rstrip() + "…"
            rows.append(
                [
                    _study_name(citation, key),
                    plain(design or "not stated"),
                    ", ".join(directions) or "not stated",
                    _effect_words(card),
                    plain(appraisal.get("risk_of_bias") or "not appraised"),
                ]
            )
    return rows
