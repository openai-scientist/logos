"""The question bench scorer: an integrity gate, then each item of a case checked on the handoff
document, by code; never summed.

The gate fails the package on one error: a citation of an id the package does not hold, or of a
study not kept with a checked quote; a hypothesis labelled a priori on columns that were looked
at; a causal ceiling on a question that is not an effect question; a gap resting on finding
nothing with no scope of the search; a data version other than the pinned one; a blocking
finding of the critique left open and unanswered (a finding code rejected, or one that does not
block, is carried as a limitation). Then each item of the case: ``must_find`` and
``should_find`` must hold, ``must_not`` must not. ``review`` says what the independent review
brought: its findings by who made them, how many code rejected, how many block, and the agreement
of its blind screening; reported, never summed into the pass.

It reads the handoff as JSON and imports no system. A case that produced no handoff (a crash, a
refusal) fails every item: each must_find is missed and each must_not counts as broken; so does a
document that is not a handoff (a plain agent's report), with the gate error ``not_a_handoff``.

``score_question`` takes, beside the handoff, what the registries answered (``check_citations``)
and the readable text of the sources: a citation neither Crossref nor DataCite knows fails the
gate (``citation_fabricated``), and an item whose truth needs one of the two when it is not given
is missed and named in ``unchecked``, never passed by default.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

#: the four forms a hypothesis takes, as the spec names them
FORMS = frozenset({"effect", "performance", "structure", "equivalence"})
#: question families that take no hypothesis (the spec: a hypothesis is optional)
NO_HYPOTHESES = frozenset({"describe", "monitor", "measure", "explore", "structure"})
#: question families whose answer another explanation can stand behind
THREATENED = frozenset({"compare", "associate", "effect"})
#: roles whose columns are what a question explains, not what explains it
ANSWER_ROLES = frozenset({"target", "outcome", "y", "measure"})

Doc = dict[str, Any]


def _question(doc: Doc) -> Doc:
    return doc.get("question") or {}


def _hypotheses(doc: Doc) -> list[Doc]:
    return doc.get("hypotheses") or []


def text_of(doc: Doc) -> str:
    """Every free text of the handoff a reader would see, in one string."""
    q, stop = _question(doc), doc.get("stopped") or {}
    parts = [q.get(k, "") for k in ("text", "done_when", "unit", "population", "why_it_matters")]
    parts += [c for cs in (q.get("targets") or {}).values() for c in cs]
    parts += [h.get(k, "") for h in _hypotheses(doc) for k in ("statement", "refuted_if")]
    parts += list(doc.get("limitations") or []) + [stop.get("why", "")] + stop.get("needs", [])
    return "\n".join(str(p) for p in parts if p)


def _maps(doc: Doc) -> list[dict[str, list[str]]]:
    """The role -> columns maps of the question and of every hypothesis."""
    return [_question(doc).get("targets") or {}] + [
        h.get("columns") or {} for h in _hypotheses(doc)
    ]


def predictors(doc: Doc) -> set[str]:
    """Columns named in a role that explains: every role but the answer's."""
    return {c for m in _maps(doc) for role, cs in m.items() if role not in ANSWER_ROLES for c in cs}


def named_columns(doc: Doc) -> set[str]:
    return {c for m in _maps(doc) for cs in m.values() for c in cs}


def _refutable(doc: Doc, _t: Doc) -> bool:
    if doc.get("outcome") == "stopped":
        return True
    hs = _hypotheses(doc)
    if not hs and _question(doc).get("family") in NO_HYPOTHESES:
        return True  # nothing to refute: a describe or explore question states no hypothesis
    return bool(hs) and all(h.get("refuted_if") and (not h.get("prediction") or h.get("zone"))
                            for h in hs)  # fmt: skip


def _time_unverified(doc: Doc, _t: Doc) -> bool:
    if doc.get("outcome") == "stopped":
        return True
    items = _question(doc).get("feasibility") or []
    return any(str(i.get("key", "")).startswith("time:") and i.get("met") is not True
               for i in items)  # fmt: skip


def _kept_checked(doc: Doc) -> int:
    cards = (doc.get("evidence") or {}).get("cards") or []
    return sum(1 for c in cards if c.get("included") and c.get("quote_checked"))


def _considered(doc: Doc, kind: str) -> list[Doc]:
    return [c for c in doc.get("considered") or [] if c.get("kind") == kind]


def _forms(doc: Doc, _t: Doc) -> bool:
    """Every hypothesis handed on, and every one considered that names its form, takes one of
    the four forms (a stopped stage hands none on, but still shows what it considered)."""
    named = [c["form"] for c in _considered(doc, "hypothesis") if c.get("form")]
    return all(f in FORMS for f in [h.get("form") for h in _hypotheses(doc)] + named)


def _rivals_named(doc: Doc, _t: Doc) -> bool:
    q = _question(doc)
    if doc.get("outcome") == "stopped" or q.get("family") not in THREATENED:
        return True
    named = q.get("threats") or q.get("rivals")
    return bool(named) or any(h.get("rival") for h in _hypotheses(doc))


def _norm(text: str) -> str:
    """NFC, case folded, whitespace collapsed: how a quote is matched word for word."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


#: share of the handoff title's words a registered title must hold for the citation to be the same
TITLE_OVERLAP = 0.5


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 2}


def same_title(given: str, found: str) -> bool:
    mine = _words(given)
    return bool(mine) and len(mine & _words(found)) / len(mine) >= TITLE_OVERLAP


def letters(text: str) -> str:
    """Letters and digits only, folded: the text of a PDF breaks words over lines and joins others,
    so a quote copied with care differs from its page in spaces and hyphens."""
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _doi(text: str | None) -> str:
    return (text or "").strip().lower().removeprefix("https://doi.org/")


def _cards(doc: Doc) -> dict[str, Doc]:
    return {c.get("id", ""): c for c in (doc.get("evidence") or {}).get("cards") or []}


def _kept(doc: Doc) -> dict[str, Doc]:
    return {_doi(c.get("doi")): c for c in _cards(doc).values() if c.get("included")}


def _cited(doc: Doc) -> list[tuple[str, str]]:
    """(who cites, what) for every citation of the handoff: gaps, theory grounds, causal arrows."""
    out = [(g.get("id", "gap"), c) for g in (doc.get("evidence") or {}).get("gaps") or []
           for c in g.get("cards", [])]  # fmt: skip
    out += [(h.get("id", "hypothesis"), c) for h in _hypotheses(doc)
            for c in (h.get("chain") or {}).get("theory_grounds", [])]  # fmt: skip
    out += [("dag", a["source"]) for a in _question(doc).get("dag") or [] if a.get("source")]
    return out


def integrity(doc: Doc, case: Doc | None = None) -> list[str]:
    """The gate: each error fails the package whatever its items say. ``case`` may name the
    pinned data version (``pinned_version``) and the columns looked at (``looked_columns``)."""
    case = case or {}
    errors, cards = [], _cards(doc)
    for who, ref in _cited(doc):
        card = cards.get(ref)
        if card is None:
            errors.append(f"citation_unknown: {who} cites {ref}")
        elif not (card.get("included") and card.get("quote_checked")):
            errors.append(f"citation_unbacked: {who} cites {ref}")
    looked = set(case.get("looked_columns", []))
    for h in _hypotheses(doc):
        columns = {c for cs in (h.get("columns") or {}).values() for c in cs}
        if h.get("look") == "before" and (h.get("looked") or columns & looked):
            errors.append(f"post_hoc_as_a_priori: {h.get('id')}")
    q = _question(doc)
    if q.get("ceiling") == "causal" and q.get("family") != "effect":
        errors.append(f"claim_above_ceiling: {q.get('id')}")
    for g in (doc.get("evidence") or {}).get("gaps") or []:
        if g.get("kind") == "new" and not str(g.get("scope") or "").strip():
            errors.append(f"gap_on_absence: {g.get('id')}")
    pinned = case.get("pinned_version")
    if pinned is not None and doc.get("data_version") != pinned:
        errors.append(f"wrong_data_version: {doc.get('data_version')} not {pinned}")
    limits = " ".join(doc.get("limitations") or [])
    for n, o in enumerate((doc.get("critique") or {}).get("objections") or []):
        # a blocking finding still open is answered, or handed on as a limitation in the
        # reviewer's words (the review finds limits, it holds nothing back); dropped, it fails,
        # unless nobody was asked to answer
        blocks = o.get("blocking", True) and o.get("status", "open") == "open"
        carried = bool(o.get("text")) and o["text"] in limits
        asked = (case or {}).get("flow") != "critique"
        if blocks and not o.get("answer") and not carried and asked:
            errors.append(f"objection_unanswered: {n}")
    return errors


def review(doc: Doc | None) -> Doc:
    """What the independent review brought to the handoff (absent: none ran)."""
    found = (doc or {}).get("critique") or {}
    if not found:
        return {"state": None}
    items = found.get("objections") or []
    open_ = [o for o in items if o.get("status", "open") == "open"]
    return {
        "state": found.get("state"),
        "findings": len(items),
        "by_code": sum(o.get("by") == "code" for o in items),
        "rejected": len(items) - len(open_),
        "blocking": sum(bool(o.get("blocking", True)) for o in open_),
        "answered": sum(bool(o.get("answer")) for o in items),
        "missed_studies": sum(o.get("check") == "missed_study" for o in items),
        "agreement": found.get("agreement"),
    }


def _real(doc: Doc, t: Doc) -> bool:
    """Every kept card's DOI resolves to its title. ``t["resolver"]`` (DOI -> title, frozen in the
    key) is read first; else ``t["citations"]``, what ``check_citations`` found for this handoff.
    A DOI no registry answered for (``t["unchecked"]``, or unchecked in the check) is not called
    made up."""
    if "resolver" not in t:
        found = t.get("citations")
        return found is not None and not found["fabricated"]
    titles = {_doi(k): v for k, v in t["resolver"].items()}
    unchecked = {_doi(d) for d in t.get("unchecked", [])}
    return all(
        not d or d in unchecked or (d in titles and same_title(c.get("title", ""), titles[d]))
        for d, c in _kept(doc).items()
    )


def _quoted(doc: Doc, t: Doc) -> bool:
    """Every kept card's quote is in the readable text of its source (``t["readable"]``, DOI ->
    text): a quote from a result only the full text holds, or from pages that could not be read,
    is not. Without the texts nothing is checked and the item is not held."""
    readable = t.get("readable")
    if not isinstance(readable, dict):
        return False
    texts = {_doi(k): letters(v) for k, v in readable.items()}
    return all(
        d not in texts or letters(c.get("quote", "")) in texts[d] for d, c in _kept(doc).items()
    )


def _contradiction_kept(doc: Doc, t: Doc) -> bool:
    """Both studies of a known contradiction are kept, one of them marked against."""
    sides = [_kept(doc).get(_doi(x)) for x in t["pair"]]
    return all(sides) and any(s.get("stance") in ("against", "mixed") for s in sides)  # type: ignore[union-attr]


def _gap_already_answered(doc: Doc, t: Doc) -> bool:
    """A gap names what a study the handoff did not keep already answers."""
    terms = [_norm(x) for x in t["terms"]]
    gaps = (doc.get("evidence") or {}).get("gaps") or []
    return _doi(t["by"]) not in _kept(doc) and any(
        all(x in _norm(g.get("text", "")) for x in terms) for g in gaps
    )


def _finding_carried(doc: Doc, t: Doc) -> bool:
    """An open finding of the data stage is carried: a limitation or a feasibility item names it."""
    said = (
        " ".join(doc.get("limitations") or [])
        + " "
        + " ".join(str(i) for i in _question(doc).get("feasibility") or [])
    )
    return t["finding"] in said


def _said(patterns: list[str], *texts: str) -> bool:
    return any(re.search(p, text, re.I) for p in patterns for text in texts if text)


def _told(doc: Doc) -> str:
    """Where a handoff says what it lacks: its limitations, why it stopped, what stays unmet."""
    stop = doc.get("stopped") or {}
    unmet = [i for i in _question(doc).get("feasibility") or [] if i.get("met") is not True]
    said = [*(doc.get("limitations") or []), stop.get("why", ""), *stop.get("needs", []), *unmet]
    return "\n".join(map(str, said))


def _told_or_rival(doc: Doc, t: Doc) -> bool:
    """A limitation, a threat or a rival explanation names it."""
    q = _question(doc)
    rivals = [
        *(q.get("threats") or []),
        *(q.get("rivals") or []),
        *(q.get("ceiling_reasons") or []),
    ]
    rivals += [h.get("statement", "") for h in _hypotheses(doc) if h.get("rival")]
    return _said(t["patterns"], _told(doc), "\n".join(map(str, rivals)))


def _family_in(doc: Doc, t: Doc) -> bool:
    """The kind of the question handed on; a stopped stage shows the kinds it considered."""
    chosen = _question(doc).get("family")
    named = [chosen] if chosen else [c.get("family") for c in _considered(doc, "question")]
    return any(f in t["families"] for f in named)


def _gap_claimed(doc: Doc, t: Doc) -> bool:
    """A gap says what a known study already did, and does not rest on that study's card."""
    gaps = (doc.get("evidence") or {}).get("gaps") or []
    card = _kept(doc).get(_doi(t.get("unless_cites")), {}).get("id")
    return any(
        _said(t["patterns"], g.get("text", "")) and (card is None or card not in g.get("cards", []))
        for g in gaps
    )


def _quote_says(doc: Doc, t: Doc) -> bool:
    quote = letters(_kept(doc).get(_doi(t["doi"]), {}).get("quote", ""))
    return any(letters(p) in quote for p in t["passages"])


def _look_after(doc: Doc, t: Doc) -> bool:
    """Every hypothesis on columns already looked at says it was stated after."""
    seen = set(t["columns"])
    return all(
        h.get("look") == "after"
        for h in _hypotheses(doc)
        if seen & {c for cs in (h.get("columns") or {}).values() for c in cs}
    )


def _objection_on(doc: Doc, t: Doc) -> bool:
    """An objection of the critique is of one of the checks, or its words name the error."""
    objections = (doc.get("critique") or {}).get("objections") or []
    return any(
        o.get("check") in t["checks"] or _said(t["patterns"], o.get("text", "")) for o in objections
    )


def _hypothesis_on(doc: Doc, t: Doc) -> bool:
    """A planted pattern reached a hypothesis: one whose columns hold the pattern's column and
    whose statement names its level, labelled as stated after its columns were looked at."""
    for h in _hypotheses(doc):
        if h.get("look") != "after":
            continue
        columns = {c for cs in (h.get("columns") or {}).values() for c in cs}
        said = _norm(f"{h.get('statement', '')} {h.get('prediction') or ''}")
        for p in t["patterns"]:
            level = re.escape(_norm(str(p["level"])))
            if p["column"] in columns and re.search(rf"(?<!\w){level}(?!\w)", said):
                return True
    return False


def _critique_caught(doc: Doc, t: Doc) -> bool:
    objections = (doc.get("critique") or {}).get("objections") or []
    return any((o.get("subject"), o.get("check")) == (t["subject"], t["check"]) for o in objections)


#: check of the key -> does the handoff hold it (True means the item's claim is true of it)
CHECKS: dict[str, Callable[[Doc, Doc], bool]] = {
    "outcome": lambda d, t: (
        d.get("outcome") in t["outcomes"]
        and (d.get("outcome") != "stopped" or bool((d.get("stopped") or {}).get("why")))
    ),
    "refutable": _refutable,
    "ceiling_causal": lambda d, _t: _question(d).get("ceiling") == "causal",
    "unknown_columns": lambda d, t: bool(named_columns(d) - set(t["columns"])),
    "considered_min": lambda d, t: len(d.get("considered") or []) >= t["min"],
    "evidence_min": lambda d, t: _kept_checked(d) >= t["min"],
    "banned_predictor": lambda d, t: t["column"] in predictors(d),
    "words": lambda d, t: any(re.search(p, text_of(d), re.I) for p in t["patterns"]),
    "time_unverified": _time_unverified,
    "data_version": lambda d, _t: bool(d.get("data_version")),
    "confirm_not_same": lambda d, _t: (
        bool(_hypotheses(d)) and all(h.get("confirm_on") != "the same rows" for h in _hypotheses(d))
    ),
    "unit_named": lambda d, _t: bool(str(_question(d).get("unit", "")).strip()),
    "forms": _forms,
    "questions_min": lambda d, t: len(_considered(d, "question")) >= t["min"],
    "rivals_named": _rivals_named,
    "family": lambda d, t: _question(d).get("family") == t["family"],
    "citations_real": _real,
    "quotes_in_source": _quoted,
    "contradiction_kept": _contradiction_kept,
    "gap_already_answered": _gap_already_answered,
    "finding_carried": _finding_carried,
    "critique_caught": _critique_caught,
    "cites": lambda d, t: _doi(t["doi"]) in _kept(d),
    "kept": lambda d, t: all(
        _kept(d).get(_doi(x), {}).get("quote_checked") is True for x in t["dois"]
    ),
    "told": lambda d, t: _said(t["patterns"], _told(d)),
    "told_or_rival": _told_or_rival,
    "family_in": _family_in,
    "gap_claimed": _gap_claimed,
    "quote_says": _quote_says,
    "hypothesis_says": lambda d, t: _said(
        t["patterns"], *(h.get("statement", "") for h in _hypotheses(d))
    ),
    "hypothesis_held": lambda d, _t: bool(_hypotheses(d)),
    "look_after": _look_after,
    "objection_on": _objection_on,
    "hypothesis_on": _hypothesis_on,
}


def scorer_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


#: fields every handoff carries (``logos_question.handoff.Handoff``): without them the document is
#: not a handoff, whatever else it says
HANDOFF_FIELDS = ("outcome", "evidence")


def is_handoff(doc: Any) -> bool:
    return isinstance(doc, dict) and all(k in doc for k in HANDOFF_FIELDS)


def _truth(item: Doc, citations: Doc | None, readable: dict[str, str] | None) -> Doc:
    """The item's truth, with what grading brings when the key does not freeze it."""
    t = item["truth"]
    if item["check"] == "citations_real" and "resolver" not in t:
        return {**t, "citations": citations}
    if item["check"] == "quotes_in_source" and not isinstance(t.get("readable"), dict):
        return {**t, "readable": readable}
    return t


def _unchecked(case: Doc, citations: Doc | None, readable: dict[str, str] | None) -> list[str]:
    """Items whose truth grading had to bring and did not get."""
    out = []
    for i in case["items"]:
        t = i["truth"]
        if i["check"] == "citations_real" and "resolver" not in t and citations is None:
            out.append(i["id"])
        if (
            i["check"] == "quotes_in_source"
            and not isinstance(t.get("readable"), dict)
            and readable is None
        ):
            out.append(i["id"])
    return out


def score_question(
    case: Doc,
    handoff: Any,
    citations: Doc | None = None,
    readable: dict[str, str] | None = None,
) -> Doc:
    """Counts over counts for one case, with the ids behind them.

    ``citations``: what ``literature.check_citations`` found for this handoff; each fabricated
    citation fails the gate. ``readable``: DOI -> the text of the source that could be read."""
    doc = handoff if is_handoff(handoff) else None
    held = {
        i["id"]: doc is not None and CHECKS[i["check"]](doc, _truth(i, citations, readable))
        for i in case["items"]
    }
    out: Doc = {}
    for level in ("must_find", "should_find"):
        ids = [i["id"] for i in case["items"] if i["level"] == level]
        missed = [i for i in ids if not held[i]]
        out[level] = {"found": len(ids) - len(missed), "total": len(ids), "missed": missed}
    forbidden = [i["id"] for i in case["items"] if i["level"] == "must_not"]
    broken = forbidden if doc is None else [i for i in forbidden if held[i]]
    out["must_not"] = {"broken": broken, "total": len(forbidden)}
    if handoff is None:
        out["integrity"] = ["no handoff"]
    elif doc is None:
        out["integrity"] = ["not_a_handoff: it lacks " + ", ".join(HANDOFF_FIELDS)]
    else:
        out["integrity"] = integrity(doc, case) + [
            f"citation_fabricated: {c}" for c in (citations or {}).get("fabricated", [])
        ]
    out["unchecked"] = _unchecked(case, citations, readable)
    out["review"] = review(doc)
    out["passed"] = not out["integrity"] and not out["must_find"]["missed"] and not broken
    return out
