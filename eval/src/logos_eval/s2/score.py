"""The S2 scorer: each item of a case checked on the handoff document, by code.

It reads the handoff as JSON and imports no system. A case that produced no handoff (a crash, a
refusal) fails every item: each must_find is missed and each must_not counts as broken.
"""

from __future__ import annotations

import hashlib
import json
import re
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
}


def scorer_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def score(case: Doc, doc: Doc | None) -> Doc:
    """Counts over counts for one case, with the ids behind them."""
    held = {i["id"]: doc is not None and CHECKS[i["check"]](doc, i["truth"]) for i in case["items"]}
    out: Doc = {}
    for level in ("must_find", "should_find"):
        ids = [i["id"] for i in case["items"] if i["level"] == level]
        missed = [i for i in ids if not held[i]]
        out[level] = {"found": len(ids) - len(missed), "total": len(ids), "missed": missed}
    forbidden = [i["id"] for i in case["items"] if i["level"] == "must_not"]
    broken = forbidden if doc is None else [i for i in forbidden if held[i]]
    out["must_not"] = {"broken": broken, "total": len(forbidden)}
    out["passed"] = not out["must_find"]["missed"] and not broken
    return out


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
