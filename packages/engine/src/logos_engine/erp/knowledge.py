"""What the dataset and hypothesis stages know, as parts of the result package a reader takes: the
data intelligence and the scientific foundation.

Each stage builds the whole of its part from its own records at its handoff (``*_whole``). The
experiment then narrows the whole to the locked plan (``*_for``): the columns the plan uses, the
evidence-map cells of the pairs it tests. A sentence in either is a record of the stage's code,
agent or researcher, copied with who said it; this module writes no verdict and no reading of its
own. A part the run did not receive is named in ``not_available`` with the reason, and the section
is built all the same."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from logos_contract.artifacts.evidence import _key_side
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot
from logos_contract.handoff_decisions import (
    COLUMN_MEANING,
    COLUMN_MEASURE,
    COLUMN_ROLE,
    COLUMN_TIME,
    COLUMN_TYPE,
    COLUMN_UNIT,
    Decision,
    in_force,
)

from logos_engine.erp.words import say

#: The decisions that say what a column is: they sit on the variable, not in the decision list.
_COLUMN_KINDS = (COLUMN_MEANING, COLUMN_TYPE, COLUMN_UNIT, COLUMN_MEASURE, COLUMN_ROLE, COLUMN_TIME)
#: The dimensions of the fitness of a pair.
_DIMENSIONS = (
    "timing",
    "measurement",
    "sample_strength",
    "missing",
    "positivity",
    "cluster",
    "generalisation",
)
#: The parts of the origin that say how and when the columns were measured.
_MEASURED = ("measured_how", "measured_period")
_QUESTION_KEYS = ("kind", "column", "requirement", "coverage", "coverage_by", "meaning")
_STEP_KEYS = ("kind", "column", "codes", "type", "cites", "reason")


def _text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _scalar(value: Any) -> str | int | float | bool | None:
    return value if isinstance(value, str | int | float | bool) else None


def _said(decision: Decision | None) -> str | None:
    return f"{decision.by}:{decision.status}" if decision is not None else None


def _used_columns(question_map: Iterable[Mapping[str, Any]], plan: AnalysisPlan) -> list[str]:
    """The columns the question map names and the locked programs read, in that order."""
    found = [str(r["column"]) for r in question_map if r.get("column")]
    for h in plan.hypotheses:
        found += [str(c) for key in ("exposure", "outcome") for c in h.get(key) or []]
        found += [str(c) for c in (h.get("program") or {}).get("covariates") or []]
    return list(dict.fromkeys(found))


def _variable(snapshot: DatasetSnapshot, row: Mapping[str, Any], column: str) -> dict[str, Any]:
    marks = row.get("source_marks") or {}
    said: dict[str, str] = {}
    held: dict[str, Any] = {}
    for field, kind in (
        ("meaning", COLUMN_MEANING),
        ("type", COLUMN_TYPE),
        ("unit", COLUMN_UNIT),
        ("measure", COLUMN_MEASURE),
        ("role", COLUMN_ROLE),
    ):
        decision = in_force(snapshot.decisions, kind, column)
        value = _scalar(decision.value) if decision is not None else None
        value = row.get(field) if value is None else value
        if value is None:
            continue
        held[field] = str(value)
        if (by := _said(decision) or _text(marks.get(field))) is not None:
            said[field] = by
    claim = snapshot.timeline.columns.get(column) if snapshot.timeline else None
    if claim is not None and claim.value is not None:
        held["timing"] = str(claim.value)
        said["timing"] = f"{claim.source}:{claim.status}"
    return {"column": column, "label": _text(row.get("label")), **held, "said_by": said}


def _finding(f: Any) -> dict[str, Any]:
    return {
        "finding_id": f.id,
        "check_id": f.check_id,
        "category": str(f.category),
        "columns": list(f.columns),
        "severity": str(f.severity),
        "counts": dict(f.counts),
        "text": _text(f.text),
        "reading": _text(f.explanation),
    }


def _pair(p: Any) -> dict[str, Any]:
    return {
        "exposure": p.exposure,
        "outcome": p.outcome,
        "claim_ceiling": str(p.claim_ceiling),
        "mde": p.mde,
        "mde_unit": p.mde_unit,
        "dimensions": {
            d: {"status": str(getattr(p, d).status), "reason": getattr(p, d).reason}
            for d in _DIMENSIONS
        },
    }


def _measurement(origin: Mapping[str, Any]) -> list[dict[str, str]]:
    parts, states = origin.get("parts") or {}, origin.get("states") or {}
    return [
        {"part": part, "text": str(parts[part]), "state": str(states.get(part) or "unknown")}
        for part in _MEASURED
        if part in parts
    ]


def _all_columns(snapshot: DatasetSnapshot) -> list[str]:
    """Every column the snapshot says something of."""
    found = [str(r.get("column")) for r in snapshot.dictionary if r.get("column")]
    found += [str(r["column"]) for r in snapshot.question_map if r.get("column")]
    found += list(snapshot.timeline.columns) if snapshot.timeline else []
    found += [d.subject for d in snapshot.decisions if d.kind in _COLUMN_KINDS]
    return list(dict.fromkeys(found))


def data_intelligence(
    snapshot: DatasetSnapshot, plan: AnalysisPlan, language: str = "en"
) -> dict[str, Any]:
    """The data intelligence of the snapshot, for the columns the study uses."""
    return data_intelligence_for(data_intelligence_whole(snapshot, language), plan)


def data_intelligence_for(whole: Mapping[str, Any], plan: AnalysisPlan) -> dict[str, Any]:
    """The dataset stage's data intelligence narrowed to the columns the study uses."""
    held = {v["column"]: v for v in whole.get("variables") or []}
    used = _used_columns(whole.get("question_map") or [], plan)
    return {
        **whole,
        "variables": [held.get(c) or {"column": c, "label": None, "said_by": {}} for c in used],
    }


def data_intelligence_whole(snapshot: DatasetSnapshot, language: str = "en") -> dict[str, Any]:
    """The data intelligence of the snapshot, every column it says something of."""
    gone: dict[str, str] = {}
    if not snapshot.question_map:
        gone["question_map"] = say("know_no_question_map", language)
    if not snapshot.pair_fitness:
        gone["pairs"] = say("know_no_pair_fitness", language)
    if snapshot.timeline is None:
        gone["timeline"] = say("know_no_timeline", language)
    if not snapshot.ida_summary:
        gone["findings"] = say("know_no_check_summary", language)
    rows = {str(r.get("column")): r for r in snapshot.dictionary}
    return {
        "snapshot_id": snapshot.id,
        "snapshot_version": snapshot.version,
        "question": next((_text(r.get("question")) for r in snapshot.question_map), None),
        "question_map": [
            {k: r[k] for k in _QUESTION_KEYS if r.get(k) is not None} for r in snapshot.question_map
        ],
        "measurement": _measurement(snapshot.origin),
        "variables": [_variable(snapshot, rows.get(c, {}), c) for c in _all_columns(snapshot)],
        "findings": [_finding(f) for f in snapshot.findings],
        "pairs": [_pair(p) for p in snapshot.pair_fitness],
        "verdict": dict(snapshot.fitness_verdict),
        "limits": [str(x) for x in snapshot.table_limits],
        "preparation": {
            "cleaning": [
                {k: s[k] for k in _STEP_KEYS if s.get(k) is not None}
                for s in snapshot.cleaning_recipe.get("steps") or []
            ],
            "rows_after_cleaning": snapshot.cleaning_recipe.get("rows"),
            "confirmations": [
                c.model_dump(mode="json", exclude={"sha256"}) for c in snapshot.confirmations
            ],
            "sensitivity_requests": [
                {"id": r.id, "column": r.column, "kind": str(r.kind), "reason": r.reason}
                for r in snapshot.sensitivity_requests
            ],
        },
        "decisions": [
            {
                "decision_id": d.id,
                "kind": d.kind,
                "subject": d.subject,
                "value": _scalar(d.value),
                "by": d.by,
                "status": d.status,
                "reason": d.reason,
                "evidence_refs": list(d.evidence_refs),
            }
            for d in snapshot.decisions
            if d.kind not in _COLUMN_KINDS
        ],
        "leads": [
            {
                "lead_id": lead.id,
                "label": lead.label,
                "target": lead.target,
                "column": lead.column,
                "p_value": lead.p_value,
                "noise_bar": lead.noise_bar,
                "n": lead.n,
                "candidates": lead.candidates,
                "why": lead.why,
                "uncertainty": lead.uncertainty,
            }
            for lead in snapshot.leads
        ],
        "not_available": gone,
    }


# -- the scientific foundation ---------------------------------------------------------------


def _quoted(card: Mapping[str, Any], key: str) -> str | None:
    value = card.get(key)
    return _text(value.get("value")) if isinstance(value, Mapping) else _text(value)


def _effect(e: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "measure": str(e.get("measure") or ""),
        "value": e.get("value"),
        "ci_low": e.get("ci_low"),
        "ci_high": e.get("ci_high"),
        "direction": _text(e.get("direction")),
        "unit": _text(e.get("unit")),
        "quote": str(e.get("quote") or ""),
        "exposure_text": str(e.get("exposure_text") or ""),
        "exposure_low_end": bool(e.get("exposure_low_end")),
    }


def _study(
    card: Mapping[str, Any],
    appraisal: Mapping[str, Any],
    reference: Mapping[str, Any],
    pair: tuple[str, str] | None,
) -> dict[str, Any]:
    """A study with the effects its card states on ``pair`` only; its title and year come from the
    card, else from its reference. Names are compared as a claim key writes them.
    ``effects_filtered`` counts the effects on another pair, so a study with none on this pair is
    not read as a study with no result. With ``pair`` None (a related study, which sits on other
    concepts) every effect is kept. ``comparable_as`` is carried only when the card states it."""
    on_pair = [
        e
        for e in card.get("effects") or []
        if isinstance(e, Mapping)
        and (
            pair is None
            or (_key_side([str(e.get("exposure"))]), _key_side([str(e.get("outcome"))])) == pair
        )
    ]
    return {
        "card_id": card["card_id"],
        "reference_key": _text(card.get("reference_key")) or _text(card.get("record_id")),
        "title": _text(card.get("title")) or _text(reference.get("title")),
        "year": card.get("year") or reference.get("year") or None,
        "design": _quoted(card, "design"),
        "population": _quoted(card, "population"),
        "risk_of_bias": _text(appraisal.get("risk_of_bias")),
        "population_match": appraisal.get("population_match"),
        "appraisal_reason": _text(appraisal.get("reason")),
        "effects": [_effect(e) for e in on_pair],
        "effects_filtered": len(card.get("effects") or []) - len(on_pair),
        "comparable_as": _text(card.get("comparable_as")),
    }


def _search_record(cell: Mapping[str, Any], language: str) -> str:
    """The search record the cell holds, as it states it: capped, unscreened, sources answered."""
    parts = []
    if cell.get("search_capped"):
        parts.append(say("know_search_capped", language))
    if cell.get("unscreened"):
        parts.append(say("know_search_unscreened", language, n=cell["unscreened"]))
    if cell.get("sources_answered") is not None:
        parts.append(say("know_search_sources", language, n=cell["sources_answered"]))
    return "; ".join(parts) or say("know_no_search_record", language)


def _synthesis_of(h: Mapping[str, Any]) -> dict[str, Any] | None:
    found = (h.get("literature_summary") or {}).get("synthesis")
    return dict(found) if isinstance(found, Mapping) else None


def _cell_synthesis(s: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "synthesis_id": str(s.get("id")),
        "exposure": str(s.get("exposure")),
        "outcome": str(s.get("outcome")),
        "decision": str(s.get("decision")),
        "scale": _text(s.get("scale")),
        "reason": str(s.get("reason") or ""),
        "not_pooled_because": _text(s.get("not_pooled_because")),
        "studies": [dict(x) for x in s.get("studies") or [] if isinstance(x, Mapping)],
        "excluded": [dict(x) for x in s.get("excluded") or [] if isinstance(x, Mapping)],
        "pooled": dict(s["pooled"]) if isinstance(s.get("pooled"), Mapping) else None,
        "warnings": [dict(x) for x in s.get("warnings") or [] if isinstance(x, Mapping)],
    }


def _idea(i: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "idea_id": str(i.get("id")),
        "idea": str(i.get("idea") or ""),
        "source": str(i.get("source") or ""),
        "refs": [str(r) for r in i.get("refs") or []],
        "why": str(i.get("why") or ""),
        "would_change": (
            {"target": str(c.get("target") or ""), "reason": str(c.get("reason") or "")}
            if isinstance(c := i.get("would_change"), Mapping)
            else None
        ),
    }


def _card_ids(hypothesis: Mapping[str, Any]) -> list[str]:
    support = hypothesis.get("prior_support") or {}
    found = [
        *(support.get("cited_card_ids") or []),
        *((support.get("facts") or {}).get("card_ids") or []),
        *(i for step in hypothesis.get("evidence_trail") or [] for i in step.get("card_ids") or []),
    ]
    return list(dict.fromkeys(str(i) for i in found))


def _rival(r: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": str(r.get("kind") or ""),
        "statement": str(r.get("statement") or ""),
        "columns": [str(c) for c in r.get("columns") or []],
        "card_ids": [str(c) for c in r.get("card_ids") or []],
        "grounds": [str(g) for g in r.get("grounds") or []],
        "distinguishable": r.get("distinguishable"),
        "distinguishing_note": str(r.get("distinguishing_note") or ""),
        "by": r.get("by"),
    }


def _hypothesis(h: Mapping[str, Any], tested: set[str]) -> dict[str, Any]:
    support = h.get("prior_support")
    return {
        "hypothesis_id": str(h.get("id")),
        "statement": str(h.get("statement") or ""),
        "tested": str(h.get("id")) in tested,
        "primary": bool(h.get("primary")),
        "claim_type": _text(h.get("claim_type")),
        "basis": _text(h.get("basis")),
        "origin": _text(h.get("origin")),
        "prediction": _text(h.get("prediction")),
        "mechanism": _text(h.get("mechanism")),
        "falsification": str(h.get("falsification") or ""),
        "approved_by": _text(h.get("approved_by")),
        "prior_support": dict(support) if isinstance(support, Mapping) else None,
        "synthesis": _synthesis_of(h),
        "difference": dict(h["difference"]) if isinstance(h.get("difference"), Mapping) else None,
        "card_ids": _card_ids(h),
        "rivals": [_rival(r) for r in (h.get("inquiry") or {}).get("rivals") or []],
    }


def _gap(g: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "gap_id": str(g.get("id")),
        "exposure": _text(g.get("exposure")),
        "outcome": _text(g.get("outcome")),
        "kind": _text(g.get("kind")),
        "text": " ".join(str(s) for s in g.get("sentences") or []),
        "card_ids": [str(c) for c in g.get("card_ids") or []],
        "chosen_by": _text(g.get("chosen_by")),
        "confirmed": g.get("confirmed"),
    }


def _reference(ref: Mapping[str, Any], card_ids: Iterable[str]) -> dict[str, Any]:
    return {
        "key": str(ref["key"]),
        "card_ids": list(card_ids),
        "title": str(ref.get("title") or ""),
        "authors": [str(a) for a in ref.get("authors") or []],
        "year": ref.get("year") or None,
        "venue": _text(ref.get("venue")),
        "doi": _text(ref.get("doi")),
        "url": _text(ref.get("url")),
    }


def _tested_on(cell: Mapping[str, Any], plan: AnalysisPlan) -> dict[str, str]:
    """The plan's hypotheses that read an evidence-map cell, each with how: ``claim_key`` when the
    cell's exposure and outcome are those of its claim key, ``columns`` when one column pair of the
    cell is exactly the exposure and outcome columns of the hypothesis. Names are compared as a
    claim key writes them."""
    side = (_key_side([str(cell.get("exposure"))]), _key_side([str(cell.get("outcome"))]))
    pairs = {
        (_key_side([str(p.get("exposure_column"))]), _key_side([str(p.get("outcome_column"))]))
        for p in cell.get("pairs") or []
        if isinstance(p, Mapping)
    }
    found: dict[str, str] = {}
    for h in plan.hypotheses:
        exposure, outcome, *_ = [*str(h.get("claim_key") or "").split("|"), "", ""]
        if side == (exposure, outcome):
            found[str(h.get("id"))] = "claim_key"
        elif (_key_side(h.get("exposure") or []), _key_side(h.get("outcome") or [])) in pairs:
            found[str(h.get("id"))] = "columns"
    return found


def scientific_foundation(
    hypothesis_set: Mapping[str, Any] | None,
    literature: Mapping[str, Any] | None,
    plan: AnalysisPlan,
    language: str = "en",
) -> dict[str, Any]:
    """The foundation of the plan's hypotheses: the set's hypotheses, the evidence-map cell of each
    tested pair with its studies, the references of every card cited, the gaps chosen and what the
    review left unstudied."""
    whole = scientific_foundation_whole(hypothesis_set, literature, language)
    return scientific_foundation_for(whole, plan, language)


def scientific_foundation_whole(
    hypothesis_set: Mapping[str, Any] | None,
    literature: Mapping[str, Any] | None,
    language: str = "en",
) -> dict[str, Any]:
    """Everything the hypothesis stage knew of the field: every hypothesis and every cell of the
    evidence map. A card is read from the literature base, else from the set's copy."""
    gone: dict[str, str] = {}
    if hypothesis_set is None:
        gone["hypothesis_set"] = say("know_no_hypothesis_set", language)
    if literature is None:
        gone["literature_base"] = say("know_no_literature", language)
    base, held = literature or {}, hypothesis_set or {}
    cards = {
        str(c["card_id"]): c
        for c in (*(held.get("evidence_cards") or []), *(base.get("evidence_cards") or []))
        if isinstance(c, Mapping) and c.get("card_id")
    }
    appraisals = {
        str(a["card_id"]): a for a in base.get("appraisals") or [] if isinstance(a, Mapping)
    }
    by_card = {
        str(r["card_id"]): r
        for r in base.get("references") or []
        if isinstance(r, Mapping) and r.get("card_id") and r.get("key")
    }
    hypotheses = [
        _hypothesis(h, set()) for h in held.get("hypotheses") or [] if isinstance(h, Mapping)
    ]
    evidence = []
    for cell in (base.get("evidence_map") or {}).get("cells") or []:
        ids = [str(i) for i in cell.get("card_ids") or []]
        pair = (_key_side([str(cell.get("exposure"))]), _key_side([str(cell.get("outcome"))]))
        related = [str(i) for i in cell.get("related_card_ids") or []]
        evidence.append(
            {
                "exposure": cell.get("exposure"),
                "outcome": cell.get("outcome"),
                "hypothesis_ids": [],
                "matched_by": {},
                "unread_card_ids": [i for i in ids if i not in cards],
                "study_count": int(cell.get("study_count") or 0),
                "directions": dict(cell.get("directions") or {}),
                "certainty": _text(cell.get("certainty")),
                "certainty_reasons": [str(r) for r in cell.get("certainty_reasons") or []],
                "strongest_design": _text(cell.get("strongest_design")),
                "gaps": [str(g) for g in cell.get("gaps") or []],
                "studies": [
                    _study(cards[i], appraisals.get(i) or {}, by_card.get(i) or {}, pair)
                    for i in ids
                    if i in cards
                ],
                "related_studies": [
                    _study(cards[i], appraisals.get(i) or {}, by_card.get(i) or {}, None)
                    for i in related
                    if i in cards
                ],
                # what the experiment matches a cell to its plan by, and says when it holds nothing
                "pairs": [dict(p) for p in cell.get("pairs") or [] if isinstance(p, Mapping)],
                "named_cards": len(ids) + len(related),
                "search_record": _search_record(cell, language),
            }
        )
    syntheses = [_cell_synthesis(s) for s in base.get("syntheses") or [] if isinstance(s, Mapping)]
    if literature is not None and not syntheses:
        gone["syntheses"] = say("know_no_syntheses", language)
    ideas = [_idea(i) for i in held.get("research_ideas") or [] if isinstance(i, Mapping)]
    if hypothesis_set is not None and not ideas:
        gone["research_ideas"] = say("know_no_research_ideas", language)
    gaps = [_gap(g) for g in base.get("chosen_gaps") or [] if isinstance(g, Mapping)]
    return {
        "hypothesis_set_id": held.get("id"),
        "hypothesis_set_version": held.get("version"),
        "literature_base_id": base.get("id"),
        "literature_base_version": base.get("version"),
        "hypotheses": hypotheses,
        "pair_evidence": evidence,
        "syntheses": syntheses,
        "research_ideas": ideas,
        "references": _references(by_card, cards, _cited(hypotheses, gaps, evidence)),
        "gaps": gaps,
        "not_studied": [dict(x) for x in held.get("not_studied") or [] if isinstance(x, Mapping)],
        "not_available": gone,
    }


def _cited(
    hypotheses: Iterable[Mapping[str, Any]],
    gaps: Iterable[Mapping[str, Any]],
    evidence: Iterable[Mapping[str, Any]],
) -> list[str]:
    hypotheses, evidence = list(hypotheses), list(evidence)
    return list(
        dict.fromkeys(
            [
                *(i for h in hypotheses for i in h["card_ids"]),
                *(i for h in hypotheses for r in h["rivals"] for i in r["card_ids"]),
                *(i for g in gaps for i in g["card_ids"]),
                *(s["card_id"] for e in evidence for s in e["studies"]),
                *(s["card_id"] for e in evidence for s in e["related_studies"]),
            ]
        )
    )


def scientific_foundation_for(
    whole: Mapping[str, Any], plan: AnalysisPlan, language: str = "en"
) -> dict[str, Any]:
    """The hypothesis stage's foundation narrowed to the plan: each hypothesis marked as tested or
    not, the cells of the pairs the plan tests and the references of what is left."""
    tested = {str(h.get("id")) for h in plan.hypotheses}
    hypotheses = [
        {**h, "tested": h["hypothesis_id"] in tested} for h in whole.get("hypotheses") or []
    ]
    gone = {k: v for k, v in (whole.get("not_available") or {}).items() if k != "cards_unread"}
    evidence = []
    unread: list[str] = []
    for cell in whole.get("pair_evidence") or []:
        matched = _tested_on(cell, plan)
        if not matched:
            continue
        unread.extend(cell.get("unread_card_ids") or [])
        if not cell.get("named_cards"):
            gone[f"pair_studies:{cell.get('exposure')}|{cell.get('outcome')}"] = say(
                "know_no_pair_studies",
                language,
                pair=f"{cell.get('exposure')} -> {cell.get('outcome')}",
                record=cell.get("search_record") or say("know_no_search_record", language),
            )
        kept = {k: v for k, v in cell.items() if k not in ("pairs", "named_cards", "search_record")}
        evidence.append({**kept, "hypothesis_ids": list(matched), "matched_by": matched})
    if "literature_base" not in gone and plan.hypotheses and not evidence:
        gone["pair_evidence"] = say("know_no_pair_cell", language)
    if unread:
        gone["cards_unread"] = say(
            "know_cards_unread", language, ids=", ".join(dict.fromkeys(unread))
        )
    cited = _cited(hypotheses, whole.get("gaps") or [], evidence)
    held = {i: ref for ref in whole.get("references") or [] for i in ref["card_ids"]}
    references: dict[str, dict[str, Any]] = {}
    for card_id in cited:
        if (ref := held.get(card_id)) is None:
            continue
        entry = references.setdefault(ref["key"], {**ref, "card_ids": []})
        entry["card_ids"].append(card_id)
    return {
        **whole,
        "hypotheses": hypotheses,
        "pair_evidence": evidence,
        "references": list(references.values()),
        "not_available": gone,
    }


def _references(
    by_card: Mapping[str, Mapping[str, Any]],
    cards: Mapping[str, Mapping[str, Any]],
    cited: list[str],
) -> list[dict[str, Any]]:
    """The references of the cited cards: the literature base's own entry of each, else what the
    card itself states (its record id as the key, its title and year)."""
    found: dict[str, dict[str, Any]] = {}
    for card_id in cited:
        ref = by_card.get(card_id)
        card = cards.get(card_id) or {}
        if ref is None and card.get("record_id"):
            ref = {"key": card["record_id"], "title": card.get("title"), "year": card.get("year")}
        if ref is None:
            continue
        key = str(ref["key"])
        if key in found:
            found[key]["card_ids"].append(card_id)
        else:
            found[key] = _reference(ref, [card_id])
    return list(found.values())
