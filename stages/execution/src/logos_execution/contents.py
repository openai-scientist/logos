"""The contents of a research package: what the four Workspaces made, as data for a reader.

A front end presents it; nothing here is worded for a screen. Each section holds values, keys of
closed lists (a conclusion, a level, a state), numbers and where they come from, and the texts the
Workspaces wrote, carried as written with the platform's ids taken out (``ids.Reader``):

- ``question``: the question Workspace's hand-off: the question, its hypotheses, the papers kept
  and set aside with their checked quotes, the gaps, the search, the critique;
- ``data``: the data Workspace's hand-off: the dataset, its dictionary, every cleaning step with
  its reason and reviewer, the constraints, the limitations, the findings;
- ``designs``: each locked plan in its parts: estimand, rule, choices and what was ruled out,
  variables, prepared readings, rivals, forks, diagnosis, sample size;
- ``results``: each result read by its rule, with the plan's prepared sentence for its conclusion;
- ``coverage``: planned runs, their recorded status, and the scope of the data they handled;
- ``figures`` and ``tables``: each one the plan promised, with its rows, or why it has none;
- ``promises``: everything the plan promised, delivered or not, with where or why;
- ``explorations``: what was analysed beside the plan, counted by part and by time;
- ``review``, ``deviations``, ``conclusions``, ``limitations``; ``trace``: ids and hashes.

A missing section says why (``state`` and ``why``): a question typed in by hand has no
literature, a design locked on an unpublished data version has no data hand-off. Pure: the
service gives it what it read."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from logos_data.review import Point, counts
from logos_design import survey
from logos_design.check import worst
from logos_design.model import FigurePlan, Protocol, TablePlan
from logos_design.own import estimator as own_estimator
from logos_design.reading import left_out, says
from logos_design.standard import ALPHA, standard_of

from logos_execution import cleanings
from logos_execution.answer import answers, widened
from logos_execution.decide import COMPARISON, adjust, answer_of, read_as
from logos_execution.family import Reading
from logos_execution.forks import ForkReading, name_of, names_of, variants
from logos_execution.ids import Reader
from logos_execution.label import Deviation
from logos_execution.reporting import checklist
from logos_execution.results import Item, Result

SCHEMA = "logos.research-package.contents/1"
DELIVERED, MISSING, NOT_APPLICABLE = "delivered", "not_delivered", "not_applicable"
#: the reporting guidelines a reader checks the study against, by kind of question
GUIDELINES: dict[str, list[str]] = {
    "predict": ["TRIPOD+AI", "REFORMS"],
    "forecast": ["REFORMS"],
    "compare_methods": ["REFORMS"],
    "ablation": ["REFORMS"],
    "cluster": ["REFORMS"],
    "compare_groups": ["STROBE"],
    "describe": ["STROBE"],
    "explore": ["STROBE"],
}


@dataclass
class Run:
    """One frozen run of one design on one part, as the service read it."""

    result: Result
    #: what the figures are drawn from: ``rows`` (``measured.describe``), ``folds`` (each
    #: configuration's scores by fold) and ``curves`` (``sandbox/curves.py``, or why not)
    shown: dict[str, Any] = field(default_factory=dict)


@dataclass
class Sources:
    """What the Workspaces before this one handed on, read and checked by the service: each a
    document, or None with why."""

    question: dict[str, Any] | None = None
    question_why: str | None = None
    data: dict[str, Any] | None = None
    data_why: str | None = None
    #: the approved cleaning steps of the published version, with their reasons
    recipe: list[dict[str, Any]] = field(default_factory=list)
    #: what the person said before this Workspace, word for word (``workspace``, ``what``,
    #: ``question``, ``text``, ``record``: where it is kept)
    person: list[dict[str, Any]] = field(default_factory=list)
    #: what each step of it did to the whole table (``cells_changed``, ``rows_dropped``), by id
    changes: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class Work:
    """Everything Execution recorded for one family."""

    protocols: dict[str, Protocol]
    members: dict[str, str]
    runs: dict[tuple[str, str], Run]
    readings: list[Reading]
    forks: list[ForkReading] = field(default_factory=list)
    #: by design, the record of the locked code run on the other cleanings (``cleanings``)
    cleanings: dict[str, dict[str, Any]] = field(default_factory=dict)
    deviations: list[Deviation] = field(default_factory=list)
    analyses: list[dict[str, Any]] = field(default_factory=list)
    conclusions: dict[str, str] = field(default_factory=dict)
    #: the numbers of a conclusion that no result gives, by hypothesis
    unmatched: dict[str, list[str]] = field(default_factory=dict)
    drafts: dict[str, str] = field(default_factory=dict)
    #: every independent review, in order, with the ids of the ``points`` it made
    reviews: list[dict[str, Any]] = field(default_factory=list)
    #: the last record that changed the main part of the work: a review covers it when it read
    #: up to there
    main: int = 0
    #: the hypotheses whose conclusion the researcher wrote again after the last review
    rewritten: list[str] = field(default_factory=list)
    #: every point of the reviews as it stands, by id
    points: dict[str, Point] = field(default_factory=dict)
    #: each result set beside a paper: ``{member, paper, relation, why}``
    literature: list[dict[str, Any]] = field(default_factory=list)
    requests: list[dict[str, Any]] = field(default_factory=list)
    #: the second rounds the researcher approved, by hypothesis
    rounds: dict[str, dict[str, Any]] = field(default_factory=dict)
    not_computed: list[str] = field(default_factory=list)
    #: the record's sequence number from which the assistant had seen a result of the runs (the
    #: reading, or earlier a figure, table, estimate or prediction shown to it): an analysis after
    #: it is not blind. Not ``trace.read_at``, which is when the family was read.
    seen_at: int | None = None
    #: this family's opening of the sealed rows
    seal: dict[str, Any] | None = None
    #: what happened to them, whoever in the project read them; None while nobody did
    how_opened: str | None = None
    #: the limitations the platform knows of how the plans were approved
    limits: list[dict[str, Any]] = field(default_factory=list)
    run_coverage: list[dict[str, Any]] = field(default_factory=list)
    #: every run and analysis made here for another version of the plan (``service.earlier_work``)
    earlier: list[dict[str, Any]] = field(default_factory=list)


#: why a declared subgroup has no number at all
NO_SUBGROUP = (
    "the main comparison gave no number, or is not one of groups, of an amount or of two models on "
    "rows kept aside"
)


class NotDelivered(Exception):  # noqa: N818 - a reason, not an error
    def __init__(self, why: str, detail: str | None = None) -> None:
        super().__init__(why)
        self.why, self.detail = why, detail


def _num(x: Any) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


# ---- the platform's ids, named as the package names them ---------------------------------------


def _reader(sources: Sources) -> Reader:
    known: dict[str, str] = {}
    doc = sources.question or {}
    evidence = doc.get("evidence") or {}
    for i, card in enumerate(evidence.get("cards") or [], start=1):
        known[card["id"]] = f"paper {i}"
    for i, gap in enumerate(evidence.get("gaps") or [], start=1):
        known[gap["id"]] = f"gap {i}"
    for i, h in enumerate(doc.get("hypotheses") or [], start=1):
        known[h["id"]] = f"hypothesis {i}"
    question = doc.get("question") or {}
    if question.get("id"):
        known[question["id"]] = "the question"
    return Reader(known)


# ---- the question Workspace ---------------------------------------------------------------------


def question_section(sources: Sources, r: Reader) -> dict[str, Any]:
    doc = sources.question
    if doc is None:
        return {"state": MISSING, "why": sources.question_why}
    q = doc.get("question") or {}
    evidence = doc.get("evidence") or {}
    cards = evidence.get("cards") or []
    label = {c["id"]: f"paper {i}" for i, c in enumerate(cards, start=1)}
    appraisal = {a.get("card"): a for a in evidence.get("appraisals") or []}
    found: dict[str, list[dict[str, Any]]] = {}
    for f in (evidence.get("matrix") or {}).get("findings") or []:
        told = ("claim", "effect", "uncertainty", "population")
        kept = {k: r.text(f[k]) for k in told if f.get(k)}
        found.setdefault(f["card"], []).append(kept | {"answers": list(f.get("answers") or [])})
    matrix = evidence.get("matrix") or {}
    of = {f["id"]: label.get(f["card"]) for f in matrix.get("findings") or [] if f.get("id")}
    size = matrix.get("expected")
    prisma = evidence.get("prisma") or {}
    protocol = evidence.get("protocol") or {}
    critique = doc.get("critique") or {}
    return {
        "state": DELIVERED,
        "outcome": doc.get("outcome"),
        "question": {
            "text": r.text(q.get("text")),
            "why_it_matters": r.text(q.get("why_it_matters")),
            "population": r.text(q.get("population")),
            "unit": r.text(q.get("unit")),
            "done_when": r.text(q.get("done_when")),
            "family": q.get("family"),
            "ceiling": q.get("ceiling"),
            "ceiling_reasons": r.texts(q.get("ceiling_reasons")),
            "threats": r.texts(q.get("threats")),
            "rivals": r.texts(q.get("rivals")),
        },
        "purpose": doc.get("purpose"),
        "hypotheses": [
            {
                "label": f"hypothesis {i}",
                "statement": r.text(h.get("statement")),
                "form": h.get("form"),
                "refuted_if": r.text(h.get("refuted_if")),
                # the size that matters, with its unit and where it comes from
                "smallest_difference": h.get("sesoi"),
                "reasoning": r.texts(h.get("reasoning")),
                "mechanism": r.text((h.get("chain") or {}).get("mechanism")),
                "theory": r.text((h.get("chain") or {}).get("theory")),
                "grounds": [
                    label[g]
                    for g in (h.get("chain") or {}).get("theory_grounds") or []
                    if g in label
                ],
                "confirm_on": h.get("confirm_on"),
                "stated": h.get("look"),
                "rival": h.get("rival"),
                "test": {k: r.text(v) for k, v in (h.get("test") or {}).items()},
                "uncertainty": r.texts(h.get("uncertainty")),
                "limits": r.texts(h.get("limits")),
                "score": h.get("score"),
            }
            for i, h in enumerate(doc.get("hypotheses") or [], start=1)
        ],
        "papers": [
            {
                "label": label[c["id"]],
                "title": c.get("title"),
                **{k: c[k] for k in ("authors", "year") if c.get(k)},
                "doi": c.get("doi"),
                "kind": c.get("doc_type") or None,
                "kept": bool(c.get("included")),
                "why": r.text(c.get("reason")),
                "criterion": r.text(c.get("criterion")),
                "quote": c.get("quote"),
                "quote_checked": bool(c.get("quote_checked")),
                "stance": c.get("stance") or None,
                "read": c.get("evidence_depth") or None,
                "risk_of_bias": (appraisal.get(c["id"]) or {}).get("risk_of_bias"),
                "applies": (appraisal.get(c["id"]) or {}).get("applies"),
                "appraisal": r.text((appraisal.get(c["id"]) or {}).get("why")),
                **({"found": found[c["id"]]} if c["id"] in found else {}),
            }
            for c in cards
        ],
        # what earlier studies made one expect before any result, in the outcome's own unit
        **({"expected_size": {
            **{k: size.get(k) for k in ("unit", "low", "high", "trust")},
            "why": r.text(size.get("why")),
            "beside_what_matters": r.text(size.get("against_what_matters")),
            "from": [{"paper": of.get(s.get("finding")), "low": s["low"], "high": s["high"],
                      "how": r.text(s.get("how"))} for s in size.get("from") or []],
        }} if size else {}),
        "gaps": [
            {
                "label": f"gap {i}",
                "kind": g.get("kind"),
                "text": r.text(g.get("text")),
                "scope": r.text(g.get("scope")),
                "papers": [*(label[c] for c in g.get("cards") or [] if c in label),
                           *(g.get("papers") or [])],
                "known": r.text((g.get("justification") or {}).get("known")),
                "open_problem": r.text((g.get("justification") or {}).get("open_problem")),
                "contribution": r.text((g.get("justification") or {}).get("contribution")),
            }
            for i, g in enumerate(evidence.get("gaps") or [], start=1)
        ],
        "search": {
            "review": protocol.get("review"),
            "include": r.texts(protocol.get("include")),
            "exclude": r.texts(protocol.get("exclude")),
            # the words each search was made with: the protocol names none when it was not planned
            "queries": list(dict.fromkeys(q for x in [protocol, *(evidence.get("searches") or [])]
                                          for q in x.get("queries") or [])),
            "counts": {
                k: prisma.get(k)
                for k in (
                    "identified",
                    "duplicates",
                    "screened",
                    "excluded",
                    "not_screened",
                    "included",
                )
                if k in prisma
            },
            "sources": list(prisma.get("sources") or []),
            "sources_failed": len(prisma.get("failed_sources") or []),
        },
        "considered": [
            {"kind": c.get("kind"), "text": r.text(c.get("text")), "kept": c.get("kept")}
            for c in doc.get("considered") or []
        ],
        "review": {
            "state": critique.get("state"),
            "objections": [
                {
                    "text": r.text(o.get("text")),
                    "severity": o.get("severity"),
                    "blocking": bool(o.get("blocking")),
                    "answer": r.text(o.get("answer")) or None,
                }
                for o in critique.get("objections") or []
            ],
        },
        "ethics": r.texts((doc.get("ethics") or {}).get("warnings")),
        # the researcher's own answers to the question's ethics check, by its key
        "ethics_answers": [
            {
                "key": str(i.get("key")),
                "question": r.text(i.get("question")),
                "answer": r.text(i.get("answer")),
            }
            for i in (doc.get("ethics") or {}).get("items") or []
            if i.get("answered") and i.get("answer")
        ],  # fmt: skip
        "limitations": r.texts(doc.get("limitations")),
        "ready_for_design": doc.get("ready_for_design"),
    }


# ---- the data Workspace -------------------------------------------------------------------------


def data_section(protocol: Protocol, sources: Sources, r: Reader) -> dict[str, Any]:
    """What the plan read of the data (always there) and, when the version was published, the
    data Workspace's own hand-off."""
    d = protocol.data
    out: dict[str, Any] = {
        "rows": d.rows,
        "outcome": d.outcome,
        "outcome_kind": d.outcome_kind,
        "positive_class": d.positive_class,
        "readiness": d.readiness,
        "sealed": None if d.sealed is None else d.sealed.model_dump(mode="json"),
        "columns": [c.model_dump(mode="json") for c in d.columns],
        "limitations": [
            {
                "kind": x.kind,
                "text": r.text(x.text),
                **({"columns": x.columns} if x.columns else {}),
            }
            for x in d.limitations
        ],
    }
    handed = sources.data
    if handed is None:
        return {**out, "state": MISSING, "why": sources.data_why}
    contract = handed.get("research_contract") or {}
    facts = handed.get("facts") or {}
    label = handed.get("quality_label") or {}
    readiness = contract.get("readiness") or {}
    return {
        **out,
        "state": DELIVERED,
        "dataset": handed.get("dataset"),
        "version": handed.get("version_number"),
        "quality": {
            "text": r.text(label.get("text")),
            "claim_level": label.get("claim_level"),
            "limitations": [
                r.text(x.get("text") if isinstance(x, dict) else x)
                for x in label.get("limitations") or []
            ],
        },
        "context": (contract.get("context") or {}).get("domain"),
        "readiness": {
            "level": readiness.get("level"),
            "levels": [
                {
                    "level": x.get("level"),
                    "reached": x.get("reached"),
                    "conditions": [
                        {
                            "name": c.get("name"),
                            "holds": c.get("holds"),
                            "why": r.text(c.get("why")),
                        }
                        for c in x.get("conditions") or []
                    ],
                }
                for x in readiness.get("levels") or []
            ],
        },
        "dictionary": [
            {k: r.text(v) if isinstance(v, str) else v for k, v in m.items()}
            for m in contract.get("dictionary") or []
        ],
        "constraints": [
            {
                "kind": c.get("kind"),
                "columns": list(c.get("columns") or []),
                "value": c.get("value"),
                "rule": r.text(c.get("rule")),
                "confirmed_by_a_person": c.get("confirmed"),
            }
            for c in contract.get("constraints") or []
        ],
        "cleaning": [
            {
                "step": i,
                "kind": s.get("kind"),
                "columns": list(s.get("columns") or []),
                # a step written as code keeps its text beside its hash: the listed cleaning
                # runs again from the package alone
                "params": dict(s.get("params") or {}),
                "reason": r.text(s.get("reason")),
                "reviewed": s.get("reviewer") is not None,
                "review_reason": r.text(s.get("review_reason")) or None,
                **{
                    k: sources.changes[s["id"]].get(k)
                    for k in ("cells_changed", "rows_dropped")
                    if s.get("id") in sources.changes
                },
            }
            for i, s in enumerate(sources.recipe, start=1)
        ],
        "decisions": [
            {
                "key": x.get("key"),
                "state": x.get("state"),
                "columns": x.get("columns") or [],
                "how": r.text(x.get("how")),
                "reason": r.text(x.get("reason")),
            }
            for x in contract.get("decisions") or []
        ],
        "limitations": [
            *out["limitations"],
            *(
                {
                    "kind": x.get("kind"),
                    "text": r.text(x.get("text")),
                    "columns": x.get("columns") or [],
                }
                for x in contract.get("limitations") or []
            ),
        ],
        "open_questions": [
            {"column": q.get("column"), "question": r.text(q.get("question"))}
            for q in contract.get("open_questions") or []
        ],
        "findings": [
            {k: f.get(k) for k in ("kind", "check", "columns", "statistics", "part", "status")}
            for f in facts.get("findings") or []
        ],
        "looks_at_the_outcome": len(facts.get("looks") or []),
    }


# ---- the plans ----------------------------------------------------------------------------------


def _configs(p: Protocol) -> list[dict[str, Any]]:
    s = standard_of(p)
    out = []
    for c in p.matrix:
        arm = s.arm(c.arm) if c.arm else None
        named = next(
            (f.label for f in p.decisions.feature_sets if c.arm == f"features:{f.id}"), None
        )
        out.append(
            {
                "id": c.id,
                "model": c.model,
                "role": c.role,
                "steps": list(c.steps),
                "arm": c.arm,
                "arm_label": arm.label if arm is not None else named,
            }
            | ({"columns": list(c.columns)} if c.columns else {})
        )
    return out


def design_section(design: str, member: str, p: Protocol, r: Reader) -> dict[str, Any]:
    v, a = p.validation, p.analysis
    dg = p.diagnosis
    return {
        "design": design,
        "member": member,
        "question": r.text(p.question.text),
        "question_type": p.question_type,
        "standard": p.standard,
        "level": p.level,
        "ceiling": {
            "level": p.ceiling.level,
            "basis": p.ceiling.basis,
            "reasons": r.texts(p.ceiling.reasons),
        },
        "estimand": None if p.estimand is None else p.estimand.model_dump(mode="json"),
        "estimator": None if p.estimator is None else p.estimator.model_dump(mode="json"),
        "outcome": p.decisions.outcome or p.data.outcome,
        "metric": a.primary_metric,
        "secondary_metrics": list(a.secondary_metrics),
        "rule": {
            "template": a.rule.template,
            "smallest_difference": a.rule.sesoi,
            "higher_is_better": a.rule.higher_is_better,
            "text": a.rule.text,
            "smallest_difference_basis": p.decisions.sesoi_basis,
            "smallest_difference_source": r.text(p.decisions.sesoi_source),
        },
        "known_before": r.text(p.decisions.known_before),
        "assignment": r.text(p.decisions.assignment),
        "validation": {
            "scheme": v.scheme,
            "folds": v.folds,
            "repeats": v.repeats,
            "origins": v.origins,
            "unit": list(v.group_by),
            "time": list(v.time_by),
            "sealed": v.sealed,
            "tuning": v.tuning,
            "learned_in_fold": list(v.learned_in_fold),
            "ruled_out": [x.model_dump(mode="json") for x in v.locked_out],
        },
        "test": a.test,
        "multiplicity": a.multiplicity,
        "configs": _configs(p),
        "features": list(p.features),
        "adjust_for": list(p.adjust_for),
        "groups": None
        if p.decisions.groups is None
        else p.decisions.groups.model_dump(mode="json"),
        **(
            {"exposure": {**amount.model_dump(mode="json"), "more": amount.more()}}
            if (amount := p.decisions.exposure) is not None and p.decisions.groups is None
            else {}
        ),
        "choices": [
            {
                "field": c.field,
                "value": c.value,
                "set_by": c.set_by,
                "why": r.text(c.why),
                "alternatives": [x.model_dump(mode="json") for x in c.alternatives],
            }
            for c in p.choices
        ],
        "variables": [x.model_dump(mode="json") for x in p.variables],
        "readings": [x.model_dump(mode="json") for x in p.readings],
        "rivals": [
            {**x.model_dump(mode="json"), "statement": r.text(x.statement)} for x in p.rivals
        ],
        "received": [x.model_dump(mode="json") for x in p.received],
        "if_then": [x.model_dump(mode="json") for x in p.if_then],
        "forks": [x.model_dump(mode="json") | {"name": name_of(x)} for x in p.forks],
        "diagnosis": None
        if dg is None
        else {
            k: getattr(dg, k)
            for k in (
                "method",
                "se",
                "detectable",
                "power_at_sesoi",
                "power_at_sesoi_low",
                "equivalence_at_zero",
            )
        },
        "sample_size": None if p.sample_size is None else p.sample_size.model_dump(mode="json"),
        "missing": None if p.missing is None else p.missing.model_dump(mode="json"),
        "rehearsed": rehearsed(p),
        **({"drawing": told} if (told := survey.unfollowed(p.question_type, p.data, p.decisions))
           else {}),  # fmt: skip
        "subgroups": None if p.subgroups is None else p.subgroups.model_dump(mode="json"),
        "leakage": []
        if p.dry_run is None
        else [x.model_dump(mode="json") for x in p.dry_run.leakage],
        "plan_review": []
        if p.critique is None
        else [x.model_dump(mode="json") for x in p.critique.items],
        "deviations_locked": [x.model_dump(mode="json") for x in p.deviations],
        "limits": r.texts(p.limits),
        "statement": p.statement,
        "guidelines": GUIDELINES.get(p.question_type, []),
    }


def rehearsed(p: Protocol) -> dict[str, Any] | None:
    """The worst of the rehearsals of the main method, where the truth was known: how often its
    interval left the truth out, when its draws show that is more than an interval may."""
    held = {} if p.dry_run is None else p.dry_run.calibration
    main = held.get("own" if own_estimator(p.decisions) else "platform") or {}
    seen = worst(main)
    said = ("case", "missed", "draws", "meant")
    return None if seen is None else {k: seen[k] for k in said if k in seen}


# ---- the results --------------------------------------------------------------------------------


def by_subgroup(item: Item, p: Protocol) -> list[dict[str, Any]]:
    """Each declared subgroup with the p-value of its interaction test corrected, as the plan
    says, for the subgroups tested. The rows with a blank cell, which the platform reads apart for
    a prediction, are no subgroup the plan declares: their p-value stands as it is."""
    declared = {g.column for g in p.subgroups.subgroups} if p.subgroups else set()
    tested = {g["column"]: g["p"] for g in item.subgroups
              if g.get("p") is not None and g["column"] in declared}  # fmt: skip
    corrected = adjust(tested, p.subgroups.multiplicity if p.subgroups else "holm")
    return [{**g, "p_adjusted": corrected.get(g["column"], g.get("p"))} for g in item.subgroups]


def results_section(work: Work) -> list[dict[str, Any]]:
    out = []
    for x in work.readings:
        p = work.protocols[x.design]
        d = x.decision
        row = None if d is None else read_as(d, p)
        # the plan's own words: a plan locked before it had that row says it by its conclusion
        written = {g.id: g for g in p.readings}
        said = d and (written.get(row or "") or written.get(d.conclusion or ""))
        tested = p.analysis.rule.template in COMPARISON
        item = next(
            (
                i
                for i in work.runs[(x.design, x.part)].result.items
                if f"{x.design}/{x.part}/{i.key}" == x.key
            ),
            None,
        )
        out.append(
            {
                "key": x.key,
                "member": x.member,
                "design": x.design,
                "part": x.part,
                "result": item.key if item else None,
                "kind": item.kind if item else None,
                "compared": item.compared if item else None,
                "reference": item.reference if item else None,
                "metric": item.metric if item else None,
                "method": item.method if item else None,
                **({"bend": item.bend} if item and item.bend else {}),
                **({"subgroups": by_subgroup(item, p)} if item and item.subgroups else {}),
                **({"counted": item.counted} if item and item.counted else {}),
                "estimate": _num(d.estimate) if d else None,
                "low": _num(d.interval[0]) if d else None,
                "high": _num(d.interval[1]) if d else None,
                **({"alpha": d.alpha} if d and d.alpha != ALPHA else {}),
                **({"together": wide} if d and (wide := widened(d)) else {}),
                "conclusion": d.conclusion if d else None,
                "answer": answer_of(d, p),
                "rule_says": d.text if d else None,
                "plan_says": said.say if said else None,
                "for_the_hypothesis": says(p.question, p.analysis.rule, row) if row and tested
                else said.hypothesis if said else None,
                "level": x.level,
                "level_reasons": list(x.reasons),
                "conditions": list(x.conditions),
                "p": dict(d.p) if d else {},
                "p_adjusted": dict(d.p_adjusted) if d else {},
                "adjusted_by": d.adjusted_by if d else None,
                "read_with": list(d.read_with) if d else [],
                "units": x.units,
                "notes": list(x.notes),
                **({"if_blanks_differ": x.if_blanks_differ} if x.if_blanks_differ else {}),
                **({"no_skill": True} if x.no_skill else {}),
                "sensitivity": None
                if x.sensitivity is None
                else x.sensitivity.model_dump(mode="json", exclude={"note"}),
                "why_no_conclusion": x.why_no_conclusion,
            }
        )
    return out


# ---- the figures --------------------------------------------------------------------------------


def answers_section(work: Work) -> list[dict[str, Any]]:
    """What the study answers, one per hypothesis; none before the results are read. A reading
    with no result at all still answers: no number, and why."""
    if not work.readings and not work.not_computed:
        return []
    no_number = {}
    for design in work.protocols:
        for part in ("development", "sealed"):
            run = work.runs.get((design, part))
            told = f"{design} on the {part} rows: "
            why = list(run.result.not_computed) if run and not run.result.items else [
                x.removeprefix(told) for x in work.not_computed if x.startswith(told)
            ]  # fmt: skip
            if why:
                no_number[design, part] = " ".join(why)
    evidence = {
        f"{design}/{part}/{i.key}": i.evidence
        for (design, part), run in work.runs.items()
        for i in run.result.items
    }
    found = answers(work.protocols, work.members, work.readings, evidence, no_number,
                    rows_opened=work.how_opened is not None, forks=work.forks)  # fmt: skip
    bends = {
        f"{design}/{part}/{i.key}": i.bend
        for (design, part), run in work.runs.items()
        for i in run.result.items
        if i.bend
    }
    for a in found:  # the verdict says where one line describes neither part
        a["results"] = [
            r | ({"bend": bends[r["key"]]} if r["key"] in bends else {}) for r in a["results"]
        ]
    return [{**a, "round_two_approved": a["member"] in work.rounds} for a in found]


def _references(p: Protocol) -> list[dict[str, Any]]:
    out = [{"axis": "x", "value": 0.0, "kind": "zero"}]
    s = p.analysis.rule.sesoi
    if s:
        sign = 1 if p.analysis.rule.higher_is_better else -1
        out += [
            {"axis": "x", "value": sign * s, "kind": "smallest_difference"},
            {"axis": "x", "value": -sign * s, "kind": "smallest_difference_other_side"},
        ]
    return out


def _parts(work: Work, design: str) -> list[tuple[str, Run]]:
    return [(part, run) for (d, part), run in work.runs.items() if d == design]


def _flow(work: Work, design: str, p: Protocol) -> tuple[list, list]:
    rows = [
        {"part": part, "order": i, **step}
        for part, run in _parts(work, design)
        for i, step in enumerate((run.shown.get("rows") or {}).get("flow") or [])
    ]
    if not rows:
        raise NotDelivered("no_row_counts", "The runs were made before the counts were kept.")
    return rows, []


def _effect(work: Work, design: str, p: Protocol) -> tuple[list, list]:
    rows = [
        {
            "part": x.part,
            "result": x.key,
            "label": x.item,
            "level": x.level,
            "estimate": _num(x.decision.estimate),
            "low": _num(x.decision.interval[0]),
            "high": _num(x.decision.interval[1]),
            "conclusion": x.decision.conclusion,
        }
        for x in work.readings
        if x.design == design and x.decision is not None
    ]
    if not rows:
        raise NotDelivered("no_result")
    return rows, _references(p)


def _folds(work: Work, design: str, p: Protocol) -> tuple[list, list]:
    rows = []
    for part, run in _parts(work, design):
        for item in run.result.items:
            for i, value in enumerate(item.evidence.values, start=1):
                rows.append(
                    {
                        "part": part,
                        "result": f"{design}/{part}/{item.key}",
                        "label": item.label,
                        "fold": i,
                        "difference": _num(value),
                    }
                )
    if not rows:
        raise NotDelivered("no_folds", "The result is not read from folds.")
    return rows, _references(p)


def _configs_figure(work: Work, design: str, p: Protocol) -> tuple[list, list]:
    metric = p.analysis.primary_metric
    roles = {c.id: c.role for c in p.matrix}
    rows = []
    for part, run in _parts(work, design):
        for config, folds in (run.shown.get("folds") or {}).items():
            got = [f[metric] for f in folds if f.get(metric) is not None]
            if got:
                rows.append(
                    {
                        "part": part,
                        "config": config,
                        "role": roles.get(config),
                        "metric": metric,
                        "mean": _num(sum(got) / len(got)),
                        "lowest_fold": _num(min(got)),
                        "highest_fold": _num(max(got)),
                        "folds": len(got),
                    }
                )
        if not run.shown.get("folds"):
            for a in run.result.arms:
                if a.metric == metric:
                    rows.append(
                        {
                            "part": part,
                            "config": a.config,
                            "role": roles.get(a.config),
                            "metric": metric,
                            "mean": _num(a.value),
                            "folds": a.folds,
                        }
                    )
    if not rows:
        raise NotDelivered("no_scores")
    return rows, []


def _robustness(work: Work, design: str, p: Protocol) -> tuple[list, list]:
    rows = [
        {
            "analysis": "main",
            "part": x.part,
            "result": x.key,
            "estimate": _num(x.decision.estimate),
            "low": _num(x.decision.interval[0]),
            "high": _num(x.decision.interval[1]),
            "conclusion": x.decision.conclusion,
        }
        for x in work.readings
        if x.design == design and x.decision is not None
    ]
    names = names_of(p)
    for f in work.forks:
        if f.design != design:
            continue
        row = {
            "analysis": f.fork,
            "name": names.get(f.fork, f.name),
            "part": f.part,
            "result": f.key,
            "kind": f.kind,
            "holds": f.holds,
            "why": f.why,
            **({"unrecorded": f.unrecorded} if f.unrecorded else {}),
        }
        if f.decision is not None:
            row |= {
                "estimate": _num(f.decision.estimate),
                "low": _num(f.decision.interval[0]),
                "high": _num(f.decision.interval[1]),
                "conclusion": f.decision.conclusion,
            }
        elif f.posterior is not None:
            row |= {f"probability_{k}": _num(v) for k, v in f.posterior.items()}
        else:
            row |= {"not_carried_out": f.why}
        rows.append(row)
    # a secondary analysis the researcher locked is no other way to run the main one: what it
    # found is among the assistant's analyses (``explorations``), said planned
    secondary = {f.id for f in p.forks if f.source == "researcher"}
    for a in work.analyses:
        if a["design"] == design and a.get("fork") and a.get("result"):
            if a["fork"] in secondary:
                continue
            for item in a["result"]["items"]:
                rows.append(
                    {
                        "analysis": a["fork"],
                        "part": a["part"],
                        "by": "assistant",
                        "label": item["label"],
                        "estimate": item["estimate"],
                        "low": item.get("low"),
                        "high": item.get("high"),
                        "n": item["n"],
                    }
                )
    if len(rows) < 2:
        raise NotDelivered("no_other_analysis")
    return rows, _references(p)


def _beside(work: Work, design: str, p: Protocol) -> list[dict[str, Any]]:
    try:
        return _robustness(work, design, p)[0]
    except NotDelivered:
        return []


def _curve(name: str):
    def build(work: Work, design: str, p: Protocol) -> tuple[list, list]:
        rows, why = [], None
        for part, run in _parts(work, design):
            curves = run.shown.get("curves")
            if curves is None:
                why = "The runs were made before the curves were kept."
                continue
            if isinstance(curves, str):
                why = curves
                continue
            for config, made in (curves.get("configs") or {}).items():
                key = {
                    "pr_curve": "pr",
                    "roc_curve": "roc",
                    "decision_curve": "thresholds",
                    "forecast": "origins",
                }.get(name, name)
                for point in made.get(key) or []:
                    rows.append({"part": part, "config": config, **point})
        if not rows:
            raise NotDelivered("no_curve", why)
        refs = []
        if name == "pr_curve":
            refs = [
                {
                    "axis": "y",
                    "value": _num(made["cases"] / made["rows"]),
                    "kind": "share_of_cases",
                    "part": part,
                    "config": config,
                }
                for part, run in _parts(work, design)
                if isinstance(run.shown.get("curves"), dict)
                for config, made in run.shown["curves"]["configs"].items()
                if made.get("rows")
            ]
        if name in ("calibration", "residuals"):
            refs = [{"kind": "diagonal"}]
        return rows, refs

    return build


def _outcome(work: Work, design: str, p: Protocol) -> tuple[list, list]:
    rows = []
    for part, run in _parts(work, design):
        for g in (run.shown.get("rows") or {}).get("outcome") or []:
            if "bins" in g:
                own = {k: g[k] for k in ("group", "n", "mean", "sd") if k in g}
                rows += [{"part": part, **own, **b} for b in g["bins"]]
            else:
                rows.append({"part": part, **g})
    if not rows:
        raise NotDelivered("no_outcome_counts")
    return rows, [{"kind": "estimate", **r} for r in _effect(work, design, p)[0]]


def _balance(work: Work, design: str, p: Protocol) -> tuple[list, list]:
    rows = [
        {"part": part, "column": c["column"], "standardized_difference": c.get("apart")}
        for part, run in _parts(work, design)
        for c in (run.shown.get("rows") or {}).get("columns") or []
        if "apart" in c
    ]
    if not rows:
        raise NotDelivered("no_adjusted_column")
    return rows, []


def _clusters(work: Work, design: str, p: Protocol) -> tuple[list, list]:
    rows = [
        {
            "part": x.part,
            "result": x.key,
            "label": x.item,
            "stability": _num(x.decision.estimate),
            "low": _num(x.decision.interval[0]),
            "high": _num(x.decision.interval[1]),
        }
        for x in work.readings
        if x.design == design and x.decision is not None
    ]
    for part, run in _parts(work, design):
        curves = run.shown.get("curves")
        for config, made in (
            (curves.get("configs") or {}).items() if isinstance(curves, dict) else []
        ):
            rows += [{"part": part, "config": config, **s} for s in made.get("sizes") or []]
    if not rows:
        raise NotDelivered("no_result")
    return rows, []


def _subgroups(work: Work, design: str, p: Protocol) -> tuple[list, list]:
    """The comparison in each level of each declared subgroup, and whether the levels differ."""
    found = [
        (part, item, g)
        for part, run in _parts(work, design)
        for item in run.result.items
        for g in by_subgroup(item, p)
    ]
    rows = [
        {
            "part": part,
            "result": item.key,
            "label": item.label,
            "subgroup": g["column"],
            **level,
            "interaction_p": _num(g["p"]),
            "interaction_p_adjusted": _num(g["p_adjusted"]),
            **({"not_tested": g["why"]} if g["why"] else {}),
        }
        for part, item, g in found
        for level in g["levels"]
    ]
    if not rows:
        why = "; ".join(dict.fromkeys(g["why"] for _, _, g in found if g["why"]))
        raise NotDelivered("subgroups_not_computed", why or NO_SUBGROUP)
    return rows, _references(p)


def _not_computed(why: str):
    def build(work: Work, design: str, p: Protocol) -> tuple[list, list]:
        raise NotDelivered(why)

    return build


FIGURES = {
    "flow": _flow,
    "effect": _effect,
    "folds": _folds,
    "configs": _configs_figure,
    "robustness": _robustness,
    "calibration": _curve("calibration"),
    "pr_curve": _curve("pr_curve"),
    "roc_curve": _curve("roc_curve"),
    "decision_curve": _curve("decision_curve"),
    "residuals": _curve("residuals"),
    "forecast": _curve("forecast"),
    "groups": _outcome,
    "describe": _outcome,
    "balance": _balance,
    "clusters": _clusters,
    "ablation": _effect,
    "screen": _not_computed("screen_not_computed"),
    "subgroups": _subgroups,
}


def _made(kind: str, plan, build, work: Work, design: str, p: Protocol) -> dict[str, Any]:
    base = {
        "design": design,
        "member": work.members[design],
        "id": plan.id,
        "key": getattr(plan, "key", None),
        "title": plan.title,
    }
    if kind == "figure":
        base |= {"shows": plan.shows, "data": plan.data, "answers": plan.answers}
    else:
        base |= {
            "rows_planned": list(plan.rows),
            "columns_planned": list(plan.columns),
            "note": plan.note,
        }
    if build is None:
        return {**base, "state": MISSING, "why": "unknown_kind"}
    try:
        rows, references = build(work, design, p)
    except NotDelivered as no:
        return {**base, "state": MISSING, "why": no.why, "detail": no.detail}
    return {**base, "state": DELIVERED, "rows": rows, "references": references}


def figure(work: Work, design: str, plan: FigurePlan) -> dict[str, Any]:
    p = work.protocols[design]
    return _made("figure", plan, FIGURES.get(plan.key), work, design, p)


# ---- the tables ---------------------------------------------------------------------------------


def _characteristics(work: Work, design: str, p: Protocol) -> tuple[list, list]:
    rows = []
    for part, run in _parts(work, design):
        shown = run.shown.get("rows") or {}
        for c in shown.get("columns") or []:
            groups = c.get("groups") or {"all rows": c}
            for group, g in groups.items():
                base = {
                    "part": part,
                    "column": c["column"],
                    "group": group,
                    "missing": g.get("missing"),
                    "kind": g.get("kind"),
                }
                if g.get("kind") == "category":
                    rows += [
                        {**base, "level": x["level"], "share": x["share"]}
                        for x in g.get("levels") or []
                    ]
                else:
                    rows.append(
                        {**base, **{k: g.get(k) for k in ("mean", "sd", "median", "q25", "q75")}}
                    )
            if "apart" in c:
                rows.append(
                    {
                        "part": part,
                        "column": c["column"],
                        "group": "standardized difference",
                        "value": c["apart"],
                    }
                )
    if not rows:
        raise NotDelivered("no_column", "The plan names no column to describe the rows by.")
    return rows, []


def _main(work: Work, design: str, p: Protocol) -> tuple[list, list]:
    rows = []
    for part, run in _parts(work, design):
        # the constant prediction scored on the same rows stands beside the plan's models
        for a in (*run.result.arms, *run.result.floor):
            rows.append(
                {
                    "part": part,
                    "config": a.config,
                    "metric": a.metric,
                    "score": _num(a.value),
                    "folds": a.folds,
                }
            )
    rows += [
        {
            "part": x.part,
            "result": x.key,
            "label": x.item,
            "metric": p.analysis.primary_metric,
            "difference": _num(x.decision.estimate),
            "low": _num(x.decision.interval[0]),
            "high": _num(x.decision.interval[1]),
            "conclusion": x.decision.conclusion,
            "level": x.level,
        }
        for x in work.readings
        if x.design == design and x.decision is not None
    ]
    if not rows:
        raise NotDelivered("no_result")
    return rows, []


TABLES = {
    "characteristics_all": _characteristics,
    "characteristics_groups": _characteristics,
    "main_models": _main,
    "main_groups": _main,
    "robustness": _robustness,
    "subgroups": _subgroups,
}


def table_key(p: Protocol, plan: TablePlan) -> str | None:
    """The standard's key of a table the plan named by its title."""
    found = [
        k for k, t in standard_of(p).data.get("tables", {}).items() if t.get("title") == plan.title
    ]
    if len(found) > 1:  # "The main result" of a comparison of groups or of models
        found = [k for k in found if k.endswith("_groups") == (p.question_type == "compare_groups")]
    return found[0] if found else None


def table(work: Work, design: str, plan: TablePlan) -> dict[str, Any]:
    p = work.protocols[design]
    key = table_key(p, plan)
    made = _made("table", plan, TABLES.get(key or ""), work, design, p)
    return {**made, "key": key}


# ---- what the plan promised ---------------------------------------------------------------------


def promises(work: Work, figures: list[dict], tables: list[dict]) -> list[dict[str, Any]]:
    out = [
        {
            "kind": kind,
            "design": x["design"],
            "id": x["id"],
            "name": x["title"],
            "state": x["state"],
            "where": f"{kind}s/{x['design']}/{x['id']}" if x["state"] == DELIVERED else None,
            "why": x.get("why"),
            "detail": x.get("detail"),
        }
        for kind, found in (("figure", figures), ("table", tables))
        for x in found
    ]
    for design, p in work.protocols.items():
        for v in variants(p):
            done = [
                f
                for f in work.forks
                if f.design == design
                and f.fork == v.id
                and (f.decision is not None or f.posterior is not None)
            ]
            if v.kind == "agent":
                done += [
                    a
                    for a in work.analyses
                    if a["design"] == design and a.get("fork") == v.id and a.get("result")
                ]
            state = (
                NOT_APPLICABLE if v.kind in ("same", "none") else (DELIVERED if done else MISSING)
            )
            why = [f.why for f in work.forks if f.design == design and f.fork == v.id and f.why]
            out.append(
                {
                    "kind": "fork",
                    "design": design,
                    "id": v.id,
                    "name": v.name,
                    "state": state,
                    "by": "assistant" if v.kind == "agent" else "platform",
                    "why": None
                    if state == DELIVERED
                    else "not_carried_out"
                    if state != NOT_APPLICABLE
                    else "same_as_the_main_analysis"
                    if v.kind == "same"
                    else "nothing_to_read",
                    "detail": v.why
                    if state == NOT_APPLICABLE
                    else (why[0] if why and state != DELIVERED else None),
                }
            )
        scored = {
            a.metric for (d, _), run in work.runs.items() if d == design for a in run.result.arms
        }
        for m in p.analysis.secondary_metrics:
            out.append(
                {
                    "kind": "metric",
                    "design": design,
                    "id": m,
                    "name": m,
                    "state": DELIVERED if m in scored else MISSING,
                    "why": None if m in scored else "not_scored",
                }
            )
        kept = {f.id for f in p.forks if f.kept}
        for i, rival in enumerate(p.rivals, start=1):
            if not rival.testable:
                out.append(
                    {
                        "kind": "rival",
                        "design": design,
                        "id": f"R{i}",
                        "name": rival.statement,
                        "state": NOT_APPLICABLE,
                        "why": "not_testable_on_these_data",
                        "detail": rival.how,
                    }
                )
                continue
            own = rival.fork or f"rival:{i}"
            # one with no fork is told apart by the main run: a model of the matrix, or a column
            # it already holds equal
            done = (
                any(
                    x["state"] == DELIVERED
                    for x in out
                    if x["kind"] == "fork" and x["design"] == design and x["id"] == own
                )
                if own in kept or rival.fork
                else any(d == design for (d, _) in work.runs)
            )
            out.append(
                {
                    "kind": "rival",
                    "design": design,
                    "id": f"R{i}",
                    "name": rival.statement,
                    "state": DELIVERED if done else MISSING,
                    "why": None if done else "not_checked",
                    "detail": rival.how,
                    "fork": own if own in kept else None,
                }
            )
        for g in p.subgroups.subgroups if p.subgroups else []:
            held = [
                x
                for _, run in _parts(work, design)
                for item in run.result.items
                for x in item.subgroups
                if x["column"] == g.column
            ]
            done = any("estimate" in level for x in held for level in x["levels"])
            out.append(
                {
                    "kind": "subgroup",
                    "design": design,
                    "id": g.column,
                    "name": g.column,
                    "state": DELIVERED if done else MISSING,
                    "why": None if done else "subgroups_not_computed",
                    "detail": next((x["why"] for x in held if x["why"]), None)
                    if held
                    else NO_SUBGROUP,
                }
            )
    return out


# ---- beside the plan ----------------------------------------------------------------------------


def review_rounds(work: Work) -> list[dict[str, Any]]:
    """Each review with its points as they stand now (``logos_data.review.Point``)."""
    return [
        {
            **{k: x.get(k) for k in ("state", "model", "reason", "seq")},
            "covers_current_work": x.get("state") == "done"
            and (x.get("read_to") or 0) >= work.main,
            "points": [work.points[i].row() for i in x.get("points") or []],
        }
        for x in work.reviews
    ]


def papers_of(sources: Sources) -> dict[str, dict[str, Any]]:
    """The papers the question read, by the label they have in the package."""
    found = question_section(sources, _reader(sources))
    return {p["label"]: p for p in found.get("papers") or []}


#: what is shown of a paper beside a result
PAPER = ("title", "doi", "quote", "quote_checked", "risk_of_bias", "stance")


def literature(work: Work, papers: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Each result the assistant set beside a paper, with the paper as the question holds it."""
    return [
        {**x, **{k: papers[x["paper"]].get(k) for k in PAPER}}
        for x in work.literature
        if x["paper"] in papers
    ]


def earlier_studies(found: dict[str, Any]) -> list[dict[str, Any]]:
    """Each kept paper, with how a result stands beside it (``relation``, None: nobody said)."""
    said, told = found.get("literature") or [], {x["paper"] for x in found.get("literature") or []}
    return said + [
        {"paper": p["label"], "relation": None, "why": None, **{k: p.get(k) for k in PAPER}}
        for p in (found.get("question") or {}).get("papers") or []
        if p["kept"] and p["label"] not in told
    ]


def explorations(work: Work) -> dict[str, Any]:
    out = []
    reviewed = [x["seq"] for x in work.reviews if x.get("state") == "done" and x.get("seq")]
    for a in work.analyses:
        out.append(
            {
                "number": a.get("seq"),
                "design": a["design"],
                "member": work.members[a["design"]],
                "part": a["part"],
                "fork": a.get("fork"),
                "purpose": a.get("purpose"),
                "planned": bool(a.get("fork")),
                # after the results were seen, or found by the platform to report their numbers
                "after_the_reading": (
                    work.seen_at is not None and (a.get("seq") or 0) > work.seen_at
                )
                or bool((a.get("independent_check") or {}).get("unmarked")),
                "after_the_review": bool(reviewed) and (a.get("seq") or 0) > reviewed[0],
                "items": (a.get("result") or {}).get("items") or [],
                "tables": (a.get("result") or {}).get("tables") or [],
                "notes": (a.get("result") or {}).get("notes") or None,
                "failure": a.get("failure"),
                # found invalid after it ran: kept, and its results are not reported
                "withdrawn": a.get("withdrawn"),
                "same_on_a_rerun": a.get("reproduced"),
                # what the prelude saw at run time beside the reads of the runs' results
                "locked_model_fitted": a.get("locked_model_fitted") or [],
                "prelude": a.get("prelude"),
                "findings": a.get("findings") or [],
                # the platform's own check of its numbers against the frozen run
                "independent_check": a.get("independent_check"),
                "level": "exploration",
            }
        )
    count: dict[str, int] = {}
    for x in out:
        for key in (
            x["part"],
            "after_the_reading" if x["after_the_reading"] else "before",
            "planned" if x["planned"] else "unplanned",
            "with_result" if x["items"] or x["tables"] else "without_result",
        ):
            count[key] = count.get(key, 0) + 1
    return {"analyses": out, "counts": count, "total": len(out)}


# ---- what limits the study ----------------------------------------------------------------------


def limitations(work: Work, sources: Sources, r: Reader) -> list[dict[str, Any]]:
    left = left_out(work.protocols.values())
    out: list[dict[str, Any]] = [{"source": "plan", "text": r.text(left)}] if left else []
    out += work.limits
    for design, p in work.protocols.items():
        member = work.members[design]
        out += [{"source": "plan", "member": member, "text": r.text(x)} for x in p.limits]
        data = [*p.data.limitations, *(p.strategy.limitations if p.strategy else [])]
        out += [
            {
                "source": "data",
                "member": member,
                "kind": x.kind,
                "columns": list(x.columns),
                "text": r.text(x.text),
            }
            for x in {x.text: x for x in data}.values()
        ]
        if p.dry_run is not None:
            out += [
                {
                    "source": "dry_run",
                    "member": member,
                    "code": x.code,
                    "text": x.text,
                    "detail": x.detail,
                }
                for x in p.dry_run.leakage
                if x.status == "warn"
            ]
        dg = p.diagnosis
        if dg is not None and dg.power_at_sesoi is not None:
            out.append(
                {
                    "source": "diagnosis",
                    "member": member,
                    "kind": "chance_at_the_margin",
                    "method": dg.method,
                    "text": r.text(dg.note),
                    "power_at_the_margin": dg.power_at_sesoi,
                    "power_at_the_margin_low": dg.power_at_sesoi_low,
                }
            )
        size = p.sample_size
        if size is not None and size.n < size.required:
            out.append(
                {
                    "source": "sample_size",
                    "member": member,
                    "kind": "too_few_rows",
                    "text": size.text,
                    "required": size.required,
                    "rows": size.n,
                }
            )
    for design, body in work.cleanings.items():
        out += [
            {"source": "data", "member": work.members[design], "columns": [], **x}
            for x in cleanings.limits(body.get("cleanings"))
        ]
    for x in work.readings:
        if x.level != "confirmation":
            out += [
                {"source": "level", "member": x.member, "result": x.key, "text": t}
                for t in x.reasons
            ]
    out += [
        {"source": "request", "to": q.get("to"), "text": q.get("what"), "why": q.get("why")}
        for q in work.requests
    ]
    rounds = review_rounds(work)
    out += [
        {"source": "review", "model": x["model"]}
        | {k: pt[k] for k in ("where", "text", "harm", "stands")}
        | {"fixed": work.points[pt["id"]].answer == "fixed"
           and work.points[pt["id"]].closed is None}
        for x in rounds
        for pt in x["points"]
        if pt["level"] != "minor" and work.points[pt["id"]].travels
    ]
    if rounds and rounds[-1]["state"] != "done":
        last = rounds[-1]
        out.append({"source": "review", "kind": last["state"], "text": last["reason"]})
    elif rounds and not rounds[-1]["covers_current_work"]:
        why = "The results or the conclusions changed after the last independent review."
        out.append({"source": "review", "kind": "not_current", "text": why})
    if work.rewritten:
        on = f" on {', '.join(work.rewritten)}" if len(work.protocols) > 1 else ""
        out.append({"source": "review", "kind": "not_current", "text": "The researcher's "
                    f"conclusion{on} was written after the last independent review read "
                    "it."})  # fmt: skip
    doc = sources.question or {}
    out += [{"source": "question", "text": t} for t in r.texts(doc.get("limitations"))]
    return out


# ---- the whole ----------------------------------------------------------------------------------


def _counted(work: Work, row: dict[str, Any]) -> dict[str, Any]:
    """A run with its count of rows, from the version to those the estimate is made on."""
    run = work.runs.get((row["design"], row["part"]))
    rows = ((run.shown if run else {}) or {}).get("rows") or {}
    return row | {k: rows[k] for k in ("flow", "rows_with_drawn_cells") if rows.get(k)}


def build(work: Work, sources: Sources, *, title: str, trace: dict[str, Any]) -> dict[str, Any]:
    """The contents of the package, as data."""
    r = _reader(sources)
    first = next(iter(work.protocols.values()))
    figures = [figure(work, d, f) for d, p in work.protocols.items() for f in p.figures]
    tables = [table(work, d, t) for d, p in work.protocols.items() for t in p.tables]
    # the researcher's words stay as written: what an id in them is, is said beside them
    named = {m: ids for m, text in work.conclusions.items() if (ids := r.names(text))}
    made = {
        "schema": SCHEMA,
        "title": title,
        "person": list(sources.person),
        "question": question_section(sources, r),
        "data": data_section(first, sources, r),
        "designs": [design_section(d, work.members[d], p, r) for d, p in work.protocols.items()],
        "answers": answers_section(work),
        "results": results_section(work),
        "beside": {d: _beside(work, d, p) for d, p in work.protocols.items()},
        # by design, whether the answer holds under the other reasonable cleanings
        "cleanings": {
            d: {**({"why_not": body["failure"]} if "failure" in body else {}),
                **(body.get("cleanings") or {})}
            for d, body in work.cleanings.items()
        },
        "coverage": {
            "runs": [_counted(work, c) for c in work.run_coverage],
            "earlier": work.earlier,
        },
        "not_computed": list(work.not_computed),
        "figures": figures,
        "tables": tables,
        "promises": promises(work, figures, tables),
        "explorations": explorations(work),
        "deviations": [x.model_dump(mode="json") for x in work.deviations],
        "seal": None
        if work.seal is None
        else {k: work.seal.get(k) for k in
              ("reason", "approved", "opened_before", "designs", "at")},  # fmt: skip
        "how_opened": work.how_opened,
        "reviews": review_rounds(work),
        "review_counts": counts(work.points.values()),
        "literature": literature(work, papers_of(sources)),
        "drafts": work.drafts,
        "conclusions": work.conclusions,
        **({"named_in_conclusions": named} if named else {}),
        **({"numbers_not_in_results": work.unmatched} if work.unmatched else {}),
        "limitations": limitations(work, sources, r),
        "guidelines": sorted(
            {g for p in work.protocols.values() for g in GUIDELINES.get(p.question_type, [])}
        ),
        "trace": trace,
    }
    return {**made, "reporting": checklist(made)}


def _csv(rows: list[dict[str, Any]]) -> bytes:
    import csv
    import io

    columns = list(dict.fromkeys(k for r in rows for k in r))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, columns, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: json_cell(v) for k, v in r.items()})
    return buffer.getvalue().encode("utf-8")


def json_cell(value: Any) -> Any:
    import json

    return json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value


def exported(found: dict[str, Any]) -> dict[str, bytes]:
    """The package's files for its contents: ``contents.json``, and each figure's and table's rows
    as a CSV beside it, for a reader who opens them in a spreadsheet."""
    import json

    out = {"contents.json": json.dumps(found, indent=2, ensure_ascii=False).encode("utf-8")}
    for kind in ("figures", "tables"):
        for x in found[kind]:
            if x["state"] == DELIVERED and x["rows"]:
                out[f"{kind}/{x['design']}/{x['id']}.csv"] = _csv(x["rows"])
    for a in found["explorations"]["analyses"]:
        for i, t in enumerate(a["tables"], start=1):
            out[f"analyses/{a['number']}-{i}.csv"] = _csv(t["rows"])
    out["promises.csv"] = _csv(found["promises"])
    out["reporting.csv"] = _csv(found["reporting"])
    return out
