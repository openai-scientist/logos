"""The run's content events: what each stage found, sent as soon as its files hold it.

The kinds and their payloads are ``logos_contract.activity.hypothesis``. Everything here only
reads stage files: it never writes one, calls a model or decides anything. ``Workspace`` calls
:class:`Timeline` at three points:

* ``progress``: a science function announced part of its result (a card, a screened batch, a
  debate turn); the item goes out at once.
* ``done``: a stage's files passed their contract (or a step finished with them); everything the
  stage holds goes out. Items already sent with the same payload are dropped by
  ``RunContext.content``, so this only fills what progress did not send.
* ``reset``: a stage starts again from empty files; its earlier items are withdrawn.

A content item that cannot be built is logged and left out; it never fails the run.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator
from typing import Any

import yaml
from logos_contract.activity import ContentPayload
from logos_contract.activity import hypothesis as kinds
from logos_engine import RunContext

from logos_hypothesis.pipeline.contracts import normalise_margin
from logos_hypothesis.storage.artifacts import ArtifactStore

logger = logging.getLogger(__name__)

#: One content item: its model, its key and its fields (validated when it is sent).
Item = tuple[type[ContentPayload], str, dict[str, Any]]
Items = Iterator[Item]

#: Scored points per ``screen.scored`` event.
POINTS_PER_EVENT = 48
CARD_FIELDS = kinds.CARD_FIELDS


def scope_of(stage: int) -> str:
    """The content scope of a science stage: its items are withdrawn when it starts again."""
    return f"stage-{int(stage):02d}"


class Timeline:
    """Sends the content of one workspace's stage files through ``ctx.content``."""

    def __init__(self, ctx: RunContext, art: ArtifactStore, *, step_key: str | None = None):
        self.ctx = ctx
        self.art = art
        #: Set for a replayed step (the runner has not begun it); else the running step.
        self.step_key = step_key

    def progress(self, stage: int, kind: str, data: dict[str, Any]) -> None:
        build = _PROGRESS.get(kind)
        if build is not None:
            self._send(stage, lambda: build(self, int(stage), data))

    def done(self, stage: int) -> None:
        build = _DONE.get(int(stage))
        if build is not None:
            self._send(stage, lambda: build(self, int(stage)))

    def reset(self, stage: int) -> None:
        self.ctx.content_reset(scope_of(stage), step_key=self.step_key)

    def sent(self, stage: int) -> set[str]:
        return self.ctx.content_keys(scope_of(stage))

    def _send(self, stage: int, build: Callable[[], Items]) -> None:
        scope = scope_of(stage)
        try:
            items = list(build())
        except Exception:  # noqa: BLE001 - content never fails the run
            logger.exception("content of stage %s could not be built", stage)
            return
        for model, key, fields in items:
            try:
                payload = model.model_validate({"key": key, "scope": scope, **fields})
            except Exception:  # noqa: BLE001 - one bad item does not hold back the others
                logger.exception("content item %s of stage %s is invalid", key, stage)
                continue
            self.ctx.content(payload, step_key=self.step_key)


# -- shared helpers --------------------------------------------------------------------------


def _short(text: str, limit: int = 80) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0] or text[:limit]
    return cut.rstrip(",;:.") + "..."


def _citation(row: dict[str, Any]) -> str:
    """``Author et al., year`` of a paper record, else its cite key or title."""
    authors = row.get("authors") or []
    first = authors[0] if authors else None
    name = str(first.get("name", "")).split() if isinstance(first, dict) else []
    year = row.get("year") or "n.d."
    if not name:
        return str(row.get("cite_key") or row.get("title", ""))[:60]
    return f"{name[-1]} et al., {year}" if len(authors) > 1 else f"{name[-1]}, {year}"


def _citations(art: ArtifactStore) -> dict[str, str]:
    """The citation of each shortlisted paper (cards keep no authors)."""
    if not art.exists(5, "shortlist.jsonl"):
        return {}
    return {str(r["paper_id"]): _citation(r) for r in art.read_jsonl(5, "shortlist.jsonl")}


# -- stages 1-2 (understand) -----------------------------------------------------------------


def _goal(t: Timeline, stage: int) -> Items:
    goal = t.art.read_json(1, "goal.json")
    fields = (
        ("title", "Working title", goal.get("working_title")),
        ("problem", "Problem", goal.get("problem")),
        ("objective", "Objective", goal.get("objective")),
        ("scope", "Scope", goal.get("scope")),
        ("success", "Success criteria", "; ".join(goal.get("success_criteria") or [])),
    )
    for field, label, value in fields:
        if value:
            yield (
                kinds.GoalField,
                f"goal:{field}",
                {
                    "field": field,
                    "label": label,
                    "value": str(value),
                },
            )


def _problem_tree(t: Timeline, stage: int) -> Items:
    tree = t.art.read_json(2, "problem_tree.json")
    risks = [r for r in tree.get("risks") or [] if isinstance(r, dict)]
    for q in tree["sub_questions"]:
        sub_question = {
            "id": q["id"],
            "text": q["text"],
            "priority": q["priority"],
            "tests": q.get("tests") or "",
            "covers": q.get("covers") or [],
            "goal_link": q.get("goal_link"),
        }
        yield kinds.SubQuestionAdded, f"sq:{q['id']}", {"sub_question": sub_question}
        for r in risks:
            if r.get("sub_question_id") == q["id"]:
                risk = {
                    "id": r["id"],
                    "sq_id": r["sub_question_id"],
                    "text": r["text"],
                    "level": r["level"],
                }
                yield kinds.RiskAdded, f"risk:{r['id']}", {"risk": risk}
    e = t.art.read_json(2, "topic_evaluation.json")
    yield (
        kinds.TopicEvaluated,
        "topic",
        {
            "scores": {k: e[k] for k in ("novelty", "specificity", "feasibility")},
            "overall": e["overall"],
            "threshold": e.get("threshold"),
            "reasons": e.get("reasons") or {},
            "advice": e.get("suggestion") or "",
            "basis": e.get("basis") or "model judgement before any literature search",
            "waived": bool(e.get("threshold_waived")),
        },
    )


# -- stages 3-4 (search) ---------------------------------------------------------------------


def _search_plan(t: Timeline, stage: int) -> Items:
    plan = yaml.safe_load(t.art.read_text(3, "search_plan.yaml"))
    queries = t.art.read_json(3, "queries.json")["queries"]
    sources = t.art.read_json(3, "sources.json")["sources"]
    ids = {s["name"]: f"S{i}" for i, s in enumerate(plan["search_strategies"], 1)}
    for s in plan["search_strategies"]:
        strategy = {"id": ids[s["name"]], "title": s["name"], "why": s.get("rationale") or ""}
        yield kinds.SearchStrategy, f"strategy:{strategy['id']}", {"strategy": strategy}
        for q in queries:
            if q.get("strategy") == s["name"]:
                query = {"id": q["id"], "strategy_id": strategy["id"], "text": q["text"]}
                yield kinds.SearchQuery, f"query:{q['id']}", {"query": query}
    yield (
        kinds.SearchSources,
        "sources",
        {
            "sources": [{"id": s["id"], "name": s["name"]} for s in sources],
            "delay_ms": round(float(t.ctx.settings.literature_inter_query_delay_sec) * 1000),
        },
    )


def _hits(art: ArtifactStore, text: str, per_source: dict[str, Any]) -> Items:
    """What each source returned for one planned query (expansion queries have no cell)."""
    queries = {q["text"]: q["id"] for q in art.read_json(3, "queries.json")["queries"]}
    sources = {s["id"] for s in art.read_json(3, "sources.json")["sources"]}
    query_id = queries.get(text)
    if query_id is None:
        return
    for source, hits in per_source.items():
        if source in sources:
            yield (
                kinds.LiteratureBatch,
                f"hits:{query_id}:{source}",
                {
                    "query_id": query_id,
                    "source_id": source,
                    "hits": int(hits),
                },
            )


def _query(t: Timeline, stage: int, data: dict[str, Any]) -> Items:
    yield from _hits(t.art, str(data.get("text", "")), data.get("hits") or {})


def _merges(art: ArtifactStore, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Papers found as several records; the first record is the one whose metadata was kept."""
    names = {s["id"]: s["name"] for s in art.read_json(3, "sources.json")["sources"]}
    out = []
    for paper in candidates:
        records = paper.get("source_records") or []
        if len(records) < 2 or any(r.get("citations") is None for r in records):
            continue
        out.append(
            {
                "id": str(paper.get("paper_id") or records[0]["source_id"]),
                "title": paper["title"],
                "records": [
                    {
                        "source": names.get(r["provider"], r["provider"]),
                        "record_id": r["source_id"],
                        "citations": r["citations"],
                        "has_doi": bool(r.get("has_doi")),
                    }
                    for r in records
                ],
                "kept": names.get(records[0]["provider"], records[0]["provider"]),
                "kept_record": records[0]["source_id"],
            }
        )
    return out


def _collected(t: Timeline, stage: int) -> Items:
    meta = t.art.read_json(4, "search_meta.json")
    per_query = meta.get("per_query") or {}
    for text, per_source in per_query.items():
        yield from _hits(t.art, text, per_source)
    candidates = t.art.read_jsonl(4, "candidates.jsonl")
    merges = _merges(t.art, candidates)
    for m in merges:
        yield kinds.LiteratureMerged, f"merged:{m.pop('id')}", m
    stamped = all(
        r.get("citations") is not None for c in candidates for r in c.get("source_records") or []
    )
    extra = [q["text"] for q in meta.get("queries_used") or [] if q.get("origin") == "expansion"]
    yield (
        kinds.LiteratureCollected,
        "collected",
        {
            "raw": meta["raw"],
            "unique": meta["unique"],
            "duplicates": meta["duplicates"],
            # Duplicates that were not another source's record: a source returned the same record
            # to another query. Unknown for papers stored before records kept citations.
            "repeats": (
                meta["duplicates"] - sum(len(m["records"]) - 1 for m in merges) if stamped else None
            ),
            "expansion": {
                "queries": len(extra),
                "hits": sum(sum((per_query.get(q) or {}).values()) for q in extra),
            },
            "files": [
                {"name": "candidates.jsonl", "detail": f"{len(candidates)} papers"},
                {"name": "references.bib", "detail": f"{len(candidates)} entries"},
            ],
            "collected_at": meta.get("ts"),
            "per_source": meta.get("per_source") or {},
            "errors": meta.get("errors") or [],
        },
    )


# -- stage 5 (screen) ------------------------------------------------------------------------

_NOT_KEPT = ("rejected", "below_cutoff", "unscored", "prefiltered")


def _rejected(d: dict[str, Any]) -> Item:
    return (
        kinds.ScreenRejected,
        f"rejected:{d['paper_id']}",
        {
            "paper": {
                "id": d["paper_id"],
                "title": d.get("title") or "",
                "venue": d.get("venue") or "",
                "false_friend": d.get("false_friend") or "",
                "reason": d.get("reason") or "",
                "decision": d["decision"],
            }
        },
    )


def _points(rows: list[dict[str, Any]]) -> Items:
    points = [
        {"id": d["paper_id"], "relevance": d["relevance_score"], "quality": d["quality_score"]}
        for d in rows
        if d.get("relevance_score") is not None and d.get("quality_score") is not None
    ]
    for i in range(0, len(points), POINTS_PER_EVENT):
        chunk = points[i : i + POINTS_PER_EVENT]
        yield kinds.ScreenScored, f"points:{chunk[0]['id']}", {"points": chunk}


def _criteria(key: str, data: dict[str, Any]) -> Item:
    return (
        kinds.ScreenCriteria,
        key,
        {
            "rules": data.get("rules") or [],
            "relevance_min": data.get("min_relevance"),
            "quality_min": data.get("min_quality"),
            "candidates": data.get("candidates"),
        },
    )


def _screen_plan(t: Timeline, stage: int, data: dict[str, Any]) -> Items:
    phase = str(data.get("phase") or "")
    yield _criteria(f"criteria:{phase}" if phase else "criteria", data)
    for d in data.get("prefiltered") or []:
        yield _rejected(d)


def _screen_batch(t: Timeline, stage: int, data: dict[str, Any]) -> Items:
    rows = data.get("decisions") or []
    yield from _points(rows)
    for d in rows:
        if d.get("decision") in ("rejected", "unscored"):
            yield _rejected(d)


def _shortlist(t: Timeline, stage: int) -> Items:
    review = t.art.read_json(5, "review.json")
    decisions = review["decisions"]
    sent = t.sent(5)
    if not any(k.startswith("criteria") for k in sent):
        thresholds = review.get("thresholds") or {}
        yield _criteria(
            "criteria",
            {
                "rules": review.get("rules"),
                "min_relevance": thresholds.get("min_relevance"),
                "min_quality": thresholds.get("min_quality"),
                "candidates": len(decisions),
            },
        )
    if not any(k.startswith("points:") for k in sent):  # every screened batch sends its points
        yield from _points(decisions)
    for d in decisions:
        if d["decision"] in _NOT_KEPT:
            yield _rejected(d)
    for row in t.art.read_jsonl(5, "shortlist.jsonl"):
        records = row.get("source_records") or []
        paper: dict[str, Any] = {
            "id": row["paper_id"],
            "citation": _citation(row),
            "title": row["title"],
            "venue": row.get("venue") or "",
            "year": row.get("year"),
            "relevance": row["relevance_score"],
            "quality": row["quality_score"],
            "reason": row.get("keep_reason") or "",
            "source": records[0]["provider"] if records else "",
            "citations": row.get("citation_count") or 0,
        }
        if row.get("doi"):
            paper["doi"] = row["doi"]
        yield kinds.ScreenKept, f"kept:{row['paper_id']}", {"paper": paper}


# -- stage 6 (extract) -----------------------------------------------------------------------


def _card(card: dict[str, Any], citations: dict[str, str]) -> Item:
    payload: dict[str, Any] = {
        "id": card["card_id"],
        "paper_id": card["paper_id"],
        "citation": citations.get(str(card["paper_id"]))
        or card.get("cite_key")
        or card.get("title")
        or "",
        "cite_key": card.get("cite_key"),
        "title": card.get("title"),
        "evidence_scope": card.get("evidence_scope"),
        "unknown_fields": [k for k in CARD_FIELDS if card.get(k) is None],
    }
    payload.update({k: card.get(k) or "" for k in CARD_FIELDS})
    if isinstance(card.get("quotes"), dict):  # the abstract's own words behind each field
        payload["quotes"] = {k: list(v) for k, v in card["quotes"].items() if v}
    return kinds.CardExtracted, f"card:{card['card_id']}", {"card": payload}


def _card_progress(t: Timeline, stage: int, data: dict[str, Any]) -> Items:
    card = t.art.read_partial(6, t.ctx.attempt, str(data.get("partial", "")))
    if isinstance(card, dict):
        yield _card(card, _citations(t.art))


def _cards(t: Timeline, stage: int) -> Items:
    citations = _citations(t.art)
    for name in t.art.list_files(6):
        if name.startswith("cards/") and name.endswith(".json"):
            yield _card(t.art.read_json(6, name), citations)


# -- stage 7 (synthesize) --------------------------------------------------------------------


def _synthesis(t: Timeline, stage: int) -> Items:
    syn = t.art.read_json(7, "synthesis.json")
    for c in syn["clusters"]:
        cluster = {
            "id": c["id"],
            "title": c["title"],
            "claim": c.get("claim") or "",
            "card_ids": c["card_ids"],
        }
        yield kinds.SynthesisCluster, f"cluster:{c['id']}", {"cluster": cluster}
    for i, a in enumerate(syn.get("set_aside") or [], 1):
        if isinstance(a, dict) and a.get("card_ids"):
            aside = {
                "id": str(a.get("id") or f"A{i}"),
                "card_ids": a["card_ids"],
                "reason": a.get("reason") or "",
            }
            yield kinds.SynthesisSetAside, f"aside:{aside['id']}", {"aside": aside}
    if syn.get("overview"):
        yield kinds.SynthesisOverview, "overview", {"text": syn["overview"]}
    for i, x in enumerate(syn.get("tensions") or [], 1):
        tension: dict[str, Any] = {"between": x["between"], "text": x["text"]}
        if x.get("id"):
            tension["id"] = x["id"]
        if x.get("sides"):
            tension["sides"] = [
                {"claim": s["claim"], "card_ids": s["card_ids"]} for s in x["sides"]
            ]
        yield kinds.SynthesisTension, f"tension:{x.get('id') or i}", {"tension": tension}
    for g in syn["gaps"]:
        gap = {
            "id": g["id"],
            "text": g["text"],
            "from": g["card_ids"],
            "sub_question_ids": g.get("sub_question_ids") or [],
            "why_prioritized": g.get("why_prioritized"),
        }
        yield kinds.SynthesisGap, f"gap:{g['id']}", {"gap": gap}
    ranked = sorted(enumerate(syn["gaps"]), key=lambda x: (x[1].get("priority") or 10**6, x[0]))
    yield (
        kinds.SynthesisRanked,
        "ranking",
        {
            "ranking": [
                {"gap_id": g["id"], "priority": i + 1, "text": g["text"]}
                for i, (_, g) in enumerate(ranked)
            ]
        },
    )


# -- stage 8 (hypothesize, critique, verify): the debate and the set ---------------------------

#: The perspective roles of each prompt domain and the agent that speaks for them: the one who
#: proposes, the one who asks how it is measured, the one who looks for how it fails.
_ML_ROLES = {"innovator": "theorist", "pragmatist": "methodologist", "contrarian": "skeptic"}
_ROLE_ACTORS = {
    **_ML_ROLES,
    "theorist": "theorist",  # hep
    "phenomenologist": "methodologist",
    "experimentalist": "skeptic",
    "model_builder": "theorist",  # biology
    "fba_analyst": "methodologist",
}
#: Letter of a perspective's own hypotheses in the debate: T1 is the Theorist's first.
_ACTOR_LETTERS = {"theorist": "T", "methodologist": "M", "skeptic": "S"}
# Only the ML role names are engine jargon; "theorist" in a sentence is a plain word.
_ROLE_WORDS = re.compile(r"\b(" + "|".join(_ML_ROLES) + r")\b", re.IGNORECASE)
_CANDIDATE_IDS = re.compile(r"\b(" + "|".join(_ROLE_ACTORS) + r")-(\d+)\b", re.IGNORECASE)
#: Thread of the judge's ranking, which is about the positions, not one hypothesis.
_VERDICT = "Verdict"
#: Where each prediction is wrong; a negligible effect ("≈ 0") is wrong outside its margin.
_ZONES: dict[str, list[int | None]] = {
    "> 0": [None, 0],
    "< 0": [0, None],
    "≠ 0": [0, 0],
    "≈ 0": [None, None],
}
#: Order of a round's documents: the critiques come before the answers to them.
_PHASES = {"critique": 1, "answer": 2, "review": 3}


def _role_name(role: str) -> str:
    """The name a perspective has for the researcher: the innovator is the Theorist."""
    return _ROLE_ACTORS.get(role.lower(), role).title()


def _named(text: str) -> str:
    return _ROLE_WORDS.sub(lambda m: _role_name(m.group(1)), text)


def _idea(role: str, number: int) -> str:
    """Thread of one perspective's hypothesis, such as M2."""
    return f"{_ACTOR_LETTERS.get(_ROLE_ACTORS.get(role, ''), 'T')}{number}"


def _thread(candidate: str) -> str:
    """``innovator-2`` (a debate candidate) as its thread, ``T2``."""
    role, _, number = candidate.rpartition("-")
    return _idea(role, int(number)) if number.isdigit() else candidate


def _threaded(text: str) -> str:
    return _named(_CANDIDATE_IDS.sub(lambda m: _idea(m.group(1).lower(), int(m.group(2))), text))


def _turn(
    turn_id: str,
    role: str,
    rnd: int,
    stance: str,
    text: str,
    *,
    about: str,
    reply_to: str | None = None,
    actor: str | None = None,
    phase: str | None = None,
    answers: list[str] | None = None,
    note: str | None = None,
    objection: dict[str, Any] | None = None,
) -> Item:
    turn: dict[str, Any] = {
        "id": turn_id,
        "actor": actor or _ROLE_ACTORS.get(role, "theorist"),
        "stance": stance,
        "text": _named(text),
        "about": about,
        "role": role,
        "round": rnd,
    }
    if reply_to:
        turn["reply_to"] = reply_to
    if phase:
        turn["phase"] = phase
    if answers:
        turn["answers"] = answers
    if note:
        turn["note"] = _named(note)
    if objection and objection.get("severity"):
        turn["severity"] = objection["severity"]
        for key in ("flaw", "field", "card_id"):
            if objection.get(key):
                turn[key] = objection[key]
    return kinds.DebateTurn, f"turn:{turn_id}", {"turn": turn}


def _challenge_id(rnd: int, answer: dict[str, Any]) -> str:
    """The challenge an answer is about: its critic's ``response``-th critique."""
    return f"{answer['from']}-r{rnd}-{int(answer['response'])}"


def _answer_id(rnd: int, objection: dict[str, Any]) -> str | None:
    """The author's turn that answered a challenge: its rewrite, or its defence or withdrawal."""
    answer = objection.get("answer") or {}
    if objection.get("response") is None or not answer:
        return None
    if answer.get("action") == "revise":
        return f"{objection['to']}-r{rnd}-h{int(objection['hypothesis'])}"
    return f"{objection['critic']}-r{rnd}-{int(objection['response'])}-answer"


def _review_turns(doc: dict[str, Any]) -> Items:
    """A critic's review: each answered challenge resolved or standing; then its critique of
    the hypotheses added that round."""
    rnd, critic = int(doc.get("round", 0)), str(doc["role"])
    for r in doc.get("reviews") or []:
        review = r.get("review") or {}
        stands = review.get("verdict") == "stands"
        cid = f"{critic}-r{rnd}-{int(r['response'])}" if r.get("response") is not None else None
        yield _turn(
            f"{critic}-r{rnd}-v{int(r['item'])}",
            critic,
            rnd,
            "challenge" if stands else "concede",
            review.get("text")
            or ("The objection stands." if stands else "The answer resolves it."),
            about=_idea(str(r["to"]), int(r["hypothesis"])),
            reply_to=_answer_id(rnd, r) or cid,
            phase="review",
            answers=[cid] if cid else None,
            objection=r if stands else None,
        )
    for a in doc.get("added") or []:
        yield _turn(
            f"{critic}-r{rnd}-x{int(a['item'])}",
            critic,
            rnd,
            str(a["stance"]),
            str(a.get("text") or ""),
            about=_idea(str(a["to"]), int(a["hypothesis"])),
            reply_to=f"{a['to']}-r{rnd}-h{int(a['hypothesis'])}",
            phase="review",
            objection=a if a["stance"] == "challenge" else None,
        )


def _turns_of(doc: dict[str, Any]) -> Items:
    """One perspective's turns. Each hypothesis is a thread: a proposal starts it, the others'
    challenges and concessions reply to it, and its author answers each challenge by rewriting
    the claim, defending it or withdrawing it."""
    if doc.get("phase") == "review":
        yield from _review_turns(doc)
        return
    rnd, role, phase = int(doc.get("round", 0)), str(doc["role"]), doc.get("phase")
    hyps = doc.get("hypotheses") or []

    def own(i: int, turn_id: str, stance: str, **extra: Any) -> Item:
        statement = str(hyps[i - 1].get("statement", ""))
        return _turn(
            turn_id, role, rnd, stance, statement, about=_idea(role, i), phase=phase, **extra
        )

    if rnd == 0:
        for i in range(1, len(hyps) + 1):
            yield own(i, f"{role}-h{i}", "propose")
        return
    for k, r in enumerate(doc.get("responses") or [], 1):
        yield _turn(
            f"{role}-r{rnd}-{k}",
            role,
            rnd,
            str(r["stance"]),
            str(r["text"]),
            about=_idea(str(r["to"]), int(r["hypothesis"])),
            reply_to=f"{r['to']}-h{int(r['hypothesis'])}",
            phase=phase,
            objection=r,
        )
    numbers = range(1, len(hyps) + 1)
    answers = [a for a in doc.get("answers") or [] if isinstance(a, dict)]
    revised, withdrawn = set(doc.get("revised") or []), set(doc.get("withdrawn") or [])
    for i in numbers:
        mine = [a for a in answers if a.get("hypothesis") == i]
        for a in mine:
            if a["action"] in ("defend", "withdraw"):
                cid = _challenge_id(rnd, a)
                yield _turn(
                    f"{cid}-answer",
                    role,
                    rnd,
                    "defend" if a["action"] == "defend" else "concede",
                    str(a["text"]),
                    about=_idea(role, i),
                    reply_to=cid,
                    phase=phase,
                    answers=[cid],
                )
        if i in withdrawn and not any(a["action"] == "withdraw" for a in mine):
            yield _turn(
                f"{role}-r{rnd}-w{i}",
                role,
                rnd,
                "concede",
                "Withdrew this hypothesis.",
                about=_idea(role, i),
                phase=phase,
            )
        if i in revised:
            rewrites = [a for a in mine if a["action"] == "revise"]
            ids = [_challenge_id(rnd, a) for a in rewrites]
            yield own(
                i,
                f"{role}-r{rnd}-h{i}",
                "refine",
                reply_to=ids[0] if ids else None,
                answers=ids,
                note=" ".join(str(a["text"]) for a in rewrites) or None,
            )
    for i in doc.get("added") or []:
        if i in numbers:
            yield own(i, f"{role}-r{rnd}-h{i}", "propose")


def _judge_turn(record: dict[str, Any]) -> Items:
    """The independent judge's ranking of the positions, said by the PI."""
    rankings = [r for r in record.get("rankings") or [] if isinstance(r, dict)]
    if not rankings:
        return
    lines = []
    for i, r in enumerate(rankings, 1):
        score = f" ({r['score']}/10)" if r.get("score") is not None else ""
        lines.append(f"{i}. {_role_name(str(r.get('role', '')))}{score}: {r.get('reason', '')}")
    yield _turn(
        "judge",
        "judge",
        int(record.get("rounds", 0)),
        "test",
        "\n".join(line.rstrip(": ") for line in lines),
        about=_VERDICT,
        actor="pi",
    )


def _debate_doc(t: Timeline, name: str) -> Items:
    if not (name.startswith("perspectives/") and t.art.exists(8, name)):
        return
    doc = t.art.read_json(8, name)
    if name.endswith("debate_record.json"):
        yield from _judge_turn(doc)
    elif "role" in doc and ("hypotheses" in doc or "responses" in doc or "reviews" in doc):
        yield from _turns_of(doc)


def _debate_progress(t: Timeline, stage: int, data: dict[str, Any]) -> Items:
    yield from _debate_doc(t, str(data.get("file", "")))


def _debate(t: Timeline) -> Items:
    """Every turn of the debate, in order: by round, then phase, then perspective."""
    rows = []
    for name in t.art.list_files(8):
        if not (name.startswith("perspectives/") and name.endswith(".json")):
            continue
        if name.endswith("debate_record.json"):
            continue
        doc = t.art.read_json(8, name)
        if "role" not in doc:
            continue
        rows.append((int(doc.get("round", 0)), _PHASES.get(str(doc.get("phase")), 2), name))
    for *_, name in sorted(rows):
        yield from _debate_doc(t, name)
    yield from _debate_doc(t, "perspectives/debate_record.json")


def _objection(o: dict[str, Any]) -> dict[str, Any]:
    return {
        "by": _ROLE_ACTORS.get(str(o.get("from")), "skeptic"),
        "about": _thread(str(o.get("candidate", ""))),
        "severity": o.get("severity"),
        "flaw": o.get("flaw"),
        "field": o.get("field"),
        "card_id": o.get("card_id"),
        "text": _named(str(o.get("text") or "")),
    }


def _hypothesis(h: dict[str, Any]) -> dict[str, Any]:
    sq = h.get("sub_question_ids") or []
    margin = h.get("equivalence_margin")
    falsify: dict[str, Any] = {
        "text": h["falsification_criteria"],
        "zone": _ZONES.get(h["prediction"], [None, None]),
        "unit": h["outcome"],
    }
    if (
        h["prediction"] == "≈ 0"
        and isinstance(margin, int | float)
        and not isinstance(margin, bool)
    ):
        falsify["within"] = [-margin, margin]  # a negligible effect is wrong outside ± margin
    out: dict[str, Any] = {
        "id": h["id"],
        "statement": h["statement"],
        "short": _short(h["statement"]),
        "prediction": h["prediction"],
        "outcome": h["outcome"],
        "exposure": h.get("exposure") or "",
        "estimand": h.get("estimand") or "",
        "method": h.get("method") or "",
        "sub_question": sq[0] if sq else "",
        "gap": h["gap_id"],
        "novelty": h["novelty"],
        "rationale": h["rationale"],
        "falsify": falsify,
        "evidence_refs": h["evidence_refs"],
        "conditions": h.get("conditions"),
        "limitations": h.get("limitations"),
        "risk": h.get("risk"),
        "tension_ids": h.get("tension_ids") or [],
        "from": [_thread(str(c)) for c in h.get("from") or []],
        "contested": [_objection(o) for o in h.get("contested") or []],
        "caveats": [_objection(o) for o in h.get("caveats") or []],
        "evidence_support": h.get("evidence_support"),
        "quantities": h.get("quantities") or [],
    }
    if h.get("merge_note"):
        out["merge_note"] = _threaded(str(h["merge_note"]))
    if h.get("kept_by_reviewer"):
        out["kept_by_reviewer"] = h["kept_by_reviewer"]
    return out


def _not_used_reason(u: dict[str, Any], of: dict[str, Any]) -> str:
    if u["reason"] != "duplicate":
        return "Not used: the set was already full."
    mine = normalise_margin(u["hypothesis"].get("equivalence_margin"))
    theirs = of.get("equivalence_margin")
    numbers = all(isinstance(m, int | float) and not isinstance(m, bool) for m in (mine, theirs))
    if numbers and mine != theirs:
        return (
            f"Not used: {u['of']} tests the same negligible effect within ±{theirs:g} "
            f"rather than ±{mine:g}."
        )
    return f"Not used: {u['of']} already makes this claim."


def _set_aside(doc: dict[str, Any]) -> Items:
    """Each candidate the set leaves out: held back by a standing objection, or not used."""
    for b in doc.get("held_back") or []:
        first = (b.get("objections") or [{}])[0]
        who = _role_name(str(first.get("from", "")))
        flaw = str(first.get("flaw") or "fatal").replace("_", " ")
        idea = _thread(str(b["candidate"]))
        yield (
            kinds.IdeaSetAside,
            f"idea:{idea}",
            {
                "idea_id": idea,
                "kind": "held_back",
                "statement": _named(str(b["hypothesis"].get("statement", ""))),
                "reason": f"Held back: the {who}'s objection stands ({flaw}). "
                + _named(str(first.get("text") or "")),
            },
        )
    final = {str(h.get("id")): h for h in doc.get("hypotheses") or []}
    for u in doc.get("not_used") or []:
        idea = _thread(str(u["candidate"]))
        why = _not_used_reason(u, final.get(str(u.get("of"))) or {})
        yield (
            kinds.IdeaSetAside,
            f"idea:{idea}",
            {
                "idea_id": idea,
                "kind": "not_used",
                "statement": _named(str(u["hypothesis"].get("statement", ""))),
                "reason": f"{why} {_threaded(str(u.get('text') or ''))}".strip(),
            },
        )


def _novelty(t: Timeline) -> Items:
    report = t.art.read_json(8, "novelty_report.json")
    known = (
        {str(r["paper_id"]): r for r in t.art.read_jsonl(4, "candidates.jsonl")}
        if t.art.exists(4, "candidates.jsonl")
        else {}
    )
    # False when the novelty search returned nothing: only the run's own papers were compared.
    searched = report.get("search_coverage") not in ("run_corpus_only", "insufficient")
    for row in report.get("per_hypothesis") or []:
        closest = row.get("closest_paper") or {}
        similarity = float(closest.get("similarity", 0.0))
        judged = "verdict" in row
        if judged and row["verdict"] is None:
            continue  # the papers could not be judged: there is no verdict to show
        found = known.get(str(closest.get("paper_id")))
        novelty: dict[str, Any] = {
            "novel": (
                row["verdict"] != "tested"
                if judged
                else similarity < float(report.get("similarity_threshold", 0.25))
            ),
            "closest": _citation(found) if found else closest.get("title") or "",
            "similarity": similarity,
            "searched": searched,
        }
        if judged:
            novelty["verdict"] = row["verdict"]
            novelty["reason"] = row.get("reason") or ""
        yield (
            kinds.HypothesisChecked,
            f"checked:{row['hypothesis_id']}",
            {
                "hypothesis_id": row["hypothesis_id"],
                "novelty": novelty,
                "assessment": "model judgement, not proof of novelty"
                if judged
                else "heuristic, not proof of novelty",
            },
        )


def _hypotheses(t: Timeline, stage: int) -> Items:
    yield from _debate(t)
    if not t.art.exists(8, "hypotheses.json"):
        return
    doc = t.art.read_json(8, "hypotheses.json")
    hypotheses = doc["hypotheses"]
    for h in hypotheses:
        yield kinds.HypothesisDrafted, f"hypothesis:{h['id']}", {"hypothesis": _hypothesis(h)}
    yield from _set_aside(doc)
    yield (
        kinds.RuleChecked,
        "rule:5",
        {
            "rule": 5,
            "state": "pass",
            "detail": "every hypothesis states its falsification criteria",
        },
    )
    for h in hypotheses:
        yield kinds.HypothesisSelected, f"selected:{h['id']}", {"hypothesis_id": h["id"]}
    if t.art.exists(8, "novelty_report.json"):
        yield from _novelty(t)


# -- stage 9 (verify): the argument map ------------------------------------------------------


def _map(t: Timeline, stage: int) -> Items:
    graph = t.art.read_json(9, "semantic_graph.json")
    for node in graph["entities"]:
        yield kinds.MapNodeAdded, f"node:{node['id']}", {"node": node}
    for edge in graph["relations"]:
        yield kinds.MapEdgeAdded, f"edge:{edge['id']}", {"edge": edge}
    if t.art.exists(9, "research_canvas.json"):
        for piece in t.art.read_json(9, "research_canvas.json")["pieces"]:
            yield kinds.CanvasPieceAdded, f"piece:{piece['id']}", {"piece": piece}


_PROGRESS: dict[str, Callable[[Timeline, int, dict[str, Any]], Items]] = {
    "query": _query,
    "screen_plan": _screen_plan,
    "screen_batch": _screen_batch,
    "card": _card_progress,
    "perspective": _debate_progress,
    "critique": _debate_progress,
    "review": _debate_progress,
    "judged": _debate_progress,
}

_DONE: dict[int, Callable[[Timeline, int], Items]] = {
    1: _goal,
    2: _problem_tree,
    3: _search_plan,
    4: _collected,
    5: _shortlist,
    6: _cards,
    7: _synthesis,
    8: _hypotheses,
    9: _map,
}

#: The science stages each engine step works on (a step replayed sends these again).
STEP_STAGES: dict[str, tuple[int, ...]] = {
    "understand": (1, 2),
    "search": (3, 4),
    "screen": (5,),
    "extract": (6,),
    "synthesize": (7,),
    "hypothesize": (8,),
    "critique": (8,),
    "verify": (8, 9),
    "lock": (9,),
}
