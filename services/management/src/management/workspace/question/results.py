"""What a question Workspace gathered, and what it adds up to: the results a person keeps of it.

The same shape as every Workspace's results (``workspace.results``): each phase with what it ran
and the parts it gathered, and an overview led by its takeaways, with every analysis as rows ready
to draw. Read from the question core's record, as it stands; nothing here is written.

Code computes every number. A takeaway names the analysis that shows it (``figure``), the cells its
numbers come from (``basis``: ``{analysis, where, field}``), the objects it rests on (``ids``) and
its ``importance``, from 5 (it would break a conclusion) to 1 (a note). One piece failing (a read of
the record, an analysis, a part, a group of takeaways) leaves the rest: it comes back empty with
what failed, and a takeaway names it (``guard``)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from logos_data.objects import Look, Run
from logos_question import (
    canvas,
    challenge,
    ethics,
    evidence_comparison,
    framing,
    hypothesis_candidates,
    phases,
    proposals,
    review,
    rules,
    synthesis,
)
from logos_question import handoff as core
from logos_question.cards import current as current_cards
from logos_question.data_view import DataView
from logos_question.independent import cohen_kappa
from logos_question.literature import screening
from logos_question.objects import (
    SCORED,
    BlindReview,
    Challenge,
    Decision,
    Handed,
    Hypothesis,
    HypothesisCandidate,
    Intake,
    Protocol,
    Purpose,
    Question,
    SearchRun,
)

from management.workspace import guard, report, timeline

IMPORTANCE = {
    5: "would break a conclusion if missed",
    4: "answers what the study set out to settle",
    3: "changed the study, or is still open",
    2: "good to know before using the question",
    1: "a note",
}
#: the sections of the question Workspace's report, in reading order
SECTIONS = {
    "summary": "the whole in a few sentences, for someone who reads nothing else",
    "question": "the question chosen, why it matters, what its answer would change",
    "evidence": "what the literature and the data already say, and how far it can be trusted",
    "hypotheses": "what is expected, how it could be refuted, what size of effect matters",
    "did_not_hold": "the questions and hypotheses set aside, and the objections, with why",
    "limits": "what this question cannot claim, and what the review left undone",
    "next": "what the design stage must settle to test it",
}
#: the section of the report a phase's takeaways belong to, unless one says otherwise
SECTION_OF = {"context": "question", "question": "question", "literature": "evidence",
              "synthesis": "evidence", "hypothesis": "hypotheses", "critique": "limits",
              "handoff": "next"}  # fmt: skip
FILES: dict[str, tuple[str, str]] = {
    "report.md": ("text/markdown", "the report to read or print, with every takeaway"),
    "analyses.xlsx": (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "every analysis, one sheet each, ready to draw",
    ),
    "papers.csv": ("text/csv", "every paper the searches found, with its screening"),
    "references.bib": (
        "application/x-bibtex",
        "the papers kept and found, for a reference manager",
    ),
    "references.ris": ("application/x-research-info-systems", "the same papers as RIS"),
    "search_log.json": ("application/json", "each search: queries, sources, filters, what came"),
    "evidence_matrix.csv": ("text/csv", "claim by study, with direction, effect and depth read"),
    "hypotheses.json": ("application/json", "each hypothesis as for a preregistration"),
    "handoff.json": ("application/json", "what the design stage receives"),
    "timeline.csv": ("text/csv", "what happened in each phase, and who did it"),
    "results.json": ("application/json", "everything above, for a program to read"),
    "package.zip": ("application/zip", "all the files, with their hashes"),
}
#: the fields whose change changes what a hypothesis claims
HYPOTHESIS_MEANING = ("statement", "form", "prediction", "refuted_if")
#: screening states beside ``review``'s: passed a round and waiting for the next; or stopped at a
#: round whose text (an abstract, the full text) could not be had
AWAITING = "awaiting_next_round"
UNAVAILABLE = "unavailable"


def listed() -> list[dict[str, Any]]:
    return [{"name": n, "media_type": m, "what": w, "holds_rows": False}
            for n, (m, w) in FILES.items()]  # fmt: skip


def _dump(x: Any) -> dict[str, Any]:
    return x.model_dump(mode="json")


def _analysis(key: str, question: str, rows: list[dict[str, Any]], draw: dict[str, Any],
              empty: str, **more: Any) -> dict[str, Any]:  # fmt: skip
    notes = more.pop("notes", [])
    return {"key": key, "question": question, "rows": rows, "draw": draw, "n": len(rows),
            "part": None, "table": None, "hidden": None, "skipped": [], "notes": notes,
            "empty": None if rows else empty, **more}  # fmt: skip


def _takeaway(importance: int, kind: str, phase: str, text: str, **more: Any) -> dict[str, Any]:
    section = more.pop("section", None) or SECTION_OF.get(phase, "summary")
    if pending := _UNLISTED.get(None):
        # the "and N more" its lists wrote (``_some``): each count names its cell too
        more["basis"] = [*(more.get("basis") or []), *pending]
        pending.clear()
    kept = {k: v for k, v in more.items() if v not in (None, [], {}, "")}
    return {"importance": importance, "because": IMPORTANCE[importance], "kind": kind,
            "section": section, "phase": phase, "text": text, **kept}  # fmt: skip


def _shown(key: str, **where: Any) -> dict[str, Any]:
    return {"analysis": key, **({"where": where} if where else {})}


def _cell(key: str, field: str, **where: Any) -> dict[str, Any]:
    """The cell a number of a takeaway comes from, in the form ``report.checked`` reads."""
    return {"analysis": key, "field": field, **({"where": where} if where else {})}


def _count(n: int, name: str, names: str | None = None) -> str:
    return f"{n:,} {name if n == 1 else names or name + 's'}"


#: while takeaways are made: the counts written as "and N more", and where they are kept
_UNLISTED: ContextVar[list[dict[str, Any]] | None] = ContextVar("unlisted", default=None)
_TALLY: ContextVar[Any] = ContextVar("tally", default=None)


def _some(items: list[str], key: str, n: int = 3) -> str:
    """The first ``n`` of ``items``, and how many more the analysis ``key`` lists; that count is
    kept in the takeaways' tally and named in the basis of the takeaway that writes it."""
    shown = "; ".join(items[:n])
    more = len(items) - n
    if more > 0 and (tally := _TALLY.get()) is not None and (held := _UNLISTED.get()) is not None:
        held.append(tally(f"more:{key}:{len(tally.rows)}", more, f"more of {key} not listed"))
    return shown + (f"; and {more} more (all in {key})" if more > 0 else "")


#: the reads of the record whose failure could hide a warning of the highest importance: their
#: failure is told at that importance, never below
MAY_WARN = frozenset({
    "current questions", "current hypotheses", "stop", "handoff document", "handoff",
    "readiness", "flow of the review", "papers found", "screening statuses", "independent review",
    "review state", "answers to the review", "purpose", "Question", "Hypothesis", "Decision",
    "Look", "Run", "Handed", "timeline",
})  # fmt: skip


class Unread(RuntimeError):
    """An analysis rests on a read of the record that failed."""


class Held:
    """The record read once: nothing below reads it again. A read that fails is named in
    ``failed`` and in ``unread``; it stands as unknown (None, or empty where a list must stand),
    and what rests on it says it could not be read (``need``), never 0."""

    def __init__(self, record: Any, data: DataView | None, rows: list[dict[str, Any]]) -> None:
        self.record, self.data, self.rows = record, data, rows
        self.failed: list[dict[str, Any]] = []
        self.unread: set[str] = set()

        def read[T](what: str, make: Callable[[], T], fallback: T) -> T:
            before = len(self.failed)
            made = guard.call(f"the record's {what}", make, fallback, self.failed)
            if len(self.failed) > before:
                self.unread.add(what)
                self.failed[-1]["may_warn"] = what in MAY_WARN
            return made

        items = lambda kind: read(kind.__name__, lambda: list(record.items(kind)), [])  # noqa: E731
        self.questions = read("open questions", lambda: proposals.questions(record), [])
        self.current = read("current questions", lambda: phases.current_questions(record), [])
        self.hypotheses = read("current hypotheses", lambda: phases.current_hypotheses(record), [])
        self.all_questions: list[Question] = items(Question)
        self.all_hypotheses: list[Hypothesis] = items(Hypothesis)
        self.all_candidates: list[HypothesisCandidate] = items(HypothesisCandidate)
        self.main = next((q for q in self.current if q.main and q.chosen_by), None)
        self.mine = [h for h in self.hypotheses if self.main and h.question == self.main.id]
        self.stopped = read("stop", lambda: phases.stopped_of(record), None)
        self.document: dict[str, Any] | None = None
        self.refused: str | None = None
        try:
            self.document = core.handoff(record, data=data)
        except (core.HandoffRefused, ValueError) as error:
            self.refused = str(error)
        except Exception as error:  # noqa: BLE001 - the rest stays readable
            self.unread.add("handoff document")
            self.failed.append({"what": "the record's handoff document",
                                "error": f"{type(error).__name__}: {error}",
                                "may_warn": True})  # fmt: skip
        self.handed = read("handoff", lambda: phases.handed_of(record), None)
        self.published: list[Handed] = [x for x in items(Handed) if x.document]
        #: where the handoff document comes from: None, the study as it stands now
        self.document_from: str | None = None
        if self.document is None and self.published:
            # what was handed stands when the study cannot be handed as it is now
            last = self.published[-1]
            self.document = last.document
            self.document_from = f"the handed version {last.version} ({last.id})"
        self.readiness: dict[str, Any] | None = read(
            "readiness", lambda: core.readiness(record, data), None
        )
        self.prisma: dict[str, Any] | None = read(
            "flow of the review", lambda: review.prisma(record), None
        )
        self.found = read("papers found", lambda: review.found(record), {})
        self.status = read("screening statuses", lambda: review.statuses(record), {})
        self.cards = read("cards", lambda: current_cards(record), [])
        self.appraisals = read("appraisals", lambda: review.appraisals(record), {})
        self.critique = read("independent review", lambda: phases.critique_of(record), None)
        self.critique_state = read("review state", lambda: phases.critique_state(record), None)
        self.answers = (
            {}
            if self.critique is None
            else read(
                "answers to the review", lambda: phases.resolutions(record, self.critique), {}
            )
        )
        self.blind = next(iter(reversed(items(BlindReview))), None)
        self.challenges: list[Challenge] = items(Challenge)
        self.purpose = read("purpose", lambda: framing.purpose(record), None)
        self.protocol = read("protocol", lambda: review.protocol(record), None)
        self.searches: list[SearchRun] = items(SearchRun)
        self.decisions: list[Decision] = items(Decision)
        self.runs: list[Run] = items(Run)
        self.looks: list[Look] = items(Look)
        self.stuck: set[str] = set()
        self.rounds = read("screening rounds", self._rounds, {})
        self.visits, not_listed = read(
            "timeline", lambda: timeline.visits(rows, "question", phases.FIRST), ([], {})
        )
        self.effort = read("effort", lambda: timeline.effort(rows, not_listed), {})
        reports = [r["payload"].get("data") for r in rows
                   if r.get("object_kind") == report.kind_of("question")]  # fmt: skip
        self.report = reports[-1] if reports else None
        self.labels = {
            **{c.id: c.statement for c in self.all_candidates},
            **{x.id: x.statement for x in self.all_hypotheses},
            **{q.id: q.text for q in self.all_questions},
        }

    def need(self, *reads: str) -> None:
        """Refuse to make what rests on a read that failed: it stands empty, with why."""
        if gone := [r for r in reads if r in self.unread]:
            raise Unread(f"it rests on the record's {', '.join(gone)}, which could not be read")

    @property
    def ready(self) -> dict[str, Any] | None:
        """The last level of readiness, or None when it could not be read."""
        levels = (self.readiness or {}).get("levels") or []
        return levels[-1] if levels else None

    def _rounds(self) -> dict[str, list[str]]:
        """paper -> the rounds of the current protocol it passed; a paper decided at any round is
        in it, with what it passed (none when it was set aside)."""
        if self.protocol is None or not self.protocol.staged:
            return {}
        out: dict[str, list[str]] = {}
        for (paper, round_name), d in screening.decisions(self.record, self.protocol.id).items():
            out.setdefault(paper, [])
            if d.outcome == "pass":
                out[paper].append(round_name)
            elif d.outcome == "unavailable":
                self.stuck.add(paper)
        return out

    def state(self, paper: str) -> str | None:
        """The paper's screening state: ``review``'s, with a paper that passed a round and waits
        for the next told apart from one nobody screened."""
        s = self.status.get(paper)
        if s != review.NOT_SCREENED or paper not in self.rounds:
            return s
        return UNAVAILABLE if paper in self.stuck else AWAITING


# ---- the analyses ------------------------------------------------------------------------------


def _flow_counts(h: Held) -> dict[str, int]:
    """The flow of the review; the found papers by their state add up to those found, and the
    studies kept or set aside that no search found (a card added by hand) are counted apart."""
    h.need("flow of the review", "papers found", "screening statuses")
    states = Counter(h.state(pid) for pid in h.found)
    p = h.prisma or {}
    decided = states[review.INCLUDED] + states[review.EXCLUDED]
    return {"identified": p.get("identified", 0), "duplicates": p.get("duplicates", 0),
            "found": len(h.found),
            "screened": p.get("screened", 0) + states[AWAITING] + states[UNAVAILABLE],
            "not_screened": states[review.NOT_SCREENED], AWAITING: states[AWAITING],
            UNAVAILABLE: states[UNAVAILABLE],
            "excluded_found": states[review.EXCLUDED], "included_found": states[review.INCLUDED],
            "not_from_a_search": max(p.get("excluded", 0) + p.get("included", 0) - decided, 0),
            "excluded": p.get("excluded", 0), "included": p.get("included", 0),
            "citable": p.get("citable", 0)}  # fmt: skip


def _search_flow(h: Held) -> dict[str, Any]:
    p, c = h.prisma, _flow_counts(h)
    stages = ("identified", "duplicates", "found", "screened", AWAITING, UNAVAILABLE,
              "not_screened",
              "excluded_found", "included_found", "not_from_a_search", "excluded", "included",
              "citable")  # fmt: skip
    rows = [{"stage": s, "count": c[s]} for s in stages]
    total = (c["not_screened"] + c[AWAITING] + c[UNAVAILABLE] + c["excluded_found"]
             + c["included_found"])  # fmt: skip
    notes = [
        "screened counts every paper decided at any round; one passed at a round and "
        "waiting for the next is shown apart (awaiting_next_round), not as unscreened",
        "a paper stopped at a round whose text could not be had is unavailable",
        "not screened, awaiting, unavailable, excluded_found and included_found add up to the "
        "papers found; "
        "excluded and included also count studies no search found (not_from_a_search)",
    ]
    if total != c["found"]:
        notes.append(f"the found papers by state add up to {total:,}, not {c['found']:,}")
    return _analysis(
        "search_flow", "How many papers were found, screened, set aside and kept?", rows,
        {"kind": "flow", "x": "stage", "y": "count"}, "no search ran", notes=notes,
        sources=p["sources"], failed_sources=p["failed_sources"],
        excluded_by_reason=p["excluded_by_reason"], excluded_by=p["excluded_by"],
    )  # fmt: skip


def _failed_of(s: SearchRun) -> dict[str | None, set[str]]:
    """query -> the sources that failed on it, read from the errors of the search; None: an error
    that names no query of the search."""
    out: dict[str | None, set[str]] = {}
    for error in s.errors:
        source = error.partition(":")[0].strip()
        # the query is written quoted: the longest query of the search quoted in the error
        named = [q for q in s.queries if f"'{q}'" in error or f'"{q}"' in error]
        out.setdefault(max(named, key=len) if named else None, set()).add(source)
    return out


def _searches(h: Held) -> dict[str, Any]:
    rows = []
    for n, s in enumerate(h.searches, 1):
        per_query = s.trace.get("per_query") or {}
        failed = _failed_of(s)
        for query in s.queries:
            down = failed.get(query, set())
            for source, found in (per_query.get(query) or {"": None}).items():
                broke = source in down
                rows.append({"search": n, "query": query, "source": source or None,
                             "found": None if broke else found, "failed": broke,
                             "at": s.trace.get("searched_at")})  # fmt: skip
        for error in dict.fromkeys(s.errors):
            rows.append({"search": n, "query": None, "source": error.split(":", 1)[0],
                         "found": None, "failed": True, "error": error})  # fmt: skip
    return _analysis(
        "searches", "What did each query return from each source, and which failed?", rows,
        {"kind": "bar", "x": "query", "y": "found", "color": "source"}, "no search ran",
        notes=["found is empty, not 0, where the source failed on that query; an error that "
               "names no query is listed once, on its own row"],
    )  # fmt: skip


def _papers(h: Held) -> dict[str, Any]:
    h.need("papers found", "screening statuses")
    by_paper = {c.paper: c for c in h.cards if c.paper}
    rows = []
    for pid, p in h.found.items():
        card = by_paper.get(pid)
        rows.append(
            {"id": pid, "title": p.title, "year": p.year or None, "authors": "; ".join(p.authors),
             "doi": p.doi or None, "type": p.pub_type or None, "sources": ", ".join(p.providers),
             "status": h.state(pid), "rounds_passed": ", ".join(h.rounds.get(pid, [])),
             "retracted": p.retracted, "kept": None if card is None else card.included,
             "stance": None if card is None else card.stance or None,
             "quote_checked": None if card is None else card.quote_checked,
             "abstract": p.abstract or None}
        )  # fmt: skip
    return _analysis(
        "papers",
        "Which papers were found, and what became of each?",
        rows,
        {"kind": "table"},
        "no paper was found",
    )


def _counted(h: Held, key: str, by: str, of: Any, question: str, **more: Any) -> dict[str, Any]:
    h.need("papers found", "screening statuses")
    counts: Counter = Counter()
    for pid, p in h.found.items():
        for value in of(p) or [None]:
            counts[(value, h.state(pid))] += 1
    ordered = sorted(counts.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1])))
    rows = [{by: v, "status": s, "papers": n} for (v, s), n in ordered]
    return _analysis(key, question, rows, {"kind": "stacked_bar", "x": by, "y": "papers",
                                           "color": "status"}, "no paper was found",
                     **more)  # fmt: skip


def _screening(h: Held) -> dict[str, Any]:
    h.need("papers found", "screening statuses")
    made = screening.progress(h.record)
    rows = [{k: d.get(k) for k in ("paper_id", "round", "outcome", "criterion", "reason",
                                   "locator", "by")} for d in made["history"]]  # fmt: skip
    for row in rows:
        p = h.found.get(row["paper_id"])
        row["title"] = p.title if p else None
        row["criterion_text"] = made["criteria"].get(row["criterion"])
        row["status"] = h.state(row["paper_id"])
    stages = [{"round": r, **counts} for r, counts in made["stages"].items()]
    return _analysis(
        "screening", "What was decided on each paper at each round, and by which criterion?",
        rows, {"kind": "table"}, "no paper was screened", rounds=stages,
        criteria=made["criteria"],
    )  # fmt: skip


def _blind_screening(h: Held) -> dict[str, Any]:
    """The reviewer's blind screening beside the review's own decision on every paper both
    screened: kept, set aside, or passed a round."""
    h.need("papers found", "screening statuses")
    rows = []
    for s in h.blind.screened if h.blind else []:
        state = h.state(s.paper)
        mine = {review.INCLUDED: True, AWAITING: True, UNAVAILABLE: True,
                review.EXCLUDED: False}.get(state or "")  # fmt: skip
        p = h.found.get(s.paper)
        rows.append({"paper": s.paper, "title": p.title if p else None,
                     "reviewer_included": s.included, "reviewer_criterion": s.criterion or None,
                     "review_decision": state, "rounds_passed": ", ".join(h.rounds.get(s.paper,
                                                                                         [])),
                     "review_included": mine,
                     "agree": None if mine is None else mine == s.included})  # fmt: skip
    pairs = [(r["reviewer_included"], r["review_included"]) for r in rows
             if r["review_included"] is not None]  # fmt: skip
    kappa = cohen_kappa(pairs)
    return _analysis(
        "blind_screening",
        "Did the independent reviewer, screening blind, decide each paper as the review did?",
        rows, {"kind": "table", "color": "agree"}, "the independent reviewer screened no paper",
        compared=len(pairs), agreed=sum(a == b for a, b in pairs),
        kappa=None if kappa is None else round(kappa, 3),
        notes=["a paper the review passed at a round counts as kept at that stage"],
    )  # fmt: skip


def _evidence_matrix(h: Held) -> dict[str, Any]:
    made = synthesis.matrix(h.record)
    rows = []
    for c in made["claims"]:
        for s in c["studies"]:
            for f in s["findings"]:
                judged = f.get("appraisal") or {}
                rows.append(
                    {"claim": c["claim"], "study": s["study_id"], "finding": f["id"],
                     "population": f.get("population"), "design": f.get("study_design"),
                     "measure": f.get("measure"), "direction": f.get("direction"),
                     "effect": f.get("effect") or None, "uncertainty": f.get("uncertainty") or None,
                     "depth": f["citation"]["depth"] or None, "quote": f["citation"]["quote"],
                     "title": f["citation"]["title"], "doi": f["citation"]["doi"],
                     "risk_of_bias": judged.get("risk_of_bias"), "applies": judged.get("applies")}
                )  # fmt: skip
    return _analysis(
        "evidence_matrix", "What does each study say about each claim, and how surely?", rows,
        {"kind": "matrix", "x": "study", "y": "claim", "color": "direction"},
        "no finding was taken from a study", stale=made["stale_findings"],
    )  # fmt: skip


def _appraisals(h: Held) -> dict[str, Any]:
    cards = {c.id: c for c in h.cards}
    rows = [{"card": a.card, "title": getattr(cards.get(a.card), "title", None),
             "design": a.design, "risk_of_bias": a.risk_of_bias, "applies": a.applies,
             "why": a.why, "proposed_by": a.proposed_by, "confirmed_by": a.confirmed_by}
            for a in h.appraisals.values()]  # fmt: skip
    return _analysis(
        "appraisals",
        "How far can each kept study be trusted, and does it apply here?",
        rows,
        {"kind": "table"},
        "no kept study was appraised",
    )


def _agreements(h: Held) -> dict[str, Any]:
    made = evidence_comparison.view(h.record)
    rows = [{k: c.get(k) for k in ("id", "focus", "relationship", "differences", "limits",
                                   "next_step", "by")} | {"findings": len(c["findings"])}
            for c in made["comparisons"]]  # fmt: skip
    return _analysis(
        "agreements", "Where do the studies agree, differ or not overlap?", rows,
        {"kind": "table"}, "no two findings were compared", stale=made["stale_comparisons"],
    )  # fmt: skip


def _gaps(h: Held) -> dict[str, Any]:
    rows = []
    for g in synthesis.gaps(h.record):
        j = g.justification
        rows.append({"id": g.id, "kind": g.kind, "text": g.text, "scope": g.scope or None,
                     "known": j.known if j else None,
                     "established_by": ", ".join(j.established_by) if j else None,
                     "open_problem": j.open_problem if j else None,
                     "contribution": j.contribution if j else None,
                     "issues": "; ".join(synthesis.gap_issues(h.record, g)) or None})  # fmt: skip
    return _analysis(
        "gaps",
        "What does the literature leave open, and who showed what is known?",
        rows,
        {"kind": "table"},
        "no gap was named",
    )


def _current_ids(h: Held) -> set[str]:
    return {q.id for q in h.current} | {x.id for x in h.hypotheses}


def _scores(h: Held, stage: str, key: str, question: str) -> dict[str, Any]:
    rows = []
    now = _current_ids(h)
    rounds = [c for c in h.challenges if c.stage == stage]
    for n, c in enumerate(rounds, 1):
        for s in c.scores:
            for criterion in SCORED:
                rows.append({"round": n, "on": s.on, "text": h.labels.get(s.on),
                             "current": s.on in now, "criterion": criterion,
                             "score": getattr(s, criterion), "why": s.why,
                             "model": c.model})  # fmt: skip
    return _analysis(key, question, rows,
                     {"kind": "heatmap", "x": "criterion", "y": "on", "label": "text",
                      "color": "score", "facet": "round", "scale": [1, 10]},
                     f"the independent reviewer scored no {stage}",
                     notes=["scores on versions since replaced and on candidates are kept, "
                            "labelled by their own text (current false)"])  # fmt: skip


def _history(h: Held) -> dict[str, Any]:
    """Every version of every question and hypothesis, what it replaced, what changed and who
    decided a change of meaning."""
    h.need("Question", "Hypothesis")
    now = _current_ids(h)
    gone = rules.withdrawn(h.decisions)
    decided = {d.subject: d for d in h.decisions if d.stop == rules.MEANING_CHANGE}
    by_id: dict[str, Any] = {x.id: x for x in [*h.all_questions, *h.all_hypotheses]}
    rows = []
    for kind, items in (("question", h.all_questions), ("hypothesis", h.all_hypotheses)):
        for x in items:
            # the version it replaces: the latest of the same kind it is based on
            prior = [by_id[b] for b in x.based_on if b in by_id and type(by_id[b]) is type(x)]
            before = max(prior, key=lambda y: y.version, default=None)
            changed = (
                []
                if before is None
                else sorted(
                    k
                    for k, v in _dump(x).items()
                    if k not in ("id", "version", "based_on") and _dump(before).get(k) != v
                )
            )
            d = decided.get(before.id) if before is not None else None
            rows.append(
                {"id": x.id, "kind": kind, "version": x.version,
                 "replaces": before.id if before is not None else None,
                 "replaces_version": before.version if before is not None else None,
                 "text": x.text if kind == "question" else x.statement,
                 "changed": ", ".join(changed) or None,
                 "meaning_changed": bool(set(changed) & set(
                     rules.MEANING if kind == "question" else HYPOTHESIS_MEANING)),
                 "decided": None if d is None else d.choice,
                 "decided_by": None if d is None else d.by,
                 "current": x.id in now, "withdrawn": x.id in gone,
                 "main": getattr(x, "main", None), "chosen_by": getattr(x, "chosen_by", None),
                 "ceiling": getattr(x, "ceiling", None),
                 "question": getattr(x, "question", None),
                 "question_text": h.labels.get(getattr(x, "question", None) or "")}
            )  # fmt: skip
    return _analysis(
        "history", "How did each question and hypothesis change, version by version, and who "
        "decided?", rows, {"kind": "timeline", "x": "version", "y": "id", "color": "kind"},
        "nothing was proposed",
    )  # fmt: skip


def _decisions(h: Held) -> dict[str, Any]:
    rows = [{"id": d.id, "stop": d.stop, "subject": h.labels.get(d.subject, d.subject),
             "subject_id": d.subject, "choice": d.choice, "reason": d.reason or None,
             "known": d.known, "by": d.by,
             "by_a_person": not d.by.startswith("agent:")} for d in h.decisions]  # fmt: skip
    return _analysis(
        "decisions", "What was decided at each stop of the study, and by whom?", rows,
        {"kind": "table", "color": "by_a_person"}, "nothing was decided yet",
    )  # fmt: skip


def _readiness(h: Held) -> dict[str, Any]:
    h.need("readiness")
    rows = [
        {"level": x["level"], "reached": x["reached"], "condition": c["why"], "holds": c["holds"]}
        for x in (h.readiness or {}).get("levels") or []
        for c in x["conditions"]
    ]
    return _analysis(
        "readiness", "What holds, and what is missing, before design can take the question on?",
        rows, {"kind": "checklist", "label": "condition", "value": "holds"},
        "readiness names no level", notes=list((h.readiness or {}).get("notes") or []),
    )  # fmt: skip


def _feasibility(h: Held) -> dict[str, Any]:
    rows = list(((h.document or {}).get("question") or {}).get("feasibility") or [])
    return _analysis(
        "feasibility", "Can this data answer the chosen question: which conditions hold?", rows,
        {"kind": "checklist", "label": "text", "value": "met"}, "no main question is chosen",
    )  # fmt: skip


def _concept_map(h: Held) -> dict[str, Any]:
    nodes, edges = canvas.graph(h.record)
    dag = [] if h.main is None or (g := framing.sketch(h.record, h.main.id)) is None else [
        _dump(e) for e in g.edges]  # fmt: skip
    return _analysis(
        "concept_map", "How do the studies, the gaps, the questions and the hypotheses link?",
        edges, {"kind": "graph", "nodes": "nodes", "from": "from", "to": "to"},
        "nothing is linked yet", nodes=nodes, causal_sketch=dag,
    )  # fmt: skip


def _caveat(r: Run) -> str | None:
    out = r.output if isinstance(r.output, dict) else {}
    found = [out.get(k) for k in ("warning", "caveat", "note") if out.get(k)]
    return "; ".join(map(str, found)) or None


def _pilots(h: Held) -> dict[str, Any]:
    rows = [{"id": r.id, "code": r.command, "status": r.execution_status,
             "output_status": r.output_status, "held_back_by": r.reason_code,
             "reads_outcome": r.reads_outcome, "caveat": _caveat(r),
             "output": r.output} for r in h.runs]  # fmt: skip
    return _analysis(
        "pilots",
        "What did this study compute on the open rows, and what came back?",
        rows,
        {"kind": "table"},
        "no code was run on the data",
    )


def _looks(h: Held) -> dict[str, Any]:
    """Each look at the outcome a hypothesis grew from: those of this study's ledger in full, and
    those it names from before (the Dataset Workspace's ledger), by id."""
    own = {x.id for x in h.looks}
    rows = [{"id": x.id, "where": "this study", "check": x.check, "columns": ", ".join(x.columns),
             "rows_read": x.rows_read, "comparisons": x.comparisons} for x in h.looks]  # fmt: skip
    named: dict[str, list[str]] = {}
    for x in [*h.all_hypotheses, *h.all_candidates]:
        for ref in x.looked:
            if ref not in own:
                named.setdefault(ref, []).append(x.id)
    rows += [{"id": ref, "where": "before this study (the Dataset Workspace)", "check": None,
              "columns": None, "rows_read": None, "comparisons": None,
              "named_by": ", ".join(sorted(set(by)))} for ref, by in named.items()]  # fmt: skip
    return _analysis(
        "looks",
        "Each read of the outcome: where, what it read, on how many rows?",
        rows,
        {"kind": "table", "color": "where"},
        "the outcome was not read",
        here=len(own),
        before=len(named),
        notes=["a look from before this study is known here by its id only: its detail is in the "
               "Dataset Workspace's results"],
    )  # fmt: skip


def _expected_studies(h: Held) -> dict[str, Any]:
    h.need("papers found")
    held = {p.doi.lower() for p in h.found.values() if p.doi}
    rows = []
    for e in h.blind.expected if h.blind else []:
        p = e.paper
        rows.append({"title": p.title, "doi": p.doi or None, "year": p.year or None,
                     "why": e.why, "in_the_review": bool(p.doi and p.doi.lower() in held)
                     or p.id in h.found, "status": h.state(p.id)})  # fmt: skip
    return _analysis(
        "expected_studies", "Which studies did the independent reviewer expect, and are they in?",
        rows, {"kind": "table"}, "the independent reviewer named no study",
    )  # fmt: skip


def _objections(h: Held) -> dict[str, Any]:
    h.need("independent review", "answers to the review")
    rows = []
    for n, o in enumerate(h.critique.objections if h.critique else []):
        a = h.answers.get(n)
        rows.append(
            {"index": n, "on": o.subject, "on_text": h.labels.get(o.subject), "check": o.check,
             "text": o.text,
             "severity": o.severity, "blocking": o.blocking, "status": o.status,
             "by": o.by, "clear_when": o.clear_when or None,
             "answer": None if a is None else a.outcome, "answer_why": None if a is None else a.why,
             "answer_by": None if a is None else a.by,
             "answer_by_a_person": None if a is None else not a.by.startswith("agent:"),
             "needs": None if a is None else a.needs or None,
             "open": a is None and o.status == "open"}
        )  # fmt: skip
    return _analysis(
        "objections", "What did the independent review object to, and how was each answered?",
        rows, {"kind": "table", "color": "severity"}, "no independent review ran",
        state=h.critique_state, model=None if h.critique is None else h.critique.model,
    )  # fmt: skip


def _ethics(h: Held) -> dict[str, Any]:
    made = ethics.checklist(h.record, [h.main] if h.main else h.current, h.data)
    return _analysis(
        "ethics", "Is each ethics question answered, and by whom?", made["items"],
        {"kind": "checklist", "label": "question", "value": "answered"}, "no checklist",
        warnings=made["warnings"], review=made["review"],
    )  # fmt: skip


def _considered(h: Held) -> dict[str, Any]:
    rows = list((h.document or {}).get("considered") or [])
    if not rows:
        rows = [{"id": q.id, "kind": "question", "text": q.text, "kept": bool(q.chosen_by),
                 "family": q.family} for q in h.questions]  # fmt: skip
    return _analysis(
        "considered",
        "Every question and hypothesis weighed, kept or not, and why not?",
        rows,
        {"kind": "table", "color": "kept"},
        "nothing was proposed",
        notes=["the latest version of each; every version is in history"],
    )


#: the roles that name what a question explains or predicts, in the order they are read
_OUTCOME_ROLES = ("outcome", "target", "y", "measure")
#: the roles a confounder of a causal sketch points into, beside the outcome
_EXPOSURE_ROLES = ("exposure", "x", "predictors", "group", "features")


def _for_design(h: Held, x: Hypothesis) -> dict[str, Any]:
    """What this stage chose for the design of a hypothesis, each with the field of the stage it
    is read from (``for_design_basis``): the claim kind (the question's family), the level
    (exploratory when stated after looking or when the question's ceiling is an exploration), the
    outcome, the population, the
    contrast (the test's quantity and the smaller sets it must beat), when it is answered (the
    question's ``done_when``), the rivals (the question's rivals and threats and the rival
    hypotheses, as the design input copies them) and the confounders (the causes of the
    question's causal sketch that point into both an exposure and the outcome). Empty is a
    choice too: none was named."""
    q = next((q for q in h.all_questions if q.id == x.question), None)
    if q is not None:
        q = next((c for c in h.current if c.id == q.id), q)
    targets = {**((q.targets if q else {}) or {}), **(x.columns or {})}
    outcome = next((targets[r] for r in _OUTCOME_ROLES if targets.get(r)), [])
    t = x.test
    against = [s.label for s in t.against] if t else []
    rivals = ([*q.rivals, *q.threats] if q else []) + [
        o.statement + (f" ({o.rival_prediction})" if o.rival_prediction else "")
        for o in h.hypotheses if o.rival and o.id != x.id and o.question == x.question]  # fmt: skip
    sketch = guard.call("the causal sketch", lambda: framing.sketch(h.record, x.question), None,
                        h.failed) if q is not None else None  # fmt: skip
    edges = list(sketch.edges) if sketch is not None else []
    exposures = {c for r in _EXPOSURE_ROLES for c in targets.get(r, [])}
    into = lambda ends: {e.cause for e in edges if e.effect in ends}  # noqa: E731
    confounders = sorted(into(set(outcome)) & into(exposures)) if edges else []
    role = next((r for r in _OUTCOME_ROLES if targets.get(r)), None)
    # exploratory when stated after looking, or when the question can claim no more than an
    # exploration (its ceiling): a hypothesis never claims above its question
    ceiling = q.ceiling if q else None
    exploratory = x.look == "after" or ceiling == "explore"
    level_from = f"the hypothesis's look ({x.look})" + (
        f" and the question's ceiling ({ceiling})" if ceiling else ""
    )
    return {
        "claim_kind": q.family if q else None,
        "level": "exploratory" if exploratory else "confirmatory",
        "outcome": ", ".join(outcome) or None,
        "population": (q.population or None) if q else None,
        "contrast": None if t is None else t.quantity + (
            f" (against: {', '.join(against)})" if against else ""),
        "answered_when": (q.done_when or None) if q else None,
        "rivals": list(dict.fromkeys(rivals)),
        "confounders": confounders,
        "for_design_basis": {
            "claim_kind": "the question's family", "level": level_from,
            "outcome": f"the {role} column of the hypothesis" if role else "no column names it",
            "population": "the question's population", "contrast": "the test's quantity"
            + (" and the smaller sets it must beat" if against else ""),
            "answered_when": "the question's done_when",
            "rivals": "the question's rivals and threats, and its rival hypotheses",
            "confounders": "the question's causal sketch" if sketch is not None
            else "no causal sketch is drawn for the question: none is named"},
    }  # fmt: skip


def _hypotheses(h: Held) -> dict[str, Any]:
    handed = {x["id"]: x for x in (h.document or {}).get("hypotheses") or []}
    runs = {r.id: r for r in h.runs}
    rows = []
    for x in h.hypotheses:
        t = x.test
        e = t.expected if t else None
        run = runs.get(e.run) if e else None
        rows.append(
            {"id": x.id, "question": x.question, "question_text": h.labels.get(x.question),
             "main": x in h.mine, "form": x.form,
             "statement": x.statement, "refuted_if": x.refuted_if, "rival": x.rival,
             "rival_prediction": x.rival_prediction or None,
             "direction": rules.direction_of(x), "prediction": x.prediction, "look": x.look,
             "looked": len(x.looked), "version": x.version,
             "sesoi": x.sesoi.value if x.sesoi else None,
             "sesoi_metric": x.sesoi.metric if x.sesoi else None,
             "sesoi_source": x.sesoi.source if x.sesoi else None,
             "sesoi_source_text": h.labels.get(x.sesoi.source) if x.sesoi else None,
             "expected": e.estimate if e else None,
             "expected_low": e.low if e else None,
             "expected_high": e.high if e else None,
             "expected_run": e.run if e else None,
             "expected_caveat": _caveat(run) if run else None,
             "against_the_size": "; ".join(rules.against_pilot(x)) or None,
             "quantity": t.quantity if t else None, "rows": t.rows if t else None,
             "supports": t.supports if t else None, "refutes": t.refutes if t else None,
             "undecided": t.undecided if t else None, "decision": t.decision if t else None,
             "against": [_dump(c) for c in t.against] if t else [],
             "confirm_on": (handed.get(x.id) or {}).get("confirm_on"),
             "uncertainty": (handed.get(x.id) or {}).get("uncertainty") or [],
             "mechanism": x.chain.mechanism if x.chain else None,
             "theory": x.chain.theory if x.chain else None, **_for_design(h, x)}
        )  # fmt: skip
    return _analysis(
        "hypotheses", "What is expected, how could it be refuted, what size matters?", rows,
        {"kind": "interval", "x": "id", "y": "expected", "low": "expected_low",
         "high": "expected_high", "line": "sesoi"}, "no hypothesis is stated",
    )  # fmt: skip


def _candidates(h: Held) -> dict[str, Any]:
    rows = [{k: c.get(k) for k in ("id", "question", "statement", "mechanism",
                                   "expected_observation", "check", "look", "current",
                                   "superseded", "grounding")}
            for c in hypothesis_candidates.view(h.record)]  # fmt: skip
    return _analysis(
        "candidates",
        "Which possible answers were explored before the hypotheses?",
        rows,
        {"kind": "table"},
        "no candidate was proposed",
    )


def _challenges(h: Held) -> dict[str, Any]:
    rows = []
    for n, c in enumerate(h.challenges, 1):
        answers = challenge.answers(h.record, c)
        check = challenge.check_of(h.record, c)
        verdicts = {v.index: v for v in (check.verdicts if check else [])}
        for i, point in enumerate(c.points):
            a, v = answers.get(i), verdicts.get(i)
            rows.append({"round": n, "stage": c.stage, "on": point.on,
                         "on_text": h.labels.get(point.on), "text": point.text,
                         "change": point.change or None,
                         "answer": None if a is None else a.choice,
                         "answer_why": None if a is None else a.reason,
                         "recheck": None if v is None else v.resolved,
                         "recheck_why": None if v is None else v.reason})  # fmt: skip
    return _analysis(
        "challenges", "What did the independent challenge raise, and did the answer hold?",
        rows, {"kind": "table", "color": "recheck"}, "no independent challenge ran",
    )  # fmt: skip


#: key -> (what it asks, how it is made)
ANALYSES: tuple[tuple[str, str, Callable[[Held], dict[str, Any]]], ...] = (
    ("search_flow", "How many papers were found, screened, set aside and kept?", _search_flow),
    ("searches", "What did each query return from each source?", _searches),
    ("papers", "Which papers were found, and what became of each?", _papers),
    ("papers_by_year", "When were the papers found published?",
     lambda h: _counted(h, "papers_by_year", "year", lambda p: [p.year or None],
                        "When were the papers found published?")),
    ("papers_by_source", "Which source found which papers?",
     lambda h: _counted(h, "papers_by_source", "source", lambda p: p.providers,
                        "Which source found which papers?",
                        notes=["a paper several sources found counts once under each: the bars "
                               "add up to more than the papers found"])),
    ("papers_by_type", "What kinds of work were found?",
     lambda h: _counted(h, "papers_by_type", "type", lambda p: [p.pub_type or None],
                        "What kinds of work were found?")),
    ("screening", "What was decided on each paper at each round?", _screening),
    ("blind_screening", "Did the blind reviewer decide each paper as the review did?",
     _blind_screening),
    ("evidence_matrix", "What does each study say about each claim?", _evidence_matrix),
    ("appraisals", "How far can each kept study be trusted?", _appraisals),
    ("agreements", "Where do the studies agree, differ or not overlap?", _agreements),
    ("gaps", "What does the literature leave open?", _gaps),
    ("question_scores", "How did the independent reviewer score each question?",
     lambda h: _scores(h, "questions", "question_scores",
                       "How did the independent reviewer score each question?")),
    ("hypothesis_scores", "How did the independent reviewer score each hypothesis?",
     lambda h: _scores(h, "hypotheses", "hypothesis_scores",
                       "How did the independent reviewer score each hypothesis?")),
    ("history", "How did each question and hypothesis change?", _history),
    ("decisions", "What was decided at each stop, and by whom?", _decisions),
    ("readiness", "What holds, and what is missing, before design?", _readiness),
    ("feasibility", "Can this data answer the chosen question?", _feasibility),
    ("concept_map", "How do the studies, gaps, questions and hypotheses link?", _concept_map),
    ("pilots", "What did this study compute on the open rows?", _pilots),
    ("looks", "Each read of the outcome", _looks),
    ("expected_studies", "Which studies did the independent reviewer expect?", _expected_studies),
    ("objections", "What did the independent review object to?", _objections),
    ("ethics", "Is each ethics question answered?", _ethics),
    ("considered", "Every question and hypothesis weighed, kept or not", _considered),
    ("hypotheses", "What is expected, how could it be refuted, what size matters?", _hypotheses),
    ("candidates", "Which possible answers were explored before the hypotheses?", _candidates),
    ("challenges", "What did the independent challenge raise?", _challenges),
)  # fmt: skip


#: the analyses whose failure could hide a warning of the highest importance
ANALYSES_MAY_WARN = frozenset({"search_flow", "papers", "history", "readiness", "looks",
                               "objections", "hypotheses"})  # fmt: skip


def analyses(h: Held, failed: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Every analysis; one that fails stands empty with what failed."""
    out = []
    for key, question, make in ANALYSES:
        before = len(failed)
        made = guard.call(f"the analysis {key}", lambda m=make: m(h), None, failed)
        if made is None:
            failed[before]["may_warn"] = key in ANALYSES_MAY_WARN
        out.append(
            made if made is not None else guard.analysis(key, question, failed[before]["error"])
        )
    return out


# ---- the takeaways ------------------------------------------------------------------------------


def _of(made: dict[str, dict[str, Any]], key: str) -> list[dict[str, Any]]:
    return (made.get(key) or {}).get("rows") or []


class Tally:
    """The counts the takeaways write, each kept as a row of the ``counts`` analysis so every
    number of a takeaway names a cell that holds it."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    def __call__(self, what: str, value: Any, about: str = "") -> dict[str, Any]:
        self.rows[what] = {"what": what, "count": value, "about": about or what}
        return _cell("counts", "count", what=what)

    def analysis(self) -> dict[str, Any]:
        return _analysis(
            "counts", "Every count a takeaway states, by what it counts", list(self.rows.values()),
            {"kind": "table"}, "no takeaway states a count",
        )  # fmt: skip


def _t_question(h: Held, made: dict, n: Tally) -> list[dict[str, Any]]:
    out = []
    if h.main is not None:
        why = f"Its answer can claim {h.main.ceiling} at most" + (
            f", because {'; '.join(h.main.ceiling_reasons)}." if h.main.ceiling_reasons else "."
        )
        if h.main.why_it_matters:
            why = f"Why it matters: {h.main.why_it_matters.rstrip('.')}. {why}"
        out.append(_takeaway(
            4, "finding", "question", f"The question chosen: {h.main.text}", why=why,
            ids=[h.main.id], basis=[_cell("history", "text", id=h.main.id)],
            figure=_shown("history", id=h.main.id),
        ))  # fmt: skip
    elif h.stopped is not None:
        out.append(_takeaway(
            5, "warning", "question", f"The study stopped without a question: {h.stopped.why}",
            why="This data cannot answer what the researcher cares about; it needs "
            + ("; ".join(h.stopped.needs) or "something not named") + ".",
            ids=[h.stopped.id], section="summary",
            basis=[n("stop", h.stopped.why, "why the study stopped")],
        ))  # fmt: skip
    if h.purpose is not None:
        said = (f"What the answer decides: if it holds, {h.purpose.if_a.rstrip('.')}; if not, "
                f"{h.purpose.if_b.rstrip('.')}.")  # fmt: skip
        out.append(_takeaway(
            4, "finding", "context", said, why=f"It serves: {h.purpose.use}",
            ids=[h.purpose.id], section="question",
            basis=[n("purpose", [h.purpose.if_a, h.purpose.if_b], "what each answer leads to")],
        ))  # fmt: skip
        if h.purpose.same_action:
            out.append(_takeaway(5, "warning", "context", framing.SAME_ACTION,
                                 ids=[h.purpose.id], section="limits"))  # fmt: skip
    history = _of(made, "history")
    # one change per wording that still stands: the ones before it were reworded again since
    reworded_again = {x["replaces"] for x in history if x["meaning_changed"] and x["replaces"]}
    for row in history:
        if row["meaning_changed"] and row["replaces"] and row["id"] not in reworded_again:
            what = "question" if row["kind"] == "question" else "hypothesis"
            person = row["decided"] is not None and not str(row["decided_by"]).startswith("agent:")
            out.append(_takeaway(
                3 if person else 5, "changed" if person else "warning",
                "question" if what == "question" else "hypothesis",
                f"The {what} changed its meaning ({row['changed']}) from version "
                f"{row['version'] - 1} to {row['version']}: now \"{row['text']}\"."
                + ("" if person else " No person's decision on this change is recorded."),
                why=(f"A person decided: {row['decided']}." if person else
                     "A change of meaning is the person's to decide: read it as it stands now "
                     "before you rely on it."),
                decided=None if row["decided"] is None else {"choice": row["decided"],
                                                             "by": row["decided_by"]},
                ids=[row["id"], row["replaces"]], section="question" if person else "limits",
                basis=[_cell("history", f, id=row["id"]) for f in ("version", "text")]
                + [_cell("history", "version", id=row["replaces"])],
                figure=_shown("history", id=row["id"]),
            ))  # fmt: skip
    return out


def _t_hypotheses(h: Held, made: dict, n: Tally) -> list[dict[str, Any]]:
    out = []
    looks = made.get("looks") or {}
    for x in h.mine:
        sesoi = (f" The smallest effect that matters is {x.sesoi.value} ({x.sesoi.metric}), "
                 f"set by {h.labels.get(x.sesoi.source, x.sesoi.source)}."
                 if x.sesoi else " No size of effect that matters is set: only its sign can "
                 "refute it.")  # fmt: skip
        out.append(_takeaway(
            4, "finding", "hypothesis", f"Expected: {x.statement}",
            why=f"Refuted if: {x.refuted_if.rstrip('.')}.{sesoi}", ids=[x.id, *x.grounds],
            basis=[_cell("hypotheses", f, id=x.id) for f in ("statement", "sesoi")],
            figure=_shown("hypotheses", id=x.id),
        ))  # fmt: skip
        if x.look == "after":
            here = sum(r["id"] in x.looked and r["where"] == "this study"
                       for r in looks.get("rows") or [])  # fmt: skip
            out.append(_takeaway(
                5, "warning", "hypothesis",
                f"The hypothesis was stated after its columns were looked at "
                f"({_count(len(x.looked), 'look')}: {here:,} in this study, "
                f"{len(x.looked) - here:,} before it): what it grew from does not test it.",
                why="It can be confirmed only on rows nobody has looked at, or on new data.",
                ids=[x.id, *x.looked], section="limits", figure=_shown("looks"),
                basis=[_cell("hypotheses", "looked", id=x.id),
                       n(f"looks_here:{x.id}", here, "looks of this study it grew from"),
                       n(f"looks_before:{x.id}", len(x.looked) - here,
                         "looks from before this study it grew from")],
            ))  # fmt: skip
        t = x.test
        if t and t.expected:
            e, said = t.expected, rules.against_pilot(x)
            run = next((r for r in h.runs if r.id == e.run), None)
            caveat = _caveat(run) if run else None
            unsettled = any(k in s for s in said for k in ("settle neither", "other direction",
                                                            "go against"))  # fmt: skip
            text = (f"On the open rows the study's own analysis puts it at {e.estimate:.4g} "
                    f"(from {e.low:.4g} to {e.high:.4g})")  # fmt: skip
            text += f": {said[-1].split(': ', 1)[-1]}." if said else "."
            out.append(_takeaway(
                5 if unsettled else 4, "warning" if unsettled else "finding", "hypothesis", text,
                why="Read on rows already seen: it says what to expect, not whether it holds."
                + (f" Its own run warns: {caveat}." if caveat else "")
                + (" " + " ".join(s[0].upper() + s[1:] + "." for s in said[:-1])
                   if len(said) > 1 else ""),
                ids=[x.id, e.run],
                basis=[_cell("hypotheses", f, id=x.id) for f in
                       ("expected", "expected_low", "expected_high", "sesoi", "against_the_size")],
                figure=_shown("hypotheses", id=x.id),
            ))  # fmt: skip
        if t and t.against:
            out.append(_takeaway(
                3, "open", "hypothesis",
                f"The model must also do better than {_count(len(t.against), 'smaller set')} "
                "of columns: " + "; ".join(f"{c.label} ({', '.join(c.columns)})"
                                          for c in t.against) + ".",
                why="A rival that says those columns are enough.", ids=[x.id],
                basis=[_cell("hypotheses", "against", id=x.id),
                       n(f"against:{x.id}", len(t.against), "smaller sets of columns to beat")],
                figure=_shown("hypotheses", id=x.id),
            ))  # fmt: skip
    for i, text in enumerate(challenge.left_open(h.record)):
        out.append(
            _takeaway(
                3,
                "open",
                "hypothesis",
                text,
                figure=_shown("challenges"),
                section="limits",
                basis=[n(f"left_open:{i}", text, "a challenge left open")],
            )
        )
    return out


def _t_handoff(h: Held, made: dict, n: Tally) -> list[dict[str, Any]]:
    out = []
    ready = h.ready
    if ready is not None and not ready["reached"]:
        missing = [c["why"] for x in h.readiness["levels"] for c in x["conditions"]
                   if not c["holds"]]  # fmt: skip
        out.append(_takeaway(
            5, "warning", "handoff",
            "The question is not ready for experiment design: "
            + ("; ".join(missing) or "no condition is named") + ".",
            why="Design would take it over with these still open.", section="limits",
            basis=[_cell("readiness", "condition", holds=False)] if missing else [],
            figure=_shown("readiness"),
        ))  # fmt: skip
        if h.published or h.handed is not None:
            versions = ", ".join(str(x.version) for x in h.published)
            out.append(_takeaway(
                5, "warning", "handoff",
                f"It was handed on to design although it is not ready (handed version "
                f"{versions}).",
                why="Design received it with what is missing above; its results rest on it.",
                ids=[x.id for x in h.published], section="limits", figure=_shown("readiness"),
                basis=[n("handed_versions", [x.version for x in h.published],
                         "the versions handed on")],
            ))  # fmt: skip
    if h.refused is not None:
        out.append(_takeaway(
            5, "warning", "handoff",
            f"It cannot be handed on as it stands now: {h.refused}"
            + (f" What design reads is {h.document_from}." if h.document_from else ""),
            why="What the study holds now and what design received differ until this is "
            "cleared.", section="limits",
            basis=[n("refused", [h.refused, h.document_from], "why it cannot be handed on now")],
        ))  # fmt: skip
    if h.critique_state == "stale":
        out.append(_takeaway(
            5, "warning", "critique",
            "The study changed after the independent review: the changes were not reviewed.",
            why="What the review approved is not what is handed on.", figure=_shown("objections"),
        ))  # fmt: skip
    if h.report is None:
        out.append(_takeaway(
            2, "noted", "handoff",
            "The assistant has not written the report yet: the numbers here stand alone.",
            section="summary",
        ))  # fmt: skip
    return out


def _t_literature(h: Held, made: dict, n: Tally) -> list[dict[str, Any]]:
    out = []
    flow = made.get("search_flow") or {}
    c = {r["stage"]: r["count"] for r in flow.get("rows") or []}
    if c.get("identified"):
        share = c["not_screened"] / max(c["found"], 1)
        at = lambda stage: _cell("search_flow", "count", stage=stage)  # noqa: E731
        waiting = f", {c[AWAITING]:,} passed a round and wait for the next" if c[AWAITING] else ""
        if c[UNAVAILABLE]:
            waiting += f", {c[UNAVAILABLE]:,} stopped because their text could not be had"
        out.append(_takeaway(
            5 if share >= 0.5 else 3, "warning" if share >= 0.5 else "open", "literature",
            f"The searches found {c['identified']:,} records ({c['duplicates']:,} duplicates), "
            f"{c['found']:,} papers: {c['screened']:,} were screened at some round"
            f"{waiting}, {c['not_screened']:,} were not screened at all; {c['excluded']:,} set "
            f"aside, {c['included']:,} kept and {c['citable']:,} with a checked quote"
            + (f" ({c['not_from_a_search']:,} of those set aside or kept no search found)"
               if c["not_from_a_search"] else "") + ".",
            why="What the review did not screen it cannot speak for: the evidence rests on "
            f"{_count(c['included'], 'study', 'studies')}.", figure=_shown("search_flow"),
            basis=[at(s) for s in ("identified", "duplicates", "found", "screened", AWAITING,
                                   UNAVAILABLE,
                                   "not_screened", "excluded", "included", "citable",
                                   "not_from_a_search")],
        ))  # fmt: skip
    failed = [r for r in _of(made, "searches") if r.get("error")]
    if failed:
        errors = list(dict.fromkeys(r["error"] for r in failed))
        out.append(_takeaway(
            3, "open", "literature",
            f"{_count(len(errors), 'request')} to a source failed: "
            + _some(errors, "searches") + ".",
            why="Papers only those sources hold are missing.", figure=_shown("searches"),
            basis=[_cell("searches", "error", failed=True),
                   n("failed_requests", len(errors), "requests to a source that failed")],
        ))  # fmt: skip
    missed = [r for r in _of(made, "expected_studies") if not r["in_the_review"]]
    if missed:
        out.append(_takeaway(
            3, "open", "literature",
            f"The independent reviewer expected {_count(len(missed), 'study', 'studies')} the "
            "review does not hold: " + _some([r["title"] for r in missed], "expected_studies")
            + ".", figure=_shown("expected_studies"), section="limits",
            basis=[_cell("expected_studies", "title", in_the_review=False),
                   n("expected_missing", len(missed), "expected studies the review lacks")],
        ))  # fmt: skip
    blind = made.get("blind_screening") or {}
    if blind.get("compared"):
        k = blind["kappa"]
        out.append(_takeaway(
            2, "noted", "critique",
            f"The independent reviewer screened {_count(blind['compared'], 'paper')} again "
            f"without seeing the decisions and agreed on {blind['agreed']:,}"
            + ("" if k is None else f" (kappa {k:.2f})") + ".",
            why="Few papers say little about agreement." if blind["compared"] < 10 else None,
            basis=[n("blind_compared", blind["compared"], "papers screened blind and compared"),
                   n("blind_agreed", blind["agreed"], "of them decided the same"),
                   n("blind_kappa", k, "Cohen's kappa of the blind screening")],
            figure=_shown("blind_screening"), section="evidence",
        ))  # fmt: skip
    return out


def _t_synthesis(h: Held, made: dict, n: Tally) -> list[dict[str, Any]]:
    risky = [a for a in h.appraisals.values() if a.risk_of_bias in ("high", "unclear")]
    if not risky:
        return []
    return [_takeaway(
        4, "finding", "synthesis",
        f"Of {_count(len(h.appraisals), 'kept study', 'kept studies')} appraised, "
        f"{len(risky)} {'carries' if len(risky) == 1 else 'carry'} a high or unclear risk "
        "of bias.",
        why=_some([a.why for a in risky], "appraisals"), ids=[a.card for a in risky],
        basis=[n("appraised", len(h.appraisals), "kept studies appraised"),
               n("risky", len(risky), "with a high or unclear risk of bias")],
        figure=_shown("appraisals"),
    )]  # fmt: skip


def _t_critique(h: Held, made: dict, n: Tally) -> list[dict[str, Any]]:
    out, rows = [], _of(made, "objections")
    blocking = [r for r in rows if r["open"] and r["blocking"]]
    unanswered = [r for r in rows if r["open"] and not r["blocking"]]
    dismissed = [r for r in rows if r["blocking"] and r["answer"] in ("disagree", "limitation")
                 and r["answer_by_a_person"] is False]  # fmt: skip
    cannot = [r for r in rows if r["answer"] == "confirmed" and r["needs"]]
    if blocking:
        out.append(_takeaway(
            5, "warning", "critique",
            f"{_count(len(blocking), 'blocking objection')} of the independent review still "
            "open: " + _some([r["text"] for r in blocking], "objections"),
            basis=[_cell("objections", "text", open=True, blocking=True),
                   n("blocking_open", len(blocking), "blocking objections still open")],
            figure=_shown("objections"), section="limits",
        ))  # fmt: skip
    if dismissed:
        out.append(_takeaway(
            5, "warning", "critique",
            f"The assistant, not a person, set aside "
            f"{_count(len(dismissed), 'blocking objection')} of the independent review: "
            + _some([f"{r['text']} ({r['answer']}: {r['answer_why']})" for r in dismissed],
                    "objections"),
            why="An independent check is answered by a person: the assistant's own answer does "
            "not clear what it was checked on.", section="limits", figure=_shown("objections"),
            basis=[_cell("objections", f, blocking=True, answer_by_a_person=False)
                   for f in ("text", "answer_why")]
            + [n("dismissed_by_assistant", len(dismissed),
                 "blocking objections the assistant set aside")],
        ))  # fmt: skip
    if cannot:
        out.append(_takeaway(
            4, "finding", "critique",
            f"{_count(len(cannot), 'objection')} confirmed that this study cannot repair: "
            + _some([f"{r['text']} (needs {r['needs']})" for r in cannot], "objections"),
            why="They stand as limits of whatever the question concludes.", section="limits",
            figure=_shown("objections"),
            basis=[_cell("objections", f, answer="confirmed") for f in ("text", "needs")]
            + [n("confirmed_unrepairable", len(cannot), "confirmed objections not repairable")],
        ))  # fmt: skip
    if unanswered:
        out.append(_takeaway(
            3, "open", "critique",
            f"{_count(len(unanswered), 'objection')} of the independent review with no "
            "answer.", figure=_shown("objections"),
            basis=[n("unanswered", len(unanswered), "objections with no answer")],
        ))  # fmt: skip
    answered = Counter(r["answer"] for r in rows if r["answer"])
    if answered:
        out.append(_takeaway(
            2, "noted", "critique",
            f"Of {_count(len(rows), 'objection')}: "
            + ", ".join(f"{k} {v}" for v, k in answered.most_common()) + ".",
            figure=_shown("objections"), section="did_not_hold",
            basis=[n("objections", len(rows), "objections of the independent review"),
                   *(n(f"answered:{v}", k, f"objections answered {v}")
                     for v, k in answered.most_common())],
        ))  # fmt: skip
    return out


def _t_context(h: Held, made: dict, n: Tally) -> list[dict[str, Any]]:
    out = []
    items = made.get("ethics") or {"rows": [], "warnings": []}
    left = [i for i in items["rows"] if not i["answered"]]
    if left:
        out.append(_takeaway(
            3, "open", "context",
            f"{_count(len(left), 'ethics question')} of {len(items['rows'])} not answered: "
            + "; ".join(i["question"] for i in left) + ".", figure=_shown("ethics"),
            basis=[_cell("ethics", "question", answered=False),
                   n("ethics_open", len(left), "ethics questions not answered"),
                   n("ethics", len(items["rows"]), "ethics questions")], section="limits",
        ))  # fmt: skip
    for i, w in enumerate(items.get("warnings") or []):
        out.append(
            _takeaway(
                3,
                "open",
                "context",
                w,
                figure=_shown("ethics"),
                section="limits",
                basis=[n(f"ethics_warning:{i}", w, "an ethics warning")],
            )
        )
    dropped = [r for r in _of(made, "considered") if not r["kept"]]
    if dropped:
        out.append(_takeaway(
            2, "did_not_hold", "question",
            f"{_count(len(dropped), 'question or hypothesis', 'questions and hypotheses')} "
            "weighed and not kept: "
            + _some([r["text"] + (f" ({r['why_not']})" if r.get("why_not") else "")
                     for r in dropped], "considered") + ".",
            why="They count in the number of comparisons the study made.",
            figure=_shown("considered"), section="did_not_hold",
            basis=[_cell("considered", f, kept=False) for f in ("text", "why_not")
                   if any(f in r for r in dropped)]
            + [n("not_kept", len(dropped), "questions and hypotheses weighed and not kept")],
        ))  # fmt: skip
    judged = [d for d in h.decisions if not d.known]
    if judged:
        out.append(_takeaway(
            2, "noted", "context",
            f"The researcher did not know {_count(len(judged), 'answer')}; the assistant decided: "
            + _some([f"{h.labels.get(d.subject, d.subject)}: {d.choice}" for d in judged],
                    "decisions") + ".",
            why="Whoever takes the study on reads whose call it was.",
            basis=[_cell("decisions", f, known=False) for f in ("subject", "choice")]
            + [n("assistant_decided", len(judged), "answers the assistant decided")],
            figure=_shown("decisions"),
        ))  # fmt: skip
    return out


#: the groups of takeaways, each made apart so one failing leaves the others; ``True``: the group
#: may hold a warning of the highest importance, so its failure is told at that importance
TAKEAWAYS: tuple[tuple[str, Callable[[Held, dict, Tally], list[dict[str, Any]]], bool], ...] = (
    ("question", _t_question, True), ("hypotheses", _t_hypotheses, True),
    ("handoff", _t_handoff, True), ("literature", _t_literature, True),
    ("synthesis", _t_synthesis, False), ("critique", _t_critique, True),
    ("context", _t_context, False),
)  # fmt: skip


def _takeaways(h: Held, made: dict[str, dict[str, Any]], failed: list[dict[str, Any]],
               n: Tally) -> list[dict[str, Any]]:  # fmt: skip
    out = []
    _TALLY.set(n)
    _UNLISTED.set([])
    for what, make, may_warn in TAKEAWAYS:
        before = len(failed)
        out += guard.call(f"the takeaways on {what}", lambda m=make: m(h, made, n), [], failed)
        if len(failed) > before:
            failed[-1]["may_warn"] = may_warn
    for f in failed:
        top = bool(f.get("may_warn"))
        out.append(_takeaway(
            5 if top else 3, "warning" if top else "open", "handoff",
            f"{f['what'][0].upper()}{f['what'][1:]} could not be read: {f['error']}; what it "
            "would have said is unknown.",
            why="It may hide a warning that would break a conclusion: do not rely on the rest "
            "until it reads again." if top else "What rests on it shows empty.",
            section="limits", basis=[n(f"failed:{f['what']}", f["error"], "a part that failed")],
        ))  # fmt: skip
    return sorted(out, key=lambda t: -t["importance"])


# ---- the whole ----------------------------------------------------------------------------------


def _top(takeaways: list[dict[str, Any]], at_least: int = 5) -> list[dict[str, Any]]:
    """Every takeaway of importance 5, then the most important others up to ``at_least``."""
    fives = [t for t in takeaways if t["importance"] == 5]
    rest = [t for t in takeaways if t["importance"] < 5]
    return [*fives, *rest[: max(at_least - len(fives), 0)]]


def _chain(h: Held, item_id: str) -> list[Any]:
    """``item_id`` and the versions before it, first one first."""
    by_id = {q.id: q for q in h.all_questions}
    line, at = [], by_id.get(item_id)
    while at is not None and at not in line:
        line.append(at)
        at = next((by_id[b] for b in at.based_on if b in by_id), None)
    return list(reversed(line))


def _comparisons(h: Held, made: dict[str, dict[str, Any]]) -> dict[str, Any]:
    line = _chain(h, h.main.id) if h.main else []
    blind = made.get("blind_screening") or {}
    return {
        "first_and_final_question": None if not line else {
            "first": line[0].text, "final": line[-1].text, "same": len(line) == 1,
            "versions": [{"id": q.id, "version": q.version, "text": q.text} for q in line],
            "changes": [r for r in _of(made, "history") if r["id"] in {q.id for q in line[1:]}]},
        "assistant_and_blind_reviewer": None if h.blind is None else {
            "reviewer_questions": h.blind.questions,
            "reviewer_rivals": h.blind.rivals,
            "rivals_named": h.main.rivals if h.main else [],
            "out_of_reach": h.blind.out_of_reach,
            "screening": {k: blind.get(k) for k in ("compared", "agreed", "kappa")},
            "screening_on_cards": None if h.critique is None or h.critique.agreement is None
            else _dump(h.critique.agreement)},
        "hypotheses_and_rivals": [
            {"id": x.id, "statement": x.statement, "rival": x.rival,
             "rival_prediction": x.rival_prediction or None,
             "against": [_dump(c) for c in x.test.against] if x.test else []} for x in h.mine],
        "support_and_objections": [
            {"id": x.id, "statement": x.statement, "grounds": x.grounds,
             "objections": [r for r in _of(made, "objections") if r["on"] in (x.id, x.question)],
             "challenges": [r for r in _of(made, "challenges") if r["on"] == x.id]}
            for x in h.mine],
        "data_and_question": _of(made, "feasibility"),
    }  # fmt: skip


def _unknown(value: Any) -> str:
    return "could not be read" if value is None else f"{value:,}"


def overview(h: Held) -> dict[str, Any]:
    failed = list(h.failed)
    made_list = analyses(h, failed)
    made = {a["key"]: a for a in made_list}
    n = Tally()
    takeaways = _takeaways(h, made, failed, n)
    made_list.append(n.analysis())
    flow = {r["stage"]: r["count"] for r in _of(made, "search_flow")}
    unread = lambda *names: any(x in h.unread for x in names)  # noqa: E731
    work = {
        "searches": None if h.prisma is None else h.prisma.get("searches", 0),
        "papers_found": flow.get("found"), "screened": flow.get("screened"),
        "kept": flow.get("included"),
        "questions": None if unread("current questions") else len({q.id for q in h.current}),
        "question_versions": None if unread("Question") else len(h.all_questions),
        "hypotheses": None if unread("current hypotheses") else len(h.hypotheses),
        "hypothesis_versions": None if unread("Hypothesis") else len(h.all_hypotheses),
        "objections": None if unread("independent review") else (
            len(h.critique.objections) if h.critique else 0),
        "runs_of_code": None if unread("Run") else len(h.runs),
    }  # fmt: skip
    ready = h.ready
    levels = (h.readiness or {}).get("levels") or []
    last = levels[-1] if levels else None
    missing = [c["why"] for c in (last or {}).get("conditions", []) if not c["holds"]]
    comparisons = guard.call("the comparisons", lambda: _comparisons(h, made), {}, failed)
    handed = None
    if h.published or h.handed is not None:
        latest = h.published[-1] if h.published else None
        handed = {
            "ids": [x.id for x in h.published],
            "versions": [x.version for x in h.published],
            "sha256": (h.handed.document_sha256 if h.handed is not None
                       else getattr(latest, "document_sha256", None)),
            "while_not_ready": ready is not None and not ready["reached"],
        }  # fmt: skip
    made_overview = {
        "headline": {
            "question": h.main.text if h.main else None,
            "why_it_matters": h.main.why_it_matters or None if h.main else None,
            "ceiling": h.main.ceiling if h.main else None,
            "ceiling_reasons": h.main.ceiling_reasons if h.main else [],
            "decides": None if h.purpose is None else {
                "use": h.purpose.use, "if_it_holds": h.purpose.if_a,
                "if_not": h.purpose.if_b, "same_action": h.purpose.same_action},
            "purpose": None if h.purpose is None else _dump(h.purpose),
            "stopped": None if h.stopped is None else _dump(h.stopped),
            "data_version": h.data.version if h.data else None,
            "work": work,
        },
        "takeaways": takeaways,
        "journey": timeline.journey(h.visits),
        "analyses": made_list,
        "comparisons": comparisons,
        "use": {
            "level": None if ready is None else ("handoff" if ready["reached"] else None),
            "readiness_read": h.readiness is not None,
            "levels": [{"level": x["level"], "reached": x["reached"],
                        "holds": [c["why"] for c in x["conditions"] if c["holds"]],
                        "missing": [c["why"] for c in x["conditions"] if not c["holds"]]}
                       for x in levels],
            "notes": (h.readiness or {}).get("notes") or [],
            "limits": list((h.document or {}).get("limitations") or []),
            "limits_from": h.document_from,
            "handed": handed,
            "not_handed_because": h.refused,
            "document_from": h.document_from or ("the study as it stands now"
                                                 if h.document is not None else None),
        },
        "next": {
            "for_design": [
                {"hypothesis": x.id, "statement": x.statement,
                 "test": None if x.test is None else _dump(x.test)}
                for x in h.mine
            ],
            "other_questions": [r for r in _of(made, "considered")
                                if r["kind"] == "question" and not r["kept"]],
        },
        "report": h.report,
        "report_missing": None if h.report is not None else (
            "The assistant has not written the report yet: the numbers stand alone."),
        "failed": failed,
        "take_away": listed(),
    }  # fmt: skip
    top = _top(takeaways)
    if h.readiness is None:
        usable = "could not be read: whether it is ready for design is unknown"
    elif ready is None:
        usable = "unknown: the readiness names no level"
    elif ready["reached"]:
        usable = "handoff to design"
    else:
        usable = "not ready for design: read it as a draft." + (
            " Handed on to design although not ready." if handed else ""
        )
    first = {
        "what_it_is": h.main.text if h.main else (
            f"Stopped: {h.stopped.why}" if h.stopped else
            "Could not be read" if unread("current questions") else "No question is chosen yet"),
        "why_it_matters": h.main.why_it_matters or None if h.main else None,
        "about": h.purpose.use if h.purpose else None,
        "decides": made_overview["headline"]["decides"],
        "what_was_done": f"searches: {_unknown(work['searches'])}; papers found: "
        f"{_unknown(work['papers_found'])}, screened: {_unknown(work['screened'])}, kept: "
        f"{_unknown(work['kept'])}; questions weighed: {_unknown(work['questions'])} "
        f"(versions: {_unknown(work['question_versions'])}); hypotheses weighed: "
        f"{_unknown(work['hypotheses'])} (versions: {_unknown(work['hypothesis_versions'])}); "
        f"objections from the independent review: {_unknown(work['objections'])}",
        "most_important": [{k: t.get(k) for k in ("text", "why", "importance", "figure",
                                                  "basis")} for t in top],  # fmt: skip
        "more_takeaways": len(takeaways) - len(top),
        "usable_for": usable,
        "what_stops_the_next_level": missing,
        "what_next": [f"Design a test of: {x.statement}" for x in h.mine]
        or [f"Answer: {m}" for m in missing],
        "failed": [{"what": f["what"], "error": f["error"],
                    "may_hide_a_warning": bool(f.get("may_warn"))} for f in failed],
    }  # fmt: skip
    return {"first_screen": first, **made_overview}


#: phase -> the parts it gathered; each is ``(key, read)``
PARTS: dict[str, tuple[tuple[str, Any], ...]] = {
    "context": (
        ("purpose", lambda h: None if h.purpose is None else _dump(h.purpose)),
        ("intake", lambda h: next((_dump(x) for x in reversed(list(h.record.items(Intake)))),
                                  None)),
        ("ethics", lambda h: ethics.checklist(h.record, [h.main] if h.main else h.current,
                                              h.data)),
        ("decisions", lambda h: [_dump(d) for d in h.decisions]),
    ),
    "question": (
        ("questions", lambda h: [_dump(q) for q in h.all_questions]),
        ("considered", lambda h: _considered(h)["rows"]),
        ("pilots", lambda h: _pilots(h)["rows"]),
    ),
    "literature": (
        ("protocol", lambda h: [_dump(x) for x in h.record.items(Protocol)]),
        ("searches", lambda h: [{**x.model_dump(mode="json", exclude={"records"}),
                                 "records": len(x.records)} for x in h.searches]),
        ("flow", lambda h: {**(h.prisma or {}), **_flow_counts(h)}),
        ("screening", lambda h: screening.progress(h.record)),
        ("cards", lambda h: [_dump(c) for c in h.cards]),
    ),
    "synthesis": (
        ("matrix", lambda h: synthesis.matrix(h.record)),
        ("appraisals", lambda h: [_dump(a) for a in h.appraisals.values()]),
        ("agreements", lambda h: evidence_comparison.view(h.record)),
        ("gaps", lambda h: [_dump(g) for g in synthesis.gaps(h.record)]),
    ),
    "hypothesis": (
        ("candidates", lambda h: hypothesis_candidates.view(h.record)),
        ("hypotheses", lambda h: [_dump(x) for x in h.all_hypotheses]),
        ("challenges", lambda h: [_dump(c) for c in h.challenges]),
        ("purpose_check", lambda h: [_dump(x) for x in h.record.items(Purpose)]),
    ),
    "critique": (
        ("blind_review", lambda h: None if h.blind is None else _dump(h.blind)),
        ("objections", lambda h: _objections(h)["rows"]),
    ),
    "handoff": (
        ("readiness", lambda h: h.readiness),
        ("document", lambda h: None if h.document is None else {
            "from": h.document_from or "the study as it stands now", "document": h.document}),
        ("published", lambda h: [_dump(x) for x in h.published]),
        ("effort", lambda h: h.effort),
    ),
}  # fmt: skip


def phases_of(h: Held) -> dict[str, Any]:
    done = timeline.by_phase(h.visits)
    out = {}
    for phase, parts in PARTS.items():
        found = []
        for key, read in parts:
            failed: list[dict[str, str]] = []
            d = guard.call(f"the part {key}", lambda r=read: r(h), None, failed)
            part = {"key": key, "section": SECTION_OF.get(phase, "summary"), "data": d}
            if failed:
                part["empty"] = f"could not be made: {failed[0]['error']}"
            elif d in (None, [], {}):
                part["empty"] = "nothing was gathered here yet"
            found.append(part)
        out[phase] = {"ran": done.get(phase, []), "parts": found}
    return out


def results(record: Any, data: DataView | None, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """``{phases, overview}`` of the question Workspace."""
    h = Held(record, data, rows)
    return {"phases": phases_of(h), "overview": overview(h)}
