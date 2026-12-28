"""What happened in a Workspace, phase by phase, read from its Study Record. The same for every
kind: ``plan`` names the kind's phases, ``first`` the phase before any is entered, and an object of
the kind (``{plan}.…``) not named in ``MADE`` is an entry of its own kind.

``visits`` gives each stay in a phase, in order: a phase entered again shows again, with why. An
entry of ``ran`` is ``{kind, at, seq, by, text, ...}`` in the words the record wrote at the time.
``effort`` counts the work: turns, model calls, tokens, tools, looks at the outcome. A kind of
record shown nowhere is counted (``not_listed``), so nothing goes missing silently."""

from __future__ import annotations

from collections import Counter
from typing import Any

from management.workspace.continuity import REVIEW_ENDED, REVIEW_STARTED
from management.workspace.statements import STATED

#: something settled, by the assistant or the person: each can be changed later
SETTLED = ("seal.decided", "order.settled", "unit.unknown", "metric.settled", STATED,
           "timing.settled",  # of studies made before the statements
           "finding.classified", "personal.named")  # fmt: skip
#: objects that are work done, and the kind of entry each is
MADE = {
    "data.run": "code",
    "data.chart": "chart",
    "data.prediction": "prediction",
    "data.look": "look",
    "data.pattern": "pattern",
    "data.feature": "feature",
    "data.lineup": "lineup",
    "data.lineupchoice": "lineup",
    "data.multiverse": "other_recipes",
    "data.verification": "verification",
    "data.datacontext": "understanding",
    "data.documentextract": "quote",
    "data.paramschange": "threshold",
    "data.raisedquestion": "question",
    "data.limitation": "limitation",
    "data.numberwarning": "number_warning",
    "data.purposeview": "view",
    "recipe": "recipe",
    "critic.blind_analysis": "critique",
    "critic.critique": "critique",
    "data.handoff": "handoff",
    "data.report": "report",
}
#: kinds that repeat what another entry already tells
TOLD = ("tool.started", "approval.requested", "exposure", "usage", "turn.started", "phase.summary",
        "phase.entered", "job.queued", "rule.look_recorded")  # fmt: skip


def _entry(row: dict[str, Any], kind: str, text: str | None, **more: Any) -> dict[str, Any]:
    actor = row.get("actor") or {}
    kept = {k: v for k, v in more.items() if v not in (None, [], {}, "")}
    return {
        "kind": kind,
        "at": row.get("created_at"),
        "seq": row["seq"],
        "by": actor.get("label") or actor.get("kind"),
        "text": text,
        **kept,
    }


#: what a run that read the outcome says of its output while the outcome is still closed
UNTIL_OPENED = "held until the outcome is opened"


def _run(data: dict[str, Any], gated: bool = False) -> dict[str, Any]:
    """A run of code; an output held back says which rule held it. While the outcome is closed
    (``gated``), a run that read it says only that it ran."""
    closed = gated and bool(data.get("reads_outcome"))
    shown = data.get("output_status") != "withheld" and not closed
    return {
        "id": data.get("id"),
        "code": data.get("command"),
        "status": data.get("execution_status"),
        "output": data.get("output") if shown else None,
        "output_status": "withheld" if closed else data.get("output_status"),
        "held_back_by": UNTIL_OPENED if closed else data.get("reason_code"),
        "reads_outcome": data.get("reads_outcome"),
    }


def visits(
    rows: list[dict[str, Any]],
    plan: str = "data",
    first: str = "choose",
    gate: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """``rows``: the records of the Workspace in order (``record.record_item``). ``gate``: while
    the outcome is closed, what a reader may see of the checks: ``by_check``, ``clear`` and
    ``skipped``, counted from the open findings, not from what the job found (those counts move
    with the outcome). Runs that read the outcome then say only that they ran."""
    gated = gate is not None
    started: dict[str, dict] = {}
    asked: dict[str, dict] = {}
    own = f"{plan}."
    stays = [_stay(first, None, None)]
    unlisted: Counter = Counter()
    for row in sorted(rows, key=lambda r: r["seq"]):
        p, kind = row.get("payload") or {}, row["kind"]
        data = p.get("data") or {}
        here, text = stays[-1]["ran"], p.get("summary")
        if kind == "phase.entered" and p.get("plan", "data") == plan:
            seen = {s["phase"] for s in stays}
            stays.append(_stay(p["phase"], row.get("created_at"), p.get("reason")))
            stays[-1]["came_back"] = p["phase"] in seen
        elif kind == "phase.summary" and p.get("plan", "data") == plan:
            stays[-1]["said"], stays[-1]["left_open"] = p.get("text"), p.get("open") or []
        elif kind == "tool.started":
            started[p.get("call_id")] = p
        elif kind == "tool.finished":
            begun = started.get(p.get("call_id")) or {}
            here.append(
                _entry(row, "tool", begun.get("title") or text, tool=p.get("tool"),
                       why=begun.get("why"), status=p.get("status"),
                       duration_ms=p.get("duration_ms"), reads_outcome=p.get("reads_outcome"))
            )  # fmt: skip
        elif kind == "approval.requested":
            asked[p.get("call_id")] = p
        elif kind == "approval.decided":
            card = asked.get(p.get("call_id")) or {}
            given = card.get("arguments") or {}
            here.append(
                _entry(row, "answer", given.get("question") or text, answer=p.get("answer"),
                       decision=p.get("decision"), options=given.get("options"),
                       # the card's own carries the marks; an older card has only the arguments
                       context=card.get("context") or given.get("context"),
                       why=given.get("explanation"), note=p.get("note") or p.get("reason"))
            )  # fmt: skip
        elif kind == "ask.resolved":
            # the answer to a question asked through a card is told by ``approval.decided``
            if not any(e["kind"] == "answer" and e["text"] == p.get("question") for e in here):
                here.append(
                    _entry(row, "answer", p.get("question") or text, answer=p.get("answer"))
                )
        elif kind in SETTLED:
            here.append(
                _entry(row, "decision", text, about=kind, why=p.get("reason") or p.get("words"),
                       evidence=p.get("evidence"))
            )  # fmt: skip
        elif kind == "message.done":
            here.append(_entry(row, "message", p.get("text")))
        elif kind in ("job.finished", "job.failed"):
            result = p.get("result") or {}
            counts = {k: result.get(k) for k in ("by_check", "clear", "skipped")}
            if gated and kind == "job.finished" and "by_check" in result:
                counts = {k: gate[k] for k in counts}
                text = (f"Checks finished: {sum(gate['by_check'].values())} findings open to read "
                        "until the outcome is opened.")  # fmt: skip
            here.append(_entry(row, "checks", text, **counts))
        elif kind.startswith("critic."):
            here.append(_entry(row, "critique", text, answer=p.get("answer")))
        elif kind == "plan.updated":
            here.append(_entry(row, "plan", text, steps=p.get("steps")))
        elif kind == "nudge.fast_approval":
            here.append(_entry(row, "nudge", text, elapsed_ms=p.get("elapsed_ms"),
                               threshold_ms=p.get("threshold_ms")))  # fmt: skip
        elif kind in (REVIEW_STARTED, REVIEW_ENDED):
            here.append(_entry(row, kind.replace(".", "_"), text or f"review {kind[13:]}",
                               state=p.get("state"), run_id=p.get("run_id")))  # fmt: skip
        elif kind in ("run.started", "turn.finished", "turn.failed", "skill.read",
                      "dataset.published", "workspace.created"):  # fmt: skip
            here.append(_entry(row, kind.replace(".", "_"), text or p.get("name")))
        elif kind == "object.committed" and row.get("object_kind") == "data.finding":
            if data.get("source") == "agent":
                here.append(_entry(row, "finding", text, id=data.get("id"),
                                   columns=data.get("columns"),
                                   why=data.get("reason")))  # fmt: skip
            else:
                unlisted["findings of the checks (counted under checks)"] += 1
        elif kind == "object.committed" and row.get("object_kind") in MADE:
            more = _run(data, gated) if row["object_kind"] == "data.run" else {
                "id": data.get("id") or row.get("object_id"), "columns": data.get("columns"),
                "about": data.get("description") or data.get("text") or data.get("question"),
            }  # fmt: skip
            here.append(_entry(row, MADE[row["object_kind"]], text, **more))
        elif kind == "object.committed" and (row.get("object_kind") or "").startswith(own):
            made = row["object_kind"][len(own) :]
            if made == "phasesummary":
                # what the one who left the phase wrote of it, when no ``phase.summary`` told it
                left = next((s for s in reversed(stays) if s["phase"] == data.get("phase")),
                            stays[-1])  # fmt: skip
                if left["said"] is None:
                    left["said"], left["left_open"] = data.get("text"), data.get("open") or []
                continue
            if made == "phaseentered":
                continue
            here.append(_entry(row, made, text, id=data.get("id") or row.get("object_id"),
                               by_whom=data.get("by") or data.get("proposed_by")))  # fmt: skip
        elif kind not in TOLD:
            unlisted[f"{row.get('object_kind') or ''} {kind}".strip()] += 1
    return stays, dict(unlisted)


def journey(stays: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each phase the study went through, in order: what it did and what it passed on. A phase
    entered again shows again."""
    out = []
    for v in stays:
        did = Counter(e["kind"] for e in v["ran"])
        out.append(
            {
                "phase": v["phase"],
                "entered": v["at"],
                "came_back": v["came_back"],
                "why": v["why"],
                "did": dict(did),
                "read_the_outcome": sum(bool(e.get("reads_outcome")) for e in v["ran"]),
                "decisions": [e for e in v["ran"] if e["kind"] in ("decision", "answer")],
                "said": v["said"],
                "left_open": v["left_open"],
            }
        )
    return out


def _stay(phase: str, at: str | None, why: str | None) -> dict[str, Any]:
    return {"phase": phase, "at": at, "why": why, "came_back": False, "ran": [], "said": None,
            "left_open": []}  # fmt: skip


def by_phase(stays: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for s in stays:
        out.setdefault(s["phase"], []).extend(s["ran"])
    return out


def effort(rows: list[dict[str, Any]], not_listed: dict[str, int]) -> dict[str, Any]:
    """How much work the study took, and whose: each model with its calls and tokens."""
    kinds = Counter(r["kind"] for r in rows)
    models: dict[str, Counter] = {}
    for r in rows:
        if r["kind"] == "usage":
            for call in (r.get("payload") or {}).get("calls") or []:
                held = models.setdefault(str(call.get("model")), Counter())
                held["calls"] += 1
                for k in ("input_tokens", "output_tokens", "cached_tokens"):
                    held[k] += call.get(k) or 0
    answers = [r for r in rows if r["kind"] == "approval.decided"]
    return {
        "records": len(rows),
        "from": rows[0].get("created_at") if rows else None,
        "to": rows[-1].get("created_at") if rows else None,
        "turns": kinds["turn.finished"],
        "tools": kinds["tool.finished"],
        # a look of any kind's ledger: ``data.look``, ``question.look``, ...
        "looks_at_the_outcome": sum((r.get("object_kind") or "").endswith(".look") for r in rows),
        "decided_by_a_person": len(answers),
        "models": [{"model": m, **c} for m, c in models.items()],
        "not_listed": not_listed,
    }
