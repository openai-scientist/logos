"""What happened in a run, as one tree from the software down to each agent, tool and person.

The sources are the Study Records the platform keeps (one per Workspace) and what the bench did
itself (its HTTP calls, the questions it was asked, the answers it gave). Every record is in the
tree: a turn, a call of a model or a tool is a span that names the records it is made of; any
other record is an event of its own. An edge says where it comes from: ``recorded`` by the
platform, ``inferred`` here, or ``missing``; a parent is never made up.

``check`` then proves no branch was lost. It reads the tree against the records it came from, so a
tree somebody cut, or a record the platform never sent, shows. What the record does not hold well
enough to check (a request id, the sandbox's stdout and stderr apart, the output of a call) is a
limitation it names, and a trace with one is ``partly checked``, never ``complete``."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

Json = dict[str, Any]
RECORDED, INFERRED, MISSING = "recorded", "inferred", "missing"
COMPLETE, PARTLY, INCOMPLETE = "complete", "partly checked", "incomplete"
#: a turn that stopped for the person goes on later: it is not over
PAUSES = frozenset({"waiting_approval", "paused"})
#: USD per million tokens; the list price, and the price when the provider bills cached input less
PRICE = {"input": 1.25, "cached": 0.125, "output": 10.0}
#: a value longer than this is kept once, by its hash
LARGE = 4000
EXAMPLES = 5


def usd(used: Json, *, cached: bool = False) -> float:
    whole, again = used.get("input_tokens") or 0, used.get("cached_tokens") or 0
    out = (used.get("output_tokens") or 0) * PRICE["output"]
    if cached:
        return ((whole - again) * PRICE["input"] + again * PRICE["cached"] + out) / 1e6
    return (whole * PRICE["input"] + out) / 1e6


def event(
    id_: str, parent: str | None, layer: str, kind: str, *, link: str = RECORDED,
    workspace: str | None = None, actor: str | None = None, start: str | None = None,
    end: str | None = None, status: str | None = None, source: str = "study_record", **data: Any,
) -> Json:  # fmt: skip
    return {
        "id": id_, "parent": parent, "link": link, "layer": layer, "kind": kind,
        "workspace": workspace, "actor": actor, "start": start, "end": end, "status": status,
        "source": source, **data,
    }  # fmt: skip


def _is_critic(payload: Json) -> bool:
    return (payload.get("role") or "assistant") != "assistant"


def _when(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def phase_entered(record: Json) -> tuple[str, str | None] | None:
    """(the phase entered, the one it left) when a record is one; each Workspace writes its own
    way."""
    p = record.get("payload") or {}
    if record["kind"] == "phase.entered":
        return p["phase"], p.get("from_phase")
    if record["kind"] in ("design.phase", "execution.phase"):
        core = json.loads(p["core"])["object"]
        if "from_phase" in core:
            return core["phase"], core["from_phase"]
    return None


class _Workspace:
    """One Workspace's records, read once in their order."""

    def __init__(
        self, workspace_id: str, kind: str, records: list[Json], phase: str | None = None
    ) -> None:
        self.id, self.kind = f"workspace:{workspace_id}", kind
        self.phase = phase
        self.records = sorted(records, key=lambda r: r["seq"])
        self.by_id = {r["id"]: r for r in records}
        self.others: list[_Workspace] = []  # the study's other Workspaces (``build``)
        self.sent: dict[str, list[Any]] = {}  # the input of each turn's last call
        self.last: dict[str, Json] = {}  # each turn's last model call so far
        self.turns = {
            r["payload"]["turn_id"] for r in records if r["kind"] == "turn.started"
        }  # fmt: skip
        self.tools = {
            (r["payload"]["turn_id"], r["payload"]["call_id"])
            for r in records
            if r["kind"] == "tool.started"
        }
        # the job each correlation began with: a critique the platform starts after a job (the
        # Data step by rule has no assistant) shares the job's correlation and names no cause
        self.jobs: dict[str, str] = {}
        for r in self.records:
            if r["kind"] == "job.queued" and r.get("correlation_id"):
                self.jobs.setdefault(r["correlation_id"], r["id"])

    def holder(self, record: Json) -> tuple[str | None, str]:
        """The span a record belongs to, by what it names itself."""
        p = record.get("payload") or {}
        turn, call = p.get("turn_id"), p.get("call_id")
        if call and (turn, call) in self.tools:
            return f"tool:{turn}:{call}", RECORDED
        if turn in self.turns:
            # it names a call that never started: it hangs on the turn, and that is our reading
            return f"turn:{turn}", INFERRED if call else RECORDED
        if turn:
            return None, MISSING
        return self.id, RECORDED

    def caused(self, cause: str | None) -> tuple[str | None, str] | None:
        """The span of the record named as a cause, in the Workspace that holds it: a request one
        Workspace sends another is written there, caused by a call here. None: no record of it."""
        for held in (self, *self.others):
            if cause in held.by_id:
                return held.holder(held.by_id[cause])
        return None

    def parent(self, record: Json) -> tuple[str | None, str]:
        """Where an event hangs: the span it names, else the span of its cause."""
        held, link = self.holder(record)
        if held != self.id:
            return held, link
        cause = record.get("causation_id")
        if cause is None:
            # what a person or the platform did belongs to the Workspace; an agent acts in a turn
            by_agent = (record.get("actor") or {}).get("kind") == "agent"
            turn = record.get("correlation_id")
            if by_agent and turn in self.turns:
                return f"turn:{turn}", INFERRED
            if by_agent and turn in self.jobs:
                return f"record:{self.jobs[turn]}", INFERRED
            return self.id, MISSING if by_agent else RECORDED
        found = self.caused(cause)
        if found is None:
            return None, MISSING
        held, link = found
        return (self.id, INFERRED) if held is None else (held, link)

    def spans(self) -> list[Json]:
        made: dict[str, Json] = {}
        out: list[Json] = []
        entered = [e for r in self.records if (e := phase_entered(r))]
        phase = entered[0][1] if entered else self.phase
        # when each phase began: a model call belongs to the phase open when it started, not the
        # one open when its usage was written (the platform writes usage when a turn stops)
        self.timeline = [(_when(r["created_at"]), e[0]) for r in self.records
                         if (e := phase_entered(r))]  # fmt: skip
        self.first_phase = phase
        for r in self.records:
            p, actor = r.get("payload") or {}, r.get("actor") or {}
            kind, at, who = r["kind"], r["created_at"], actor.get("label") or actor.get("kind")
            if moved := phase_entered(r):
                phase = moved[0]
            elif isinstance(p.get("phase"), str):
                phase = p["phase"]
            common = {"workspace": self.kind, "actor": who, "start": at}
            if kind == "turn.started":
                parent, link = self._turn_parent(r)
                made[f"turn:{p['turn_id']}"] = opened = event(
                    f"turn:{p['turn_id']}", parent, "subagent" if _is_critic(p) else "agent",
                    "turn", link=link, status="open_at_capture", records=[r["id"]],
                    model=p.get("model"), role=p.get("role"), mode=p.get("mode"),
                    phase=phase, text=p.get("text"), tokens=None, **common,
                )  # fmt: skip
                out.append(opened)
            elif kind == "tool.started" and p.get("turn_id") in self.turns:
                span = f"tool:{p['turn_id']}:{p['call_id']}"
                made[span] = opened = event(
                    span, f"turn:{p['turn_id']}", "tool", p.get("tool") or "tool",
                    status="open_at_capture", records=[r["id"]], why=p.get("why"), phase=phase,
                    arguments=p.get("arguments"), **common,
                )  # fmt: skip
                out.append(opened)
            elif kind in ("turn.finished", "tool.finished"):
                span = self.holder(r)[0]
                if span in made and span.startswith(kind.split(".")[0]):
                    self._close(made[span], kind, r)
                else:
                    out.append(self._plain(r, common, phase))
            elif kind == "usage" and f"turn:{p.get('turn_id')}" in made:
                turn = made[f"turn:{p['turn_id']}"]
                turn["records"].append(r["id"])
                turn["tokens"] = {  # a running total: the last one is the turn's
                    k: p.get(k)
                    for k in ("input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens")
                }
                turn["spans"] = turn.get("spans", []) + (p.get("spans") or [])
                out += self._calls(p, turn, phase, common)
            else:
                out.append(self._plain(r, common, phase))
        self._last_outputs(out)
        return out

    def _last_outputs(self, out: list[Json]) -> None:
        """The output of a turn's last call is in no input after it: it is what the turn said
        (its ``message.done`` records after the call began) and the tools it asked for. Neither is
        checked against the call's ``output_sha256``; with neither, it stays ``unavailable``."""
        said: dict[str, list[Json]] = defaultdict(list)
        for e in out:
            if e["kind"] == "message.done" and (e.get("data") or {}).get("turn_id"):
                said[f"turn:{e['data']['turn_id']}"].append(e)
        for turn, call in self.last.items():
            if call["output"]["content"] != "unavailable":
                continue
            at = call.get("start")
            messages = [e for e in said.get(turn, [])
                        if not at or _when(e["start"]) >= _when(at)]  # fmt: skip
            if messages:
                call["output"] |= {
                    "content": "the turn's messages after it began",
                    "messages": [e["id"] for e in messages],
                    "text": messages[-1]["data"].get("text"),
                    "checked": False,
                }
            elif call["asked"]:
                call["output"] |= {"content": "the tools it asked for", "checked": False}

    def phase_at(self, at: str | None) -> str | None:
        """The phase open at a time, from the phases the Workspace entered."""
        if not at or not getattr(self, "timeline", None):
            return None
        when, open_ = _when(at), self.first_phase
        for started, name in self.timeline:
            if started > when:
                break
            open_ = name
        return open_

    def _turn_parent(self, r: Json) -> tuple[str | None, str]:
        p, cause = r["payload"], r.get("causation_id")
        found = self.caused(cause)
        if found is not None and found[0] is not None:
            return found
        job = self.jobs.get(r.get("correlation_id"))
        if cause is None and job is not None and _is_critic(p):
            return f"record:{job}", INFERRED  # a critique the platform started after a job
        # a critic is always asked for by something; that the record does not say by what is a gap.
        # The names of a table's columns are read when a person opens it: no call asks for that
        asked = _is_critic(p) and p["role"] != "reader"
        return self.id, MISSING if asked or cause else RECORDED

    def _close(self, span: Json, kind: str, r: Json) -> None:
        p = r["payload"]
        span["records"].append(r["id"])
        span["end"], span["status"] = r["created_at"], p.get("status")
        if kind == "tool.finished":
            span["duration_ms"] = p.get("duration_ms")
            # what the model read back, as it passed the disclosure; older records hold its hash
            text = p.get("sent_text")
            span["result"] = {
                "sha256": p.get("sent_sha256"), "bytes": p.get("sent_bytes"),
                "content": "unavailable" if text is None else text, "counts": p.get("result"),
            }  # fmt: skip
            span |= {k: p[k] for k in ("exit_code", "reason_code") if p.get(k) is not None}
            span["finished"] = span.get("finished", 0) + 1
            result = p.get("result") if isinstance(p.get("result"), dict) else {}
            if "execution_status" in p or "exit_code" in p or "stdout" in p or "stdout" in result:
                # a run in the sandbox: its exit code, and its stdout and stderr when held apart.
                # The platform keeps each stream as its hash and size ({sha256, bytes}); a key
                # held with null means the command did not run, which is not a stream lost.
                def stream(k: str) -> Any:
                    held = p[k] if k in p else result.get(k)
                    if isinstance(held, dict) and held.get("sha256"):
                        return {"sha256": held["sha256"], "bytes": held.get("bytes")}
                    if held is None and (k in p or k in result):
                        return "did not run"
                    return "held" if held is not None else None

                span["sandbox"] = {
                    "exit_code": p.get("exit_code", result.get("exit_code")),
                    "execution_status": p.get("execution_status"),
                    **{k: stream(k) for k in ("stdout", "stderr")},
                }

    def _input(self, turn: str, call: Json) -> Json:
        """What a call was sent: the first ``kept`` items of the call before it in the turn, then
        ``new`` (kept so, not whole, or a turn's tree grows with the square of its calls).
        ``unavailable`` where the record holds no contents or the chain breaks."""
        before = self.sent.pop(turn, None)
        if "input_new" not in call:
            return {"content": "unavailable"}
        kept, held = call.get("input_kept") or 0, call.get("input_sha256")
        if kept > len(before or []):
            return {"sha256": held, "content": "unavailable", "why": "the call before is not held"}
        sent = [*(before or [])[:kept], *call["input_new"]]
        if call.get("input_items") not in (None, len(sent)):
            why = f"{len(sent)} items made again, {call['input_items']} sent"
            return {"sha256": held, "content": "unavailable", "why": why}
        self.sent[turn] = sent
        return {"sha256": held, "content": "held", "items": len(sent), "kept": kept,
                "new": call["input_new"]}  # fmt: skip

    def _calls(self, p: Json, turn: Json, phase: str | None, common: Json) -> list[Json]:
        found, calls = [], p.get("calls") or []
        timed = [s for s in p.get("spans") or [] if s.get("type") == "generation"]
        # the times are the calls' own only when there is one for each
        timed = timed if len(timed) == len(calls) else [{}] * len(calls)
        for call, span in zip(calls, timed, strict=True):
            number = turn["calls"] = turn.get("calls", 0) + 1
            found.append(
                event(
                    f"model:{p['turn_id']}:{number}", turn["id"], "model", "model_call",
                    **{**common, "start": span.get("started_at")}, end=span.get("ended_at"),
                    status="error" if span.get("error") else "done",
                    phase=self.phase_at(span.get("started_at")) or phase or turn.get("phase"),
                    model=call.get("model"), duration_ms=call.get("duration_ms"),
                    request_id=call.get("request_id") or call.get("response_id"),
                    said_nothing=call.get("output_items") == 0,
                    tokens={k: v for k, v in call.items() if k.endswith("_tokens")},
                    asked=call.get("tool_calls") or [],
                    output={"sha256": call.get("output_sha256"), "content": "unavailable"},
                    input=self._input(turn["id"], call),
                )
            )  # fmt: skip
        # a call's output is in the input of the call after it, with the tools' results, also
        # when the call after it is written in the turn's next usage record
        before = self.last.get(turn["id"])
        for one, after in zip([before, *found], found, strict=False):
            if one is not None and after["input"]["content"] != "unavailable":
                one["output"]["content"] = "in the input of the next call"
        if found:
            self.last[turn["id"]] = found[-1]
        return found

    def _plain(self, r: Json, common: Json, phase: str | None) -> Json:
        parent, link = self.parent(r)
        actor = (r.get("actor") or {}).get("kind")
        layer = {"user": "person", "agent": "agent"}.get(actor, "software")
        if r["kind"].startswith("critic.") or _is_critic(r.get("payload") or {}):
            layer = "subagent"
        if r["kind"] in ("approval.decided", "ask.resolved"):
            layer = "person"
        return event(
            f"record:{r['id']}", parent, layer, r["kind"], link=link,
            status=r.get("status"), records=[r["id"]], phase=phase,
            object={k: r.get(k) for k in ("object_kind", "object_id", "version")}
            if r.get("object_id") else None,
            refs=r.get("refs") or [], based_on=r.get("based_on") or [],
            data=r.get("payload"), **{**common, "end": common["start"]},
        )  # fmt: skip


def build(workspaces: list[Json], own: Iterable[Json] = ()) -> list[Json]:
    """The tree. ``workspaces``: ``{id, kind, records}`` in the order the study went through them,
    with ``phase``, the one it is in, which is also its first when the record enters none;
    ``own``: events the bench wrote itself (``http``, ``person``), already under a parent."""
    tree = [event("run", None, "run", "run", source="bench")]
    read = []
    for held in workspaces:
        unique = {r["id"]: r for r in held["records"]}  # the same record captured twice is one
        read.append(_Workspace(held["id"], held["kind"], list(unique.values()), held.get("phase")))
    for held, one in zip(workspaces, read, strict=True):
        one.others = [w for w in read if w is not one]
        start = one.records[0]["created_at"] if one.records else None
        end = one.records[-1]["created_at"] if one.records else None
        tree.append(event(one.id, "run", "software", "workspace", workspace=held["kind"],
                           start=start, end=end, source="bench",
                           last_seq=held.get("last_seq")))  # fmt: skip
        tree += one.spans()
    return tree + list(own)


# ---- no branch may be missing ----------------------------------------------------------------


def _finding(bad: list[Any], **counts: Any) -> Json:
    return {"ok": not bad, "missing": len(bad), "examples": bad[:EXAMPLES], **counts}


def check(tree: list[Json], workspaces: list[Json], spent: Json | None = None) -> Json:
    """Every way a branch can be lost, each with what it found. ``spent``: the totals of the
    platform's own ledger (``input_tokens``, ``output_tokens``) for the same records."""
    ids = {e["id"] for e in tree}
    links = Counter(e["link"] for e in tree if e["parent"] or e["link"] != RECORDED)
    found: Json = {}
    unknown = [f"{e['kind']} {e['id']}" for e in tree if e["link"] == MISSING]
    orphans = [
        e["id"]
        for e in tree
        if e["parent"] not in ids and e["id"] != "run" and e["link"] != MISSING
    ]
    twice = [i for i, n in Counter(e["id"] for e in tree).items() if n > 1]
    found["parents"] = _finding(
        orphans + twice,
        inferred=links[INFERRED],
        unknown=len(unknown),
        unknown_examples=unknown[:EXAMPLES],
    )

    held = {i for e in tree for i in e.get("records") or []}
    records = {r["id"]: r for w in workspaces for r in w["records"]}
    found["records"] = _finding(
        [f"{r['kind']} {i}" for i, r in records.items() if i not in held]
        + [f"not in the source: {i}" for i in held if i not in records],
        records=len(records),
    )  # fmt: skip

    gaps = []
    for w in workspaces:
        seqs = {r["seq"] for r in w["records"]}
        last = max([*seqs, w.get("last_seq") or 0], default=0)
        gaps += [f"{w['kind']} {n}" for n in range(1, last + 1) if n not in seqs]
    found["sequence"] = _finding(gaps)

    turns = [e for e in tree if e["kind"] == "turn"]
    tools = [e for e in tree if e["layer"] == "tool"]
    opened = [e["id"] for e in turns if e["status"] in {"open_at_capture", *PAUSES}]
    found["turns"] = _finding(opened, turns=len(turns))

    open_turns = set(opened)
    # calls joined in one step each run under the id of the call that joined them and their place;
    # one part that ran shows that the step did, not that every part of it did
    started = {e["id"] for e in tools}
    joined = {e["id"].rpartition(".")[0] for e in tools}
    late = [e["id"] for e in tools if e["status"] == "open_at_capture"
            and e["parent"] in open_turns]  # fmt: skip
    lost = [e["id"] for e in tools if e["status"] == "open_at_capture"
            and e["parent"] not in open_turns]  # fmt: skip
    twice = [e["id"] for e in tools if e.get("finished", 0) > 1]
    # the plan an agent writes has a record of its own in place of a start and an end
    plans = Counter(e["parent"] for e in tree if e["kind"] == "plan.updated")
    # a call the person refused is meant never to run: its approval is its record
    refused = {e["data"].get("call_id") for e in tree if e["kind"] == "approval.decided"
               and e["data"].get("decision") == "rejected"}  # fmt: skip
    never = [
        f"{a['name']} {e['parent']}"
        for e in tree if e["layer"] == "model" for a in e["asked"]
        if f"tool:{e['parent'].removeprefix('turn:')}:{a['call_id']}"
        not in (started | joined if a["name"] == "run_together" else started)
        and not (a["name"] == "set_plan" and plans[e["parent"]])
        and a["call_id"] not in refused
    ]  # fmt: skip
    found["tools"] = _finding(
        lost + twice, tools=len(tools), open_at_capture=late, never_started=never
    )  # fmt: skip

    calls: dict[str, Counter[str]] = defaultdict(Counter)
    for e in tree:
        if e["layer"] == "model":
            calls[e["parent"]].update({k: v or 0 for k, v in e["tokens"].items()})
    wrong = []
    for e in turns:
        for k, total in (e["tokens"] or {}).items():
            if (total or 0) != calls[e["id"]][k]:
                wrong.append(f"{e['id']} {k}: {total} in all, {calls[e['id']][k]} over its calls")
    whole = {k: sum(c[k] for c in calls.values()) for k in ("input_tokens", "output_tokens")}
    for k in whole if spent else ():
        if spent.get(k) is not None and spent[k] != whole[k]:
            wrong.append(f"the ledger holds {spent[k]} {k}, the record {whole[k]}")
    if not spent and turns:
        wrong.append("no ledger of spending was read to check the record against")
    unspent = [e["id"] for e in turns if e["tokens"] is None and e["id"] not in open_turns]
    found["tokens"] = _finding(
        wrong + [f"{i}: no usage" for i in unspent], ledger=bool(spent), **whole
    )  # fmt: skip

    models = [e for e in tree if e["layer"] == "model"]
    blind = [e["id"] for e in models if e["input"]["content"] == "unavailable"]
    unread = [e["id"] for e in tools if e.get("result", {}).get("content") == "unavailable"]
    found["contents"] = _finding(
        blind + unread, model_calls=len(models), without_input=len(blind),
        tools_without_result=len(unread),
    )  # fmt: skip

    found["model_calls"] = _finding(
        [e["id"] for e in tree if e["layer"] == "model" and (not e["actor"] or not e["phase"])],
        calls=sum(1 for e in tree if e["layer"] == "model"),
    )

    asked = {e["data"]["call_id"]: e for e in tree if e["kind"] == "approval.requested"}
    decided = Counter(e["data"]["call_id"] for e in tree if e["kind"] == "approval.decided")
    given = {e["call_id"]: e for e in tree if e["source"] == "bench" and e["kind"] == "answer"}
    silent = [f"{c}: {decided[c]} answers" for c in asked if decided[c] != 1]
    unsourced = [c for c in decided if not (given.get(c) or {}).get("from")]
    found["person"] = _finding(
        silent + [f"{c}: decided with no answer of the person" for c in unsourced],
        asked=len(asked), without_source=len(unsourced),
    )  # fmt: skip

    limits: list[str] = []
    found["sandbox"] = _sandbox(tools, limits)
    found["request_ids"] = _request_ids(models, limits)
    found["nesting"] = _nesting(tree)
    # a call that gave no output item said nothing: there is no output to lose
    last = [e["id"] for e in models
            if e["output"]["content"] == "unavailable" and not e.get("said_nothing")]  # fmt: skip
    if last:
        limits.append(
            f"the output of {len(last)} model calls is in no record (the last call of "
            f"a turn that said nothing and asked no tool): {', '.join(last[:EXAMPLES])}"
        )
    whole_ = all(f["ok"] for f in found.values()) and not (unknown or late or never)
    state = INCOMPLETE if not whole_ else PARTLY if limits else COMPLETE
    return {"trace": state, "checks": found, "limitations": limits}


#: a sandbox run that says it ran
RAN = {"ok", "ran", "succeeded"}


def _sandbox(tools: list[Json], limits: list[str]) -> Json:
    """Each run in the sandbox has its exit code, the exit code agrees with how the run says it
    ended, and its stdout and stderr are held apart (else a limitation)."""
    runs = [e for e in tools if e.get("sandbox")]
    bad = []
    for e in runs:
        box = e["sandbox"]
        code, said = box["exit_code"], box.get("execution_status")
        if code is None and not e.get("reason_code") and (said or e.get("status")) in RAN:
            bad.append(f"{e['id']}: it ran and has no exit code")
        if said and code is not None and (code == 0) != (said == "succeeded"):
            bad.append(f"{e['id']}: exit code {code}, execution {said}")
    apart = [e["id"] for e in runs
             if e["sandbox"]["stdout"] != "did not run"
             and not (e["sandbox"]["stdout"] and e["sandbox"]["stderr"])]  # fmt: skip
    if apart:
        limits.append(
            f"{len(apart)} of {len(runs)} sandbox runs hold one output text, not their "
            "stdout and stderr apart: which stream a line came from is not checked"
        )
    return _finding(bad, runs=len(runs), without_stdout_and_stderr=len(apart))


def _request_ids(models: list[Json], limits: list[str]) -> Json:
    """Each model call names the provider's request id, once."""
    ids = [e.get("request_id") for e in models]
    held = [i for i in ids if i]
    if models and not held:
        limits.append(
            f"no model call of the {len(models)} names its request id: a call cannot "
            "be matched to the provider's bill"
        )
        return _finding([], calls=len(models), with_request_id=0)
    bad = [f"{e['id']}: no request id" for e in models if held and not e.get("request_id")]
    bad += [f"request id {i} on {n} calls" for i, n in Counter(held).items() if n > 1]
    return _finding(bad, calls=len(models), with_request_id=len(held))


def _nesting(tree: list[Json]) -> Json:
    """A tool or a model call starts and ends inside the span it hangs from, and so does a turn
    inside a Workspace. A turn a tool or another turn asked for (a critic) follows from it: the
    platform starts it once the tool has returned or the turn has ended, so it only may not start
    before."""
    by_id = {e["id"]: e for e in tree}
    bad = []
    for e in tree:
        if not (e["kind"] == "turn" or e["layer"] in ("tool", "model")) or not e.get("start"):
            continue
        parent = by_id.get(e["parent"]) or {}
        if not parent.get("start"):
            continue
        start, opened = _when(e["start"]), _when(parent["start"])
        closed = _when(parent["end"]) if parent.get("end") else None
        follows = e["kind"] == "turn" and (parent["layer"] == "tool" or parent["kind"] == "turn")
        if start < opened or (closed and start > closed and not follows):
            bad.append(f"{e['id']} starts outside {parent['id']}")
        elif closed and e.get("end") and not follows and _when(e["end"]) > closed:
            bad.append(f"{e['id']} ends after {parent['id']}")
    return _finding(bad)


# ---- on disk -----------------------------------------------------------------------------------


def keep(tree: list[Json], folder: Path) -> None:
    """``events.jsonl``, with each long value once in ``blobs/`` by its hash."""
    blobs = folder / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)

    def short(value: Any) -> Any:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        if len(text) <= LARGE:
            return value
        data = text.encode()
        name = hashlib.sha256(data).hexdigest()
        (blobs / f"{name}.json").write_bytes(data)
        return {"blob": name, "bytes": len(data)}

    with (folder / "events.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for event in tree:
            row = {k: short(v) for k, v in event.items()}
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def load(folder: Path, lost: list[str] | None = None) -> list[Json]:
    """The tree as it was before ``keep``. A blob that is not on disk, or was changed, raises;
    with ``lost`` it is named there and its reference is left in place."""

    def whole(value: Any) -> Any:
        if isinstance(value, dict) and set(value) == {"blob", "bytes"}:
            path = folder / "blobs" / f"{value['blob']}.json"
            if not path.is_file():
                if lost is None:
                    raise FileNotFoundError(f"blob {value['blob']} is not on disk")
                lost.append(f"blob {value['blob']} is not on disk")
                return value
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != value["blob"]:
                if lost is None:
                    raise ValueError(f"blob {value['blob']} was changed")
                lost.append(f"blob {value['blob']} was changed")
                return value
            return json.loads(data)
        return value

    rows = (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [{k: whole(v) for k, v in json.loads(row).items()} for row in rows]


def recheck(folder: Path, spent: Json | None = None) -> Json | None:
    """The checks again on a kept run, with what this code checks now: the tree made again from
    the kept records and the bench's own events, every blob on disk and whole, and the kept tree
    with the same events as the one made again. None when the folder keeps no records."""
    if not (folder / "records.jsonl").is_file() or not (folder / "events.jsonl").is_file():
        return None
    lost: list[str] = []
    kept = load(folder, lost)
    records: dict[str, list[Json]] = defaultdict(list)
    for line in (folder / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if line:
            r = json.loads(line)
            records[r["workspace_id"]].append(r)
    spaces = []
    for e in kept:
        if e["kind"] == "workspace":
            wid = e["id"].removeprefix("workspace:")
            first = next((x.get("phase") for x in kept if x["parent"] == e["id"]
                          and x.get("phase")), None)  # fmt: skip
            spaces.append({"id": wid, "kind": e["workspace"], "records": records.pop(wid, []),
                           "last_seq": e.get("last_seq"), "phase": first})  # fmt: skip
    spaces += [{"id": w, "kind": "unknown", "records": r} for w, r in records.items()]
    own = [e for e in kept if e["source"] == "bench" and e["kind"] not in ("run", "workspace")]
    made = build(spaces, own)
    out = check(made, spaces, spent)
    other = sorted({e["id"] for e in made} ^ {e["id"] for e in kept})
    out["checks"]["kept_tree"] = _finding([f"not in both trees: {i}" for i in other])
    out["checks"]["blobs"] = _finding(lost, blobs=len(list((folder / "blobs").glob("*")))
                                      if (folder / "blobs").is_dir() else 0)  # fmt: skip
    if not (out["checks"]["kept_tree"]["ok"] and out["checks"]["blobs"]["ok"]):
        out["trace"] = INCOMPLETE
    return out
