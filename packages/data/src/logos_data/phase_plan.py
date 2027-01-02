"""A plan of phases: the map of a Workspace's work, the same engine for every kind.

A kind declares its phases. Each phase says what it is worth to the study (``value``), what it
produces (``outputs``) and who does what in it: what code does on its own, what the agent judges,
what the researcher decides (``roles``). Each exit condition checks one output, so a phase is
done when every output it owes is there.

The kind reads from its own record the state of each condition, as the data Workspace does: a
``Criterion`` that passes, fails, is not known yet or does not apply to this study, always with
why and the ids it rests on. ``unknown`` never counts as passed; ``na`` always says why. A failed
integrity condition marks the phase ``blocked``. The kind may also give the work its record
shows is left in a phase (``Row.work``: what to do, on which ids, with which tool), so the agent
reasons instead of searching.

The phases are steps, best done one after the other, so someone new to research follows one line
of work. Each phase marks the exit conditions that are its minimum (``Exit.minimum``). A move
forward may pass over phases: what each phase left or passed over leaves unmet is carried to the
handoff as a limitation, and only an integrity condition of its minimum holds the move. Going back
is always allowed. Each phase also names the agent tools that write its outputs and
decisions (``Phase.tools``), and every phase may call them all: a tool says itself what it needs.

This module does the rest the same way for every kind: each phase's state, decision, outputs and
work, the current phase, what a move would carry to the handoff, and the text the
agent reads before each model call.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from logos_data.objects import NO_REASON, PhaseEntered, PhaseSummary

#: What the agent is told of the phases, in every Workspace that has them.
GUIDE = (
    "The phases are the parts of the study; pass one over when its work adds nothing here. Read, "
    "look and compute freely in any phase, and do what the researcher asks: all is kept. The "
    "minimum of a phase is what a move needs; its other exits are work too, as far as evidence and "
    "tools allow. You propose the next phase with `propose_phase_change`; none changes by itself. "
    "Spend the time on the research itself: test what the checks raise with your own code on the "
    "exploration rows, compare the readings, and let the evidence decide."
)
#: A criterion's state: met, checked and not met, not enough evidence to say, not for this study.
STATES = ("pass", "fail", "unknown", "na")
#: the state of a condition in a sentence a person reads
STATE_WORDS = {"pass": "met", "fail": "not met", "unknown": "not known yet", "na": "not needed"}
#: the most work items of one phase written into the agent's instructions; the rest are counted
SHOWN = 12


@dataclass(frozen=True)
class Criterion:
    """The state of one exit condition, read by code: ``state`` (one of ``STATES``), ``why`` in
    plain words, and the ids it rests on (``evidence``)."""

    state: str
    why: str
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state not in STATES:
            raise ValueError(f"a criterion is one of {STATES}, not {self.state!r}")

    @property
    def met(self) -> bool:
        return self.state in ("pass", "na")


def passed(why: str, **evidence: Any) -> Criterion:
    return Criterion("pass", why, {k: v for k, v in evidence.items() if v})


def failed(why: str, **evidence: Any) -> Criterion:
    return Criterion("fail", why, {k: v for k, v in evidence.items() if v})


def unknown(why: str) -> Criterion:
    return Criterion("unknown", why)


def not_applicable(why: str) -> Criterion:
    return Criterion("na", why)


def check(holds: bool, yes: str, no: str, **evidence: Any) -> Criterion:
    """``passed(yes)`` when ``holds``, else ``failed(no)`` with the ids that keep it from it."""
    return passed(yes) if holds else failed(no, **evidence)


@dataclass(frozen=True)
class Output:
    """What a phase produces: its ``key``, its ``name`` and ``what`` it holds. ``derived``: code
    draws it from the record whenever it is read, so no exit condition waits for it."""

    key: str
    name: str
    what: str
    derived: bool = False


@dataclass(frozen=True)
class Exit:
    """One exit condition: the ``output`` it checks, the rule in ``text`` and, in plain words for
    someone new to research, what to do while it does not hold (``hint``). ``integrity``: its
    failure is an error of integrity: the phase shows as blocked until it is fixed. ``minimum``:
    the phase cannot be left forward until it holds.

    An exit condition is operational: it says the phase's output is there and sound. How good
    the Workspace's final result is, is graded on that result by the kind's benchmark in
    ``eval/``, never by tagging exit conditions with the benchmark's criteria."""

    key: str
    output: str
    text: str
    hint: str
    integrity: bool = False
    minimum: bool = False


@dataclass(frozen=True)
class Roles:
    """Who does what in a phase: what ``code`` does on its own and always (deterministic, read
    from the record), what the ``agent`` judges, what the ``researcher`` decides."""

    code: str
    agent: str
    researcher: str


@dataclass(frozen=True)
class Phase:
    key: str
    name: str
    #: what the phase is worth to the study: why the researcher spends time on it
    value: str
    roles: Roles
    outputs: tuple[Output, ...]
    exits: tuple[Exit, ...]
    #: the agent tools that write this phase's outputs and decisions; every phase may call them
    tools: tuple[str, ...] = ()
    #: a question a newcomer can try before they see the answer, where a check is easily taken for
    #: more than it shows; never one the work waits for
    ask: str = ""

    def __post_init__(self) -> None:
        owed = {o.key for o in self.outputs if not o.derived}
        checked = {e.output for e in self.exits}
        if unknown_outputs := checked - {o.key for o in self.outputs}:
            raise ValueError(f"phase {self.key}: exits check no output {sorted(unknown_outputs)}")
        if unchecked := owed - checked:
            raise ValueError(f"phase {self.key}: no exit checks {sorted(unchecked)}")


@dataclass(frozen=True)
class Row:
    """What a kind's record says of one phase: the state of each exit condition, whether its
    work has started, the counts it rests on, whether the phase applies to this study at all
    (``applicable``, with why when it does not) and the work left in it (``work``: items with
    ``text``, ``tool`` and the ids they name)."""

    criteria: Mapping[str, Criterion]
    started: bool = False
    counts: Mapping[str, Any] = field(default_factory=dict)
    applicable: bool = True
    why_not: str = ""
    work: Sequence[Mapping[str, Any]] = ()


#: A phase's question as the person reads it, on what they decide there. Told to the agent it never
#: reached them: a phase is often over in seconds, and its work done before it is entered.
TRY = "If you want to try it yourself first: {ask} You can skip this."

_NOT_COUNTS = frozenset(
    {"phase", "key", "name", "value", "ask", "roles", "outputs", "state", "decision", "current",
     "exit", "work", "why_not", "ready", "tools"}
)  # fmt: skip


def _made(output: Mapping[str, Any]) -> str:
    if output["derived"]:
        return "drawn by code"
    return "made" if output["made"] else "open"


def _open(
    phase: Mapping[str, Any], *, minimum: bool | None = None,
    reasons: Mapping[str, str] | None = None,
) -> list[str]:  # fmt: skip
    """The exit conditions of ``phase`` not met; ``minimum``: only those of the minimum (True)
    or only those past it (False). ``reasons``: why one is left open, as whoever moves on says."""
    if phase["state"] == "not_applicable":
        return []
    return [
        f"{phase['name']}: {c['text']} (left open: {said})"
        if (said := str((reasons or {}).get(c["key"]) or "").strip())
        else f"{phase['name']}: {c['text']} ({STATE_WORDS[c['state']]}: {c['why']})"
        for c in phase["exit"]
        if not c["met"] and (minimum is None or c["minimum"] == minimum)
    ]


def _decision(phase: Phase, criteria: Mapping[str, Criterion]) -> str:
    """``complete``: every condition met; ``blocked``: an integrity condition failed; ``open``:
    some not met (moving on carries each as a limitation)."""
    if all(criteria[e.key].met for e in phase.exits):
        return "complete"
    if any(e.integrity and criteria[e.key].state == "fail" for e in phase.exits):
        return "blocked"
    return "open"


def still_carried(
    summaries: Sequence[PhaseSummary], entered: Sequence[PhaseEntered], keys: Sequence[str]
) -> list[str]:
    """The exit conditions still carried to the handoff: those the last move forward out of each
    phase left unmet. A phase gone back to, finished and left again carries what it left then,
    so a condition met since no longer lowers the claim."""
    forward = {
        e.number: e.phase
        for e in entered
        if e.from_phase in keys and e.phase in keys
        and keys.index(e.phase) > keys.index(e.from_phase)
    }  # fmt: skip
    last: dict[str, list[str]] = {}
    for summary in sorted(summaries, key=lambda s: s.number):
        if summary.number in forward:
            last[summary.phase] = list(summary.carried)
    return list(dict.fromkeys(t for k in keys for t in last.get(k, [])))


def _ids(criterion: Mapping[str, Any]) -> str:
    """The ids an open condition rests on (the patterns still pending, the steps waiting), so the
    agent can act on each one: without them it knows how many are open but not which."""
    found = [
        str(x)
        for v in (criterion.get("evidence") or {}).values()
        if isinstance(v, (list, tuple))
        for x in v
        if isinstance(x, (str, int))
    ]
    if not found:
        return ""
    shown = ", ".join(found[:20])
    return f"; ids: {shown}" + (f" and {len(found) - 20} more" if len(found) > 20 else "")


def work_text(items: Sequence[Mapping[str, Any]]) -> str:
    """The work items as lines for the agent's instructions, the rest counted."""
    lines = []
    for item in items[:SHOWN]:
        line = f"- {item['text']}"
        if item.get("ids"):
            line += f" [{', '.join(item['ids'])}]"
        if item.get("tool"):
            line += f" -> {item['tool']}"
        lines.append(line)
    if len(items) > SHOWN:
        lines.append(f"- and {len(items) - SHOWN} more")
    return "\n".join(lines)


@dataclass(frozen=True)
class PhasePlan:
    """The phases of a kind, in order; ``name`` is the kind's, written on every move so the
    moves of one kind never read as another's."""

    phases: tuple[Phase, ...]
    name: str = "data"
    #: the phase before any move, from the record (the data Workspace: intake once it holds a
    #: data version); None: the first phase
    start: Callable[[Any], str] | None = None
    guidance: str = GUIDE
    #: every minimum is read from the record alone, so the platform moves on by itself once it
    #: holds: nobody proposes or approves a move, and the agent has no tool for one
    by_code: bool = False

    def current(self, record: Any) -> str:
        """The phase of the last ``PhaseEntered`` of this plan; before any, ``start``."""
        entered = [e for e in record.items(PhaseEntered) if e.plan == self.name]
        if entered:
            return entered[-1].phase
        return self.key_of(self.start(record)) if self.start is not None else self.first

    def summaries(self, record: Any) -> list[PhaseSummary]:
        return [s for s in record.items(PhaseSummary) if s.plan == self.name]

    def finished(self, record: Any) -> set[str]:
        """The phases left by a move forward: one only ever left by going back is not done."""
        forward = {
            e.number
            for e in record.items(PhaseEntered)
            if e.plan == self.name and e.from_phase in self.keys and e.phase in self.keys
            and self.keys.index(e.phase) > self.keys.index(e.from_phase)
        }  # fmt: skip
        return {s.phase for s in self.summaries(record) if s.number in forward}

    def is_own(self, text: str) -> bool:
        """Whether a limitation is an exit condition as ``_open`` writes it: the platform's own
        check, which names nothing the person knows."""
        return text.startswith(tuple(f"{p.name}: " for p in self.phases))

    def carried(self, record: Any) -> list[str]:
        """The exit conditions still carried to the handoff (``still_carried``), in the order of
        the phases."""
        entered = [e for e in record.items(PhaseEntered) if e.plan == self.name]
        return still_carried(self.summaries(record), entered, self.keys)

    def left_open(
        self, record: Any, progress: Sequence[Mapping[str, Any]], *, last: str
    ) -> list[str]:
        """What a package made now states of the phases: the conditions carried, and those open in
        the current phase and the ones after it, up to ``last`` (which the package itself ends)."""
        now, end = self.keys.index(self.current(record)), self.keys.index(last)
        ahead = [t for p in progress if now <= self.keys.index(p["key"]) < end for t in _open(p)]
        return list(dict.fromkeys([*self.carried(record), *ahead]))

    def move(
        self,
        record: Any,
        progress: Sequence[Mapping[str, Any]],
        to: str,
        *,
        by: str,
        summary: str,
        reason: str | None = None,
        reasons: Mapping[str, str] | None = None,
    ) -> tuple[PhaseSummary, PhaseEntered]:
        """Move to ``to``: a ``PhaseSummary`` of the phase left (the words of who moved, with the
        counts and the open conditions code adds) and of each passed over, then a
        ``PhaseEntered``. ``change`` says what going forward needs and what it carries to the
        handoff as limitations."""
        passed = self.finished(record)
        plan = self.change(progress, to, reasons, passed)
        back = self.keys.index(plan["to"]) < self.keys.index(plan["from"])
        reason = (reason or "").strip() or (NO_REASON if back else None)
        number = sum(1 for e in record.items(PhaseEntered) if e.plan == self.name) + 1
        for over in (p for p in progress if p["key"] in plan["over"]):
            # not walked now: what it leaves open is read as it is now
            record.append(PhaseSummary(
                plan=self.name, phase=over["key"], text=plan["over"][over["key"]],
                open=_open(over), carried=_open(over), counts={}, by=by, number=number,
            ))  # fmt: skip
        done = PhaseSummary(
            plan=self.name, phase=plan["from"], text=summary.strip() or "left with no summary",
            open=plan["open"], carried=plan["carried"], counts=plan["counts"], by=by,
            number=number,
        )  # fmt: skip
        record.append(done)
        entered = PhaseEntered(
            plan=self.name, phase=plan["to"], from_phase=plan["from"], reason=reason, by=by,
            number=number, based_on=[done.id],
        )  # fmt: skip
        record.append(entered)
        return done, entered

    @property
    def keys(self) -> list[str]:
        return [p.key for p in self.phases]

    @property
    def first(self) -> str:
        return self.phases[0].key

    def key_of(self, key: str) -> str:
        if key not in self.keys:
            raise ValueError(f"no phase {key!r}: one of {', '.join(self.keys)}")
        return key

    def to_try(self, key: str) -> str:
        """The question of a phase (``Phase.ask``), for the page where its decision is taken."""
        (phase,) = [p for p in self.phases if p.key == key]
        return TRY.format(ask=phase.ask)

    def progress(self, rows: Mapping[str, Row], now: str) -> list[dict[str, Any]]:
        """Every phase with its value, who does what in it, its outputs (each made or not), its
        exit conditions (each with its state, why, evidence and whether it is of the minimum),
        whether its minimum holds (``ready``), its decision and state, whether it is the current
        one, the work left in it and its counts. The state reads as one line of steps: a phase
        after the current one is ``not_started`` whatever code already found in it, the current
        one ``in_progress`` until every condition holds (``done``), a phase moved past ``done``
        (its decision says what it left open)."""
        now = self.key_of(now)
        at = self.keys.index(now)
        out = []
        for number, phase in enumerate(self.phases):
            row = rows[phase.key]
            criteria = row.criteria
            decision = _decision(phase, criteria)
            if not row.applicable:
                state = "not_applicable"
            elif number > at:
                state = "not_started"
            elif number < at or decision == "complete":
                state = "done"
            else:
                state = "in_progress"
            ready = not row.applicable or all(criteria[e.key].met for e in phase.exits if e.minimum)
            out.append(
                {
                    "phase": number,
                    "key": phase.key,
                    "name": phase.name,
                    "value": phase.value,
                    "ask": phase.ask,
                    "roles": {
                        "code": phase.roles.code,
                        "agent": phase.roles.agent,
                        "researcher": phase.roles.researcher,
                    },
                    "outputs": [
                        {
                            "key": o.key,
                            "name": o.name,
                            "what": o.what,
                            "derived": o.derived,
                            "made": all(
                                criteria[e.key].met for e in phase.exits if e.output == o.key
                            ),
                        }
                        for o in phase.outputs
                    ],
                    "state": state,
                    "decision": "not_applicable" if not row.applicable else decision,
                    "why_not": row.why_not,
                    "current": phase.key == now,
                    "ready": ready,
                    "tools": list(phase.tools),
                    "exit": [
                        {
                            "key": e.key,
                            "output": e.output,
                            "text": e.text,
                            # a phase that does not apply makes each of its criteria not apply
                            "state": criteria[e.key].state if row.applicable else "na",
                            "met": criteria[e.key].met or not row.applicable,
                            "why": criteria[e.key].why if row.applicable else row.why_not,
                            "evidence": dict(criteria[e.key].evidence),
                            "hint": e.hint,
                            "integrity": e.integrity,
                            "minimum": e.minimum,
                        }
                        for e in phase.exits
                    ],
                    "work": [] if not row.applicable else [dict(w) for w in row.work],
                    **row.counts,
                }
            )
        return out

    def change(
        self,
        progress: Sequence[Mapping[str, Any]],
        to: str,
        reasons: Mapping[str, str] | None = None,
        passed: Collection[str] = (),
    ) -> dict[str, Any]:
        """What moving to ``to`` would record, written nowhere: the phase left, the direction,
        its counts and the exit conditions not met. Going forward passes over the
        phases in between that apply (``over``). Of the phase left and of each passed over, a
        minimum condition that may not be left open is a ``ValueError`` naming it, and every
        other condition not met is carried to the handoff as a limitation; none going back."""
        to = self.key_of(to)
        now = next(p for p in progress if p["current"])
        if to == now["key"]:
            raise ValueError(f"the work is in phase {to} already")
        target = self.keys.index(to)
        back = target < now["phase"]
        over: list[Mapping[str, Any]] = []
        if not back:
            over = [p for p in progress[now["phase"] + 1 : target]
                    if p["state"] != "not_applicable"]  # fmt: skip
            for left in (now, *over):
                held = [c for c in left["exit"]
                        if c["minimum"] and c["integrity"] and not c["met"]]  # fmt: skip
                if held and left["state"] != "not_applicable":
                    # each says what to do, from the evidence it reads: never a bare key
                    raise ValueError(
                        f"{left['name']} is not done: an integrity condition cannot be left open, "
                        "so do its work on the current version first: "
                        + "; ".join(f"{c['key']}: {c['text']} ({c['state']}: {c['why']})"
                                    for c in held)
                    )  # fmt: skip
        unmet = _open(now)
        carried = [] if back else _open(now, minimum=False, reasons=reasons)
        if not back and not now["ready"]:
            carried = [
                f"{now['name']}: {c['text']} (left open: "
                f"{str((reasons or {}).get(c['key']) or '').strip() or c['why']})"
                for c in now["exit"]
                if c["minimum"] and not c["met"]
            ] + carried
        return {
            "from": now["key"],
            "to": to,
            "back": back,
            "over": {
                p["key"]: "Done before; it still holds."
                if p["key"] in passed and p["ready"]
                else f"Passed over on the way to {self.phases[target].name}."
                for p in over
            },
            "ready": bool(now["ready"]),  # every minimum condition of the phase left holds
            "counts": {k: v for k, v in now.items() if k not in _NOT_COUNTS},
            "open": unmet,
            "carried": carried,
            # what the phases passed over leave open, carried beside it
            "carried_over": [text for p in over for text in _open(p)],
        }

    def now_text(
        self, progress: Sequence[Mapping[str, Any]], open_before: Sequence[str] = ()
    ) -> str:
        """The text that heads the agent's instructions: the current phase, what it is worth,
        who does what, the outputs it owes and the conditions that check them (each with its
        state and why), the work left in it, what the phase before left open, the work and the
        phases in order with their states, and how the phases are used (``GUIDE``)."""
        (now,) = [p for p in progress if p["current"]]
        roles = now["roles"]
        outputs = [f"- {o['name']} ({_made(o)}): {o['what']}" for o in now["outputs"]]
        criteria = [
            f"- {c['state']}{' (minimum)' if c['minimum'] else ''}: {c['text']} "
            f"({c['why']})" + ("" if c["met"] else f"; next: {c['hint']}{_ids(c)}")
            for c in now["exit"]
        ]
        lines = [
            f"## Current phase: {now['phase'] + 1} of {len(progress)}, {now['name']} "
            f"({now['key']}), {now['state']}, decision {now['decision']}, "
            f"minimum {'met' if now['ready'] else 'open'}"
            if not self.by_code
            else f"## Current phase: {now['phase'] + 1} of {len(progress)}, {now['name']} "
            f"({now['key']}), {now['state']}; the platform moves on by itself once its minimum "
            "holds",
            f"Why it matters: {now['value']}",
            f"Who does what: code {roles['code']}; you {roles['agent']}; the researcher "
            f"{roles['researcher']}.",
            "It produces:\n" + "\n".join(outputs),
            "Exit conditions (read by code from the record):\n" + "\n".join(criteria),
        ]
        if now["work"]:
            lines.append("Work left in this phase (worked out by code):\n" + work_text(now["work"]))
        if open_before:
            lines.append("Open from earlier phases: " + "; ".join(open_before))
        lines.append(
            "The phases, in order: "
            + ", ".join(
                f"{p['phase'] + 1}. {p['name']} ({p['key']}, {p['state']})" for p in progress
            )  # fmt: skip
        )
        lines.append(self.guidance)
        if not self.by_code:
            lines.append(
                "No tool is refused in this phase: repair what a check or a review finds from "
                "here, without moving back for it."
            )
        return "\n\n".join(lines)
