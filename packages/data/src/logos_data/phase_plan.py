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
handoff as a limitation, and an integrity condition of its minimum holds the move (as does any of
the minimum in a plan without ``open_with_reasons``). Going back is always
allowed, with a reason. Each phase also names the agent tools that write its outputs and
decisions (``Phase.tools``): such a tool of another phase is refused while the study is not in
it. Looking, reading and computing are never refused: the agent reasons on everything the
engines found, and every look is recorded.

This module does the rest the same way for every kind: each phase's state, decision, outputs and
work, the current phase, what a move would carry to the handoff, the tools refused in the
current phase, and the text the agent reads before each model call.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from logos_data.objects import PhaseEntered, PhaseSummary

#: What the agent is told of the phases, in every Workspace that has them.
GUIDE = (
    "The phases are steps best done one after the other: finish the current phase before the "
    "next, and pass one over only when its work adds nothing to this study. Read, look and "
    "compute freely in any phase, so you reason on everything the engines found; every look is "
    "recorded. A phase is done when it has carried out its responsibility, not when its minimum "
    "holds: the minimum is what a move needs, the other exit conditions are its work too. Work "
    "every exit condition as far as the evidence and your tools allow, then propose the next "
    "phase with `propose_phase_change` and a plain summary of what the phase produced and, for "
    "each condition still open, what was tried and why more work now would not change it. The "
    "move is made at once and the researcher is told; an open condition, of a phase passed over "
    "too, is carried to the handoff as a limitation. Spend the time on the research itself: test "
    "what the checks raise with your own code on the exploration rows, compare the readings, and "
    "let the evidence decide. A minimum condition you cannot meet goes with its reason in "
    "`open_reasons`; only one of integrity stops the move. If the researcher asks for the work of "
    "another phase, do it here when your tools allow, else say which phase it belongs to and "
    "propose moving there (going back needs a reason). No phase changes by itself."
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
    #: the agent tools that write this phase's outputs and decisions: refused while the study is
    #: in another phase (looking, reading and computing never are)
    tools: tuple[str, ...] = ()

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


_NOT_COUNTS = frozenset(
    {"phase", "key", "name", "value", "roles", "outputs", "state", "decision", "current", "exit",
     "work", "why_not", "ready", "tools"}
)  # fmt: skip


def _made(output: Mapping[str, Any]) -> str:
    if output["derived"]:
        return "drawn by code"
    return "made" if output["made"] else "open"


def _open(phase: Mapping[str, Any], *, minimum: bool | None = None) -> list[str]:
    """The exit conditions of ``phase`` not met; ``minimum``: only those of the minimum (True)
    or only those past it (False)."""
    if phase["state"] == "not_applicable":
        return []
    return [
        f"{phase['name']}: {c['text']} ({STATE_WORDS[c['state']]}: {c['why']})"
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
    cross_phase_tools: frozenset[str] = frozenset()
    guidance: str = GUIDE
    #: a minimum condition that cannot be met may be left open on the move forward, with a
    #: reason for each, which the researcher approves on the card and the handoff carries; an
    #: integrity condition never. False: the minimum holds before any move forward.
    open_with_reasons: bool = False
    #: a phase is left forward only once it added something to the record (a finding, a
    #: source, a decision, a direction): no phase passes empty-handed
    no_empty: bool = False
    #: every minimum is read from the record alone, so the platform moves on by itself once it
    #: holds: nobody proposes or approves a move, and the agent has no tool for one
    by_code: bool = False
    #: the kinds of record that give the agent something new to go back for (a review, a
    #: rehearsal, an answer); empty: its reason is enough. Nothing new, it goes back with a note.
    back_on: frozenset[str] = frozenset()

    def back_note(self, record: Any, progress: Sequence[Mapping[str, Any]], to: str) -> str:
        """What the agent is told as it goes back to ``to`` when nothing new came since it last
        went back and the minimum of ``to`` holds; "" otherwise. It guides, the move is made."""
        now = next(p for p in progress if p["current"])
        target = next((p for p in progress if p["key"] == to), None)
        if not self.back_on or target is None or not target["ready"]:
            return ""
        if target["phase"] >= now["phase"]:
            return ""
        new = False
        for item in record.items():
            if isinstance(item, PhaseEntered):
                if item.plan != self.name or item.from_phase not in self.keys:
                    continue
                if self.keys.index(item.phase) < self.keys.index(item.from_phase):
                    new = False
            elif getattr(item, "kind", None) in self.back_on:
                new = True
        if new:
            return ""
        return (
            f"nothing new came since you last went back, and {target['name']} already holds: make "
            f"the change you came for, then go straight back to {now['name']}. Tools that work in "
            "every phase need no move"
        )

    def added(self, record: Any) -> list[str]:
        """The ids of what the record gained in the current phase: every item after the last
        ``PhaseEntered`` of this plan (from the start before any), moves themselves aside."""
        out: list[str] = []
        for item in record.items():
            if isinstance(item, PhaseEntered) and item.plan == self.name:
                out = []
            elif not isinstance(item, (PhaseEntered, PhaseSummary)):
                out.append(item.id)
        return out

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

    def carried(self, record: Any) -> list[str]:
        """The exit conditions still carried to the handoff (``still_carried``), in the order of
        the phases."""
        entered = [e for e in record.items(PhaseEntered) if e.plan == self.name]
        return still_carried(self.summaries(record), entered, self.keys)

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
        ``PhaseEntered``. Going back needs a reason; ``change`` says what going forward needs and
        what it carries to the handoff as limitations."""
        if not summary.strip():
            raise ValueError("a change of phase needs a summary of what was done")
        # a phase done once and come back to holds its work already: it is not empty-handed
        again = any(s.phase == self.current(record) for s in self.summaries(record))
        passed = self.finished(record)
        plan = self.change(progress, to, reasons, None if again else self.added(record), passed)
        reason = (reason or "").strip() or None
        if plan["back"] and reason is None:
            raise ValueError("going back to an earlier phase needs a reason")
        number = sum(1 for e in record.items(PhaseEntered) if e.plan == self.name) + 1
        for over in (p for p in progress if p["key"] in plan["over"]):
            # not walked now: what it leaves open is read as it is now
            record.append(PhaseSummary(
                plan=self.name, phase=over["key"], text=plan["over"][over["key"]],
                open=_open(over), carried=_open(over), counts={}, by=by, number=number,
            ))  # fmt: skip
        done = PhaseSummary(
            plan=self.name, phase=plan["from"], text=summary.strip(), open=plan["open"],
            carried=plan["carried"], counts=plan["counts"], by=by, number=number,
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

    def tools_refused(self, now: str) -> dict[str, str]:
        """Each agent tool of another phase, refused in phase ``now``, with why in plain words."""
        now = self.key_of(now)
        here = next(p for p in self.phases if p.key == now)
        owners: dict[str, list[str]] = {}
        for phase in self.phases:
            for name in phase.tools:
                owners.setdefault(name, []).append(phase.name)
        return {
            name: f"refused: {name} does the work of {' or '.join(names)}; the study is in "
            f"{here.name}. Finish it and propose the next phase, or propose going back with a "
            "reason."
            for name, names in owners.items()
            if name not in here.tools and name not in self.cross_phase_tools
        }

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
        added: Sequence[str] | None = None,
        passed: Collection[str] = (),
    ) -> dict[str, Any]:
        """What moving to ``to`` would record, written nowhere: the phase left, the direction,
        its counts and the exit conditions not met. ``added``: what the phase added to the
        record (``added``); a plan with ``no_empty`` hands on, as a limitation, that a phase
        left forward added nothing. Going forward passes over the phases in between that apply
        (``over``). Of the phase left and of each passed over, a minimum condition that may not be
        left open is a ``ValueError`` naming it, and every other condition not met is carried to
        the handoff as a limitation; none going back."""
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
                if not left["ready"]:
                    self._left_open(left)
        unmet = _open(now)
        carried = [] if back else _open(now, minimum=False)
        if not back and not now["ready"]:
            carried = [
                f"{now['name']}: {c['text']} (left open: "
                f"{str((reasons or {}).get(c['key']) or '').strip() or c['why']})"
                for c in now["exit"]
                if c["minimum"] and not c["met"]
            ] + carried
        if not back and self.no_empty and added is not None and not added:
            carried = [f"{now['name']}: it added nothing to the study", *carried]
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
            "counts": {k: v for k, v in now.items() if k not in _NOT_COUNTS}
            | ({"added": len(added)} if self.no_empty and added is not None else {}),
            "open": unmet,
            "carried": carried,
            # what the phases passed over leave open, carried beside it
            "carried_over": [text for p in over for text in _open(p)],
        }

    def _left_open(self, now: Mapping[str, Any]) -> None:
        """Whether the minimum of ``now`` may be left open: never in a plan that does not allow
        it and never an integrity condition. Any other is guidance: the move is made and what is
        open goes with it, in the agent's words or in those of the record."""
        opened = [c for c in now["exit"] if c["minimum"] and not c["met"]]
        listed = "; ".join(_open(now, minimum=True))
        if not self.open_with_reasons:
            raise ValueError(f"{now['name']} is not done: its minimum is open: {listed}")
        if held := [c for c in opened if c["integrity"]]:
            # each says what to do, from the evidence the condition reads: never a bare key
            raise ValueError(
                f"{now['name']} is not done: an integrity condition cannot be left open, so do "
                "its work on the current version first: "
                + "; ".join(f"{c['key']}: {c['text']} ({c['state']}: {c['why']})" for c in held)
            )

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
            f"({c['why']})" + ("" if c["met"] else f"; next: {c['hint']}")
            for c in now["exit"]
        ]
        lines = [
            f"## Current phase: {now['phase'] + 1} of {len(progress)}, {now['name']} "
            f"({now['key']}), {now['state']}, decision {now['decision']}, "
            + (
                (
                    "minimum met; finish the open conditions below as far as the evidence "
                    "allows before you propose the next phase"
                    if any(not c["met"] for c in now["exit"])
                    else "every condition met: propose the next phase"
                )
                if now["ready"]
                else "minimum open: finish it before the next phase"
                + (
                    " when the evidence allows; a condition you cannot meet holds nobody back: "
                    "move on and say in open_reasons what was tried and what is missing"
                    if self.open_with_reasons
                    else ""
                )
            )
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
        if refused := sorted(self.tools_refused(now["key"])):
            lines.append(
                "Refused in this phase, because they write another phase's work: "
                f"{', '.join(refused)}."
            )
        elif not self.by_code:
            lines.append(
                "No tool is refused in this phase: repair what a check or a review finds from "
                "here, without moving back for it."
            )
        return "\n\n".join(lines)
