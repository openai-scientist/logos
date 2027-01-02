"""The paper's skeleton: which paragraphs a section must have, in which order, with which move
and which statements. The journal profile gives the frame as slot templates; code fills them from
the run (one paragraph for each tested hypothesis, the statements the outline gave the section).
The model plans the sentences inside it; it may add a paragraph between two slots, never drop,
merge or reorder the slots themselves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from logos_writing.evidence import means_compared
from logos_writing.journal import REASONS_BACKGROUND, use_bounds
from logos_writing.paper import (
    Frame,
    OutlineSection,
    SectionContracts,
    WrittenSection,
    reviewed_keys,
)
from logos_writing.story import EXPLAIN
from logos_writing.studies import shared_ids
from logos_writing.style import FUNCTION_WORDS, stems
from logos_writing.synthesis import discussed
from logos_writing.tokens import TOKEN, cite_keys


@dataclass
class Slot:
    """One part of a section the skeleton fixes."""

    name: str
    moves: list[str]  # the paragraph makes one of these moves
    statements: list[str]  # the statements its paragraphs carry
    #: All its statements in one paragraph of their own (one paragraph for each hypothesis).
    together: bool = False
    #: The section's first paragraph.
    first: bool = False
    #: What the authors write here, when the run cannot: the paragraph holds this
    #: sentence, as code prints it, between the sentences the model writes around it.
    placeholder: str | None = None
    #: The warrant the paragraph opens on, and the claim it licenses, which closes it
    #: (The Craft of Research, 11.5, 12.1.4): the paragraph builds to its point.
    opens: str | None = None
    closes: str | None = None
    #: The papers of the literature cards the paragraph compares the findings with: it cites at
    #: least one of them, to compare the findings with prior work.
    cites: list[str] = field(default_factory=list)
    #: The claims of this study the comparison sets beside prior work: its topic sentence
    #: recalls one, so the paragraph has a point the comparisons bear on (The Craft of
    #: Research, 6.3).
    recalls: list[str] = field(default_factory=list)
    #: Each hypothesis the synthesis compares with prior studies, with the papers it compares it
    #: with: the paragraph compares every one, citing one of its papers.
    compared: dict[str, list[str]] = field(default_factory=dict)
    #: Each hypothesis the study could not settle whose statements the paragraph carries, with
    #: those statements: the paragraph says what its result means, beyond the verdict.
    unsettled: dict[str, list[str]] = field(default_factory=dict)
    #: The section's last paragraph, which ends on what was learned.
    last: bool = False
    #: Slots next to each other with the same key may share one paragraph, when the record gives
    #: one of them too little to develop a paragraph of its own: the claim two limits bound, the
    #: problem of the Introduction and the response to it.
    joins: str | None = None
    #: The fewest sentences the record gives the slot's paragraph, when that is fewer than a body
    #: paragraph is planned with and no slot next to it can take it: the paragraph is planned
    #: with what it has, and the shortfall is recorded, never filled with words.
    short: int | None = None
    #: The values of the record the slot's paragraph prints besides its statements' own: a
    #: hypothesis's components and what its difference means in cases, which the paragraph
    #: says after the finding, so it is developed from the record, never padded.
    values: list[str] = field(default_factory=list)

    @property
    def placeholder_shape(self) -> list[str]:
        """The sentence roles around the authors' placeholder; the Discussion's last paragraph
        drops the closing qualification, so the section never ends on a limit."""
        shape = PLACEHOLDER_SHAPE[self.moves[0]]
        return [r for r in shape if r != "qualification"] if self.last else shape

    @property
    def interpreted(self) -> set[str]:
        """The statements of the hypotheses the slot interprets: stated, then read."""
        return {x for own in self.unsettled.values() for x in own}

    @property
    def framings(self) -> list[str]:
        """The objections that a result the study could not settle shows no effect, which the
        record answers: code writes the answer, the sentence that reads the result."""
        return [x for x in self.statements if x.startswith("ACK-") and x.endswith(".framing")]

    @property
    def pattern(self) -> str | None:
        if self.opens:
            return WARRANT_FIRST
        return COMPARISON if self.cites and "comparison" in self.moves else None

    def as_json(self) -> dict[str, Any]:
        out = {
            "slot": self.name,
            "moves": self.moves,
            "statements": [x for x in self.statements if x not in (HOLDS, CITES)],
            "together": self.together,
            "first": self.first,
        }
        if self.placeholder:
            out["placeholder"] = self.placeholder
            out["sentences"] = self.placeholder_shape
        if self.cites:
            out["cites"] = self.cites
            out["sentences"] = COMPARISON_SHAPE if "comparison" in self.moves else LITERATURE_SHAPE
            if "territory" in self.moves and "niche" in self.moves:
                # The context and what prior studies report, one paragraph: the context first.
                out["sentences"] = ["topic", "evidence", "evidence", "qualification"]
        if self.recalls:
            out["recalls_finding"] = self.recalls
        if self.compared:
            out["compare_each"] = self.compared
        if self.unsettled:
            out["interpret"] = self.unsettled
        framed = {
            x: x.removeprefix("ACK-").split(".")[0]
            for x in self.framings
            if x.removeprefix("ACK-").split(".")[0] in self.interpreted
        }
        if framed:
            # The objection, then code's answer: one sentence carrying both it and the result.
            out["answer_by_code"] = framed
        if self.values:
            out["values"] = self.values
        if self.joins:
            out["joins"] = self.joins
        if self.short is not None:
            out["record_gives"] = self.short
        doubts = [x for x in self.statements if x.startswith("ACK-")]
        if doubts and not self.name.startswith("limit"):
            # Each objection is raised and answered: two sentences that carry it.
            out["answer_each"] = doubts
        if self.opens:
            out |= {
                "pattern": WARRANT_FIRST,
                "opens_with": self.opens,
                "closes_with": self.closes,
                "sentences": WARRANT_SHAPE,
            }
        return out


#: How a slot of the skeleton counts the paragraph that holds the authors' placeholder.
HOLDS = "⟦placeholder⟧"
#: How a slot counts the paragraph that cites a literature card's paper.
CITES = "⟦cites⟧"
#: A comparison with prior studies: the finding, what a prior study reports with its citation,
#: then how the two agree or differ and what that bounds.
COMPARISON_SHAPE = ["topic", "comparison", "qualification"]
#: The pattern of that paragraph: a comparison with prior studies that cites them.
COMPARISON = "PP11"
#: What prior studies report, in the Introduction before its gap, when the run read their
#: papers: what they establish, what each states, then what they leave open (The Craft of
#: Research, 16.2-16.3: the common ground the condition then unsettles). The gap opens the next
#: paragraph, so each keeps its point first.
LITERATURE_SHAPE = ["topic", "evidence", "qualification"]
#: The sentence roles of a paragraph around the placeholder: in the Introduction the
#: topic, the placeholder, then why the question is worth asking (PP02-N); in the Discussion the
#: finding, what it means, the placeholder, then its bounds (PP11-N).
PLACEHOLDER_SHAPE = {
    "niche": ["topic", "placeholder", "consequence"],
    "comparison": ["topic", "evidence", "placeholder", "qualification"],
}
#: Where the placeholder paragraph goes: after these slots (a slot made for each hypothesis or
#: statement goes by its template's name), or first.
PLACEHOLDER_AFTER = {
    "introduction": ("context",),
    "discussion": ("answer", "reason", "conclusion"),
}
PLACEHOLDER_MOVE = {"introduction": "niche", "discussion": "comparison"}
#: The paragraph that states a warrant before the reason and the claim it licenses: the warrant,
#: the reason's evidence, then the claim (The Craft of Research, 12.1.4).
WARRANT_FIRST = "PP12-W"
WARRANT_SHAPE = ["topic", "evidence", "summary"]


@dataclass
class Skeleton:
    section_id: str
    slots: list[Slot] = field(default_factory=list)
    #: The section is one paragraph.
    single: bool = False

    def as_json(self) -> dict[str, Any]:
        return {"slots": [s.as_json() for s in self.slots], "single_paragraph": self.single}


#: The threats a Limitations paragraph takes, in the order they bear on the main point: what
#: bounds the scope of every claim, what threatens the evidence the main point rests on, then
#: that of the other claims, a change to the plan, the groups not examined and the uses not
#: bounded elsewhere, the questions the plan put off, and any other limit.
SCOPE, MAIN, OTHER_CLAIMS, DEVIATION, GROUPS, DEFERRED, ELSE = range(7)


#: How a Limitations slot of one kind of validity is named, before the kind.
VALIDITY = "validity "


def same_limit(condition: str, other: str) -> bool:
    """Another limit says the condition again: the two share three words of their content at
    least, half the shorter one's, whatever the longer adds ("observed hourly weather stands in
    for weather forecasts, the inputs of next-day planning"; "deferred because the data contain
    observed hourly weather but no weather forecasts")."""

    def content(text: str) -> set[str]:
        return stems(TOKEN.sub(" ", text)) - stems(" ".join(FUNCTION_WORDS))

    mine, theirs = content(condition), content(other)
    shared = mine & theirs
    return len(shared) >= 3 and 2 * len(shared) >= min(len(mine), len(theirs))


def limitation_slots(mine: list, frame: Frame, moves: list[str]) -> list[Slot]:
    """The Limitations skeleton: one paragraph for each threat, with all its limits together,
    in the order the threats bear on the main point, then the objections the paper grants that
    no stated threat answers (``conceded_slots``). Code knows where each limit comes from: a
    violated assumption of the record (one threat, whatever analyses it touches), a flag on the
    results, a deviation, a deferred hypothesis, a condition of the evidence, or the standard
    statements of a model that ranks people. Each slot names the claim it bounds: two slots next
    to each other that bound one claim may share a paragraph when one is too short alone."""
    pkg = frame.evidence.pkg
    # The analyses the main point rests on: its own, and those of the statements it is drawn
    # from, down the chain.
    todo = [frame.story.message] if frame.story and frame.story.message else []
    core: set[str] = set()
    while todo:
        x = todo.pop()
        if x in core or x not in frame.statements:
            continue
        core.add(x)
        todo += frame.statements[x].links_from
    main = {a for x in core for a in frame.statements[x].analysis_ids}
    checks = {f"LIM-{c.check_id}": c for c in pkg.results.checks if c.status == "violated"}
    flags = {f"LIM-{f.flag_id}" for f in pkg.results.flags}
    deviations = {f"LIM-{d.deviation_id}" for d in pkg.protocol.deviations}
    kinds = {f"LIM-{o.obligation_id}": o.kind for o in frame.evidence.obligations}

    def scoping(sid: str) -> bool:
        return sid == "LIM-time-split" or kinds.get(sid) == "condition"

    # A condition that a question put off for it, or a flag, says again is a threat of its own
    # (observed weather standing in for forecasts), apart from the scope's other conditions (one
    # system, one city): each is one paragraph, its objections with it.
    kin = {
        s.statement_id: next(
            (
                c
                for c in mine
                if c.type == "limitation"
                and scoping(c.statement_id)
                and c.text
                and same_limit(c.text, s.text)
            ),
            None,
        )
        for s in mine
        if s.type == "limitation" and s.text and (s.hypothesis_id or s.statement_id in flags)
    }
    claimed = {c.statement_id for c in kin.values() if c is not None}
    # a flag that carries the condition it repeats is that condition's limit as well
    claimed |= {
        s.statement_id
        for s in mine
        if s.statement_id in flags and any(o.startswith("condition-") for o in s.obligations)
    }

    def threat(s) -> tuple[int, str, str]:
        """Its rank, the threat it belongs to and the move its paragraph makes. Limits the
        weighing read as cases of threats to one kind of validity are one threat to the reader
        (to whom the results apply; whether the result is what it seems; how far its intervals
        can be trusted): they share a paragraph, whatever part of the record each comes from.
        A question the plan put off and a change to the plan keep their own."""
        rank, key, move = by_record(s)
        owner = kin.get(s.statement_id)
        kind = frame.validity.get(s.statement_id) or (
            frame.validity.get(owner.statement_id) if owner is not None else None
        )
        if kind and key not in ("deferred", "deviation"):
            return rank, f"{VALIDITY}{kind}", move
        return rank, key, move

    def by_record(s) -> tuple[int, str, str]:
        """The threat a limit belongs to by where the record holds it."""
        sid = s.statement_id
        if sid in checks:
            c = checks[sid]
            rank = MAIN if c.analysis_id in main else OTHER_CLAIMS
            return rank, f"assumption {c.assumption}", "design"
        if kinds.get(sid) == "overlap":
            # Test sets that share units are one threat with units that are not independent:
            # both say how far the intervals can be trusted.
            c = next((c for c in checks.values() if c.analysis_id in main), None)
            if c is not None:
                return MAIN, f"assumption {c.assumption}", "design"
            return MAIN, sid, "design"
        if kin.get(sid) is not None:
            # A question put off for a condition of the evidence (no forecasts in data that
            # hold observed weather), or a flag that says that condition again, is that
            # condition's limit: one threat, said once, where the condition bounds the scope.
            return SCOPE, f"scope {kin[sid].statement_id}", "scope"
        if sid in claimed:
            return SCOPE, f"scope {sid}", "scope"
        if s.hypothesis_id:
            return DEFERRED, "deferred", "deferred"
        if scoping(sid):
            return SCOPE, "scope", "scope"
        if sid in ("LIM-ceiling", "LIM-near-ceiling"):
            # What the ceiling bounds and what brings a model near it are one threat: the most
            # the data allow.
            return MAIN, "LIM-ceiling", "data"
        if sid in flags:
            return MAIN, sid, "data"
        if kinds.get(sid) in ("missing_item", "failure"):
            # What the record lacks, and the runs that failed, are each one threat: limits of
            # one kind are said in one paragraph, never one here and one there.
            return MAIN, f"kind {kinds[sid]}", "data"
        if sid == "LIM-groups-checked":
            return MAIN, sid, "design"
        if sid in deviations:
            return DEVIATION, "deviation", "design"
        if sid.startswith("LIB-fair"):
            # Groups the study did not compare bound who the findings hold for: the scope, or
            # the groups it did check, never a paragraph of one standard sentence.
            if "LIM-groups-checked" in {x.statement_id for x in mine}:
                return MAIN, "LIM-groups-checked", "design"
            return SCOPE, "scope", "scope"
        if s.origin == "library":
            return GROUPS, "groups", "conditions"
        if kinds.get(sid):
            # Any other kind the record gives its limits (the claims it withholds): one threat.
            return ELSE, f"kind {kinds[sid]}", "conditions"
        return ELSE, sid, "conditions"

    groups: dict[str, tuple[int, str, list[str]]] = {}
    for s in mine:
        if s.type != "limitation":
            continue
        rank, key, move = threat(s)
        held = groups.setdefault(key, (rank, move, []))
        groups[key] = (min(held[0], rank), move, [*held[2], s.statement_id])
    named = ("scope", "deferred", "deviation", "groups")
    slots = [
        Slot(
            "limit "
            + (key if key in named or key.startswith(VALIDITY) else ids[0].removeprefix("LIM-")),
            [move if move in moves else moves[0]],
            ids,
            together=True,
        )
        for key, (_, move, ids) in sorted(groups.items(), key=lambda kv: kv[1][0])
    ]
    acks = [s.statement_id for s in mine if s.type == "acknowledgment"]
    slots += conceded_slots(slots, acks, frame, "conditions" if "conditions" in moves else moves[0])
    for slot in slots:
        slot.joins = f"bounds {bound_claim(slot, frame)}"
    return slots


def _base(key: str) -> str:
    return re.sub(r"\.(?:ci|lo|hi)$", "", key)


def threat_of(slot: Slot, frame: Frame) -> set[str]:
    """What names a Limitations slot's threat: its limitations, the checks, flags and deviations
    they stand for, and the record's values they hold, other than a finding's own result (which
    any objection to it may name)."""
    own = {_base(k) for st in frame.statements.values() if st.type == "finding" for k in st.keys}
    out: set[str] = set()
    for x in slot.statements:
        st = frame.statements.get(x)
        if st is None or st.type != "limitation":
            continue
        out |= {x, x.removeprefix("LIM-")}
        out |= {_base(k) for k in st.keys if not k.endswith(".verdict")} - own
        out |= {o.split("-", 1)[1] for o in st.obligations if "-" in o}
    return out


def root_finding(sid: str, frame: Frame) -> str:
    """The finding a claim is drawn from, down its chain (an implication from a conclusion, a
    conclusion from a finding); the claim itself when it is drawn from none."""
    seen: set[str] = set()
    todo = [sid]
    while todo:
        x = todo.pop(0)
        if x in seen:
            continue
        seen.add(x)
        st = frame.statements.get(x)
        if st is None:
            continue
        if st.type == "finding":
            return x
        todo += list(st.links_from)
    return sid


def bound_claim(slot: Slot, frame: Frame) -> str:
    """The claim a Limitations paragraph bounds, which it closes on: the conclusion drawn from
    the finding its first limit or objection is about, else the main point."""
    message = frame.story.message if frame.story else None
    held = [frame.statements[x] for x in slot.statements if x in frame.statements]
    limits = [st for st in held if st.type == "limitation"]
    # A threat bounds what its limits bear on: the claim of the analysis a limit is of, else the
    # main point (the scope, the questions put off); only a slot of objections alone is placed
    # by the claims they are raised against.
    for st in limits or held:
        found = (
            root_finding(st.links_from[0], frame)
            if st.type == "acknowledgment" and st.links_from
            else next(
                (
                    f
                    for f, other in frame.statements.items()
                    if other.type == "finding" and set(other.analysis_ids) & set(st.analysis_ids)
                ),
                None,
            )
        )
        if found is None:
            continue
        drawn = next(
            (
                c
                for c, other in frame.statements.items()
                if other.type == "conclusion" and found in other.links_from
            ),
            None,
        )
        return drawn or found
    return message or ""


def conceded_slots(slots: list[Slot], acks: list[str], frame: Frame, move: str) -> list[Slot]:
    """The objections the Limitations grant, each said once, in as few paragraphs as say them
    well: one whose answer rests on a threat a slot states goes with that threat; the others
    that raise one doubt, against whatever claims, are one paragraph (the intervals of two
    results that leave room for a difference); and an objection left alone joins the others
    raised against its claim's line of argument (a finding, the conclusion drawn from it, the
    implication drawn from that). Returns the new slots; the threats' own take theirs in place."""
    rests = frame.story.rests_on if frame.story else {}
    left: list[str] = []
    for a in acks:
        grounds = {_base(g) for g in rests.get(a, [])}
        home = next((s for s in slots if threat_of(s, frame) & grounds), None)
        if home is not None:
            home.statements.append(a)
        else:
            left.append(a)
    by_doubt: dict[str, list[str]] = {}
    for a in left:
        by_doubt.setdefault(a.rsplit(".", 1)[-1], []).append(a)
    out = [
        Slot(f"limit {d}", [move], ids, together=True)
        for d, ids in by_doubt.items()
        if len(ids) > 1
    ]
    lines: dict[str, list[str]] = {}
    for ids in by_doubt.values():
        if len(ids) == 1:
            st = frame.statements.get(ids[0])
            target = st.links_from[0] if st is not None and st.links_from else ids[0]
            lines.setdefault(root_finding(target, frame), []).extend(ids)
    order = [j.hypothesis_id for j in frame.evidence.judgements]

    def place(item: tuple[str, list[str]]) -> int:
        h = getattr(frame.statements.get(item[0]), "hypothesis_id", None)
        return order.index(h) if h in order else len(order)

    out += [
        Slot(f"limit {root}", [move], ids, together=True)
        for root, ids in sorted(lines.items(), key=place)
    ]
    return out


def gather_discussion(out: Skeleton, frame: Frame, message: str | None) -> None:
    """A Discussion argues its conclusion: it has no paragraph that only repeats a result
    (Writing Science, 8.3). A finding the main point rests on, when it is its only reason, stands
    with the answer. The hypotheses the study could not settle, and what is concluded from them,
    are said together: taken one by one each says the same thing. So are the objections that
    raise one doubt about different claims (The Craft of Research, 13.4, item 6)."""
    verdicts = {j.hypothesis_id: j.verdict for j in frame.evidence.judgements}
    shared = shared_ids(frame.evidence.pkg)
    # a hypothesis several studies tested is settled when one of them supports it: what the
    # others gave is read beside it
    supported = {shared.get(h, h) for h, v in verdicts.items() if v == "supported"}
    reasons = [s for s in out.slots if s.name.startswith("reason ") and s.opens is None]
    unsettled = [s for s in reasons if s.name.split(" ", 1)[1] not in supported]
    findings = {x for s in unsettled for x in s.statements}
    following = [
        s
        for s in out.slots
        if s.name.startswith("conclusion ")
        and s.opens is None
        and s.statements[0] != message
        and (links := frame.statements[s.statements[0]].links_from)
        and set(links) <= findings
    ]
    _gather(out, [*unsettled, *following], "reason open")
    settled = [s for s in reasons if s not in unsettled]
    answer = next((s for s in out.slots if s.name == "answer"), None)
    rests_on = set(frame.statements[message].links_from) if message in frame.statements else set()
    if answer is not None and len(settled) == 1 and rests_on & set(settled[0].statements):
        answer.statements += settled[0].statements
        answer.together = True
        out.slots.remove(settled[0])
    # The main point's one reason, led by its warrant, is the answer's own paragraph: the
    # Discussion opens on the main point, then the warrant, the finding, why it may have come
    # out so and its other reading. Apart, the answer was a paragraph of the claim and the
    # question said again, and the reason's paragraph closed on the claim a second time (v128
    # said the main point at both ends of the Discussion's first two paragraphs).
    led = [
        s
        for s in out.slots
        if s.name.startswith("reason ") and s.opens is not None and s.closes == message
    ]
    answered_by_reason = False
    if answer is not None and message in answer.statements and len(led) == 1:
        answered_by_reason = True
        asked = {
            x
            for x in answer.statements
            if getattr(frame.statements.get(x), "type", "") == "question"
        }
        answer.statements = [x for x in answer.statements if x not in asked]
        answer.statements += [x for x in led[0].statements if x not in answer.statements]
        answer.together = True
        out.slots.remove(led[0])
    doubts: dict[str, list[Slot]] = {}
    for s in out.slots:
        # What an unsettled result is (its framing) is read where that result is, each apart.
        if s.name.startswith("acknowledgment ") and "." in s.name and not s.framings:
            doubts.setdefault(s.name.rsplit(".", 1)[1], []).append(s)
    for doubt, slots in doubts.items():
        _gather(out, slots, f"acknowledgment {doubt}")
    # The objections to one claim are answered in one paragraph, each objection and its answer
    # in turn: apart, each is a paragraph of two sentences that does not develop its point.
    claims: dict[str, list[Slot]] = {}
    for s in out.slots:
        targets = {
            x.removeprefix("ACK-").split(".")[0] for x in s.statements if x.startswith("ACK-")
        }
        if s.name.startswith("acknowledgment ") and len(targets) == 1:
            claims.setdefault(targets.pop(), []).append(s)
    for claim, slots in claims.items():
        # Three objections at most a paragraph: each is raised and answered, two sentences, and
        # the paragraph may close on what of the claim stands.
        parts = -(-len(slots) // DOUBTS_A_PARAGRAPH)  # as few paragraphs as hold them, even
        size = -(-len(slots) // parts)
        for n in range(parts):
            part = slots[n * size : (n + 1) * size]
            suffix = f" {n + 1}" if parts > 1 else ""
            _gather(out, part, f"acknowledgment {claim}{suffix}")
    # A confirmatory hypothesis the study could not settle is interpreted, not only given its
    # verdict: the paragraph that carries its statements says what the result means.
    for h, verdict in verdicts.items():
        if verdict not in ("not_shown", "contradicted", "open"):
            continue
        own = [
            x
            for x, st in frame.statements.items()
            if getattr(st, "hypothesis_id", None) == h and getattr(st, "type", "") == "finding"
        ]
        own += [
            x
            for x, st in frame.statements.items()
            if getattr(st, "type", "") == "conclusion"
            and (links := getattr(st, "links_from", None))
            and set(links) <= set(own)
        ]
        if not own:
            continue
        findings = [x for x in own if getattr(frame.statements[x], "type", "") == "finding"]

        def drawn_from(slot: Slot, findings: list[str] = findings) -> bool:
            """A conclusion of the slot is drawn from one of these findings."""
            return any(
                set(getattr(frame.statements.get(x), "links_from", None) or []) & set(findings)
                for x in slot.statements
                if getattr(frame.statements.get(x), "type", "") == "conclusion"
            )

        # The finding goes where it is read: its own slot, else the conclusion drawn from it,
        # else a slot of what is concluded from it alone.
        home = (
            next((s for s in out.slots if set(s.statements) & set(findings)), None)
            or next((s for s in out.slots if s.name != "answer" and drawn_from(s)), None)
            or next((s for s in out.slots if set(s.statements) & set(own)), None)
        )
        if home is None:
            # Left out of the Discussion by the outline, it is read in the answer, after the
            # sentence that answers the question: what the study could not settle beside it.
            # Once the answer is the main point's own paragraph (its reason, warrant and
            # evidence), it is read in a paragraph of its own after it: the main finding is
            # developed first and the results the study could not settle are not folded into
            # it (the paragraph planned for both had sixteen sentences).
            home = next((s for s in out.slots if s.name == "answer"), None)
            if home is not None and home.together and answered_by_reason:
                apart = next((s for s in out.slots if s.name == "reason open"), None)
                if apart is None:
                    apart = Slot("reason open", list(home.moves), [], together=True)
                    out.slots.insert(out.slots.index(home) + 1, apart)
                home = apart
        if home is None:
            continue
        # The finding goes with the conclusion drawn from it, for the sentence that reads it,
        # unless another slot holds it already.
        held = {x for s in out.slots for x in s.statements}
        home.statements += [x for x in own if x not in held]
        home.unsettled[h] = [x for x in own if x in home.statements]
    # A doubt raised about a result the study could not settle is answered where that result is
    # read: in a paragraph of its own, it says again what the reading says (13.4, item 6).
    for home in [s for s in out.slots if s.unsettled]:
        for doubt in [s for s in out.slots if s.name.startswith("acknowledgment ")]:
            targets = {
                x.removeprefix("ACK-").split(".")[0]
                for x in doubt.statements
                if x.startswith("ACK-")
            }
            if targets and targets <= home.interpreted:
                home.statements += [x for x in doubt.statements if x not in home.statements]
                home.moves = [*home.moves, *(m for m in doubt.moves if m not in home.moves)]
                home.together = True
                out.slots.remove(doubt)
    # A conclusion is argued from the findings it is drawn from, as the answer is from its own:
    # without them its paragraph has nothing to say after the claim but the claim again.
    held = {x for s in out.slots for x in s.statements}
    for slot in out.slots:
        if not (slot.name == "answer" or slot.name.startswith("conclusion ")) or slot.opens:
            continue
        drawn = [
            x
            for c in slot.statements
            if getattr(frame.statements.get(c), "type", "") == "conclusion"
            for x in (getattr(frame.statements.get(c), "links_from", None) or [])
            if getattr(frame.statements.get(x), "type", "") == "finding" and x not in held
        ]
        drawn = list(dict.fromkeys(drawn))
        slot.statements += drawn
        held |= set(drawn)
    # One objection to the claim the answer argues is raised and answered there, after the
    # claim's evidence (The Craft of Research, 13.4: an acknowledgment stands where the claim it
    # doubts is argued). Apart it is a paragraph of an objection and its answer, two sentences
    # that develop no point of their own. Only while the answer's paragraph stays one a reader
    # can hold: each statement a sentence, each objection one more for its answer.
    if answer is not None and answer in out.slots:
        for doubt in [s for s in out.slots if s.name.startswith("acknowledgment ")]:
            raised = [x for x in doubt.statements if x.startswith("ACK-")]
            targets = {x.removeprefix("ACK-").split(".")[0] for x in raised}
            fits = (
                len(answer.statements) + len(doubt.statements) + len(raised)
                <= frame.limits.paragraph_sentences[1]
            )
            if len(raised) == 1 and targets <= set(answer.statements) and fits:
                answer.statements += [x for x in doubt.statements if x not in answer.statements]
                answer.moves = [*answer.moves, *(m for m in doubt.moves if m not in answer.moves)]
                answer.together = True
                out.slots.remove(doubt)


def explain(out: Skeleton, reasons: list, frame: Frame) -> None:
    """Each possible reason for a finding, worded by code from the record, goes after the
    finding it explains, in the paragraph that reads it, else the one whose conclusion is drawn
    from it, else the answer: the Discussion says why the result may have come out so, rather
    than saying the result again (TRIPOD, item 25, interpretation)."""
    for r in reasons:
        finding = (r.links_from or [None])[0]
        home = next((s for s in out.slots if finding in s.statements), None) or next(
            (
                s
                for s in out.slots
                if any(
                    finding in (getattr(frame.statements.get(x), "links_from", None) or [])
                    for x in s.statements
                )
            ),
            None,
        )
        home = home or next((s for s in out.slots if s.name == "answer"), None)
        if home is None or r.statement_id in home.statements:
            continue
        at = home.statements.index(finding) + 1 if finding in home.statements else None
        if at is None:
            home.statements.append(r.statement_id)
        else:
            home.statements.insert(at, r.statement_id)
        home.together = True
        # What the record holds on the model the reason is about, computed on its runs alone (a
        # share of the cases it flags), is another reading of the same result: it is read beside
        # the reason, in the same paragraph, not paragraphs later as a caution apart.
        after = home.statements.index(r.statement_id) + 1
        for x in bearing_on(r.statement_id, frame):
            held = next((s for s in out.slots if x in s.statements), None)
            if held is None or held is home:
                continue
            held.statements.remove(x)
            home.statements.insert(after, x)
            after += 1
            if not held.statements:
                out.slots.remove(held)


def bearing_on(reason_id: str, frame: Frame) -> list[str]:
    """The statements on an analysis added after the lock to look into the cases of the model a
    possible reason (``EXP-<comparison>``) is about, computed on that model's runs alone: the
    record says why the analysis was added, and what it found bears on why the model's result
    came out so. A result the plan foresaw (a ceiling, a result by group) is not one."""
    pkg = frame.evidence.pkg
    cid = reason_id.removeprefix("EXP-")
    comparison = next((c for c in pkg.results.comparisons if c.comparison_id == cid), None)
    if comparison is None:
        return []
    job = {j.job_id: j.treatment_id for j in pkg.design.jobs}
    of_run = {r.run_id: job.get(r.job_id) for r in pkg.execution.runs}
    added = {a.analysis_id for a in pkg.results.added_analyses}
    own = {
        d.descriptive_id
        for d in pkg.results.descriptives
        if d.analysis_id in added
        and d.run_ids
        and {of_run.get(r) for r in d.run_ids} == {comparison.target_treatment_id}
    }
    return [
        k
        for k, st in frame.statements.items()
        if not st.hypothesis_id
        and st.type in ("limitation", "note")
        and {key.split(".", 1)[0].split("|", 1)[0] for key in st.keys} & own
    ]


#: How many objections one paragraph of the Discussion raises and answers, at most.
DOUBTS_A_PARAGRAPH = 3


def _gather(out: Skeleton, slots: list[Slot], name: str) -> None:
    """Two or more slots as one paragraph, where the first of them stood."""
    if len(slots) < 2:
        return
    at = out.slots.index(slots[0])
    joined = Slot(name, slots[0].moves, [x for s in slots for x in s.statements], together=True)
    out.slots = [s for s in out.slots if s not in slots]
    out.slots.insert(at, joined)


def skeleton(plan: OutlineSection, frame: Frame) -> Skeleton:
    """The skeleton of one section: the profile's slot templates, filled with the statements the
    outline gave the section. A template with nothing to take is left out."""
    spec = frame.profile.section(plan.section_id)
    out = Skeleton(plan.section_id, single=bool(spec and spec.single_paragraph))
    if spec is None:
        return out
    mine = [frame.statements[x] for x in plan.statements if x in frame.statements]
    message = frame.story.message if frame.story else None
    known = bool(frame.story and frame.story.known)
    order = [j.hypothesis_id for j in frame.evidence.judgements]
    shared = shared_ids(frame.evidence.pkg)
    bounds = use_bounds(frame.statements)
    led: dict[str, Slot] = {}
    for t in spec.slots:
        if known and t.unless_known:
            continue
        # The main point goes to the slot that takes it, never to one for the other claims.
        told = [
            s
            for s in mine
            if (
                ("main_point" in t.takes and s.statement_id == message)
                or ("intended_use" in t.takes and s.statement_id in bounds)
                or (s.type in t.takes and ("main_point" in t.takes or s.statement_id != message))
            )
            and (t.analysed is None or bool(s.analysis_ids) == t.analysed)
            and (t.exploratory is None or (s.status == "exploratory") == t.exploratory)
        ]
        if t.each == "hypothesis":
            # The hypotheses that test one shared hypothesis in several studies are one paragraph.
            held: dict[str, list] = {}
            for s in sorted(
                (s for s in told if s.hypothesis_id),
                key=lambda s: order.index(s.hypothesis_id) if s.hypothesis_id in order else 999,
            ):
                held.setdefault(shared.get(s.hypothesis_id, s.hypothesis_id), []).append(s)
            for h, of_it in held.items():
                ids = [s.statement_id for s in of_it]
                out.slots.append(Slot(f"{t.name} {h}", t.moves, ids, t.together, t.first))
        elif t.each == "statement":
            out.slots += [
                Slot(f"{t.name} {s.statement_id}", t.moves, [s.statement_id], t.together, t.first)
                for s in told
            ]
        elif told:
            ids = [s.statement_id for s in told]
            out.slots.append(Slot(t.name, t.moves, ids, t.together, t.first))
        # A warrant opens the paragraph of the claim it licenses, or of the main point's first
        # reason, where a slot can open on it; elsewhere the answer states it.
        if t.opens_with:
            made = [x for x in out.slots if x.name.split(" ", 1)[0] == t.name]
            for w in [s for s in mine if s.type in t.opens_with and s.statement_id not in led]:
                claim = w.links_from[0] if w.links_from else None
                home = next((x for x in made if claim in x.statements), None)
                if home is None and claim == message and t.each == "hypothesis":
                    home = made[0] if made else None
                if home is not None and home.opens is None:
                    home.opens, home.closes = w.statement_id, claim
                    home.statements.insert(0, w.statement_id)
                    led[w.statement_id] = home
    if plan.section_id == "limitations":
        out.slots += limitation_slots(mine, frame, spec.moves)
    for slot in out.slots:
        slot.statements = [x for x in slot.statements if led.get(x, slot) is slot]
    out.slots = [x for x in out.slots if x.statements]
    if plan.section_id == "introduction" and any(
        s.statement_id == REASONS_BACKGROUND for s in mine
    ):
        reasons_with_hypotheses(out, frame)
    if plan.section_id == "results":
        with_its_checks(out, frame)
        planned_again(out, frame)
    if plan.section_id == "discussion":
        gather_discussion(out, frame, message)
        explain(out, [s for s in mine if s.statement_id.startswith(EXPLAIN[:4])], frame)
    text = frame.placeholder(plan.section_id)
    if text and PLACEHOLDER_MOVE[plan.section_id] in spec.moves:
        # Without literature, the Introduction's niche opens on the research question and leaves
        # what prior studies report to the authors; the response then states the objective. So
        # the question is asked before the objective, and before what answers it.
        asked = (
            [s.statement_id for s in mine if s.type == "question"]
            if plan.section_id == "introduction"
            else []
        )
        for slot in out.slots:
            slot.statements = [x for x in slot.statements if x not in asked]
        out.slots = [s for s in out.slots if s.statements]
        after = [
            i
            for i, s in enumerate(out.slots)
            if s.name.split(" ", 1)[0] in PLACEHOLDER_AFTER[plan.section_id]
        ]
        at = after[-1] + 1 if after else 0
        out.slots.insert(
            at,
            Slot(
                "prior studies",
                [PLACEHOLDER_MOVE[plan.section_id]],
                [*asked, HOLDS],
                together=True,
                placeholder=text,
                # The Discussion ends on what was learned, never on a limit (Schimel, 9.2.3):
                # the comparison that closes it ends on what the authors write, with no
                # qualification after it.
                last=plan.section_id == "discussion" and at == len(out.slots),
            ),
        )
    elif frame.cards and plan.section_id == "discussion" and "comparison" in spec.moves:
        # With the literature cards, the Discussion compares the findings with the prior
        # studies whose own words the paper may cite, after the reasons and before the limits.
        after = [
            i
            for i, s in enumerate(out.slots)
            if s.name.split(" ", 1)[0] in PLACEHOLDER_AFTER["discussion"]
        ]
        at = after[-1] + 1 if after else 0
        keys = [s.key for s in frame.sources if s.card_id]
        if frame.synthesis is not None and frame.synthesis.comparisons:
            # The comparisons the synthesis plan holds that the Discussion discusses; a card it
            # left out is not compared.
            planned = {frame.card_keys.get(c.card_id) for c in discussed(frame.synthesis)}
            keys = [k for k in keys if k in planned]
        hypotheses = (
            {c.hypothesis_id for c in frame.synthesis.comparisons} if frame.synthesis else set()
        )
        compared: dict[str, list[str]] = {}
        for c in discussed(frame.synthesis) if frame.synthesis else []:
            key = frame.card_keys.get(c.card_id)
            if key in keys:
                compared.setdefault(c.hypothesis_id, [])
                if key not in compared[c.hypothesis_id]:
                    compared[c.hypothesis_id].append(key)
        # The comparisons the argument locked are what the paragraph sets beside the findings,
        # each citing its prior study.
        locked = [s.statement_id for s in mine if s.type == "comparison"]
        keys += [k for s in mine if s.type == "comparison" for k in s.sources if k not in keys]
        if not keys:
            # No prior study the paper may cite is compared here: the slot is the authors' own
            # to complete, a stated limit, not a paragraph no writer can fill.
            out.slots.insert(
                at,
                Slot(
                    "prior studies",
                    ["comparison"],
                    [HOLDS],
                    together=True,
                    placeholder=frame.placeholder(plan.section_id, uncited=True),
                    last=at == len(out.slots),
                ),
            )
        else:
            prior = Slot(
                "prior studies",
                ["comparison"],
                [CITES, *locked],
                together=True,
                cites=keys,
                recalls=recalled(claims_of(hypotheses, mine, message), mine, message),
                compared=compared,
            )
            out.slots.insert(at, prior)
            # What a comparison grants (the source's population or setting is not this study's) is
            # what its differences bound: said in the comparison, once, not as a paragraph apart.
            for doubt in [s for s in out.slots if s.name.startswith(ACKNOWLEDGMENT)]:
                targets = {
                    x.removeprefix("ACK-").split(".")[0]
                    for x in doubt.statements
                    if x.startswith("ACK-")
                }
                if (
                    targets
                    and targets <= set(locked)
                    and len(doubt.statements)
                    == len([x for x in doubt.statements if x.startswith("ACK-")])
                ):
                    prior.statements += [x for x in doubt.statements if x not in prior.statements]
                    out.slots.remove(doubt)
    elif frame.cards and plan.section_id == "introduction" and "niche" in spec.moves:
        # With the literature cards, the Introduction says what the prior studies whose own
        # words the paper may cite report, after the context and before the gap: the studies
        # the gap is open among, the common ground it unsettles.
        keys = reviewed_keys(frame)
        if keys:
            after = [
                i
                for i, s in enumerate(out.slots)
                if s.name.split(" ", 1)[0] in PLACEHOLDER_AFTER["introduction"]
            ]
            at = after[-1] + 1 if after else 0
            # What the studies show together is the locked background that cites several of
            # them: the paragraph's sentence on them all says it, wherever the outline put it.
            together = [
                k
                for k, st in frame.statements.items()
                if st.type == "background" and len(set(st.sources) & set(keys)) > 1
            ]
            emptied = []
            for slot in out.slots:
                if set(slot.statements) & set(together):
                    slot.statements = [x for x in slot.statements if x not in together]
                    if not slot.statements:
                        emptied.append(slot)
            out.slots = [s for s in out.slots if s not in emptied]
            out.slots.insert(
                at,
                Slot("literature", ["niche"], [CITES, *together], together=True, cites=keys),
            )
    if plan.section_id == "introduction":
        # The gap and the response to it may share one paragraph: the problem and its answer.
        for slot in out.slots:
            if slot.name in ("condition", "response"):
                slot.joins = "problem"
    settle_lengths(out, frame)
    return out


def material(slot: Slot, frame: Frame, section_id: str) -> int:
    """The fewest sentences the record gives a slot's paragraph, each saying what no other
    sentence of it says: a statement, a value, a check, an objection and its answer, the claim a
    limit closes on (in the section's last paragraph; every other ends on what its own threat
    bounds, a sentence all the same). A count of what there is to say, never of words."""
    held = [frame.statements[x] for x in slot.statements if x in frame.statements]
    kinds = [st.type for st in held]
    if slot.cites or slot.opens or slot.placeholder:
        return 3  # a comparison or prior studies, a warrant-first paragraph, the authors'
    if section_id == "limitations":
        limits = [st for st in held if st.type == "limitation"]
        checked = any(o.startswith("check-") for st in limits for o in st.obligations)
        # The hypotheses the study put off are one limit, said once, together: why each was put
        # off is said in Methods, so they give the paragraph one sentence, however many they are.
        return (
            (1 if limits else 0)
            + (1 if checked else 0)
            + kinds.count("acknowledgment")
            + 1  # what of the claim still stands, or what this threat bounds
        )
    if section_id == "introduction":
        consequence = bool(frame.story and frame.story.consequence)
        gaps = kinds.count("gap")
        # The response: the question and objective, the hypotheses, the point.
        response = 3 if {"question", "objective", "hypothesis"} & set(kinds) else 0
        return kinds.count("background") + gaps + (1 if gaps and consequence else 0) + response
    if section_id == "results" and slot.name.startswith("hypothesis "):
        findings = kinds.count("finding")
        described = {d.descriptive_id for d in frame.evidence.pkg.results.descriptives}
        # The means it is taken between, its components, what it means in cases: a sentence each.
        develops = {
            "cases" if k.endswith(".cases") else "means" if k in described else "components"
            for k in slot.values
        }
        return (
            2 * findings  # the finding, then its estimate, interval and verdict
            + kinds.count("note")
            + len(develops)
        )
    if section_id == "discussion":
        doubts = kinds.count("acknowledgment")
        analyses = {a for st in held if st.type == "finding" for a in st.analysis_ids}
        # A claim's findings may be said with their robustness checks; the answer may open on
        # the question it answers; an implication rests on the claim it is drawn from.
        checks = [
            x
            for x, st in frame.statements.items()
            if st.type == "note"
            and x.startswith("R-")
            and set(st.analysis_ids) & analyses
            # one note on the rechecks of several analyses gives one paragraph a sentence, and
            # which one is the plan's: no paragraph is asked to have it
            and len(st.analysis_ids) == 1
        ]
        # A possible reason develops the answer: with one, the question is not said again in a
        # sentence of its own (the reader of the stored run cut that sentence as talk about the
        # study three times, and the paragraph was left one sentence short of its plan).
        explained = any(x.startswith(EXPLAIN[:4]) for x in slot.statements)
        asked = (
            slot.name == "answer"
            and not explained
            and any(st.type == "question" for st in frame.statements.values())
        )
        drawn = [
            c
            for st in held
            if st.type == "implication"
            for c in st.links_from
            if c not in slot.statements
        ]
        return (
            len(held)
            + doubts
            + (1 if slot.unsettled else 0)
            + len(checks)
            + (1 if asked else 0)
            + (1 if drawn else 0)
        )
    return max(len(held), 3)


#: The slots of a section that may take a short neighbour, by the slot's name: the context
#: joins what prior studies report (the common ground the gap unsettles, 16.2), a gap the
#: response (the problem and its answer, 16.4), and in the Limitations a limit the threat next
#: to it that bounds the same claim.
JOINS_WITH = {"context": ("literature",), "condition": ("response",)}


def settle_lengths(out: Skeleton, frame: Frame) -> None:
    """Each slot the record gives too little for a body paragraph is planned as one paragraph
    with the slot next to it that may take it; one that none can take is marked with what the
    record gives, so its paragraph is planned with that and the shortfall is recorded."""
    least = 3
    section = out.section_id
    joined: list[Slot] = []  # the Limitations paragraphs that hold two threats
    changed = True
    while changed:
        changed = False
        for i, slot in enumerate(out.slots):
            if material(slot, frame, section) >= least:
                continue
            if section == "limitations":
                # Two threats that bound one claim share a paragraph whose topic sentence
                # states both; a paragraph that holds two already takes no third: each threat
                # keeps a paragraph of its own, and a short one says so.
                if any(slot is j for j in joined):
                    continue
                near = [o for o in (out.slots[i - 1] if i else None,) if o is not None]
                near += out.slots[i + 1 : i + 2]
                host = next(
                    (o for o in near if o.joins == slot.joins and not any(o is j for j in joined)),
                    None,
                )
            else:
                names = JOINS_WITH.get(slot.name, ())
                host = next(
                    (o for o in out.slots[i - 1 : i] + out.slots[i + 1 : i + 2] if o.name in names),
                    None,
                )
            if host is None:
                continue
            first, second = (host, slot) if out.slots.index(host) < i else (slot, host)
            first.statements = [
                *first.statements,
                *(x for x in second.statements if x not in first.statements),
            ]
            first.moves = list(dict.fromkeys([*first.moves, *second.moves]))
            first.cites = list(dict.fromkeys([*first.cites, *second.cites]))
            first.recalls = list(dict.fromkeys([*first.recalls, *second.recalls]))
            first.values = list(dict.fromkeys([*first.values, *second.values]))
            first.together = True
            first.first = first.first or second.first
            out.slots.remove(second)
            if section == "limitations":
                joined.append(first)
            changed = True
            break
    for slot in out.slots:
        n = material(slot, frame, section)
        slot.short = n if n < least else None


def with_its_checks(out: Skeleton, frame: Frame) -> None:
    """Each hypothesis's paragraph of the Results carries the robustness check of its own
    analysis and the values that develop its finding: the two means its difference is taken
    between, its components (the gain below and above a median) and what its difference means in
    cases. A check in a paragraph of its own, apart from the result it checks, leaves both
    paragraphs two sentences long.

    One note on the rechecks of several hypotheses' analyses is no hypothesis's own: it opens
    the paragraph of the planned analyses that follows, or closes the last of those hypotheses'
    paragraphs when nothing planned follows."""
    pkg = frame.evidence.pkg
    by_analysis: dict[str, Slot] = {}
    for slot in out.slots:
        if not slot.name.startswith("hypothesis "):
            continue
        for x in slot.statements:
            st = frame.statements.get(x)
            for a in getattr(st, "analysis_ids", None) or []:
                by_analysis.setdefault(a, slot)
    for slot in [s for s in out.slots if s.name == "robustness"]:
        moved, shared = [], []
        for x in slot.statements:
            st = frame.statements.get(x)
            homes = [
                by_analysis[a] for a in getattr(st, "analysis_ids", None) or [] if a in by_analysis
            ]
            if not homes:
                continue
            if any(h is not homes[0] for h in homes):
                shared.append((x, max(homes, key=out.slots.index)))
                continue
            homes[0].statements.append(x)
            homes[0].moves = list(dict.fromkeys([*homes[0].moves, *slot.moves]))
            moved.append(x)
        together = [x for x, _ in shared]
        rest = [x for x in slot.statements if x not in moved and x not in together]
        if rest:
            slot.statements = [*together, *rest]
            continue
        for x, last in shared:
            last.statements.append(x)
            last.moves = list(dict.fromkeys([*last.moves, *slot.moves]))
        slot.statements = []
    out.slots = [s for s in out.slots if s.statements]
    said: set[str] = set()
    for a, slot in by_analysis.items():
        components = [
            c.comparison_id
            for c in pkg.results.comparisons
            if c.analysis_id == a and c.role == "component" and c.comparison_id in frame.ledger
        ]
        primary = [c for c in pkg.results.comparisons if c.analysis_id == a and c.role == "primary"]
        cases = [
            f"{c.comparison_id}.cases"
            for c in primary
            if f"{c.comparison_id}.cases" in frame.ledger
        ]
        # Each mean is said once, where the first hypothesis that compares it is reported.
        means = [k for c in primary for k in means_compared(pkg, c) if k in frame.ledger]
        means = [k for k in means if k not in said]
        said |= set(means)
        slot.values = list(dict.fromkeys([*slot.values, *means, *components, *cases]))


def reasons_with_hypotheses(out: Skeleton, frame: Frame) -> None:
    """Why the study expected what its hypotheses state is said with them, before the first: in
    the paragraph of the setting it would argue for hypotheses no reader has met."""
    response = next(
        (
            s
            for s in out.slots
            if any(
                (st := frame.statements.get(x)) is not None and st.type == "hypothesis"
                for x in s.statements
            )
        ),
        None,
    )
    if response is None:
        return
    # out of the setting's paragraph, which a reader who knows the problem is not even given
    for slot in out.slots:
        slot.statements = [x for x in slot.statements if x != REASONS_BACKGROUND]
    out.slots = [s for s in out.slots if s.statements]
    at = next(
        n
        for n, x in enumerate(response.statements)
        if (st := frame.statements.get(x)) is not None and st.type == "hypothesis"
    )
    response.statements.insert(at, REASONS_BACKGROUND)


#: The slot of the exploratory analyses that estimate a planned comparison again.
AGAIN = "exploratory planned comparisons"


def planned_again(out: Skeleton, frame: Frame) -> None:
    """The exploratory analyses that estimate a planned comparison again (another run, another
    interval, another set of units) are one paragraph, apart from those that ask a question of
    their own: the first bear on whether the planned results hold, the others on something
    else, and one paragraph listing both has no point. An analysis estimates a planned
    comparison again when the record gives it the ``comparison`` of a confirmatory analysis;
    they stand in the order of the planned analyses."""
    pkg = frame.evidence.pkg
    planned = [a for a in pkg.analyses() if a.analysis_class == "confirmatory"]
    order = {a.comparison.strip().lower(): n for n, a in enumerate(planned)}
    compared = {a.analysis_id: a.comparison.strip().lower() for a in pkg.analyses()}

    def again(sid: str) -> int | None:
        st = frame.statements.get(sid)
        found = [
            order[compared[a]]
            for a in getattr(st, "analysis_ids", None) or []
            if compared.get(a) in order
        ]
        return min(found) if found else None

    for i, slot in enumerate(out.slots):
        if slot.name != "exploratory":
            continue
        ranked = {x: n for x in slot.statements if (n := again(x)) is not None}
        rest = [x for x in slot.statements if x not in ranked]
        # One of either kind develops no paragraph of its own: the slot stays whole.
        if len(ranked) < 2 or len(rest) < 2:
            return
        slot.statements = rest
        first = sorted(ranked, key=lambda x: ranked[x])
        out.slots.insert(i, Slot(AGAIN, list(slot.moves), first, together=True))
        return


def values_problems(paragraphs: list[tuple[str, set[str], set[str]]], sk: Skeleton) -> list[str]:
    """The values a slot carries besides its statements are planned in its paragraph: each
    component, and the difference in cases, in a sentence of evidence after the finding.
    ``paragraphs``: each paragraph's id, the statements it carries and the keys it plans."""
    out = []
    for slot in sk.slots:
        if not slot.values:
            continue
        home = next((p for p in paragraphs if set(slot.statements) & p[1]), None)
        if home is None:
            continue
        planned = {re.sub(r"\.(?:ci|lo|hi)$", "", k) for k in home[2]}
        missing = [k for k in slot.values if k not in planned]
        if missing:
            out.append(
                f"slot {slot.name}: paragraph {home[0]} does not plan {missing}; plan each in a "
                "sentence of evidence after the finding (a component, what the difference means "
                "in cases): they develop the finding from the record"
            )
    return out


def holds_placeholder(roles: list[str] | None, texts: list[str]) -> bool:
    """The paragraph holds the authors' placeholder: planned with its role, or written."""
    return "placeholder" in (roles or []) or any(
        "[[To be completed by the authors:" in t for t in texts
    )


def slots_of(c: SectionContracts, sk: Skeleton) -> dict[str, str]:
    """The skeleton slot each planned paragraph fills: the first paragraph that carries one of
    the slot's statements (or its placeholder). A paragraph added between slots fills none."""
    out: dict[str, str] = {}
    for slot in sk.slots:
        for p in c.paragraphs:
            told = (
                set(p.statements)
                | ({HOLDS} if holds_placeholder([x.role for x in p.sentences], []) else set())
                | ({CITES} if compares(sk, [k for x in p.sentences for k in x.cites]) else set())
            )
            if set(slot.statements) & told and p.paragraph_id not in out:
                out[p.paragraph_id] = slot.name
                break
    return out


def recalled(claims: list[str], mine, message: str | None) -> list[str]:
    """What the comparison's topic sentence recalls: the claims it compares, the main point by
    the findings it is drawn from, named in words, since the paper says the main point itself
    only where its story places it (the end of the Introduction, the opening of the Discussion,
    the end of the Conclusion)."""
    others = [c for c in claims if c != message]
    if message not in claims:
        return claims
    drawn = next((s.links_from for s in mine if s.statement_id == message), [])
    findings = [s.statement_id for s in mine if s.type == "finding" and s.statement_id in drawn]
    return [*findings, *others] or claims


def claims_of(hypotheses: set[str], mine, message: str | None) -> list[str]:
    """The section's claims that answer these hypotheses: the conclusions drawn from their
    findings, the main point first. Without hypotheses, every conclusion the section carries."""
    findings = {
        s.statement_id
        for s in mine
        if s.type == "finding" and (not hypotheses or set(s.links_from) & hypotheses)
    }
    claims = [
        s.statement_id
        for s in mine
        if s.type == "conclusion" and (not hypotheses or set(s.links_from) & findings)
    ]
    return sorted(claims, key=lambda x: x != message)


def comparison_point_problems(
    paragraphs: list[tuple[str, list[tuple[list[str], list[str]]]]], sk: Skeleton
) -> list[str]:
    """The comparison with prior studies has a point: its topic sentence recalls the claim of
    this study the comparisons bear on, so each says how a prior study agrees or differs with
    it rather than only what the study did (The Craft of Research, 6.3; 11.2, a paragraph whose
    point is nowhere). ``paragraphs``: each paragraph's id and, for each sentence, the
    statements it carries and the sources it cites."""
    out = []
    for slot in sk.slots:
        if not (slot.cites and slot.recalls and "comparison" in slot.moves):
            continue
        for pid, sentences in paragraphs:
            if not any(set(cites) & set(slot.cites) for _, cites in sentences):
                continue
            if not sentences or not set(sentences[0][0]) & set(slot.recalls):
                out.append(
                    f"slot {slot.name}: paragraph {pid} compares prior studies with no claim of "
                    f"this study; open it on the claim they bear on, carrying one of "
                    f"{slot.recalls} in its topic sentence, in a few words without its values"
                )
            break
    return out


def compares(sk: Skeleton, cited: list[str]) -> bool:
    """The paragraph cites a literature card's paper a comparison slot of the skeleton names."""
    return any(set(cited) & set(slot.cites) for slot in sk.slots if slot.cites)


def skeleton_problems(c: SectionContracts, sk: Skeleton) -> list[str]:
    """Where the planned paragraphs leave the skeleton: a slot missing, split or merged with
    another, out of order, or with a move it does not make."""
    return (
        _problems(
            [
                (
                    p.paragraph_id,
                    {x for plan in p.sentences for x in plan.statements}
                    | ({HOLDS} if holds_placeholder([x.role for x in p.sentences], []) else set())
                    | (
                        {CITES}
                        if compares(sk, [k for x in p.sentences for k in x.cites])
                        else set()
                    ),
                    set(p.moves),
                )
                for p in c.paragraphs
            ],
            sk,
        )
        + warrant_order_problems(
            [(p.paragraph_id, [x.statements for x in p.sentences]) for p in c.paragraphs], sk
        )
        + answer_problems(
            [(p.paragraph_id, [x.statements for x in p.sentences]) for p in c.paragraphs], sk
        )
        + comparison_point_problems(
            [
                (p.paragraph_id, [(x.statements, x.cites) for x in p.sentences])
                for p in c.paragraphs
            ],
            sk,
        )
        + discussion_problems(
            [
                (p.paragraph_id, [(x.role, x.statements, x.cites) for x in p.sentences])
                for p in c.paragraphs
            ],
            sk,
        )
        + values_problems(
            [
                (
                    p.paragraph_id,
                    {x for plan in p.sentences for x in plan.statements},
                    {k for plan in p.sentences for k in plan.keys},
                )
                for p in c.paragraphs
            ],
            sk,
        )
    )


def compared_problems(said: set[str], sk: Skeleton) -> list[str]:
    """Each hypothesis the synthesis sets beside prior studies is compared with one of them in a
    sentence of its own: a comparison planned, or written, for one claim does not stand for
    another's. ``said``: the sources the comparison sentences cite."""
    return [
        f"slot {slot.name}: the synthesis compares {h} with {keys}, but no comparison sentence "
        "cites them; give each hypothesis the synthesis compares a comparison sentence citing "
        "one of its studies, beside that hypothesis's own claim"
        for slot in sk.slots
        for h, keys in slot.compared.items()
        if not said & set(keys)
    ]


def discussion_problems(
    paragraphs: list[tuple[str, list[tuple[str, list[str], list[str]]]]], sk: Skeleton
) -> list[str]:
    """The Discussion compares each hypothesis the synthesis set beside prior studies with them,
    and interprets each hypothesis the study could not settle rather than restating its verdict:
    a result that settles nothing is still read for which way it went and why it is open.
    ``paragraphs``: each paragraph's id and, for each sentence, its role, the statements it
    carries and the sources it cites."""
    out = compared_problems(
        {
            k
            for _, sentences in paragraphs
            for role, _, cites in sentences
            if role == "comparison"
            for k in cites
        },
        sk,
    )
    for slot in sk.slots:
        for h, own in slot.unsettled.items():
            home = next((s for _, s in paragraphs if any(set(x) & set(own) for _, x, _ in s)), None)
            if home is None:
                continue
            opened = set(home[0][1]) if home else set()
            fresh = [x for x in own if x not in opened]
            after = [x for role, x, _ in home[1:] if role in INTERPRETS and set(x) & set(fresh)]
            framed = [x for x in slot.framings if x.removeprefix("ACK-").split(".")[0] in own]
            if fresh and not after and not framed:
                out.append(
                    f"slot {slot.name}: {h} was not settled; after the topic sentence, plan a "
                    f"sentence (role qualification) carrying {fresh}, which the "
                    "topic sentence does not carry, that says what the result means: which way "
                    "the estimate went and why that does not settle it (how wide its interval "
                    "is), in words, without printing the values"
                )
            for x in framed:
                out += framing_problems(slot.name, home, x)
    return out


def framing_problems(name: str, sentences: list[tuple[str, list[str], list[str]]], ack: str):
    """The reading of a result the study could not settle answers the objection that no clear
    difference means no effect: the objection first, in a sentence of its own, then code's
    answer, the one sentence after it that carries both the objection and the result, and reads
    that result; no other sentence of the paragraph reads it again. ``sentences``: each
    sentence's role, statements and citations."""
    target = ack.removeprefix("ACK-").split(".")[0]
    carrying = [n for n, (_, x, _) in enumerate(sentences) if ack in x]
    both = [n for n in carrying if target in sentences[n][1]]
    rest = [
        n
        for n, (role, x, _) in enumerate(sentences)
        if target in x and n not in both and role != "topic"
    ]
    if len(both) == 1 and carrying and carrying[0] < both[0] and not rest:
        return []
    return [
        f"slot {name}: {ack} is answered by code's reading of {target}: plan the objection in a "
        f"sentence carrying {ack} alone, then one sentence after it (role qualification) "
        f"carrying both {ack} and {target}, which code writes (which way the estimate went and "
        f"how far its interval reaches); no other sentence of the paragraph carries {target}"
    ]


#: The roles of a sentence that interprets a result after the paragraph has stated it.
INTERPRETS = ("evidence", "qualification", "summary")


#: The slot of a reader's objection, which the paper raises and answers.
ACKNOWLEDGMENT = "acknowledgment "


def answer_problems(paragraphs: list[tuple[str, list[list[str]]]], sk: Skeleton) -> list[str]:
    """An objection the paper raises is answered in the same paragraph (The Craft of Research,
    10.4): the objection and the paper's answer are two sentences that carry it, never the
    objection alone. In the Limitations an objection the paper grants is a limit, said once as
    what the claim grants. ``paragraphs``: each paragraph's id and the statements of its
    sentences."""
    out = []
    if sk.section_id == "limitations":
        return out
    for slot in sk.slots:
        # An objection answered where the result it doubts is read keeps that slot's name.
        doubts = [
            x
            for x in slot.statements
            if slot.name.startswith(ACKNOWLEDGMENT) or x.startswith("ACK-")
        ]
        for x in doubts:
            for pid, told in paragraphs:
                n = sum(x in t for t in told)
                if n == 1:
                    out.append(
                        f"slot {slot.name}: paragraph {pid} raises the objection without the "
                        "paper's answer; give the answer a sentence of its own that carries "
                        f"{x} too"
                    )
    return out


def warrant_order_problems(
    paragraphs: list[tuple[str, list[list[str]]]], sk: Skeleton
) -> list[str]:
    """A paragraph that opens on a warrant states it before the reason it connects, and closes
    on the claim it licenses (The Craft of Research, 12.1.4). ``paragraphs``: each paragraph's
    id and the statements of its sentences, in order."""
    out = []
    for slot in sk.slots:
        p = next((p for p in paragraphs if slot.opens and slot.opens in sum(p[1], [])), None)
        if p is None:
            continue
        carrying = [x for x in p[1] if x]
        if slot.opens not in carrying[0]:
            out.append(
                f"slot {slot.name}: open paragraph {p[0]} with the warrant {slot.opens}, before "
                "the reason it connects to the claim"
            )
        if slot.closes and slot.closes not in carrying[-1]:
            out.append(
                f"slot {slot.name}: close paragraph {p[0]} with the claim {slot.closes} that the "
                "warrant licenses"
            )
    return out


def written_skeleton_problems(section: WrittenSection, sk: Skeleton) -> list[str]:
    """The same for a written section, whose paragraphs carry no moves: what revision or the
    verifier moved, merged or cut since the plan."""
    return (
        _problems(
            [
                (
                    p.paragraph_id,
                    {x for s in p.sentences for x in s.statements}
                    | ({HOLDS} if holds_placeholder(None, [s.text for s in p.sentences]) else set())
                    | (
                        {CITES}
                        if compares(sk, [k for s in p.sentences for k in cite_keys(s.text)])
                        else set()
                    ),
                    None,
                )
                for p in section.paragraphs
            ],
            sk,
        )
        + warrant_order_problems(
            [(p.paragraph_id, [s.statements for s in p.sentences]) for p in section.paragraphs], sk
        )
        + answer_problems(
            [(p.paragraph_id, [s.statements for s in p.sentences]) for p in section.paragraphs], sk
        )
        + comparison_point_problems(
            [
                (p.paragraph_id, [(s.statements, cite_keys(s.text)) for s in p.sentences])
                for p in section.paragraphs
            ],
            sk,
        )
        + compared_problems(
            {
                k
                for p in section.paragraphs
                for s in p.sentences
                if s.role == "comparison"
                for k in cite_keys(s.text)
            },
            sk,
        )
        + unread_problems(section, sk)
    )


#: Words that say which way an estimate went.
WHICH_WAY = re.compile(
    r"\b(?:larger|smaller|higher|lower|greater|less|more|fewer|positive|negative|direction|"
    r"favou?r(?:s|ed|ing)?|toward|towards|exceed\w*|opposite)\b",
    re.I,
)


def unread_problems(section: WrittenSection, sk: Skeleton) -> list[str]:
    """A hypothesis the study could not settle is read, not only judged: after the sentence that
    states it, a sentence carrying its statements says which way the estimate went and why that
    does not settle it (how wide its interval is). "There was no clear difference; the interval
    included zero" says the verdict again and nothing of which way the result went. A section in
    which no sentence carries them any more (the one that did was cut or dropped) has not read it
    at all: the hypothesis is gone from the section, which is the same fault, never a pass."""
    out = []
    for slot in sk.slots:
        for h, own in slot.unsettled.items():
            home = next(
                (
                    p
                    for p in section.paragraphs
                    if any(set(s.statements) & set(own) for s in p.sentences)
                ),
                None,
            )
            if home is None:
                out.append(
                    f"slot {slot.name}: {h} was not settled, and no paragraph carries {own} any "
                    "more; say its result in a sentence carrying them, which way its estimate "
                    "went (which group or model the estimate favoured), then why that does not "
                    "settle it"
                )
                continue
            # Every sentence after the opening that carries the hypothesis's statements: none of
            # them saying which way the estimate went, or none at all, leaves it unread.
            after = [s for s in home.sentences[1:] if set(s.statements) & set(own)]
            if not any(WHICH_WAY.search(TOKEN.sub(" ", s.text)) for s in after):
                out.append(
                    f"slot {slot.name}: {h} was not settled, and paragraph {home.paragraph_id} "
                    "does not say which way its estimate went; say it in words (which group or "
                    "model the estimate favoured), then why that does not settle it"
                )
    return out


def _problems(paragraphs: list[tuple[str, set[str], set[str] | None]], sk: Skeleton) -> list[str]:
    out: list[str] = []
    if sk.single and len(paragraphs) != 1:
        out.append(f"the {sk.section_id} is one paragraph; plan {len(paragraphs)} as one")
    carried = [told for _, told, _ in paragraphs]
    ids = [pid for pid, _, _ in paragraphs]
    together = [s for s in sk.slots if s.together]
    # Where each statement is first said: a later paragraph that recalls it ("prior studies
    # establish …") does not move its slot.
    home: dict[str, int] = {}
    for i, told in enumerate(carried):
        for x in told:
            home.setdefault(x, i)
    last, ahead = -1, ""
    before: Slot | None = None  # the slot before this one, and the paragraphs that carry it
    before_at: list[int] = []
    for slot in sk.slots:
        at = sorted({home[x] for x in slot.statements if x in home})
        # Two slots next to each other that may share a paragraph and share it, whole.
        shared = (
            before is not None
            and slot.joins is not None
            and before.joins == slot.joins
            and len(at) == 1
            and before_at == at
        )
        if slot.cites and "comparison" not in slot.moves:
            # What prior studies report is a paragraph of its own: one that cites their papers
            # while it carries another slot's statements (the context's background) is not it.
            owned = {x for o in sk.slots if o is not slot for x in o.statements} - {CITES, HOLDS}
            at = [i for i, told in enumerate(carried) if CITES in told and not told & owned][:1]
            if not at:
                out.append(
                    f"slot {slot.name}: plan one paragraph of its own with the move "
                    f"{slot.moves[0]}, after the context and before the gap, whose sentences "
                    f"have the roles {LITERATURE_SHAPE}, each citing one of the prior studies "
                    f"given ({slot.cites}) for what it reports of it; "
                    + (
                        f"its topic sentence carries {told}, what the studies show together"
                        if (told := [x for x in slot.statements if x not in (CITES, HOLDS)])
                        else "it carries no statement"
                    )
                )
                continue
        if not at and slot.placeholder:
            told = [x for x in slot.statements if x != HOLDS]
            out.append(
                f"slot {slot.name}: plan one paragraph with the move {slot.moves[0]} whose "
                f"sentences have the roles {slot.placeholder_shape}"
                + (f", its topic sentence carrying {told}" if told else "")
                + f"; code prints the placeholder sentence: {slot.placeholder}"
            )
            continue
        if not at:
            out.append(
                f"slot {slot.name}: no paragraph carries {slot.statements}; plan a paragraph "
                f"with the move {slot.moves[0]} for them"
            )
            continue
        if slot.first and at[0] != 0:
            out.append(
                f"slot {slot.name}: the {sk.section_id} opens on it; make the paragraph that "
                f"carries {slot.statements} its first"
            )
        if slot.together:
            whole = [i for i in at if set(slot.statements) <= carried[i]]
            if len(at) > 1 or not whole:
                first = {x: ids[home[x]] for x in slot.statements if x in home}
                out.append(
                    f"slot {slot.name}: {slot.statements} go in one paragraph of their own; "
                    f"they are spread over {[ids[i] for i in at]} (first said in {first}); "
                    "say each first in that paragraph, never in an earlier one, even as a "
                    "qualification"
                )
            for other in together:
                if (
                    other is not slot
                    and not (slot.joins and other.joins == slot.joins)
                    and at[0] in {home.get(x) for x in other.statements}
                ):
                    out.append(
                        f"slot {slot.name}: paragraph {ids[at[0]]} also "
                        f"carries {other.name}; give each its own paragraph"
                    )
                    break
        if at[0] <= last and not shared:
            early = [x for x in slot.statements if x in home and home[x] <= last]
            out.append(
                f"slot {slot.name}: {early} first said in "
                f"{sorted({ids[home[x]] for x in early})}, before slot {ahead}, planned ahead of "
                f"it (up to {ids[last]}); a slot is placed where its statements are first said, "
                f"so say them first in its own paragraph, after {ids[last]}, and in no earlier "
                "paragraph, even as a qualification; keep the skeleton's order"
            )
        if at[-1] > last:
            ahead = slot.name
        last = max(last, at[-1])
        before, before_at = slot, at
        for i in at:
            moves = paragraphs[i][2]
            if moves is not None and not moves & set(slot.moves):
                out.append(
                    f"slot {slot.name}: paragraph {ids[i]} makes the move "
                    f"{slot.moves[0]}; add it to its moves"
                )
    return list(dict.fromkeys(out))
