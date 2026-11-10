"""The paper's skeleton: which paragraphs a section must have, in which order, with which move
and which statements. The journal profile gives the frame as slot templates; code fills them from
the run (one paragraph for each tested hypothesis, the statements the outline gave the section).
The model plans the sentences inside it; it may add a paragraph between two slots, never drop,
merge or reorder the slots themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from logos_writing.journal import BOUNDS_USE
from logos_writing.paper import Frame, OutlineSection, SectionContracts, WrittenSection
from logos_writing.tokens import cite_keys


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
            out["sentences"] = PLACEHOLDER_SHAPE[self.moves[0]]
        if self.cites:
            out["cites"] = self.cites
            out["sentences"] = COMPARISON_SHAPE if "comparison" in self.moves else LITERATURE_SHAPE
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


def limitation_slots(mine: list, frame: Frame, moves: list[str]) -> list[Slot]:
    """The Limitations skeleton: one paragraph for each threat, with all its limits together,
    in the order the threats bear on the main point. Code knows where each limit comes from:
    a violated assumption of the record (one threat, whatever analyses it touches), a flag on
    the results, a deviation, a deferred hypothesis, a condition of the evidence, or the
    standard statements of a model that ranks people."""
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

    def threat(s) -> tuple[int, str, str]:
        """Its rank, the threat it belongs to and the move its paragraph makes."""
        sid = s.statement_id
        if sid in checks:
            c = checks[sid]
            rank = MAIN if c.analysis_id in main else OTHER_CLAIMS
            return rank, f"assumption {c.assumption}", "design"
        if s.hypothesis_id:
            return DEFERRED, "deferred", "deferred"
        if sid == "LIM-time-split" or kinds.get(sid) == "condition":
            return SCOPE, "scope", "scope"
        if sid in flags or kinds.get(sid) in ("missing_item", "failure") or sid == "LIM-ceiling":
            return MAIN, sid, "data"
        if sid == "LIM-groups-checked":
            return MAIN, sid, "design"
        if sid in deviations:
            return DEVIATION, "deviation", "design"
        if s.origin == "library":
            return GROUPS, "groups", "conditions"
        return ELSE, sid, "conditions"

    groups: dict[str, tuple[int, str, list[str]]] = {}
    for s in mine:
        if s.type != "limitation":
            continue
        rank, key, move = threat(s)
        held = groups.setdefault(key, (rank, move, []))
        groups[key] = (min(held[0], rank), move, [*held[2], s.statement_id])
    named = ("scope", "deferred", "deviation", "groups")
    return [
        Slot(
            f"limit {key if key in named else ids[0].removeprefix('LIM-')}",
            [move if move in moves else moves[0]],
            ids,
            together=True,
        )
        for key, (_, move, ids) in sorted(groups.items(), key=lambda kv: kv[1][0])
    ]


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
                or ("intended_use" in t.takes and s.statement_id in BOUNDS_USE)
                or (s.type in t.takes and ("main_point" in t.takes or s.statement_id != message))
            )
            and (t.analysed is None or bool(s.analysis_ids) == t.analysed)
            and (t.exploratory is None or (s.status == "exploratory") == t.exploratory)
        ]
        if t.each == "hypothesis":
            for h in sorted(
                dict.fromkeys(s.hypothesis_id for s in told if s.hypothesis_id),
                key=lambda h: order.index(h) if h in order else len(order),
            ):
                ids = [s.statement_id for s in told if s.hypothesis_id == h]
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
            # The comparisons the synthesis plan holds; a card it left out is not compared.
            planned = {frame.card_keys.get(c.card_id) for c in frame.synthesis.comparisons}
            keys = [k for k in keys if k in planned]
        out.slots.insert(
            at,
            Slot("prior studies", ["comparison"], [CITES], together=True, cites=keys),
        )
    elif frame.cards and plan.section_id == "introduction" and "niche" in spec.moves:
        # With the literature cards, the Introduction says what the prior studies whose own
        # words the paper may cite report, after the context and before the gap.
        keys = [s.key for s in frame.sources if s.card_id]
        if keys:
            after = [
                i
                for i, s in enumerate(out.slots)
                if s.name.split(" ", 1)[0] in PLACEHOLDER_AFTER["introduction"]
            ]
            at = after[-1] + 1 if after else 0
            out.slots.insert(at, Slot("literature", ["niche"], [CITES], together=True, cites=keys))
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
    )


#: The slot of a reader's objection, which the paper raises and answers.
ACKNOWLEDGMENT = "acknowledgment "


def answer_problems(paragraphs: list[tuple[str, list[list[str]]]], sk: Skeleton) -> list[str]:
    """An objection the paper raises is answered in the same paragraph (The Craft of Research,
    10.4): the objection and the paper's answer are two sentences that carry it, never the
    objection alone. ``paragraphs``: each paragraph's id and the statements of its sentences."""
    out = []
    for slot in sk.slots:
        if not slot.name.startswith(ACKNOWLEDGMENT):
            continue
        for x in slot.statements:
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
    )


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
    last = -1
    for slot in sk.slots:
        at = sorted({home[x] for x in slot.statements if x in home})
        if slot.cites and "comparison" not in slot.moves:
            # What prior studies report is a paragraph of its own: one that cites their papers
            # while it carries another slot's statements (the context's background) is not it.
            owned = {x for o in sk.slots if o is not slot for x in o.statements} - {CITES, HOLDS}
            at = [i for i, told in enumerate(carried) if CITES in told and not told & owned][:1]
            if not at:
                out.append(
                    f"slot {slot.name}: plan one paragraph of its own with the move "
                    f"{slot.moves[0]}, after the context and before the gap, whose sentences "
                    f"have the roles {LITERATURE_SHAPE} and cite the prior studies given "
                    f"({slot.cites}); it carries no statement"
                )
                continue
        if not at and slot.placeholder:
            told = [x for x in slot.statements if x != HOLDS]
            out.append(
                f"slot {slot.name}: plan one paragraph with the move {slot.moves[0]} whose "
                f"sentences have the roles {PLACEHOLDER_SHAPE[slot.moves[0]]}"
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
                out.append(
                    f"slot {slot.name}: {slot.statements} go in one paragraph of their own; "
                    f"they are spread over {[ids[i] for i in at]}"
                )
            for other in together:
                if other is not slot and at[0] in {home.get(x) for x in other.statements}:
                    out.append(
                        f"slot {slot.name}: paragraph {ids[at[0]]} also "
                        f"carries {other.name}; give each its own paragraph"
                    )
                    break
        if at[0] <= last:
            out.append(
                f"slot {slot.name}: its paragraph {ids[at[0]]} comes before "
                "the slot planned ahead of it; keep the skeleton's order"
            )
        last = max(last, at[-1])
        for i in at:
            moves = paragraphs[i][2]
            if moves is not None and not moves & set(slot.moves):
                out.append(
                    f"slot {slot.name}: paragraph {ids[i]} makes the move "
                    f"{slot.moves[0]}; add it to its moves"
                )
    return list(dict.fromkeys(out))
