"""A section's paragraphs as code plans them from its skeleton.

The skeleton fixes which statements go to which part of a section, and ``blueprint.material``
counts what the record gives each part to say: a statement, a value, a check, an objection and
its answer, the claim a limit closes on. Here that count is written out: one paragraph for each
slot, one planned sentence for each thing the slot has to say, with the role the slot's pattern
gives it, the values the section may print and the sources the statement rests on.

A sentence plan holds ids only (statements, ledger keys, citations), so nothing here is worded:
what each paragraph is for and what it adds are a model's to say. The plan is held to the rules
every plan is held to, and it is used only when it breaks none of them; a section with a slot
this module has no way to plan, or whose plan breaks a rule, is planned by the model as before.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from logos_writing.blueprint import CITES, HOLDS, Skeleton, Slot, bound_claim
from logos_writing.paper import (
    LIMITS_A_SENTENCE,
    NAMED_ONLY,
    VALUE_KINDS,
    Frame,
    OutlineSection,
    _result,
)
from logos_writing.synthesis import stance_of
from logos_writing.tokens import verdict_word

Sentence = dict[str, Any]


def _exhibit(key: str) -> bool:
    return key.startswith(("fig:", "tab:"))


@dataclass
class Scaffold:
    """The plan of one section, built slot by slot. ``prints``: the values a section that
    discusses the results may print (None: any); ``recalls``: the statements of other sections
    it may say again."""

    frame: Frame
    section: OutlineSection
    skeleton: Skeleton
    obligations: list[str]
    prints: set[str] | None
    recalls: list[str]
    #: The paragraph that prints each result, and the sentence that plans each verdict.
    owner: dict[str, int] = field(default_factory=dict)
    verdicts: set[str] = field(default_factory=set)
    #: The source sentences a sentence of the section has reported.
    reported: set[str] = field(default_factory=set)
    #: The notes on rechecks a sentence of the section has recalled: one that speaks of several
    #: analyses is recalled once, beside the first finding it bears on.
    rechecked: set[str] = field(default_factory=set)
    at: int = 0
    #: Why code has no plan for the section, when it has none.
    why: str = ""

    # -- what a sentence carries ---------------------------------------------------------

    def kind(self, statement: str) -> str:
        return getattr(self.frame.statements.get(statement), "type", "")

    def keys_of(self, statements: list[str]) -> list[str]:
        """The keys a sentence that carries ``statements`` plans: their own and those their
        obligations require, less a result another paragraph of the section prints and a
        verdict planned already. A value the section may not print again is shown by the table
        or figure that holds it."""
        frame = self.frame
        wanted: list[str] = []
        for sid in statements:
            st = frame.statements.get(sid)
            if st is None:
                continue
            wanted += st.keys
            for o in st.obligations:
                ob = frame.obligations.get(o)
                if ob is None or o not in self.obligations:
                    continue
                for group in ob.requires:
                    if {_result(k) for k in group} & frame.code_printed:
                        continue
                    if not set(group) & set(wanted):
                        wanted.append(group[0])
        out: list[str] = []
        held: list[str] = []  # the exhibits that hold what the sentence may not print
        for key in dict.fromkeys(wanted):
            if key not in frame.ledger and key not in frame.labels:
                continue
            if _exhibit(key):
                out.append(key)
                continue
            if key in self.unprinted():
                continue
            if key.endswith(".verdict"):
                if key not in self.verdicts:
                    self.verdicts.add(key)
                    out.append(key)
                continue
            entry = frame.ledger.get(key)
            value = entry is not None and entry.kind in VALUE_KINDS
            if value and self.section.section_id in NAMED_ONLY:
                continue
            if value and self.prints is not None and _result(key) not in self.prints:
                held += [t for t, shown in frame.shown.items() if _result(key) in shown][:1]
                continue
            if value and self.owner.setdefault(_result(key), self.at) != self.at:
                continue
            out.append(key)
        printed = {k for k in out if not _exhibit(k) and not k.endswith(".verdict")}
        for exhibit in dict.fromkeys(held):
            # A pointer stands beside values only when it shows one of them.
            if exhibit not in out and (not printed or printed & frame.shown.get(exhibit, set())):
                out.append(exhibit)
        return out

    def shows(self, statement: str, keys: list[str]) -> list[str]:
        """Those of ``keys`` the record shows for ``statement``: its values and the ones its
        obligations require, and the table or figure that holds them. A verdict is not shown:
        it is part of stating the limit."""
        frame = self.frame
        st = frame.statements[statement]
        own = set(st.keys)
        for o in st.obligations:
            ob = frame.obligations.get(o)
            if ob is not None:
                own |= {k for group in ob.requires for k in group}
        results = {_result(k) for k in own}
        out: list[str] = []
        for key in keys:
            if _exhibit(key):
                if key in own or results & frame.shown.get(key, set()):
                    out.append(key)
                continue
            entry = frame.ledger.get(key)
            if key in own and entry is not None and entry.kind in VALUE_KINDS:
                out.append(key)
        return out

    def unprinted(self) -> set[str]:
        """What the Discussion prints nowhere: the parts a difference is taken between, which
        the Results report, and the verdict of a hypothesis the study put off, which the
        Limitations and the Conclusion say."""
        if self.section.section_id != "discussion":
            return set()
        pkg = self.frame.evidence.pkg
        parts = {c.comparison_id for c in pkg.results.comparisons if c.role == "component"}
        put_off = {
            f"{j.hypothesis_id}.verdict"
            for j in self.frame.evidence.judgements
            if j.verdict == "deferred"
        }
        return parts | put_off

    def verdicts_of(self, statements: list[str]) -> list[str]:
        """The verdicts of ``statements``, planned once for them all by the sentence that
        states them together."""
        out = []
        for sid in statements:
            for key in getattr(self.frame.statements.get(sid), "keys", []):
                if (
                    key.endswith(".verdict")
                    and key in self.frame.ledger
                    and key not in self.verdicts
                    and key not in self.unprinted()
                ):
                    self.verdicts.add(key)
                    out.append(key)
        return out

    def say(self, role: str, statements: list[str], *, values: bool = True) -> Sentence:
        """A sentence that carries ``statements``: with their values and the sources they rest
        on (``values``: False for one that names them in words)."""
        cites = list(
            dict.fromkeys(
                k
                for sid in statements
                if sid in self.frame.statements
                for k in self.frame.statements[sid].sources
            )
        )
        return {
            "role": role,
            "statements": list(statements),
            "keys": self.keys_of(list(statements)) if values else [],
            "cites": cites,
            "spans": [],
        }

    def one_verdict_once(self, sentences: list[Sentence]) -> list[Sentence]:
        """``sentences`` with those that each plan one hypothesis's verdict, the same verdict,
        and no value of their own planned as one: it carries their statements and all their
        verdicts, as the paper names hypotheses of one verdict together once (the answers to
        one objection raised against several results that settled nothing)."""
        ledger = self.frame.ledger

        def verdict(s: Sentence) -> str | None:
            verdicts = [k for k in s["keys"] if k.endswith(".verdict") and k in ledger]
            values = [
                k
                for k in s["keys"]
                if not k.endswith(".verdict") and k in ledger and ledger[k].kind in VALUE_KINDS
            ]
            alone = len(verdicts) == 1 and not values
            return verdict_word(ledger[verdicts[0]].value) if alone else None

        out: list[Sentence] = []
        first: dict[str, Sentence] = {}
        for s in sentences:
            word = verdict(s)
            if word is None or word not in first:
                out.append(s)
                if word is not None:
                    first[word] = s
                continue
            held = first[word]
            for part in ("statements", "keys", "cites", "spans"):
                held[part] = list(dict.fromkeys([*held[part], *s[part]]))
        return out

    def shown(self, role: str, statements: list[str]) -> Sentence:
        """A sentence of evidence when the record gives it a value, a table or a source to
        show; one that says it in words otherwise."""
        made = self.say(role, statements)
        if role == "evidence" and not made["keys"] and not made["cites"]:
            made["role"] = "qualification"
        return made

    def least(self, slot: Slot) -> int:
        """The fewest sentences the slot's paragraph is planned with: three, or what the record
        gives it when that is fewer, never less than two."""
        return 3 if slot.short is None else max(2, min(3, slot.short))

    def objections(self, doubts: list[str], *, answered: bool, first: str) -> list[Sentence]:
        """The objections of a paragraph: those that raise one doubt against several claims are
        raised once, in one sentence that carries them all; ``answered``: each is then answered
        in a sentence that carries it again. ``first``: the role of the first sentence."""
        by_kind: dict[str, list[str]] = {}
        for x in doubts:
            by_kind.setdefault(x.rsplit(".", 1)[-1], []).append(x)
        out: list[Sentence] = []
        for group in by_kind.values():
            out.append(self.say(first if not out else "qualification", group))
            if answered:
                out += [self.say("qualification", [x], values=False) for x in group]
        return out

    # -- the slots -----------------------------------------------------------------------

    def limitation(self, slot: Slot, last: bool) -> list[Sentence] | None:
        """A threat of the Limitations: the limits it holds, two a sentence at most, the first
        sentence stating the threat; each objection the paper grants, said once; then, in the
        section's last paragraph, what of the claim still stands. Where that is fewer sentences
        than a paragraph is planned with, each limit of a sentence that states two is then said
        alone: the point, then its parts."""
        frame = self.frame
        held = [x for x in slot.statements if x in frame.statements]
        limits = [x for x in held if self.kind(x) == "limitation"]
        deferred = [x for x in limits if x in frame.deferred_limits]
        plain = [x for x in limits if x not in deferred]
        doubts = [x for x in held if self.kind(x) == "acknowledgment"]
        if [x for x in held if x not in limits and x not in doubts]:
            return None
        # Limits of one assumption are said in one sentence: they stand next to each other.
        assumption = {
            f"LIM-{c.check_id}": c.assumption.strip().lower()
            for c in frame.evidence.pkg.results.checks
            if c.status == "violated"
        }
        plain.sort(key=lambda x: (assumption.get(x) is None, assumption.get(x) or ""))
        groups = [plain[i : i + LIMITS_A_SENTENCE] for i in range(0, len(plain), LIMITS_A_SENTENCE)]
        out = [self.say("topic" if n == 0 else "evidence", g) for n, g in enumerate(groups)]
        if deferred:
            # The hypotheses the study put off are one limit, said once, together.
            out.append(self.say("evidence" if out else "topic", deferred))
        out += self.objections(doubts, answered=False, first="qualification" if out else "topic")
        closing = 1 if last else 0
        alone = [g for g in groups if len(g) > 1]
        by_kind: dict[str, list[str]] = {}
        for x in doubts:
            by_kind.setdefault(x.rsplit(".", 1)[-1], []).append(x)
        if not alone and len(groups) == 1 and out[0]["keys"]:
            # One limit with something to show: the threat in words, then what the record shows.
            shown = self.say("evidence", groups[0], values=False)
            shown["keys"], out[0]["keys"] = out[0]["keys"], []
            out.insert(1, shown)
        # The parts of a sentence that states two are said alone both, or neither; what the
        # record shows for a limit then stands in the sentence that says it alone.
        at = len(groups)
        for n, pair in enumerate(groups):
            if len(pair) < 2:
                continue
            if len(out) + closing >= self.least(slot):
                break
            stated = out[n]
            for x in pair:
                alone = self.say("evidence", [x], values=False)
                alone["keys"] = self.shows(x, stated["keys"])
                stated["keys"] = [k for k in stated["keys"] if k not in alone["keys"]]
                out.insert(at, alone)
                at += 1
        for group in [g for g in by_kind.values() if len(g) > 1]:
            if len(out) + closing >= self.least(slot):
                break
            out += [self.say("qualification", [x], values=False) for x in group]
        if last:
            claim = bound_claim(slot, frame)
            if not claim:
                return None
            out.append(self.say("qualification", [claim], values=False))
        return out

    def comparison(self, slot: Slot) -> list[Sentence] | None:
        """The findings beside prior studies: the claim of this study the comparisons bear on,
        then the comparisons locked with each source, in one sentence that cites it, and after
        it the sentence code writes on how far the two studies are alike and what a reader may
        object to the comparison, with the paper's answer."""
        frame = self.frame
        if slot.placeholder or not slot.recalls:
            return self.none(f"the slot {slot.name} holds the authors' placeholder or no claim")
        locked = [x for x in slot.statements if self.kind(x) == "comparison"]
        doubts = [x for x in slot.statements if self.kind(x) == "acknowledgment"]
        if set(slot.statements) - {CITES, HOLDS} - set(locked) - set(doubts) or not locked:
            return self.none(f"the slot {slot.name} holds no locked comparison, or more than them")
        stance = {
            c.statement_id: stance_of(c)
            for c in (frame.synthesis.comparisons if frame.synthesis else [])
            if c.statement_id
        }
        by_source: dict[tuple[str, str], list[str]] = {}
        for x in locked:
            sources = frame.statements[x].sources
            if len(sources) != 1:
                return self.none(f"{x} is compared with {len(sources)} sources")
            by_source.setdefault((sources[0], stance.get(x) or ""), []).append(x)
        out = [self.say("topic", slot.recalls[:1], values=False)]
        bounded: set[str] = set()
        for (source, _), made in by_source.items():
            spans = [
                k for x in made for k in frame.statements[x].spans if k.startswith(f"{source}#")
            ]
            # A source sentence is reported once: a comparison that rests on one an earlier
            # sentence reported refers back to it.
            again = bool(set(spans) & self.reported)
            self.reported |= set(spans)
            if again:
                back = self.say("qualification", made)
                back["cites"] = []
                out.append(back)
            else:
                out.append(self.say("comparison", made))
            if frame.bounds_of([source]) is not None and source not in bounded:
                bounded.add(source)
                # Code's sentence rests on the source sentences the comparison was made with.
                out.append(
                    {
                        "role": "qualification",
                        "statements": [],
                        "keys": [],
                        "cites": [source],
                        "spans": list(dict.fromkeys(spans)),
                    }
                )
            mine = [x for x in doubts if x.removeprefix("ACK-").split(".")[0] in made]
            out += self.objections(mine, answered=True, first="qualification")
            doubts = [x for x in doubts if x not in mine]
        out += self.objections(doubts, answered=True, first="qualification")
        return out

    def argued(self, slot: Slot) -> list[Sentence] | None:
        """A part of the Discussion that argues from the record. A warrant first, where the
        slot opens on one; each statement once; the results the study could not settle said
        together, then the objection that no clear difference means no effect, once, and the
        reading code writes of each; a reader's other objections with the paper's answers; how
        a finding held under its robustness check; in the answer, the question it answers; the
        claim or the implication the paragraph builds to last."""
        frame = self.frame
        if slot.placeholder:
            return None
        held = [x for x in slot.statements if x in frame.statements]
        if not held:
            return None
        framings = {x: x.removeprefix("ACK-").split(".")[0] for x in slot.framings}
        framings = {x: target for x, target in framings.items() if target in held}
        open_ = [x for own in slot.unsettled.values() for x in own if x in held]
        doubts = [x for x in held if self.kind(x) == "acknowledgment" and x not in framings]
        closing = [
            x
            for x in held
            if x == slot.closes
            or self.kind(x) == "implication"
            or (self.kind(x) == "conclusion" and x != held[0] and not slot.opens)
        ]
        body = [
            x
            for x in held
            if x not in closing
            and x not in doubts
            and x not in framings
            and x not in open_
            and x != slot.opens
        ]
        out: list[Sentence] = []

        def role(wanted: str) -> str:
            return wanted if out else "topic"

        if slot.opens:
            out.append(self.say("topic", [slot.opens], values=False))
        if drawn := self.drawn_from([x for x in closing if self.kind(x) == "implication"], held):
            out.append(self.say(role("qualification"), drawn, values=False))
        for x in body:
            wanted = "evidence" if self.kind(x) == "finding" else "qualification"
            out.append(self.shown(role(wanted), [x]) if out else self.say("topic", [x]))
        if open_:
            # A result that settles nothing is read where the objection to it is answered; one
            # with no such objection is stated, then read.
            read = [x for x in open_ if x not in framings.values()]
            if not out:
                together = self.say("topic", open_, values=False)
                # Results of one verdict are planned together once, with all their verdicts.
                together["keys"] = self.verdicts_of(open_) if len(open_) > 1 else []
                out.append(together)
                read = read if len(open_) > 1 else []
            out += [self.say("qualification", [x], values=False) for x in read]
        if framings:
            out.append(self.say(role("qualification"), list(framings), values=False))
            out += self.one_verdict_once(
                [self.say("qualification", [x, target]) for x, target in framings.items()]
            )
        out += self.objections(doubts, answered=True, first=role("qualification"))
        analyses = {
            a for x in body if self.kind(x) == "finding" for a in frame.statements[x].analysis_ids
        }
        checks = [
            x
            for x in self.recalls
            if self.kind(x) == "note"
            and x.startswith("R-")
            and x not in self.rechecked
            and set(frame.statements[x].analysis_ids) & analyses
        ]
        self.rechecked |= set(checks)
        out += [self.say("qualification", [x], values=False) for x in checks]
        if slot.name == "answer" and not any(x.startswith("EXP-") for x in held):
            asked = [x for x in self.recalls if self.kind(x) == "question"]
            out += [self.say("definition", [x], values=False) for x in asked[:1]]
        for x in closing:
            out.append(self.say(role("summary"), [x]))
        return out

    def drawn_from(self, claims: list[str], held: list[str]) -> list[str]:
        """What the implications of a paragraph are drawn from, which it opens on: the claims
        they link from that the paragraph does not hold; the main point by the findings it is
        drawn from, since the paper says the main point itself only where its story places
        it."""
        frame = self.frame
        message = frame.story.message if frame.story else None
        out: list[str] = []
        for x in claims:
            for c in frame.statements[x].links_from:
                if c in held or c not in frame.statements:
                    continue
                if c == message:
                    out += [
                        f
                        for f in frame.statements[c].links_from
                        if self.kind(f) == "finding" and f not in held
                    ]
                else:
                    out.append(c)
        return list(dict.fromkeys(out))

    def slot(self, slot: Slot, last: bool) -> list[Sentence] | None:
        sid = self.section.section_id
        if sid == "limitations":
            return self.limitation(slot, last)
        if sid == "discussion":
            if slot.cites and "comparison" in slot.moves:
                return self.comparison(slot)
            return self.argued(slot)
        return None

    def concluded(self) -> list[dict[str, Any]] | None:
        """The Conclusion, one paragraph: what the findings show for the question, the tested
        hypotheses of one verdict said together once with that verdict and no value (the Results
        print each estimate), the primary first; then the research the story leaves open; last,
        what the study learned for the question it opened with, the one sentence that carries
        the main point."""
        frame = self.frame
        story = frame.story
        if story is None or not story.message or story.message not in frame.statements:
            return self.none("the story names no main point")
        verdict = {j.hypothesis_id: j.verdict for j in frame.evidence.judgements}
        groups: dict[str, list[str]] = {}
        for x in dict.fromkeys(self.recalls):
            st = frame.statements.get(x)
            if st is None or st.type != "finding" or not st.hypothesis_id:
                continue
            given = verdict.get(st.hypothesis_id)
            if given and given != "deferred":
                groups.setdefault(given, []).append(x)
        if not groups or len(groups) > 2:
            return self.none("the findings do not fall into one or two verdicts")
        sentences: list[Sentence] = []
        for held in groups.values():
            made = self.say("topic" if not sentences else "evidence", held, values=False)
            made["keys"] = self.verdicts_of(held)
            sentences.append(made)
        further = [x for x in story.further if x in frame.statements][:1]
        if further:
            sentences.append(self.say("further_research", further, values=False))
        asked = [x for x in self.recalls if self.kind(x) == "question"][:1]
        sentences.append(self.say("summary", [story.message, *asked], values=False))
        sid = self.section.section_id
        return [
            {
                "paragraph_id": f"{sid}-1",
                "moves": list(self.section.moves),
                "sentences": sentences,
                # The section's obligations are its one paragraph's.
                "obligations": list(self.obligations),
                "needs": [],
            }
        ]

    def paragraphs(self) -> list[dict[str, Any]] | None:
        """The section's paragraphs, one for each slot in the skeleton's order; None when a
        slot is of a kind this module does not plan."""
        sid = self.section.section_id
        if sid == "conclusion":
            return self.concluded()
        spec = self.frame.profile.section(sid)
        if spec is None or not self.skeleton.slots or self.skeleton.single:
            return None
        out = []
        slots = self.with_bounds(self.skeleton.slots)
        for n, slot in enumerate(slots):
            self.at = n
            sentences = self.slot(slot, n == len(slots) - 1)
            if not sentences:
                return self.none(self.why or f"no plan for the slot {slot.name}")
            out.append(
                {
                    "paragraph_id": f"{sid}-{n + 1}",
                    "moves": [m for m in slot.moves if m in spec.moves] or slot.moves[:1],
                    "sentences": sentences,
                    "obligations": [],
                    "needs": [],
                }
            )
        for o, n in self.unstated().items():
            out[n]["obligations"].append(o)
        if sid == "discussion":
            # The Discussion ends on what was learned: the paper's answer to the last objection
            # is what stands, never a limit; a paragraph that can only end on one is not this
            # module's to plan.
            end = out[-1]["sentences"][-1]
            if any(self.kind(x) == "limitation" for x in end["statements"]):
                return self.none("the Discussion would end on a limit")
            if end["role"] == "qualification":
                if not end["statements"]:
                    return self.none("the Discussion would end on code's qualification")
                end["role"] = "summary"
        placed = {x for p in out for plan in p["sentences"] for x in plan["statements"]}
        if left := [x for x in self.section.statements if x not in placed]:
            return self.none(f"the skeleton places {left} in no slot")
        return out

    def none(self, why: str) -> None:
        self.why = why
        return None

    def with_bounds(self, slots: list[Slot]) -> list[Slot]:
        """The slots, with each limit the Discussion carries that the skeleton places in none
        put where it bounds what the study implies: in the implication's paragraph, before it."""
        if self.section.section_id != "discussion":
            return slots
        placed = {x for s in slots for x in s.statements}
        left = [x for x in self.section.statements if x not in placed]
        home = next(
            (s for s in slots if any(self.kind(x) == "implication" for x in s.statements)), None
        )
        if not left or home is None or any(self.kind(x) != "limitation" for x in left):
            return slots
        return [replace(s, statements=[*left, *s.statements]) if s is home else s for s in slots]

    def unstated(self) -> dict[str, int]:
        """The section's obligations that no statement of it carries, each with the paragraph
        that takes it: the first whose statements carry an obligation of its kind, else the
        section's first. The paragraph lists it, and its writer says what it states."""
        frame = self.frame
        kinds: dict[str, int] = {}
        carried: set[str] = set()
        for n, slot in enumerate(self.skeleton.slots):
            for x in slot.statements:
                for o in getattr(frame.statements.get(x), "obligations", []):
                    carried.add(o)
                    if o in frame.obligations:
                        kinds.setdefault(frame.obligations[o].kind, n)
        return {
            o: kinds.get(frame.obligations[o].kind, 0)
            for o in self.obligations
            if o not in carried and o in frame.obligations
        }
