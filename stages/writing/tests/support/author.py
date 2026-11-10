"""A model double that answers every call of the writing engine from the task it is given, as a
careful author, critic, judge and reviewer would: it words every fixed statement, plans every
obligation, prints every value with a mark and cites only listed sources. It lets the engine run
end to end without a real model; the switches of :class:`Script` make it misbehave on purpose."""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from typing import Any

from logos_contract import ModelConfig, ModelRole
from logos_engine import Reply, ToolCall, Usage, UsageMeter

FILLER = (
    "Each step of the study is stated so that another team can repeat it on the same open data, "
    "and every value is printed from the analysis output."
)


_FILLED = itertools.count()


def _filler() -> str:
    """The filler sentence, with a word of its own so no two are the same sentence."""
    n = next(_FILLED)
    tag = "".join("abcdefghijklmnopqrstuvwxyz"[int(d)] for d in str(n))
    return FILLER.replace("Each step", f"Each step ({tag})")


def _told(p: dict) -> set[str]:
    return {x for plan in p["sentences"] for x in plan["statements"]}


def _fit_skeleton(
    paragraphs: list[dict], sk: dict, sid: str, exhibits: list[str] = ()
) -> list[dict]:
    """The paragraphs in the skeleton's order, each with the move of the slot it carries.
    ``exhibits``: the tables and figures an evidence sentence may point to."""
    slots = sk.get("slots", [])

    def rank(p: dict) -> int | None:
        told = {x for plan in p["sentences"] for x in plan["statements"]}
        return next((i for i, s in enumerate(slots) if told & set(s["statements"])), None)

    ranked, last = [], -1
    for n, p in enumerate(paragraphs):
        r = rank(p)
        last = r if r is not None else last
        ranked.append((last, n, p))
        if r is not None:
            p["moves"] = list(dict.fromkeys([*p["moves"], slots[r]["moves"][0]]))
    # The paragraph that holds the authors' placeholder, in the roles the skeleton gives; its
    # topic sentence carries the slot's statements (the research question), said nowhere else.
    for i, slot in enumerate(slots):
        if slot.get("placeholder"):
            held = set(slot["statements"])
            ranked = [
                (r, n, p)
                for r, n, p in ranked
                if not {x for plan in p["sentences"] for x in plan["statements"]} <= held
                or not held
            ]
            # Its evidence sentence points to the table the finding is in.
            plan = [
                {
                    "role": r if r != "evidence" or exhibits else "summary",
                    "statements": slot["statements"] if r == "topic" else [],
                    "keys": list(exhibits[:1]) if r == "evidence" else [],
                    "cites": [],
                }
                for r in slot["sentences"]
            ]
            held = {"job": "Leave room for the authors.", "moves": slot["moves"][:1]}
            ranked.append((i, -1, {**held, "sentences": plan, "obligations": [], "needs": []}))
    # The comparison with prior studies: its comparison sentence cites a card's paper. In the
    # Introduction, what prior studies report: its topic and evidence sentences cite one.
    for i, slot in enumerate(slots):
        if slot.get("cites"):
            citing = ("comparison",) if "comparison" in slot["moves"] else ("topic", "evidence")
            plan = [
                {
                    "role": r,
                    "statements": [],
                    "keys": [],
                    "cites": slot["cites"][:1] if r in citing else [],
                }
                for r in slot["sentences"]
            ]
            job = (
                "Compare with prior studies."
                if "comparison" in slot["moves"]
                else ("Say what prior studies report.")
            )
            compared = {"job": job, "moves": slot["moves"][:1]}
            ranked.append((i, -1, {**compared, "sentences": plan, "obligations": [], "needs": []}))
    out = [p for _, _, p in sorted(ranked, key=lambda x: (x[0], x[1]))]
    # A paragraph that opens on a warrant: the warrant first, the claim it licenses last.
    for slot in slots:
        if not slot.get("opens_with"):
            continue
        w, claim = slot["opens_with"], slot["closes_with"]
        for p in out:
            p["sentences"] = [x for x in p["sentences"] if x["statements"] != [w]]
            for plan in p["sentences"]:
                plan["statements"] = [x for x in plan["statements"] if x != w]
        out = [p for p in out if p["sentences"]]
        home = next(p for p in out if set(slot["statements"]) - {w} & _told(p))
        home["sentences"] = [
            {"role": "topic", "statements": [w], "keys": [], "cites": []},
            *home["sentences"],
            {"role": "summary", "statements": [claim], "keys": [], "cites": []},
        ]
    for n, p in enumerate(out, start=1):
        p["paragraph_id"] = f"{sid}-{n}"
    return out


def _pad(sentences: list[str], words: int) -> list[str]:
    out = list(sentences)
    while sum(len(s.split()) for s in out) < words:
        out.append(_filler())
    return out


@dataclass
class Script:
    """``review_blocking``: review rounds whose method reviewer raises one blocking comment.
    ``typed_number``: the first section answer types a result. ``readback_new``: the read-back
    reports one sentence as a claim no frozen statement says. ``conflict``: two reviewers give
    opposite advice. ``deadlock``: the judge cannot rule on the first exchange."""

    review_blocking: int = 0
    typed_number: bool = False
    #: The verifier passes the planted false sentences too (an unreliable verifier).
    lenient_verifier: bool = False
    #: Sentences (by text fragment) the verifier finds unsupported until they are rewritten.
    unsupported: tuple[str, ...] = ()
    #: A mark the fixer adds to every rewrite, which the sentence never printed.
    fix_adds: str = ""
    #: The premise the verifier said each sentence rests on (by id), so it notices its removal.
    rests_on: dict[str, str] = field(default_factory=dict)
    #: Facts the record lacks, by section: its first paragraph lists them under "needs".
    needs: dict[str, list[str]] = field(default_factory=dict)
    readback_new: bool = False
    #: Every revision types a result into the paragraphs it patches.
    revision_breaks: bool = False
    #: The revision adds what the findings mean to a Results paragraph it patches.
    revision_interprets: bool = False
    conflict: bool = False
    deadlock: bool = False
    #: The reasons the editor gives, one list for each time it reads the draft; it sends the
    #: draft on when a round has no fatal reason.
    desk: list[list[dict]] = field(default_factory=list)
    desk_reads: int = 0
    #: The block whose text-first reading scores its first criterion two levels lower.
    split: str | None = None
    #: The writing reviewer calls an Introduction sentence critical.
    writing_critical: bool = False
    #: A reviewer raises a new major issue on text that did not change since the last round.
    late_major: bool = False
    first_reading: dict[str, str] = field(default_factory=dict)
    #: The first Toulmin answer gives each card a limitation among its data.
    limitation_as_data: bool = False
    #: The data report calls the record's tuning and preprocessing unstated until told otherwise.
    unstated_tuning: bool = False
    #: The data report prints the data's licence with a mark that names no ledger key, on every
    #: try.
    invented_mark: bool = False
    #: The Discussion's plan ends on a paragraph that carries nothing until told it does
    #: nothing for the argument.
    idle_paragraph: bool = False
    #: The gap is worded from a hypothesis the study deferred until told what a gap is.
    deferred_gap: bool = False
    #: The main conclusion types its hypothesis's verdict until told it is printed by its mark.
    conclusion_verdict: bool = False
    #: The data report types a hypothesis's verdict until told it is printed by its mark.
    typed_verdict: bool = False
    #: Every Toulmin answer gives each finding its own hypothesis among its data.
    hypothesis_as_data: bool = False
    #: Each other way of telling the story names its key terms in the reverse order, so it is
    #: an option of its own.
    story_options: bool = False
    calls: list[str] = field(default_factory=list)
    tasks: list[dict] = field(default_factory=list)
    reviews: int = 0
    typed: bool = False


#: Words a sentence may not type for a number the source states.
NUMBER_WORDS = {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}


def _digit(word: str) -> bool:
    return any(ch.isdigit() for ch in word) or word.lower().strip(",.;") in NUMBER_WORDS


def _ledger_keys(task: dict) -> list[str]:
    return [line.split(" = ", 1)[0] for line in task.get("ledger", [])]


class Author:
    def __init__(self, role: ModelRole, script: Script):
        self.role = role
        self.script = script

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        task = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
        kind = task["kind"]
        # A repair goes on the same conversation: the editor answers it as it first did.
        self.repair = any(m["role"] == "assistant" for m in messages)
        self.told = " ".join(
            str(m.get("content") or "") for m in messages[1:] if m["role"] != "assistant"
        )
        self.script.calls.append(f"{self.role.value}:{kind}")
        self.script.tasks.append(task)
        answer = getattr(self, f"_{kind}")(task)
        call = ToolCall(
            id=f"c{len(self.script.calls)}", name="finish", arguments=json.dumps(answer)
        )
        return Reply(content="", tool_calls=(call,), usage=Usage(100, 50))

    # -- data -------------------------------------------------------------------------------
    def _data_report(self, task: dict) -> dict:
        values = [
            {
                "field_id": f["field_id"],
                "value": f"As the package records it: {f['label'].lower()}.",
            }
            for f in task["frame"]
            if f["field_id"] != "M.1"
        ]
        if self.script.unstated_tuning and "the record states it" not in self.told:
            for v in values:
                if v["field_id"] in ("D.3", "E.1"):
                    v["value"] = "Not stated in the record: how the model was tuned."
        if self.script.typed_verdict:
            for v in values:
                if v["field_id"] == "B.4":
                    v["value"] = (
                        "H1 was {{H1.verdict}}."
                        if "printed by its mark" in self.told
                        else "H1 was supported."
                    )
        if self.script.invented_mark:
            for v in values:
                if v["field_id"] == "A.2":
                    v["value"] = "The data are licensed under {{UCI-697.license}}."
        return {
            "values": values,
            "na": [],
            "time": False,
            "time_reason": "The data carry no entry year, only cohort-level values.",
        }

    # -- argue ------------------------------------------------------------------------------
    def _statements(self, task: dict) -> dict:
        out = []
        sources = [s["key"] for s in task["sources"]]
        finding = None
        for s in task["fixed"]:
            text = s["text"]
            if s["type"] == "finding":
                finding = finding or s["statement_id"]
                marks = " ".join(f"{{{{{k}}}}}" for k in s["keys"])
                text = f"The planned comparison for {s['hypothesis_id']} gave {marks}."
            if not text:
                text = f"The study reports {s['statement_id']}."
            if s["statement_id"] == "N-ceiling":  # a model that rewords what code computed
                text = "GB-ES1 came near the maximum possible recall."
            out.append(
                {
                    **{k: s[k] for k in ("statement_id", "type", "status", "keys", "links_from")},
                    "text": text,
                    "sources": [],
                }
            )
        cards = task.get("literature_cards", True)
        out += [
            {
                "statement_id": "GAP1",
                "type": "gap",
                "status": "established",
                "text": "It is not known whether the gain holds when earlier cohorts train and "
                "later cohorts test, because the data have no entry year."
                if self.script.deferred_gap and "which this study deferred" not in self.told
                else "No study tested first-semester records against enrolment data under a "
                "locked plan.",
                "sources": sources[:2],
                "links_from": [],
                "keys": [],
            }
        ] * cards + [
            {
                "statement_id": "BG1",
                "type": "background",
                "status": "established",
                "text": "Dropout prediction from administrative records is well studied."
                if cards
                else "Advisers at one polytechnic contact about a fifth of first-year students "
                "each January.",
                # A background statement cites the papers of the literature cards.
                "sources": [x["key"] for x in task["sources"] if x.get("states")][:2]
                if cards
                else [],
                "links_from": [],
                "keys": [],
            },
            {
                "statement_id": "C1",
                "type": "conclusion",
                "status": "proposed",
                "text": "First-semester records add to early warning at this polytechnic"
                + (
                    ""
                    if not self.script.conclusion_verdict
                    else "; H1 was {{H1.verdict}}"
                    if "printed by its mark" in self.told
                    else "; H1 was supported"
                )
                + ".",
                "sources": [],
                "links_from": [finding] if finding else [],
                "keys": [],
            },
            {
                "statement_id": "IMP1",
                "type": "implication",
                "status": "proposed",
                "text": "Advisers can plan outreach from the ranking each January.",
                "sources": [],
                "links_from": ["C1"],
                "keys": [],
            },
            {
                "statement_id": "C2",
                "type": "conclusion",
                "status": "proposed",
                "text": "Other universities can use the same ranking.",
                "sources": [],
                "links_from": [finding] if finding else [],
                "keys": [],
            },
        ]
        return {"statements": out}

    def _critic(self, task: dict) -> dict:
        ground = _ledger_keys(task)[0]
        return {
            "challenges": [
                {
                    "exchange_id": x["exchange_id"],
                    "challenge": f"Is {x['question'].lower()}",
                    "grounds": [ground],
                }
                for x in task["exchanges"]
            ]
        }

    def _reply(self, task: dict) -> dict:
        return {
            "replies": [
                {
                    "exchange_id": x["exchange_id"],
                    "reply": "The record answers it.",
                    "grounds": x["challenge_grounds"],
                    "qualifier": "within the students of the record",
                }
                for x in task["exchanges"]
            ]
        }

    def _judge(self, task: dict) -> dict:
        rulings = []
        for i, x in enumerate(task["exchanges"]):
            if self.script.deadlock and i == 0:
                rulings.append(
                    {
                        "exchange_id": x["exchange_id"],
                        "outcome": "undecided",
                        "reason": "The data cannot settle it.",
                    }
                )
            else:
                rulings.append(
                    {
                        "exchange_id": x["exchange_id"],
                        "outcome": "answered",
                        "reason": "The reply meets the challenge from the record.",
                    }
                )
        return {"rulings": rulings}

    def _toulmin(self, task: dict) -> dict:
        cards = []
        limits = [s["statement_id"] for s in task["statements"] if s["type"] == "limitation"]
        for c in task["claims"]:
            data = c["keys"] or c["links_from"] or ["Q1"]
            if self.script.limitation_as_data and not self.repair:
                data = [*data, *limits[:1]]
            if self.script.hypothesis_as_data and c.get("hypothesis_id"):
                data = [*data, c["hypothesis_id"]]
            weighty = [
                x["exchange_id"]
                for x in task["exchanges"]
                if x["claim_id"] == c["statement_id"] and x["outcome"] in ("conceded", "upheld")
            ]
            cards.append(
                {
                    "claim_id": c["statement_id"],
                    "data": data,
                    "warrant": "The measure answers the question the claim is about.",
                    "warrant_source": None,
                    "backing": c["sources"][:1] or ["lock"],
                    "qualifier": "within the population the data cover",
                    "rebuttals": [],
                    "from_exchanges": weighty,
                }
            )
        return {"cards": cards}

    def _approve(self, task: dict) -> dict:
        claims = []
        for c in task["claims"]:
            base = c["statement"].strip().rstrip(".")
            lower = base[:1].lower() + base[1:]
            interpretive = c["type"] in ("conclusion", "implication")
            said = (
                f"These results {c['strength']} that {lower}"
                if interpretive and c["strength"] != "none"
                else base
            )
            claims.append(
                {
                    "statement_id": c["statement_id"],
                    "approved_text": f"{said}, {c['qualifier']}." if c["qualifier"] else f"{said}.",
                    "negation": f"It is not the case that {lower}." if interpretive else "",
                }
            )
        return {"claims": claims}

    # -- write ------------------------------------------------------------------------------
    def _outline(self, task: dict) -> dict:
        sections = []
        exhibits = [e["key"] for e in task["exhibits"]]
        for spec in task["contract"]["rules"]["sections"]:
            sid = spec["section_id"]
            sections.append(
                {
                    "section_id": sid,
                    "purpose": spec["guidance"].split(".")[0],
                    "moves": spec["moves"],
                    "statements": [s for s, home in task["placement"].items() if home == sid],
                    "exhibits": exhibits if sid == "results" else [],
                }
            )
        return {
            "working_title": "Early warning of student dropout from first-semester records",
            "storyline": list(task["placement"])[:6],
            "contributions": ["A locked, reproducible comparison of early-warning models."],
            "sections": sections,
        }

    def _story(self, task: dict) -> dict:
        span = task["premises"].get("R:case.intent", "").rstrip(".")
        # Terms the main point itself uses come first: a careful writer names its point in the
        # words it locks.
        terms = sorted(
            task["candidate_terms"], key=lambda t: t.lower() not in task["main_point"].lower()
        )[:4]
        if self.script.story_options and task.get("strategy"):
            terms.reverse()
        return {
            "consequence_source": "R:case.intent" if span else "",
            "consequence_span": span,
            "key_terms": terms,
            "topic": "We studied early warning of student dropout,",
            "question": f"to find out {task['question'].rstrip('?')},",
            "significance": f"so that we can {span[:1].lower()}{span[1:]}.",
        }

    def _contracts(self, task: dict) -> dict:
        section = task["section"]
        sid = section["section_id"]
        moves = section["spec"]["moves"]
        obligations = {o["obligation_id"]: o for o in task["obligations"]}
        statements = {s["statement_id"]: s for s in task["statements"]}
        paragraphs = []
        shows = {e["key"]: e["shows"] for e in task.get("exhibits", [])}
        # Each exhibit is named with a value no statement of the section prints, if it has one.
        said = {k for st in section["statements"] for k in statements[st]["keys"]}
        # One sentence for each exhibit, so each prints only what its exhibit shows.
        pointers = [
            {
                "role": "topic",
                "statements": [],
                "keys": [x, *[v for v in shows.get(x, []) if v not in said][:1]],
                "cites": [],
            }
            for x in section["exhibits"]
        ]
        topic = {"role": "topic", "statements": [], "keys": [], "cites": []}
        # The question is asked before the objective is stated.
        kinds = {"question": 0, "objective": 1}
        ordered = sorted(
            section["statements"],
            key=lambda x: kinds.get(statements[x].get("type", ""), 0),
        )
        for n, st in enumerate(ordered, start=1):
            s = statements[st]
            keys = list(s["keys"])
            mine = [o for o in s.get("obligations", []) if o in obligations]
            for o in mine:
                keys += [g[0] for g in obligations[o]["requires"] if not set(g) & set(keys)]
            plan = [{"role": "topic", "statements": [st], "keys": keys, "cites": s["sources"]}]
            if sid == "limitations":
                # A limit ends on the claim it bears on.
                plan.append({"role": "qualification", "statements": [], "keys": [], "cites": []})
            if s.get("type") == "acknowledgment":
                # The objection, then the paper's answer: both carry the acknowledgment.
                plan.append({"role": "summary", "statements": [st], "keys": [], "cites": []})
            if n == 1 and pointers:
                # The first sentence that names an exhibit says what it shows: it carries a claim.
                plan[0:0] = [{**x, "statements": [st]} for x in pointers]
            paragraphs.append(
                {
                    "paragraph_id": f"{sid}-{n}",
                    "job": f"Carry {st}.",
                    "moves": moves[:1],
                    "sentences": plan,
                    "obligations": mine,
                    "needs": self.script.needs.get(sid, []) if n == 1 else [],
                }
            )
        met = {o for p in paragraphs for o in p["obligations"]}
        left = [o for o in obligations if o not in met]
        if paragraphs and left:
            first = paragraphs[0]
            first["obligations"] += left
            first["sentences"].append(
                {
                    "role": "evidence",
                    "statements": [],
                    "keys": [g[0] for o in left for g in obligations[o]["requires"]],
                    "cites": [],
                }
            )
        if not paragraphs:
            paragraphs.append(
                {
                    "paragraph_id": f"{sid}-1",
                    "job": "Frame the section.",
                    "moves": moves[:1],
                    "sentences": (pointers or [topic])
                    + [
                        {"role": "evidence", "statements": [], "keys": [g[0]], "cites": []}
                        for o in left
                        for g in obligations[o]["requires"]
                    ],
                    "obligations": left,
                    "needs": self.script.needs.get(sid, []),
                }
            )
        # A result is planned in one paragraph of a section: the one whose obligation needs it,
        # else the first that names it.
        needed = {
            p["paragraph_id"]: {g[0] for o in p["obligations"] for g in obligations[o]["requires"]}
            for p in paragraphs
        }
        owner: dict[str, tuple[str, int]] = {}
        for p in paragraphs:
            for k in needed[p["paragraph_id"]]:
                base = re.sub(r"\.(ci|lo|hi)$", "", k)
                n = next((i for i, plan in enumerate(p["sentences"]) if k in plan["keys"]), 0)
                owner.setdefault(base, (p["paragraph_id"], n))
        for p in paragraphs:
            for n, plan in enumerate(p["sentences"]):
                kept = []
                for k in plan["keys"]:
                    base = re.sub(r"\.(ci|lo|hi)$", "", k)
                    here = (p["paragraph_id"], n)
                    free = k.startswith(("fig:", "tab:")) or k.endswith(".verdict")
                    if free or owner.setdefault(base, here) == here:
                        kept.append(k)
                plan["keys"] = list(dict.fromkeys(kept))
        # A section that discusses the results prints only the values it is given.
        if "prints_only" in task:
            only = set(task["prints_only"])
            for p in paragraphs:
                for plan in p["sentences"]:
                    plan["keys"] = [
                        k
                        for k in plan["keys"]
                        if k.startswith(("fig:", "tab:"))
                        or k.endswith(".verdict")
                        or re.sub(r"\.(ci|lo|hi)$", "", k) in only
                    ]
        # The model's intended use bounds the implication in its paragraph, which then closes on
        # the implication: the Discussion ends on what was learned.
        slots = (task.get("skeleton") or {}).get("slots", [])
        used = next((s for s in slots if s["slot"] == "implications"), None)
        if sid == "discussion" and used:
            claim = next(
                (x for x in used["statements"] if statements[x].get("type") == "implication"), None
            )
            bounds = [x for x in used["statements"] if x != claim]
            home = next((p for p in paragraphs if claim in _told(p)), None)
            if home is not None and bounds:
                paragraphs = [p for p in paragraphs if not _told(p) & set(bounds)]
                home["sentences"] += [
                    {"role": "qualification", "statements": [x], "keys": [], "cites": []}
                    for x in bounds
                ] + [{"role": "summary", "statements": [claim], "keys": [], "cites": []}]
        # One paragraph for each threat of the Limitations: its topic sentence states every
        # limit of that threat, with their values.
        if sid == "limitations":
            for slot in slots:
                rest = slot["statements"][1:]
                home = next((p for p in paragraphs if slot["statements"][0] in _told(p)), None)
                if not (rest and home and slot.get("together")):
                    continue
                gone = [p for p in paragraphs if p is not home and _told(p) & set(rest)]
                paragraphs = [p for p in paragraphs if p not in gone]
                topic = home["sentences"][0]
                topic["statements"] += rest
                topic["keys"] += [k for p in gone for x in p["sentences"] for k in x["keys"]]
                home["obligations"] += [o for p in gone for o in p["obligations"]]
        paragraphs = _fit_skeleton(
            paragraphs,
            task.get("skeleton") or {},
            sid,
            [e["key"] for e in task.get("exhibits", [])],
        )
        # The story: the Introduction poses the problem and ends on the main point; the
        # Conclusion states the point, its significance and the research left open, last.
        story = task.get("story") or {}
        point = (story.get("main_point") or {}).get("statement_id")

        def said(role: str, statement: str | None) -> dict:
            return {
                "role": role,
                "statements": [statement] if statement else [],
                "keys": [],
                "cites": [],
            }

        if sid == "introduction":
            if (story.get("problem") or {}).get("consequence"):
                # The paragraph of the gap: a niche one that carries a statement (what prior
                # studies report carries none).
                gap = next(
                    (
                        p
                        for p in paragraphs
                        if "niche" in p["moves"] and any(x["statements"] for x in p["sentences"])
                    ),
                    paragraphs[0],
                )
                if not any(x["role"] == "consequence" for x in gap["sentences"]):
                    gap["sentences"].append(said("consequence", None))
            if point:
                paragraphs[-1]["sentences"].append(said("point", point))
        if sid == "conclusion":
            tail = [said("point", point)] if point else []
            if story.get("significance"):
                tail.append(said("significance", story["significance"]["statement_id"]))
            further = [f for f in story.get("further_research") or [] if f]
            if further:
                tail.append(said("further_research", further[0]["statement_id"]))
            paragraphs[-1]["sentences"] += tail
        # Every move of the section is made by a paragraph that needs no missing fact.
        writable = [p for p in paragraphs if not p["needs"]]
        made = {m for p in writable for m in p["moves"]}
        if writable:
            writable[-1]["moves"] += [m for m in moves if m not in made]
        if (
            self.script.idle_paragraph
            and sid == "discussion"
            and "does nothing for the argument" not in self.told
        ):
            paragraphs.append(
                {
                    "paragraph_id": f"discussion-{len(paragraphs) + 1}",
                    "job": "Say what the ranking means for the tutoring team.",
                    "moves": [],
                    "sentences": [{"role": "topic"}, {"role": "qualification"}],
                    "obligations": [],
                    "needs": [],
                }
            )
        return {"paragraphs": paragraphs}

    def _section(self, task: dict) -> dict:
        contracts = task["contracts"]
        section = task["section"]["section_id"]
        low = task["section"]["words"][0]
        per = max(20, low // max(len(contracts), 1) + 5)
        exploratory = {
            line.split(" = ", 1)[0]
            for line in task.get("ledger", [])
            if line.rstrip().endswith("; exploratory)")
        }
        paragraphs = []
        for c in contracts:
            sentences = []
            for plan in c["sentences"]:
                # At most four keys a sentence: more values belong in a table. Each verdict is
                # stated in a sentence of its own, so two equal verdicts never share one.
                verdicts = [[k] for k in plan["keys"] if k.endswith(".verdict")]
                rest = [k for k in plan["keys"] if not k.endswith(".verdict")]
                chunks = [rest[i : i + 4] for i in range(0, len(rest), 4)] + verdicts or [[]]
                for n, keys in enumerate(chunks):
                    marks = " ".join(f"{{{{{k}}}}}" for k in keys)
                    cites = f" [@{'; @'.join(plan['cites'])}]" if plan["cites"] and n == 0 else ""
                    # A deviation's rerun is always called the rerun, an exploratory value
                    # exploratory.
                    rerun = any(re.match(r"D\d+\.", k) for k in keys)
                    explored = any(k in exploratory for k in keys)
                    kind = "rerun as planned" if rerun else "analysis"
                    text = (
                        f"The {'exploratory ' if explored else ''}{kind} gives {marks}{cites}"
                        f"{'' if section == 'results' else f' in the {section}'}."
                        if marks or cites
                        else _filler()
                        .split(",")[0]
                        .replace("Each step", "The section states each step")
                        + "."
                    )
                    # A comparison names what the planned source states, in its words.
                    planned = [c for c in task.get("synthesis", []) if c["cites"] in plan["cites"]]
                    if plan["role"] == "comparison" and planned and n == 0:
                        said = next(
                            a["source_states"]
                            for a in planned[0]["attributes"]
                            if a["source_states"] != "n/r"
                        )
                        plain = " ".join(w for w in said.rstrip(".").split() if not _digit(w))
                        text = (
                            f"Prior work on {plain[:1].lower()}{plain[1:]} "
                            f"[@{planned[0]['cites']}] matches the discussion here."
                        )
                    # What a prior study reports, in the Introduction: what its paper states.
                    states = [
                        x["states"][0]
                        for x in task.get("sources", [])
                        if x["key"] in plan["cites"] and x.get("states")
                    ]
                    if section == "introduction" and plan["cites"] and states and n == 0:
                        plain = " ".join(w for w in states[0].rstrip(".").split() if not _digit(w))
                        text = f"{plain} [@{plan['cites'][0]}]."
                    if plan["role"] == "consequence":
                        span = task["story"]["problem"]["consequence"]["span"]
                        text = f"Without this answer, the team cannot {span[:1].lower()}{span[1:]}."
                    # The story's own sentences say their statement in its words.
                    told = [
                        st["text"]
                        for st in task.get("statements", [])
                        if st["statement_id"] in plan["statements"]
                    ]
                    if plan["role"] in ("point", "significance", "further_research") and told:
                        text = told[0].strip()
                        if section == "conclusion":  # summed up, not copied
                            text = f"In sum, {text[:1].lower()}{text[1:]}"
                            if plan["role"] == "point" and "{{" not in text:
                                text = text[:-1] + " by {{A1}}."
                        if section in ("introduction", "conclusion") and plan["role"] == "point":
                            terms = task["story"].get("key_terms", [])[:2]
                            missing = [t for t in terms if t.lower() not in text.lower()]
                            if missing:
                                text = text[:-1] + f", for {' and '.join(missing)}."
                    # A warrant no source states is the study's assumption.
                    if any(x.startswith("W-") for x in plan["statements"]) and n == 0:
                        text = f"We assume that {text[:1].lower()}{text[1:]}"
                    if self.script.typed_number and not self.script.typed:
                        self.script.typed = True
                        text = text[:-1] + " with a gain of 0.1113."
                    sentences.append(
                        {
                            "text": text,
                            "role": plan["role"] if n == 0 else "evidence",
                            "statements": plan["statements"] if n == 0 else [],
                        }
                    )
            # A condition the record names, with no value to print, is said in its own words.
            conditions = {
                o["obligation_id"]: o["what"]
                for o in task.get("obligations", [])
                if o["obligation_id"].startswith("condition-")
            }
            for oid in c.get("obligations", []):
                if oid in conditions and sentences:
                    sentences.insert(
                        1,
                        {
                            "text": f"The study is limited: {conditions[oid].rstrip('.')}.",
                            "role": "qualification",
                            "statements": [],
                        },
                    )
            texts = _pad([s["text"] for s in sentences], per)
            padding = [
                {"text": t, "role": "evidence", "statements": []} for t in texts[len(sentences) :]
            ]
            # The paper opens on a key term, and its last paragraph closes on one.
            terms = (task.get("story") or {}).get("key_terms", [])[:1]
            first = section == "introduction" and not paragraphs
            last = section == "conclusion" and c is contracts[-1]
            if terms and sentences and (first or last):
                at = 0 if first else -1
                own = sentences[at]["text"]
                if terms[0].lower() not in own.lower():
                    sentences[at]["text"] = own[:-1] + f", for {terms[0]}."
            # A paragraph that builds to its point keeps the point last, before the research it
            # leaves open and the limits it sets: the padding goes before the point.
            ends = [
                i
                for i, x in enumerate(sentences)
                if x["role"] not in ("further_research", "qualification")
            ]
            at = ends[-1] if ends else len(sentences) - 1
            if sentences and sentences[at]["role"] in ("point", "significance", "further_research"):
                sentences[at:at] = padding
            else:
                sentences += padding
            paragraphs.append({"paragraph_id": c["paragraph_id"], "sentences": sentences})
        return {"paragraphs": paragraphs}

    def _synthesis(self, task: dict) -> dict:
        """Each card set beside the first hypothesis, on the first of its atoms."""
        first = task["hypotheses"][0]["hypothesis_id"]
        cards = list(dict.fromkeys(a["card_id"] for a in task["atoms"]))
        return {
            "comparisons": [
                {
                    "card_id": card,
                    "hypothesis_id": first,
                    "attributes": [
                        {
                            "attribute": "dataset",
                            "atom_id": next(
                                a["atom_id"] for a in task["atoms"] if a["card_id"] == card
                            ),
                            "same": False,
                        }
                    ],
                    "direction": "same",
                    "relation": "wider_application",
                    "warrant": "none",
                }
                for card in cards
            ]
        }

    def _lay_summary(self, task: dict) -> dict:
        given = [s["statement_id"] for s in task["statements"]]
        return {
            "sentences": [
                {
                    "text": "The study asked how early advisers can see who may leave.",
                    "statements": given[:1],
                },
                {
                    "text": "Its answer rests on the records of the first months.",
                    "statements": given[:1],
                },
                {"text": "The result holds for this one school only.", "statements": given[-1:]},
            ]
        }

    def _front(self, task: dict) -> dict:
        terms = task.get("key_terms") or ["student dropout"]
        gap = task.get("gap", "").rstrip(".")
        start = (
            f"For {terms[0]}, {gap[:1].lower()}{gap[1:]}. "
            if gap
            else f"For {terms[0]}, "
            "whether the first-semester record adds to enrolment data is not known. "
        ) + (
            "We compared early-warning models of student dropout under a locked plan. "
            "The first-semester record raised recall by {{A1}} {{A1.ci}}, and the hypothesis "
            "that it would was {{H1.verdict}}."
        )
        # Each verdict in its own clause, with what its hypothesis was.
        for line in task.get("ledger", []):
            key, _, value = line.partition(" = ")
            if key.endswith(".verdict") and key != "H1.verdict" and "deferred" not in value:
                name = key.split(".")[0].lower()
                start += f" The planned hypothesis on {name} was {{{{{key}}}}}."
        abstract = " ".join(_pad([start], task["abstract_words"][0] + 5))
        return {
            "title": f"Early warning of student dropout from first-semester records: {terms[0]}",
            "abstract": abstract,
            "keywords": ["student dropout", "early warning", "preregistration"],
        }

    def _readback(self, task: dict) -> dict:
        claims = []
        method = re.search(r"<(methods-\d+\.s\d+)>", task["draft"])
        if method:
            claims.append(
                {
                    "sentence_id": method[1],
                    "claim": "every model saw the same split",
                    "strength": "none",
                    "scope": "same",
                    "match": "record",
                }
            )
        if self.script.readback_new:
            first = re.search(r"<(discussion-\d+\.s\d+)>", task["draft"]) or re.search(
                r"<([a-z_]+-\d+\.s\d+)>", task["draft"]
            )
            if first:
                claims.append(
                    {
                        "sentence_id": first[1],
                        "claim": "the ranking works everywhere",
                        "strength": "none",
                        "scope": "same",
                        "match": "new",
                    }
                )
        return {"claims": claims}

    # -- verifier: follows when the sentence is not planted and not marked unsupported -------
    def _false(self, sid: str, text: str) -> bool:
        if sid.startswith("canary-"):
            return not self.script.lenient_verifier
        return any(x in text for x in self.script.unsupported)

    def _verify_follows(self, task: dict) -> dict:
        out = []
        for x in task["sentences"]:
            held = {**task["shared_record"], **x["premises"]}
            needed = self.script.rests_on.get(x["sentence_id"])
            follows = not self._false(x["sentence_id"], x["sentence"]) and (
                needed is None or needed in held
            )
            out.append(
                {
                    "sentence_id": x["sentence_id"],
                    "follows": follows,
                    "unsupported": "" if follows else x["sentence"],
                }
            )
        return {"sentences": out}

    def _verify_claims(self, task: dict) -> dict:
        out = []
        for x in task["sentences"]:
            own = task["premises"].get(x["sentence_id"], {})
            premise, text = next(iter(own.items()), ("", ""))
            if not premise:
                premise, text = next(iter(task["shared_record"].items()))
            false = self._false(x["sentence_id"], x["sentence"])
            self.script.rests_on[x["sentence_id"]] = premise
            out.append(
                {
                    "sentence_id": x["sentence_id"],
                    "claims": [
                        {
                            "claim": x["sentence"][:60],
                            "label": "insufficient_evidence" if false else "supported",
                            "relation": "restate",
                            "premise": premise,
                            "support_span": " ".join(text.split()[:4]),
                        }
                    ],
                }
            )
        return {"sentences": out}

    def _fix_sentences(self, task: dict) -> dict:
        return {
            "sentences": [
                {
                    "sentence_id": s["sentence_id"],
                    "text": s["sentence"]
                    .replace("The analysis gives", "The study reports")
                    .replace(".", f"{self.script.fix_adds}.", 1),
                }
                for s in task["sentences"]
            ]
        }

    def _rewrite(self, task: dict) -> dict:
        return {"paragraph": task["paragraph"]}

    def _revision_pass(self, task: dict) -> dict:
        return {"edits": []}

    def _cold_read(self, task: dict) -> dict:
        return {
            "paraphrase": "The paper asks whether first-semester results add to enrolment data "
            "for finding students who drop out.",
            "main_point": "First-semester results add to enrolment data.",
        }

    # -- verify -----------------------------------------------------------------------------
    def _desk(self, task: dict) -> dict:
        if not self.repair:
            self.script.desk_reads += 1
        n = self.script.desk_reads - 1
        reasons = self.script.desk[n] if n < len(self.script.desk) else []
        fatal = any(r["severity"] == "fatal" for r in reasons)
        return {
            "decision": "return" if fatal else "send",
            "summary": "The manuscript is complete and in form." if not fatal else "Fix first.",
            "reasons": reasons,
        }

    def _rubric(self, task: dict) -> dict:
        """A careful reviewer of one part: every criterion adequate, every item answered, every
        earlier issue marked by whether its text changed; a script's issues on top."""
        lines = re.findall(r"⟨([a-z_]+-\d+\.s\d+)⟩ (.+)", task["part"])
        first = lines[0][0] if lines else None
        refs = [first] if first else []
        issues = []

        def raised(sid: str, text: str, severity: str, problem: str, fix: str = "") -> dict:
            return {
                "locator": sid.split(".s")[0],
                "quote": " ".join(text.split()[:6]),
                "severity": severity,
                "problem_kind": "incorrect",
                "problem": problem,
                "fix": fix,
                "category": "framing",
                "evidence_refs": [sid],
            }

        if task["pass"] == "A" and task["block"] == "discussion" and lines:
            self.script.reviews += 1
            if self.script.reviews <= self.script.review_blocking:
                issues.append(
                    raised(
                        *lines[0],
                        "critical",
                        "The paragraph reads as a causal claim.",
                        "Say the model predicts; it does not explain.",
                    )
                )
        if (
            self.script.writing_critical
            and task["pass"] == "A"
            and task["block"] == "introduction"
            and lines
        ):
            issues.append(raised(*lines[0], "critical", "The opening misstates the outcome."))
        if task["block"] == "discussion" and task["pass"] == "A" and not task.get("previous"):
            self.script.first_reading = dict(lines)
        if (
            self.script.late_major
            and task.get("previous")
            and task["pass"] == "A"
            and task["block"] == "discussion"
        ):
            # A sentence that reads as it did in the first round.
            same = [(sid, t) for sid, t in lines if self.script.first_reading.get(sid) == t]
            if same:
                late = raised(*same[0], "major", "This paragraph overstates the gain.")
                issues.append({**late, "locator": same[0][0]})
        levels = [
            {"criterion": c["criterion"], "level": 3, "evidence_refs": refs, "reason": "adequate"}
            for c in task["criteria"]
        ]
        if task["pass"] == "B" and task["block"] == self.script.split and levels and lines:
            levels[0]["level"] = 1
            issues.append(
                {
                    **raised(*lines[0], "major", "Part of what this criterion asks is missing."),
                    "criterion": levels[0]["criterion"],
                }
            )
        if self.script.conflict and task["pass"] == "A" and lines:
            if task["block"] == "research-questions":
                issues.append(
                    raised(*lines[0], "major", "Rerun A1 without students who stopped attending.")
                )
            if task["block"] == "related-work":
                issues.append(
                    raised(
                        *lines[0], "minor", "The line in Limitations is enough; no rerun is needed."
                    )
                )
        return {
            "levels": levels,
            "issues": issues,
            "checklist": [
                {"item": i["item"], "answer": "yes", "locator": first or task["block"]}
                for i in task.get("checklist", [])
            ],
            "previous": [
                {
                    "issue_id": i["issue_id"],
                    "status": "resolved" if i["changed"] else "not_resolved",
                    "evidence_refs": i["changed"][:1],
                }
                for i in task.get("previous", [])
            ],
        }

    def _cross(self, task: dict) -> dict:
        ref = re.search(r"⟨([a-z_]+-\d+\.s\d+)⟩", " ".join(task["topic_sentences"]))
        return {
            "levels": [
                {
                    "criterion": c["criterion"],
                    "level": 3,
                    "evidence_refs": [ref[1]] if ref else [],
                    "reason": "consistent",
                }
                for c in task["criteria"]
            ],
            "issues": [],
        }

    def _adjudicate(self, task: dict) -> dict:
        readings = list(task["readings"].values())
        low = min(readings, key=lambda r: r["level"])
        return {
            "level": low["level"],
            "evidence_refs": low["evidence_refs"] or ["title"],
            "reason": "the lower reading holds",
        }

    def _escalate(self, task: dict) -> dict:
        return {
            "rulings": [{"issue_id": i["issue_id"], "severity": "major"} for i in task["issues"]]
        }

    def _late(self, task: dict) -> dict:
        return {"holds": False}

    def _rebuttal(self, task: dict) -> dict:
        return {"ruling": "refutes", "quote": task["evidence"]["span"]}

    def _disagree(self, task: dict) -> dict:
        ids = {c["reviewer"]: c["comment_id"] for c in task["comments"]}
        if self.script.conflict and "method" in ids and "evidence" in ids:
            method = [c["comment_id"] for c in task["comments"] if c["reviewer"] == "method"][-1]
            return {
                "conflicts": [
                    {
                        "a": method,
                        "b": ids["evidence"],
                        "point": "students who stopped attending",
                        "stricter": "a",
                    }
                ]
            }
        return {"conflicts": []}

    def _revise(self, task: dict) -> dict:
        paragraphs = task["paragraphs"]
        if self.script.revision_breaks:
            paragraphs = [
                {
                    **p,
                    "sentences": [
                        {**x, "text": x["text"].rstrip(".") + " with a gain of 0.1113."}
                        if n == 0
                        else x
                        for n, x in enumerate(p["sentences"])
                    ],
                }
                for p in paragraphs
            ]
        # A patch changes the words of the paragraphs its issues name, and only those.
        named = {i["locator"].split(".s")[0] for i in task["issues"]}
        whole = task["section_id"] in named
        paragraphs = [
            p
            if p["paragraph_id"] not in named and not whole
            else {
                **p,
                "sentences": [
                    {
                        **x,
                        "text": re.sub(
                            r"\beach step\b",
                            "every step",
                            x["text"],
                            count=1,
                            flags=re.I,
                        ),
                    }
                    for x in p["sentences"]
                ],
            }
            for p in paragraphs
        ]
        if self.script.revision_interprets and task["section_id"] == "results":
            told = {
                "role": "summary",
                "statements": ["C1"],
                "text": "Taken together, these results suggest that the first-semester record "
                "adds to what is known at enrolment.",
            }
            paragraphs = [
                {**p, "sentences": [*p["sentences"], told]}
                if p["paragraph_id"] in named or whole
                else p
                for p in paragraphs
            ]
        return {
            "paragraphs": paragraphs,
            "responses": [
                {"issue_id": i["comment_id"], "outcome": "fixed", "note": ""}
                for i in task["issues"]
            ],
        }

    def _revise_front(self, task: dict) -> dict:
        return {
            "title": task["title"],
            "abstract": task["abstract"],
            "responses": [
                {"issue_id": i["comment_id"], "outcome": "fixed", "note": ""}
                for i in task["issues"]
            ],
        }


class AuthorFactory:
    def __init__(self, script: Script | None = None):
        self.script = script or Script()

    def __call__(self, role: ModelRole, config: ModelConfig, usage: UsageMeter, settings=None):
        return Author(role, self.script)
