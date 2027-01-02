"""A model double that answers every call of the writing engine from the task it is given, as a
careful author, critic, judge and reviewer would: it words every fixed statement, plans every
obligation, prints every value with a mark and cites only listed sources. It lets the engine run
end to end without a real model; the switches of :class:`Script` make it misbehave on purpose."""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from logos_contract import ModelConfig, ModelRole
from logos_engine import Reply, ToolCall, Usage, UsageMeter

from logos_writing.paper import SHOWED

FILLER = (
    "Each step of the study is stated so that another team can repeat it on the same open data, "
    "and every value is printed from the analysis output."
)


_FILLED = itertools.count()
#: How a compliant writer reads a result it could not settle, worded anew each time: which way
#: the estimate went and why that does not settle it, never one clause said twice.
_UNSETTLED = itertools.cycle(
    (
        "; the estimate went in one direction, but its interval was wide.",
        "; it leaned higher, yet its range stayed too wide to settle.",
        "; the gap favoured one side but remained uncertain in size.",
        "; it pointed toward one model, though its spread stayed broad.",
        "; its sign was positive, and still the bounds left it open.",
        "; the shift ran lower, with bounds too loose to decide it.",
    )
)


def _filler() -> str:
    """The filler sentence, with a word of its own so no two are the same sentence."""
    n = next(_FILLED)
    tag = "".join("abcdefghijklmnopqrstuvwxyz"[int(d)] for d in str(n))
    return FILLER.replace("Each step", f"Each step ({tag})")


#: Sentences that carry nothing a plan gives (a transition, a qualification in plain words): a
#: subject and a predicate, paired so that no two sentences of a run share both, and so a paper
#: never says the same thing twice.
SUBJECTS = (
    "This part",
    "The reading here",
    "Each claim in it",
    "Its wording",
    "The comparison",
    "The account",
    "This passage",
    "The point here",
    "The text",
    "The summary",
    "The argument here",
    "The section",
)
PREDICATES = (
    "keeps to the evaluated comparison",
    "rests on the planned analyses",
    "stays within what the intervals allow",
    "names results without printing them again",
    "stays inside the evaluated data",
    "lets others check it openly",
    "reports what was compared",
    "stays with the setting studied",
    "uses the same inputs throughout",
    "follows what the planned analyses allow",
    "matches the scope of the record",
    "keeps the terms the methods defined",
)

#: The predicates of the second and later turns, once every predicate above has met every
#: setting: new words, so no sentence of a later turn says one of the first again.
LATER_PREDICATES = (
    "draws on the locked protocol",
    "uses only the recorded runs",
    "gives each estimate its interval",
    "treats every split alike",
    "leaves the deferred questions open",
    "states which inputs were known",
    "separates planned from added work",
    "points to the supplementary tables",
    "describes the flagged students plainly",
    "avoids any reading beyond the data",
    "notes where the data stop",
    "credits the public data release",
)


#: The setting a plain sentence names; thirteen, so no two sentences share two parts.
TAILS = (
    "for the tutoring office",
    "across the January intake",
    "within the polytechnic",
    "under the fixed flag rate",
    "for first-year students",
    "over the evaluated splits",
    "at the decision point",
    "for the advisers",
    "in the enrolment records",
    "for each course group",
    "at the end of term",
    "for the student services team",
    "in this cohort",
)


#: What a plain sentence adds once every predicate has met every setting.
FURTHER = (
    "as planned",
    "as encoded",
    "as locked",
    "as recorded",
)


#: How each paragraph of a section opens: no three of a section alike.
#: Words a sentence opens with when two of its section already open as it would.
TURNS = (
    "Moreover,",
    "In turn,",
    "Likewise,",
    "Separately,",
    "Beyond this,",
    "For its part,",
    "In addition,",
    "Equally,",
    "Similarly,",
    "Meanwhile,",
    "Elsewhere,",
    "Besides,",
    "Alongside,",
    "Over and above,",
    "Taken alone,",
    "Seen apart,",
    "By contrast,",
    "On its own,",
    "To this end,",
    "At the same time,",
    "For the record,",
    "Set apart,",
    "Once settled,",
    "In the main,",
    "Under the plan,",
    "In the event,",
    "By design,",
    "On balance,",
    "Side by side,",
    "From here,",
    "Even so,",
    "Put plainly,",
)
LEADS = (
    "The",
    "Here the",
    "In this part the",
    "Next the",
    "Then the",
    "After that the",
    "Further on the",
    "At this point the",
    "Below the",
    "Later the",
    "Again the",
    "Once more the",
)
HELD = tuple(
    f"{w}, the result held as planned"
    for w in (
        "First",
        "Next",
        "Then",
        "After that",
        "Further",
        "Below",
        "Here",
        "Again",
        "Once more",
        "Later",
        "In turn",
        "Last",
    )
)


def _bare(script) -> str:
    """A plain sentence of its own: a subject, a predicate and a setting; no two sentences share
    their subject and predicate, so none says another again."""
    script.bare += 1
    n = script.bare - 1
    predicates = PREDICATES + LATER_PREDICATES
    pairs = len(SUBJECTS) * len(predicates)
    k, turn = n % pairs, n // pairs
    who, row = k % len(SUBJECTS), k // len(SUBJECTS)
    subject = SUBJECTS[who]
    predicate = predicates[(row + who) % len(predicates)]
    tail = TAILS[(row + turn) % len(TAILS)]
    further = f", {FURTHER[(turn - 1) % len(FURTHER)]}" if turn else ""
    # A word of its own between the predicate and the setting: no two plain sentences share a
    # run of words as long as the paper's check reads as one thing said twice.
    tag = "".join("abcdefghijklmnopqrstuvwxyz"[int(d)] for d in str(n + 10))
    return f"{subject} {predicate}, {tag} {tail}{further}."


def _alike(a: str, b: str) -> bool:
    """Two sentences the repeats rule would read as one said twice."""
    from logos_writing.style import REPEAT_OVERLAP, REPEAT_WORDS, _content

    x, y = _content(a), _content(b)
    return min(len(x), len(y)) >= REPEAT_WORDS and len(x & y) / len(x | y) >= REPEAT_OVERLAP


def _said(task: dict, plan: dict, said: dict[str, set[str]]) -> str:
    """A sentence with no value to print says its statement in the statement's words, so no two
    sentences of a section say the same thing."""
    from logos_writing.style import split_sentences

    section = task["section"]["section_id"]
    told = [
        first
        for st in task.get("statements", [])
        # Said as the researcher approved it: a gap with the scope code gave it. An objection's
        # sentence says the objection; its answer is the next sentence's.
        for words in [
            (st.get("approved_text") or st["text"])
            .removeprefix("A reader may object: ")
            .split(" The paper's answer: ")[0]
        ]
        if st["statement_id"] in plan["statements"] and "{{" not in words
        for first in split_sentences(words.strip())[-1:]
        if not first.endswith("?")
        and not first.startswith("The study reports")
        # Related work positions the study on the gap the Introduction states: it says it again.
        and (
            (section == "related_work" and st.get("type") == "gap")
            or not any(_alike(first, x) for sid, xs in said.items() if sid != section for x in xs)
        )
        # Within its section a statement is said once: its second sentence words it otherwise.
        and first not in said.get(section, set())
    ]
    # A statement said in one section is not said again word for word in another; a section
    # written again says its own again.
    if told:
        said.setdefault(section, set()).add(told[0])
    if not told:
        return ""
    # A sentence that states a hypothesis gives its label where it states it, as the writer is
    # told to.
    labels = [
        st["statement_id"]
        for st in task.get("statements", [])
        if st["statement_id"] in plan["statements"] and st.get("type") == "hypothesis"
    ]
    text = told[0]
    if labels and not all(h in text for h in labels):
        text = f"{text.rstrip('.')} ({', '.join(labels)})."
    return text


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
            held = {
                "job": "Leave room for the authors.",
                "adds": "What the authors will say.",
                "moves": slot["moves"][:1],
            }
            ranked.append((i, -1, {**held, "sentences": plan, "obligations": [], "needs": []}))
    # The comparison with prior studies: its comparison sentence cites a card's paper. In the
    # Introduction, what prior studies report: its topic and evidence sentences cite one.
    for i, slot in enumerate(slots):
        if slot.get("cites"):
            citing = ("comparison",) if "comparison" in slot["moves"] else ("topic", "evidence")
            # Every other sentence says the slot's statement, else what the source states; a
            # comparison opens on the claim of this study it bears on.
            own = (slot.get("recalls_finding") or slot.get("statements", []))[:1]
            # Each sentence that cites reports a source of the slot no sentence before it
            # reported; a sentence that would cite with no source left and says nothing of its
            # own goes.
            left = list(dict.fromkeys(slot["cites"]))
            plan = []
            for r in slot["sentences"]:
                cites = r in citing or not own
                plan.append(
                    {
                        "role": r,
                        # A comparison rests on both sides: the source cited, this study's claim.
                        "statements": own if r not in citing or r == "comparison" else [],
                        "keys": [],
                        "cites": [left.pop(0)] if cites and left else [],
                    }
                )
                if cites and not plan[-1]["cites"] and not plan[-1]["statements"]:
                    plan.pop()
            # Where the slot opens on a statement of its own (the study's setting), the topic
            # sentence says it, citing nothing; the evidence sentences cite the prior studies.
            if "comparison" not in slot["moves"] and own and plan and plan[0]["role"] == "topic":
                plan[0].update(statements=list(own), cites=[])
                keys = list(slot.get("cites") or [])
                spare = []
                for x in plan[1:]:
                    if x["statements"] == list(own):
                        # What a prior study reports, each sentence citing one of them; a
                        # sentence no study is left for goes.
                        if keys:
                            x.update(statements=[], role="evidence", cites=[keys.pop(0)])
                        else:
                            spare.append(x)
                plan = [x for x in plan if x not in spare]
            # The claim is stated once: a later sentence with nothing new defines the words.
            stated = False
            for x in plan:
                if x["statements"] and stated and x["role"] != "comparison":
                    x.update(role="definition", statements=[])
                stated = stated or bool(x["statements"])
            # The slot's other statements (what the prior studies report, after the study's own
            # setting) go in its citing sentences, and in no other paragraph.
            rest = [
                x
                for x in slot.get("statements", [])
                if not x.startswith("⟦") and x not in own and "comparison" not in slot["moves"]
            ]
            if rest:
                where = next(
                    (x for x in plan if x["role"] in citing and x["role"] != "topic"), None
                )
                if where is not None:
                    where["statements"] = [*where["statements"], *rest]
                    held = set(rest) | set(own)
                    ranked = [
                        (r, n, q) for r, n, q in ranked if not (_told(q) and _told(q) <= held)
                    ]
            job = (
                "Compare with prior studies."
                if "comparison" in slot["moves"]
                else ("Say what prior studies report.")
            )
            # Each hypothesis the synthesis compares gets a comparison citing one of its studies.
            cited = {k for x in plan if x["role"] == "comparison" for k in x["cites"]}
            for keys in (slot.get("compare_each") or {}).values():
                if not cited & set(keys):
                    at = max(n for n, x in enumerate(plan) if x["role"] == "comparison") + 1
                    plan.insert(
                        at,
                        {"role": "comparison", "statements": own, "keys": [], "cites": keys[:1]},
                    )
                    cited.add(keys[0])
            compared = {"job": job, "adds": job, "moves": slot["moves"][:1]}
            ranked.append((i, -1, {**compared, "sentences": plan, "obligations": [], "needs": []}))
    out = [p for _, _, p in sorted(ranked, key=lambda x: (x[0], x[1]))]
    # A slot whose statements go in one paragraph of their own (code joined short slots, as the
    # gap with its answer): the paragraphs that carry only its statements are one, the first
    # sentence of each later one a sentence of its body.
    for slot in slots:
        own = {x for x in slot.get("statements", []) if not x.startswith("⟦")}
        if not slot.get("together") or len(own) < 2 or slot.get("cites") or slot.get("opens_with"):
            continue
        # A paragraph that cites a prior study is the comparison's, whatever claim it bears on.
        parts = [
            q
            for q in out
            if _told(q)
            and _told(q) <= own
            and not any(x["role"] == "comparison" for x in q["sentences"])
        ]
        if len(parts) < 2:
            continue
        home = parts[0]
        for q in parts[1:]:
            for n, x in enumerate(q["sentences"]):
                if n == 0 and x["role"] == "topic":
                    x = {**x, "role": "qualification" if x["statements"] else "definition"}
                home["sentences"].append(x)
            home["moves"] = list(dict.fromkeys([*home["moves"], *q["moves"]]))
        out = [q for q in out if q not in parts[1:]]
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
    # A hypothesis the study could not settle is read after the sentence that opens the
    # paragraph of its slot (the answer, when the outline left it out of the section).
    for slot in slots:
        for own in (slot.get("interpret") or {}).values():
            home = next((p for p in out if _told(p) & set(own)), None) or next(
                (p for p in out if _told(p) & set(slot["statements"])), None
            )
            if home is None:
                continue
            opened = set(home["sentences"][0]["statements"])
            fresh = [x for x in own if x not in opened]
            if not fresh:
                continue
            for plan in home["sentences"][1:]:
                plan["statements"] = [x for x in plan["statements"] if x not in fresh]
            home["sentences"].insert(
                1, {"role": "qualification", "statements": fresh, "keys": [], "cites": []}
            )
    # A slot that reads a hypothesis the study could not settle is one paragraph: the doubts
    # about that result (what it is, which way it went) join the paragraph that reads it.
    for slot in slots:
        doubts = {x for x in slot["statements"] if x.startswith("ACK-")}
        if not (slot.get("together") and doubts):
            continue
        # The paragraph that reads the result, else the first that says one of the doubts.
        read = {x for own in (slot.get("interpret") or {}).values() for x in own} or doubts
        home = next((p for p in out if _told(p) & read), None)
        joined = [p for p in out if p is not home and _told(p) and _told(p) <= doubts]
        if home is None:
            continue
        for p in joined:
            home["sentences"] += p["sentences"]
        out = [p for p in out if p not in joined]
    # The objection that an unsettled result shows no effect, then code's answer, the one
    # sentence that carries both the objection and the result it reads.
    for slot in slots:
        for ack, target in (slot.get("answer_by_code") or {}).items():
            home = next((p for p in out if _told(p) & {ack, target}), None)
            if home is None:
                continue
            kept = [home["sentences"][0]]
            for plan in home["sentences"][1:]:
                had = bool(plan["statements"])
                plan["statements"] = [x for x in plan["statements"] if x not in (ack, target)]
                if plan["statements"] or not had:
                    kept.append(plan)
            # Before the sentence that closes the paragraph on its claim, when one does.
            closing = (
                kept[-1:] if len(kept) > 1 and kept[-1]["role"] in ("summary", "point") else []
            )
            home["sentences"] = [
                *kept[: len(kept) - len(closing)],
                {"role": "qualification", "statements": [ack], "keys": [], "cites": []},
                {"role": "qualification", "statements": [ack, target], "keys": [], "cites": []},
                *closing,
            ]
    # One objection raised against two results is raised once, in one sentence carrying both
    # acknowledgments; each answer follows.
    for p in out:
        raised: dict[str, dict] = {}
        kept = []
        for plan in p["sentences"]:
            told = plan["statements"]
            if len(told) == 1 and told[0].startswith("ACK-") and "." in told[0]:
                kind = told[0].rsplit(".", 1)[1]
                if kind in raised and told[0] not in raised[kind]["statements"]:
                    raised[kind]["statements"].append(told[0])
                    continue
                raised.setdefault(kind, plan)
            kept.append(plan)
        p["sentences"] = kept
    for n, p in enumerate(out, start=1):
        p["paragraph_id"] = f"{sid}-{n}"
    return out


def _locked(text: str, terms: list[str]) -> str:
    """The text with each variant of a key term written as the term."""
    from logos_writing.craft import term_variants

    for variant, term in term_variants(text, terms):
        text = re.sub(
            re.escape(variant),
            lambda m, t=term: t[:1].upper() + t[1:] if m[0][:1].isupper() else t,
            text,
            flags=re.I,
        )
    return text


def _defined(text: str, names: dict[str, str], defined: set[str]) -> str:
    """The text with each study id written as "long form (ID)" where it is first used."""
    parts = re.split(r"(\{\{.*?\}\})", text)
    for i, part in enumerate(parts):
        if part.startswith("{{"):
            continue
        for token in re.findall(r"\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*\b", part):
            if token in names and token not in defined:
                defined.add(token)
                long = f"{names[token]} ({token})"
                part = re.sub(rf"\b{re.escape(token)}\b", long, part, count=1)
        parts[i] = part
    return "".join(parts)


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
    #: The qualifier of a claim's card, by the words of the claim: the usual one by default.
    qualifier_of: Callable[[dict], str] = lambda claim: "within the population the data cover"
    #: Every wording of the gap prints a value of a prior study by a mark the ledger lacks.
    gap_invents_mark: bool = False
    #: What the reader of the whole plan finds, from its task: none by default.
    outline_findings: Callable[[dict], list] = lambda task: []
    #: What the reader of the whole paper finds, from its task: none by default.
    whole_findings: Callable[[dict], list] = lambda task: []
    #: The statements the sections said in their own words so far.
    said: dict = field(default_factory=dict)
    #: How many plain sentences the sections have written so far.
    bare: int = 0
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
    #: The method reviewer asks, every round, for an analysis the record does not hold: a major
    #: issue no revision closes, which the researcher decides at sign-off.
    open_major: bool = False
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
    #: The Discussion's plan keeps a paragraph that carries nothing, whatever it is told, until it
    #: is sent back to be revised.
    stubborn_plan: bool = False
    #: The gap is worded from a hypothesis the study deferred until told what a gap is.
    deferred_gap: bool = False
    #: The gap cites a study it can read without what that study found, and rests on none of its
    #: sentences, until told.
    ungrounded_gap: bool = False
    #: The gap calls unknown what its source sentence already answers, until a second reader
    #: says so; then it is narrowed to what the sentence leaves open.
    known_gap: bool = False
    #: Given the hypothesis stage's gaps, the gap names none of them until told.
    unrooted_gap: bool = False
    #: The main conclusion types its hypothesis's verdict until told it is printed by its mark.
    conclusion_verdict: bool = False
    #: The main conclusion is two sentences until told a conclusion is one.
    two_sentence_conclusion: bool = False
    #: The implication leaves its question open until told it is said last.
    open_implication: bool = False
    #: The data report types a hypothesis's verdict until told it is printed by its mark.
    typed_verdict: bool = False
    #: Every Toulmin answer gives each finding its own hypothesis among its data.
    hypothesis_as_data: bool = False
    #: Each other way of telling the story names its key terms in the reverse order, so it is
    #: an option of its own.
    story_options: bool = False
    #: The modifiers the bank reader says apply ("yes"); every other one it says does not.
    bank_yes: tuple[str, ...] = ()
    #: The bank reader names no field of the record for its answers, on every try.
    bank_no_field: bool = False
    #: The fields a "yes" of the bank reader rests on, by modifier (else "results.comparisons").
    bank_where: dict[str, str] = field(default_factory=dict)
    #: The modifiers whose "yes" the second reader does not find borne out.
    bank_refused: tuple[str, ...] = ()
    #: The bank reader keeps its "yes" when the second reader's findings come back.
    bank_insists: bool = False
    #: The threats the threat reader says apply, with no check of the record; every other one it
    #: says does not, on the record's word.
    threats_apply: tuple[str, ...] = ()
    #: The limitations the weigher finds change no claim; every other one may change a claim.
    limits_aside: tuple[str, ...] = ()
    #: The claim types the question reader says the question asks, each read from the whole
    #: question; the analyses whose metric's bank entry is in ``kinds_answered`` answer them.
    question_kinds: tuple[str, ...] = ()
    #: Words of the sentences the reader of rows left out names ("" names none).
    left_out_rows: str = ""
    kinds_answered: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: The statement writer sends only the statements it worded or added, never a fixed one
    #: as it was given.
    only_changed: bool = False
    #: How the author says Data and Methods as prose. "": each fact as it is given (the prose is
    #: the fixed sentences). "reworded": each paragraph's facts in other words that carry them.
    #: "types": a number the facts do not hold, on every try. "drops": without the last fact,
    #: until told.
    prose: str = ""
    #: How the editor of the argued paragraphs answers: "" gives each back as it is.
    reader_edit: str = ""
    #: The reader of that prose finds a fault in every paragraph, each time it reads.
    prose_reader_objects: bool = False
    #: The planner leaves a paragraph out of what it says each paragraph of a code-built plan is
    #: for, until told.
    words_short: bool = False
    calls: list[str] = field(default_factory=list)
    tasks: list[dict] = field(default_factory=list)
    reviews: int = 0
    typed: bool = False


#: Words a sentence may not type for a number the source states.
NUMBER_WORDS = {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"}


def _digit(word: str) -> bool:
    return any(ch.isdigit() for ch in word) or word.lower().strip(",.;") in NUMBER_WORDS


def printed_marks(keys: list[str]) -> str:
    """Each key as a mark; a verdict is said in a clause of its own."""
    return " ".join(
        f"and the hypothesis was {{{{{k}}}}}" if k.endswith(".verdict") else f"{{{{{k}}}}}"
        for k in keys
    )


def _ledger(task: dict) -> dict[str, tuple[str, str]]:
    """Each key the ledger's lines give, with the value it prints and its whole line: a result's
    own key and those of its parts, which stand in its line before what it is ("A1 = −0.139;
    A1.ci = [−0.144, −0.133], its 95% interval (…)")."""
    out = {}
    for line in task.get("ledger", []):
        for part in line.split(" (", 1)[0].split("; "):
            key, found, value = part.partition(" = ")
            if found:
                value = re.split(r", (?:its|the) ", value)[0].removesuffix(" it is taken over")
                out[key] = (value, line)
    return out


def _ledger_keys(task: dict) -> list[str]:
    return list(_ledger(task))


#: The fields of a statement, which a task lists only where they hold something.
OF_A_STATEMENT: dict[str, Any] = {
    **{k: [] for k in ("keys", "sources", "spans", "links_from", "from_gaps")},
    **{k: [] for k in ("analysis_ids", "obligations")},
    **{"hypothesis_id": None, "blocked_reason": None, "approved_text": ""},
}


def with_all_fields(value: Any) -> Any:
    """A task with every field of its statements, empty or not, as this author's code reads
    them."""
    if isinstance(value, list):
        return [with_all_fields(v) for v in value]
    if not isinstance(value, dict):
        return value
    out = {k: with_all_fields(v) for k, v in value.items()}
    if {"statement_id", "type", "text", "status"} <= set(out):
        out = {k: list(v) if isinstance(v, list) else v for k, v in OF_A_STATEMENT.items()} | out
    return out


def _abstract_steps(task: dict, abstract: str) -> list[str]:
    """A step for each sentence of the abstract: the obligatory ones first, then the first other."""
    from logos_writing.style import split_sentences

    steps = [st for m in task["abstract_moves"] for st in m["steps"]]
    first = [st["step"] for st in steps if st["expectation"] == "obligatory"]
    other = next((st["step"] for st in steps if st["expectation"] != "obligatory"), first[0])
    n = len(split_sentences(abstract))
    return (first + [other] * n)[:n]


class Author:
    def __init__(self, role: ModelRole, script: Script):
        self.role = role
        self.script = script

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any):
        task = with_all_fields(
            json.loads(next(m["content"] for m in messages if m["role"] == "user"))
        )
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

    # -- Data and Methods in prose -----------------------------------------------------------
    def _record_prose(self, task: dict) -> dict:
        facts = list(task["facts"])
        how = self.script.prose
        if how == "reworded":
            # The same facts, the first said with a clause before it: every name and value stays.
            facts[0] = "As the record states, " + facts[0][:1].lower() + facts[0][1:]
        elif how == "types":
            facts.append("The analysis was repeated 7 times.")
        elif how == "drops" and not self.repair and "reader_found" not in task:
            facts = facts[:-1] or facts
        return {"sentences": facts}

    def _record_prose_read(self, task: dict) -> dict:
        if self.script.prose_reader_objects:
            return {"added": [{"sentence": 1, "what": "a reason the facts do not give"}]}
        said = " ".join(s["text"] for s in task["sentences"])
        left = [f for f in task["facts"] if f["text"] not in said and f["text"][1:] not in said]
        return {"left_out": [{"fact": f["n"], "what": "the whole fact"} for f in left]}

    # -- the paragraphs edited for their reader ----------------------------------------------
    def _reader_edit(self, task: dict) -> dict:
        """An editor that gives each paragraph back as it is, or edits as its script says."""
        given = [{"text": s["text"], "says": [s["n"]]} for s in task["sentences"]]
        how = self.script.reader_edit
        free = [i for i, s in enumerate(task["sentences"]) if not s.get("fixed")]
        if how == "reworded" and free:
            # The same sentence with a clause before it: every mark, number and name stays.
            text = given[free[0]]["text"]
            given[free[0]]["text"] = "As the section shows, " + text[:1].lower() + text[1:]
        elif how == "types" and free and not self.repair:
            given[free[0]]["text"] += " This was repeated 7 times."
        elif how == "leaves_out" and len(given) > 1:
            given = given[:-1]
        return {"sentences": given}

    # -- a plan code built: what each paragraph is for -----------------------------------------
    def _plan_words(self, task: dict) -> dict:
        steps = [
            {"step": v["step"], "take": True, "reason": "the record gives it something to carry"}
            for v in task.get("venue_steps", [])
            if v["expectation"] != "obligatory"
        ]
        planned = task["paragraphs"]
        if self.script.words_short and not self.repair:
            planned = planned[:-1]
        return {
            "paragraphs": [
                {
                    "paragraph_id": p["paragraph_id"],
                    "job": f"Does what the part {p['slot']} is for.",
                    "adds": f"What {p['paragraph_id']} says.",
                }
                for p in planned
            ],
            **({"steps": steps} if steps else {}),
        }

    # -- the whole paper --------------------------------------------------------------------
    def _outline_read(self, task: dict) -> dict:
        """A reader of the plan that finds what its script planted, else nothing."""
        return {"findings": self.script.outline_findings(task)}

    def _whole_read(self, task: dict) -> dict:
        """A reader that finds what its script planted, else nothing."""
        return {"findings": self.script.whole_findings(task)}

    def _threat_read(self, task: dict) -> dict:
        return {
            "readings": [
                {
                    "threat": t["id"],
                    "applies": "yes" if t["id"] in self.script.threats_apply else "no",
                    "ground": "the record states the design and its analyses",
                    "refs": ["protocol.question"],
                    "direction": "unknown",
                }
                for t in task["threats"]
            ]
        }

    def _threat_read_check(self, task: dict) -> dict:
        return {"verdicts": [{"threat": r["threat"], "reading": "agree"} for r in task["readings"]]}

    def _question_read(self, task: dict) -> dict:
        kinds = self.script.question_kinds
        return {
            "asked": [
                {"claim_type": k, "words": task["question"], "why": "the question asks it"}
                for k in kinds
            ],
            "analyses": [
                {
                    "analysis_id": a["analysis_id"],
                    "metric_entry": a["proposed_entry"] or "",
                    "answers": [
                        k
                        for k in kinds
                        if (a["proposed_entry"] or "") in self.script.kinds_answered.get(k, ())
                    ],
                    "why": "by what its metric measures on which data",
                }
                for a in task["analyses"]
            ],
        }

    def _question_read_check(self, task: dict) -> dict:
        reading = task["reading"]
        items = [k["claim_type"] for k in reading["asked"]]
        items += [a["analysis_id"] for a in reading["analyses"]]
        return {"verdicts": [{"item": i, "agree": True} for i in items]}

    def _left_out_rows(self, task: dict) -> dict:
        """The sentences the reader takes for rows left out: those the script names."""
        said = self.script.left_out_rows
        return {"sentences": [s["n"] for s in task["sentences"] if said and said in s["text"]]}

    def _technique_read(self, task: dict) -> dict:
        """Each technique applies, on the ground of a paragraph of its section."""
        first = {}
        for p in task["plan"]:
            first.setdefault(p["section_id"], p["paragraph_id"])
        return {
            "readings": [
                {
                    "key": t["key"],
                    "applies": "yes" if t["section"] in first else "unclear",
                    "ground": "the paragraph's job takes this step",
                    "refs": [first[t["section"]]] if t["section"] in first else [],
                }
                for t in task["techniques"]
            ]
        }

    def _technique_read_check(self, task: dict) -> dict:
        return {"verdicts": [{"key": r["key"], "agree": True} for r in task["readings"]]}

    def _limit_weigh(self, task: dict) -> dict:
        return {
            "weights": [
                {
                    "statement": sid,
                    "changes": "no" if sid in self.script.limits_aside else "unclear",
                    "why": "no claim rests on what this limitation bears on, by the record",
                }
                for sid in task["weigh"]
            ]
        }

    def _limit_weigh_check(self, task: dict) -> dict:
        return {"verdicts": [{"statement": w["statement"], "agree": True} for w in task["weighed"]]}

    def _gap_read(self, task: dict) -> dict:
        """A second reader that finds no source sentence answering the gap."""
        return {"answered": False, "source": "", "quote": "", "why": "no sentence answers it"}

    def _attribute_read(self, task: dict) -> dict:
        """A second reader that cannot tell the attribute of the two studies apart."""
        return {"answer": "unclear", "basis": "", "why": "the sentences do not say"}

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
    def _gap(self, task: dict, sources: list[str]) -> dict:
        """The gap: what a study it can read found, then what is not known. A script that words
        it from a deferred hypothesis, or without the sentences it rests on, does so until told."""
        if self.script.gap_invents_mark:
            text = "One study found {{kemper-recall}} recall; what the rest would add is not known."
            return {"text": text, "sources": sources[:2], "spans": []}
        if self.script.deferred_gap and "which this study deferred" not in self.told:
            text = (
                "It is not known whether the gain holds when earlier cohorts train and later "
                "cohorts test, because the data have no entry year."
            )
            return {"text": text, "sources": sources[:2], "spans": []}
        found = [x for x in task.get("source_sentences", []) if "alone" in x["text"]]
        if not found:
            text = "No study tested first-semester records against enrolment data under a plan."
            return {"text": text, "sources": sources[:2], "spans": []}
        if self.script.ungrounded_gap and "without what the cited studies found" not in self.told:
            text = "It is not known whether first-semester records add to enrolment data."
            return {"text": text, "sources": [found[0]["source"]], "spans": []}
        text = (
            "Prior studies found that predictions from the first semester alone were less "
            "accurate; it is not known whether first-semester records add to enrolment data."
        )
        if any("GAP1" in f for f in task.get("source_findings", [])):
            text = text.replace(
                "add to enrolment data.",
                "add to enrolment data when only a fifth of students can be flagged.",
            )
        return {"text": text, "sources": [found[0]["source"]], "spans": [found[0]["span_id"]]}

    def _source_check(self, task: dict) -> dict:
        """A second reader: each sentence bears out its statement, but for a script whose gap
        calls unknown what its sentence answers, until the gap is narrowed."""
        checks = []
        for p in task["pairs"]:
            known = (
                self.script.known_gap
                and p["type"] == "gap"
                and "a fifth of students" not in p["statement"]
            )
            checks.append(
                {
                    "statement_id": p["statement_id"],
                    "span_id": p["span_id"],
                    "label": "already_known" if known else "supported",
                    "reason": "The sentence answers it: first-semester predictions were compared."
                    if known
                    else "The sentence says it.",
                }
            )
        return {"checks": checks}

    def _statements(self, task: dict) -> dict:
        out = []
        sources = [s["key"] for s in task["sources"]]
        finding = None
        for s in task["fixed"]:
            text = s["text"]
            if s["statement_id"] == "BG-case":
                # The study's setting, worded in one sentence in the case's words.
                text = re.sub(r"\.\s+(?=\S)", "; ", text.strip())
            if s["type"] == "finding":
                finding = finding or s["statement_id"]
                marks = printed_marks(s["keys"])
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
        rooted = task.get("research_gaps") and not (
            self.script.unrooted_gap and "word it from research_gaps" not in self.told
        )
        out += [
            {
                "statement_id": "GAP1",
                "type": "gap",
                "status": "established",
                **self._gap(task, sources),
                "from_gaps": [task["research_gaps"][0]["gap_id"]] if rooted else [],
                "links_from": [],
                "keys": [],
            }
        ] * cards + [
            # Without the literature cards the only background is the study's own setting, which
            # the fixed statement of the case states: no new background says it again.
            *(
                [
                    {
                        "statement_id": "BG1",
                        "type": "background",
                        "status": "established",
                        "text": "Dropout prediction from administrative records is well studied.",
                        # A background statement cites the papers of the literature
                        # cards, each for a sentence of its own.
                        "sources": [x["key"] for x in task["sources"] if x.get("states")][:2]
                        if cards
                        else [],
                        "spans": [
                            next(
                                y["span_id"]
                                for y in task["source_sentences"]
                                if y["source"] == x["key"]
                            )
                            for x in task["sources"]
                            if x.get("states")
                        ][:2]
                        if cards
                        else [],
                        "links_from": [],
                        "keys": [],
                    },
                ]
                if cards
                else []
            ),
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
                + (
                    ". The gain held in every split"
                    if self.script.two_sentence_conclusion and "is one sentence" not in self.told
                    else ""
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
                "text": "Advisers can plan outreach from the ranking each January, if the gain "
                "holds on later cohorts"
                + (
                    ", but its value for later cohorts remains untested"
                    if self.script.open_implication and "leaves a question open" not in self.told
                    else ""
                )
                + ".",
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
        if self.script.only_changed:
            # Sends only what it worded: each fixed statement it gave back as given is left out.
            given = {s["statement_id"]: s["text"] for s in task["fixed"]}
            out = [x for x in out if given.get(x["statement_id"]) != x["text"]]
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
                    # A conclusion's warrant goes a step past its findings' warrant.
                    "warrant": "When a result holds across planned splits, it bears on the "
                    "practice the question serves."
                    if c["type"] in ("conclusion", "implication")
                    else "The measure answers the question the claim is about.",
                    "warrant_source": None,
                    "backing": c["sources"][:1] or ["lock"],
                    "qualifier": self.script.qualifier_of(c),
                    "rebuttals": [],
                    "from_exchanges": weighty,
                }
            )
        return {"cards": cards}

    def _bank_claims(self, task: dict) -> dict:
        """A reader of the bank's matrix: it takes the first fitting option (a recommendation for
        an implication), and says the record shows no modifier applies, citing the field. A
        script that names no field does so on every try."""
        claims = []
        told = " ".join(task.get("reader_findings") or [])
        for c in task["claims"]:
            options = c["options"]
            pick = None
            if options:
                wanted = "ct.recommendation" if c["type"] == "implication" else "ct.comparative"
                pick = wanted if wanted in options else options[0]
            claims.append(
                {
                    "statement_id": c["statement_id"],
                    "claim_type": pick,
                    "claim_type_reason": "Its words say what the claim asserts." if pick else "",
                    "modifiers": [
                        {
                            "modifier": m["id"],
                            "answer": "yes"
                            if m["id"] in self.script.bank_yes
                            and (
                                self.script.bank_insists
                                or f"{c['statement_id']}: {m['id']}" not in told
                            )
                            else "no",
                            "reason": "The record shows it.",
                            "where": ""
                            if self.script.bank_no_field
                            else self.script.bank_where.get(m["id"], "results.comparisons"),
                        }
                        for m in c["modifiers"]
                    ],
                }
            )
        return {"claims": claims}

    def _bank_claims_check(self, task: dict) -> dict:
        """A second reader that finds borne out every "yes" but the ones its script refuses."""
        return {
            "checks": [
                {
                    "statement_id": i["statement_id"],
                    "modifier": i["modifier"],
                    "holds": i["modifier"] not in self.script.bank_refused,
                    "reason": "the claim's words and the record field given",
                }
                for i in task["items"]
            ]
        }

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
        # Related work that compares positions the study: it says the gap and the objective too.
        positions = [
            s["statement_id"]
            for s in task["statements"]
            if s["type"] in ("gap", "objective")
            and s.get("status") != "blocked"
            and s["statement_id"] in task["placement"]
        ]
        for spec in task["contract"]["rules"]["sections"]:
            sid = spec["section_id"]
            carried = [s for s, home in task["placement"].items() if home == sid]
            if sid == "related_work" and "comparison" in spec["moves"]:
                carried += [x for x in positions if x not in carried]
            sections.append(
                {
                    "section_id": sid,
                    "purpose": spec["guidance"].split(".")[0],
                    "moves": spec["moves"],
                    "statements": carried,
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
                # A limit ends on the claim it bears on: a statement the paragraph has not said.
                claim = next(
                    (
                        x
                        for x, y in statements.items()
                        if y.get("type") in ("conclusion", "finding") and x != st
                    ),
                    st,
                )
                plan.append(
                    {"role": "qualification", "statements": [claim], "keys": [], "cites": []}
                )
            if s.get("type") == "acknowledgment":
                # The objection, then the paper's answer: both carry the acknowledgment; a limit
                # still ends on what of the claim it bears on.
                answer = {"role": "summary", "statements": [st], "keys": [], "cites": []}
                if sid == "limitations":
                    plan.insert(1, answer)
                else:
                    plan.append(answer)
            if n == 1 and pointers:
                # The first sentence that names an exhibit says what it shows: it carries a claim.
                plan[0:0] = [{**x, "statements": [st]} for x in pointers]
            paragraphs.append(
                {
                    "paragraph_id": f"{sid}-{n}",
                    "job": f"Carry {st}.",
                    "adds": f"What {st} says.",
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
                    "adds": "The frame of the section.",
                    "moves": moves[:1],
                    # A Conclusion opens on its point, which the story adds below.
                    "sentences": (
                        pointers
                        or (
                            []
                            if sid == "conclusion" and (task.get("story") or {}).get("main_point")
                            else [topic]
                        )
                    )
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
                # The implication is stated once, last: the paragraph opens on how the model is
                # meant to be used, then the cost of a wrong flag.
                topic = home["sentences"][0]
                topic["statements"] = [bounds[0] if x == claim else x for x in topic["statements"]]
                home["sentences"] += [
                    {"role": "qualification", "statements": [x], "keys": [], "cites": []}
                    for x in bounds[1:]
                ] + [{"role": "summary", "statements": [claim], "keys": [], "cites": []}]
        # A possible reason code words for a finding follows the finding, in its paragraph.
        if sid == "discussion":
            for x, st in statements.items():
                if not x.startswith("EXP-"):
                    continue
                links = set(st.get("links_from") or [])
                home = next((p for p in paragraphs if links & _told(p)), None)
                if home is None or x in _told(home):
                    continue
                for p in paragraphs:
                    p["sentences"] = [y for y in p["sentences"] if x not in y["statements"]]
                paragraphs = [p for p in paragraphs if p["sentences"]]
                home["sentences"].append(
                    {"role": "qualification", "statements": [x], "keys": [], "cites": []}
                )
                # What the skeleton reads beside the reason (an analysis added on the same model)
                # follows it, in its paragraph.
                slot = next((s for s in slots if x in s["statements"]), None)
                for y in slot["statements"][slot["statements"].index(x) + 1 :] if slot else []:
                    if y in _told(home):
                        continue
                    for p in paragraphs:
                        p["sentences"] = [
                            {**z, "statements": [w for w in z["statements"] if w != y]}
                            for z in p["sentences"]
                            if z["statements"] != [y]
                        ]
                    paragraphs = [
                        p for p in paragraphs if any(z["statements"] for z in p["sentences"])
                    ]
                    home["sentences"].append(
                        {"role": "qualification", "statements": [y], "keys": [], "cites": []}
                    )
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
                # A sentence states two limits at most: each further limit of the threat is a
                # sentence of its own after the topic sentence; the deferred ones are one.
                # Limits of one assumption stay in one sentence: the others go first.
                limits = sorted(
                    (
                        x
                        for x in topic["statements"]
                        if statements.get(x, {}).get("type") == "limitation"
                        and not statements.get(x, {}).get("hypothesis_id")
                    ),
                    key=lambda x: not x.startswith("LIM-independence"),
                )
                for n, x in enumerate(limits[2:], start=1):
                    topic["statements"].remove(x)
                    home["sentences"].insert(
                        n, {"role": "evidence", "statements": [x], "keys": [], "cites": []}
                    )
        # One paragraph for each hypothesis of the Results: its finding, then its robustness
        # check, then its values (components, the difference in cases), each a sentence.
        if sid == "results":
            for slot in slots:
                if not slot["slot"].startswith("hypothesis "):
                    continue
                home = next((p for p in paragraphs if slot["statements"][0] in _told(p)), None)
                if home is None:
                    continue
                gone = [
                    p for p in paragraphs if p is not home and _told(p) & set(slot["statements"])
                ]
                paragraphs = [p for p in paragraphs if p not in gone]
                home["sentences"] += [
                    {**x, "role": "evidence" if x["keys"] else "summary"}
                    for p in gone
                    for x in p["sentences"][:1]
                ]
                home["obligations"] += [o for p in gone for o in p["obligations"]]
                planned = {k for x in home["sentences"] for k in x["keys"]}
                values = [k for k in slot.get("values", []) if k not in planned]
                if values:
                    home["sentences"].append(
                        {"role": "evidence", "statements": [], "keys": values, "cites": []}
                    )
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

        def said(role: str, statement: str | None, cites: list[str] = ()) -> dict:
            return {
                "role": role,
                "statements": [statement] if statement else [],
                "keys": [],
                "cites": [] if statement else list(cites)[:1],
            }

        def cited(p: dict) -> list[str]:
            return [c for plan in p["sentences"] for c in plan["cites"]][:1]

        def grown(role: str, p: dict) -> dict:
            # A sentence that develops the paragraph carries what it has not said yet: once the
            # paragraph has stated its statement or cited its source, it defines what the
            # paragraph's words mean.
            if not any(plan["statements"] or plan["cites"] for plan in p["sentences"]):
                return said(role, None, [])
            return {"role": "definition", "statements": [], "keys": [], "cites": []}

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
                # The response paragraph closes the Introduction on the main point.
                # One response paragraph: the question, the objective and the hypotheses, then
                # the main point, last in the Introduction.
                held = {
                    x for slot in slots if slot["slot"] == "response" for x in slot["statements"]
                }
                parts = [p for p in paragraphs if _told(p) & held] or paragraphs[-1:]
                response = parts[0]
                for other in parts[1:]:
                    response["sentences"] += other["sentences"]
                    response["obligations"] += other["obligations"]
                    response["moves"] = list(dict.fromkeys(response["moves"] + other["moves"]))
                paragraphs = [p for p in paragraphs if p not in parts] + [response]
                # The hypotheses in one method sentence, the approach in brief.
                tested = [
                    x
                    for x in response["sentences"]
                    if x["statements"]
                    and all(
                        statements.get(y, {}).get("type") == "hypothesis" for y in x["statements"]
                    )
                ]
                for x in tested[1:]:
                    tested[0]["statements"] += x["statements"]
                    tested[0]["keys"] += x["keys"]
                # The Introduction says what was tested; the verdicts are the Results'.
                for x in tested[:1]:
                    x["keys"] = [k for k in x["keys"] if not k.endswith(".verdict")]
                response["sentences"] = [x for x in response["sentences"] if x not in tested[1:]]
                response["sentences"].append(said("point", point))
        if sid == "conclusion":
            # The claims with their verdicts, the research left open, then what the study
            # learned, which it ends on: the main point, said once, for the question; never the
            # implication.
            if point:
                for q in paragraphs:
                    for x in q["sentences"]:
                        x["statements"] = [y for y in x["statements"] if y != point]
                    q["sentences"] = [
                        x
                        for x in q["sentences"]
                        if x["statements"] or x["keys"] or x["cites"] or x["role"] != "topic"
                    ]
                    # It opens on the first claim it gives with its verdict.
                    if q["sentences"] and q["sentences"][0]["role"] != "topic":
                        q["sentences"][0]["role"] = "topic"
                    if not q["sentences"]:
                        found = [
                            s["statement_id"]
                            for s in task.get("statements", [])
                            if s.get("type") == "finding"
                        ]
                        q["sentences"] = [said("topic", found[0] if found else None)]
            tail = []
            further = [f for f in story.get("further_research") or [] if f]
            if further:
                tail.append(said("further_research", further[0]["statement_id"]))
            if point:
                tail.append(said("summary", point))
            paragraphs[-1]["sentences"] += tail
        # Each paragraph takes its pattern's required slots, in order, and develops its point;
        # every sentence it adds says the paragraph's own statement.
        for p in paragraphs:
            told = {x for plan in p["sentences"] for x in plan["statements"]}
            own = next((x for plan in p["sentences"] for x in plan["statements"]), None)
            slot = next((x for x in slots if told & set(x["statements"])), None)
            shape = (task.get("patterns") or {}).get(slot["slot"]) if slot else None
            for role in (shape or {}).get("required", []):
                roles = [x["role"] for x in p["sentences"]]
                if role in roles or role in ("point", "topic"):
                    continue
                if role == "evidence":
                    # The topic states the finding; the evidence sentence gives its numbers, or
                    # says what the table that holds them shows of it.
                    topic = p["sentences"][0]
                    shown = topic["keys"] or [e["key"] for e in task.get("exhibits", [])][:1]
                    numbers = any(not k.startswith(("fig:", "tab:")) for k in shown)
                    p["sentences"].insert(
                        1, {**said("evidence", None if numbers else own), "keys": shown}
                    )
                    topic["keys"] = []
                else:
                    # Before the claim the paragraph closes on, if it closes on one.
                    end = len(p["sentences"])
                    while end > 1 and p["sentences"][end - 1]["role"] in ("summary", "point"):
                        end -= 1
                    p["sentences"].insert(
                        end,
                        grown(role, p) if role == "qualification" else said(role, own, cited(p)),
                    )
            # A body paragraph develops its point in three sentences at least.
            while len(p["sentences"]) < 3 and "placeholder" not in {
                x["role"] for x in p["sentences"]
            }:
                end = len(p["sentences"])
                while end > 1 and p["sentences"][end - 1]["role"] in (
                    "summary",
                    "point",
                    "significance",
                    "further_research",
                    *(("qualification",) if sid == "limitations" else ()),
                ):
                    end -= 1
                p["sentences"].insert(end, grown("qualification", p))
        # The section reaches the length the journal expects: its paragraphs develop further,
        # each before the claim or story sentences it closes on.
        low = (section["spec"].get("words") or [0])[0]
        grow = [p for p in paragraphs if "placeholder" not in {x["role"] for x in p["sentences"]}]
        closing = ("summary", "point", "significance", "further_research", "consequence")
        if sid == "limitations":
            closing += ("qualification",)  # a limit ends on the claim it bears on
        while grow and sum(len(p["sentences"]) for p in paragraphs) * 10 < low:
            for p in grow:
                own = next((x for plan in p["sentences"] for x in plan["statements"]), None)
                if sid == "conclusion":
                    # The point first, then its limits, before its significance (PP14); never
                    # a limit last.
                    roles = [x["role"] for x in p["sentences"]]
                    at = roles.index("point") + 1 if "point" in roles else 1
                    p["sentences"].insert(
                        min(at, len(roles) - 1) if len(roles) > 1 else 0,
                        grown("qualification", p),
                    )
                    continue
                end = len(p["sentences"])
                while end > 1 and p["sentences"][end - 1]["role"] in closing:
                    end -= 1
                p["sentences"].insert(end, grown("qualification", p))
        if sid == "limitations" and paragraphs:
            # Only the section's last paragraph closes on what of the claim still stands; every
            # other ends on what its own threat bounds, carrying that threat, never the claim.
            claims = {
                x
                for x, y in statements.items()
                if y.get("type") in ("finding", "conclusion", "implication")
            }
            for p in paragraphs[:-1]:
                threat = next((x for x in p["sentences"][0]["statements"] if x not in claims), None)
                kept = []
                for x in p["sentences"]:
                    if set(x["statements"]) & claims:
                        # It carries the threat when no sentence before it did; once the
                        # paragraph has said its threat, it ends on the threat's sentences.
                        said = {y for z in kept for y in z["statements"]}
                        if not threat or threat in said:
                            continue
                        x["statements"] = [threat]
                    kept.append(x)
                p["sentences"] = kept
            last = paragraphs[-1]["sentences"]
            if not set(last[-1]["statements"]) & claims:
                claim = next(
                    (x for x, y in statements.items() if y.get("type") == "conclusion"), None
                )
                if claim:
                    last.append(
                        {"role": "qualification", "statements": [claim], "keys": [], "cites": []}
                    )
        # Every move of the section is made by a paragraph that needs no missing fact.
        writable = [p for p in paragraphs if not p["needs"]]
        made = {m for p in writable for m in p["moves"]}
        if writable:
            writable[-1]["moves"] += [m for m in moves if m not in made]
        if (
            self.script.idle_paragraph
            and sid == "discussion"
            and "does nothing for the argument" not in self.told
        ) or (self.script.stubborn_plan and sid == "discussion" and "revise" not in task):
            paragraphs.append(
                {
                    "paragraph_id": f"discussion-{len(paragraphs) + 1}",
                    "job": "Say what the ranking means for the tutoring team.",
                    "adds": "What the ranking means for the tutoring team.",
                    "moves": [],
                    "sentences": [{"role": "topic"}, {"role": "qualification"}],
                    "obligations": [],
                    "needs": [],
                }
            )
        # A sentence that cites a source rests on its first sentence, unless a statement it
        # carries rests on one already.
        # Each sentence of the section that cites a source rests on a sentence of it no other
        # sentence of the section reports: the next one not yet taken, nor one a statement the
        # section carries rests on.
        spans_of: dict[str, list[str]] = {}
        for x in task.get("source_sentences", []):
            spans_of.setdefault(x["source"], []).append(x["span_id"])
        taken = {
            y
            for p in paragraphs
            for plan in p["sentences"]
            for x in plan.get("statements", [])
            for y in statements.get(x, {}).get("spans", []) or []
        }

        def next_span(key: str) -> str | None:
            # A source whose sentences are all reported already gives none again: the sentence
            # that cites it once more refers back to what was reported.
            span = next((y for y in spans_of.get(key, []) if y not in taken), None)
            if span:
                taken.add(span)
            return span

        cited_so_far: set[str] = set()
        for p in paragraphs:
            for plan in p["sentences"]:
                # A comparison carries this study's claim and rests on the source's sentence.
                if plan.get("cites") and (
                    not plan.get("statements") or plan.get("role") == "comparison"
                ):
                    plan["spans"] = [y for k in plan["cites"] if (y := next_span(k))]
                # A gap is open among the studies reviewed: by its sentence, each is cited.
                if any(
                    statements.get(x, {}).get("type") == "gap" for x in plan.get("statements", [])
                ):
                    missing = [k for k in task.get("reviewed", []) if k not in cited_so_far]
                    plan["cites"] = list(dict.fromkeys([*plan["cites"], *missing]))
                cited_so_far.update(plan.get("cites", []))
        # Every step of the venue that is not obligatory is taken, for what the record gives it.
        steps = [
            {"step": v["step"], "take": True, "reason": "the record gives it a statement to carry"}
            for v in task.get("venue_steps", [])
            if v["expectation"] != "obligatory"
        ]
        return {"paragraphs": paragraphs, **({"steps": steps} if steps else {})}

    def _section(self, task: dict) -> dict:
        contracts = task["contracts"]
        section = task["section"]["section_id"]
        exploratory = {
            k for k, (_, line) in _ledger(task).items() if line.endswith("; exploratory)")
        }
        paragraphs = []
        reported: set[str] = set()
        names = task.get("abbreviations", {})
        defined: set[str] = set()
        # Each writing of a section starts afresh: it may say what an earlier writing said.
        self.script.said[section] = set()
        for c in contracts:
            sentences = []
            for plan in c["sentences"]:
                # At most four keys a sentence: more values belong in a table. Each verdict is
                # stated in a sentence of its own, so two unequal verdicts never share one;
                # hypotheses of one verdict share the sentence that prints it ("H3, H5 and H6
                # were {{H3.verdict}}").
                worded = {k: value for k, (value, _) in _ledger(task).items()}
                by_word: dict[str, list[str]] = {}
                for k in plan["keys"]:
                    if k.endswith(".verdict"):
                        by_word.setdefault(worded.get(k, k), []).append(k)
                verdicts = [ks[:1] for ks in by_word.values()]
                together = {ks[0]: ks for ks in by_word.values() if len(ks) > 1}
                rest = [k for k in plan["keys"] if not k.endswith(".verdict")]
                chunks = [rest[i : i + 4] for i in range(0, len(rest), 4)] + verdicts or [[]]
                # A sentence code writes (its "core") states the result and its verdict, so the
                # writer writes it alone, as told, and states neither again.
                if plan.get("core"):
                    chunks = [rest[:4]]
                for n, keys in enumerate(chunks):
                    marks = printed_marks(keys)
                    if len(keys) == 1 and keys[0] in together:
                        named = [k.removesuffix(".verdict") for k in together[keys[0]]]
                        marks = (
                            f"{', '.join(named[:-1])} and {named[-1]}, which were {{{{{keys[0]}}}}}"
                        )
                    cites = f" [@{'; @'.join(plan['cites'])}]" if plan["cites"] and n == 0 else ""
                    # A deviation's rerun is always called the rerun, an exploratory value
                    # exploratory.
                    rerun = any(re.match(r"D\d+\.", k) for k in keys)
                    explored = any(k in exploratory for k in keys)
                    kind = "rerun as planned" if rerun else "analysis"
                    # A plan's values over several sentences: each sentence opens its own way.
                    # Paragraphs of a section open their own way, never three alike.
                    lead = LEADS[len(paragraphs) % len(LEADS)]
                    opener = (
                        f"{lead} {'exploratory ' if explored else ''}{kind} gives"
                        if n == 0
                        else ("Beside these it reports", "It further records", "Last it lists")[
                            (n - 1) % 3
                        ]
                    )
                    text = (
                        f"{opener} {marks}{cites}"
                        f"{'' if section == 'results' else f' in the {section}'}."
                        if marks or cites
                        else _said(task, plan, self.script.said) or _bare(self.script)
                    )
                    # A Results paragraph opens on what it found, before its numbers.
                    found = {
                        st["statement_id"]
                        for st in task.get("statements", [])
                        if st.get("type") in ("finding", "note")
                    }
                    if (
                        section == "results"
                        and plan is c["sentences"][0]
                        and n == 0
                        and found & set(plan["statements"])
                        and not SHOWED.search(text)
                    ):
                        lead = text[:1].lower() + text[1:] if text[1:2].islower() else text
                        held = HELD[len(paragraphs) % len(HELD)]
                        text = f"{held}, and {lead}"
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
                    # Each sentence of it reports another thing its source states: a source
                    # cited twice is never said twice.
                    states = [
                        st
                        for x in task.get("sources", [])
                        if x["key"] in plan["cites"]
                        for st in x.get("states", [])
                        if st not in reported
                    ]
                    if section == "introduction" and plan["cites"] and states and n == 0:
                        reported.add(states[0])
                        plain = " ".join(w for w in states[0].rstrip(".").split() if not _digit(w))
                        text = f"{plain} [@{plan['cites'][0]}]."
                    # The gap is said in its approved words, with the scope code gave it, and
                    # cites the studies it is open among.
                    gaps = {
                        st["statement_id"]
                        for st in task.get("statements", [])
                        if st.get("type") == "gap"
                    }
                    if n == 0 and gaps & set(plan["statements"]):
                        words = _said(task, plan, self.script.said)
                        if words:
                            text = f"{words.rstrip('.')}{cites}."
                    if plan["role"] == "consequence":
                        span = task["story"]["problem"]["consequence"]["span"]
                        # The span's words, not its run: the setting's sentence already says
                        # the decision in the case's own order.
                        words = f"{span[:1].lower()}{span[1:]}".rstrip(".").split()
                        breaks = iter(("still,", "as yet,", "now,", "here,"))
                        spaced = []
                        for i, w in enumerate(words):
                            if i % 5 == 4:
                                spaced.append(next(breaks, "then,"))
                            spaced.append(w)
                        text = f"Without this answer, the team cannot {' '.join(spaced)}."
                    # The story's own sentences say their statement in its words.
                    told = [
                        st["text"]
                        for st in task.get("statements", [])
                        if st["statement_id"] in plan["statements"]
                    ]
                    if plan["role"] in ("point", "significance", "further_research") and told:
                        text = told[0].strip()
                        if section == "conclusion":  # summed up, not copied
                            clause = text.split(",")[0].split(";")[0].rstrip(".")
                            text = f"In sum, {clause[:1].lower()}{clause[1:]}."
                            if plan["role"] == "point" and "{{" not in text:
                                text = text[:-1] + " by {{A1}}."
                        # An open question is named by its hypothesis's label.
                        labels = [x for x in plan["statements"] if re.fullmatch(r"H\d+", x)]
                        if plan["role"] == "further_research" and labels:
                            text = text[:-1] + f" ({', '.join(labels)})."
                        if section in ("introduction", "conclusion") and plan["role"] == "point":
                            terms = task["story"].get("key_terms", [])[:2]
                            missing = [t for t in terms if t.lower() not in text.lower()]
                            if missing:
                                text = text[:-1] + f", for {' and '.join(missing)}."
                    # A compliant writer reads a result it could not settle: which way the
                    # estimate went, and why that does not settle it.
                    # A possible reason code worded is said as it gives it.
                    reason = any(x.startswith("EXP-") for x in plan["statements"])
                    if reason and told and n == 0:
                        text = told[0].strip()
                    unsettled = {
                        st["statement_id"]
                        for st in task.get("statements", [])
                        if st.get("type") == "finding" and st.get("status") != "supported"
                    }
                    if (
                        section == "discussion"
                        and plan["role"] == "qualification"
                        and set(plan["statements"]) & unsettled
                        and n == 0
                        and not reason
                    ):
                        text = text.rstrip(".") + next(_UNSETTLED)
                    # A warrant no source states is the study's assumption.
                    if any(x.startswith("W-") for x in plan["statements"]) and n == 0:
                        text = f"We assume that {text[:1].lower()}{text[1:]}"
                    if self.script.typed_number and not self.script.typed:
                        self.script.typed = True
                        text = text[:-1] + " with a gain of 0.1113."
                    # A compliant writer keeps the locked key terms word for word, whatever
                    # wording a statement it carries was approved in.
                    text = _locked(text, task.get("story", {}).get("key_terms", []))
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
                    # It carries the planned statement that states the condition.
                    held = [
                        st["statement_id"]
                        for st in task.get("statements", [])
                        if oid in st.get("obligations", [])
                        and any(st["statement_id"] in x["statements"] for x in c["sentences"])
                    ]
                    sentences.insert(
                        1,
                        {
                            "text": f"The study is limited: {conditions[oid].rstrip('.')}.",
                            "role": "qualification",
                            "statements": held[:1],
                        },
                    )
            # A section says what its plan gives it: it is never padded to a word count.
            padding: list[dict] = []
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
        # No more than two sentences of a section open alike: a later one opens its own way.
        from logos_writing.paper import SAME_OPENINGS, opening_of

        seen: dict[str, int] = {}
        turns = iter(TURNS)
        for p in paragraphs:
            for x in p["sentences"]:
                words = opening_of(x["text"])
                seen[words] = seen.get(words, 0) + 1
                if words and seen[words] > SAME_OPENINGS:
                    text = x["text"]
                    low = text[:1].lower() + text[1:] if text[1:2].islower() else text
                    x["text"] = f"{next(turns, 'Still,')} {low}"
        # A term the paper must explain ends the sentence the plan has define it, with what it
        # means.
        threads = task.get("threads", {})
        for p in paragraphs:
            for d in threads.get(p["paragraph_id"], {}).get("define", []):
                at = d["sentence"] - 1
                if at >= len(p["sentences"]):
                    continue
                text = p["sentences"][at]["text"]
                if d["term"].lower() not in text.lower():
                    means = d["means"][:1].lower() + d["means"][1:]
                    p["sentences"][at]["text"] = (
                        text.rstrip(".") + f", as judged by {d['term']}, {means.rstrip('.')}."
                    )
        # An abbreviation is defined where the reader first meets it.
        for sentence in (s for p in paragraphs for s in p["sentences"]):
            sentence["text"] = _defined(sentence["text"], names, defined)
        # A writer given the bank's steps names, for each sentence, the first step of its
        # paragraph's moves, as the trace asks.
        if task.get("bank"):
            steps = {m["move"]: [x["step"] for x in m["steps"]] for m in task["bank"]["moves"]}
            moves = {c["paragraph_id"]: c["moves"] for c in contracts}
            for p in paragraphs:
                own = [x for m in moves.get(p["paragraph_id"], []) for x in steps.get(m, [])]
                for x in p["sentences"]:
                    x["step"] = own[0] if own else ""
        return {"paragraphs": paragraphs}

    def _synthesis(self, task: dict) -> dict:
        """Each card set beside the first hypothesis, on the first of its atoms; its direction
        is read from its first finding, and is not reported without one."""
        first = task["hypotheses"][0]["hypothesis_id"]
        cards = list(dict.fromkeys(a["card_id"] for a in task["atoms"]))
        found = {
            card: next(
                (
                    a["atom_id"]
                    for a in task["atoms"]
                    if a["card_id"] == card and a.get("kind") == "finding" and a.get("quote")
                ),
                "n/r",
            )
            for card in cards
        }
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
                    "finding": found[card],
                    "direction": "same" if found[card] != "n/r" else "n/r",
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
                {
                    "text": "The result holds for this one school only, and is still to be "
                    "tested on later students.",
                    "statements": given[-1:],
                },
            ]
        }

    def _front(self, task: dict) -> dict:
        terms = task.get("key_terms") or ["student dropout"]
        gap = task.get("gap", "").rstrip(".")
        # The abstract opens on who needs to know what, never on a measure; the key term
        # comes later in the sentence.
        start = (
            "Advisers who decide each term which students to contact first need to know, for "
            + (
                f"{terms[0]}, {gap[:1].lower()}{gap[1:]}. "
                if gap
                else f"{terms[0]}, whether the first-semester record adds to enrolment data. "
            )
        ) + (
            "We compared early-warning models of student dropout under a locked plan. "
            "The difference in recall from adding the first-semester record was {{A1}} "
            "{{A1.ci}}, and the hypothesis that it would raise recall was {{H1.verdict}}."
        )
        # Each verdict in its own clause, with what its hypothesis was.
        for line in task.get("ledger", []):
            key, _, value = line.partition(" = ")
            if key.endswith(".verdict") and key != "H1.verdict" and "deferred" not in value:
                name = key.split(".")[0].lower()
                start += f" The planned hypothesis on {name} was {{{{{key}}}}}."
        abstract = " ".join(_pad([start], task["abstract_words"][0] + 5))
        return {
            "title": _locked(
                f"Early prediction of student dropout from first-semester records: {terms[0]}",
                terms,
            ),
            "abstract": _locked(abstract, terms),
            # Phrases the paper uses: a keyword is how a reader finds what it is about.
            "keywords": ["student dropout", "early warning", *terms[:1]],
            **(
                {"abstract_steps": _abstract_steps(task, _locked(abstract, terms))}
                if task.get("abstract_moves")
                else {}
            ),
        }

    # -- a section and an abstract written free ------------------------------------------------
    def _free_section(self, task: dict) -> dict:
        """A writer that says each statement it is given in its approved words, cites a study
        each statement rests on, and joins them two and three to a paragraph."""
        # The supplement's tables are named to it, so a section can point the reader to one.
        assert all(
            t["name"].startswith("Supplementary Table S") for t in task["supplementary_tables"]
        )
        # A section that carries a locked claim is given its argument: warrant, qualifier and
        # rebuttals from the frozen graph, never as ids alone.
        for a in task.get("arguments", []):
            assert a["claim"] in {s["statement_id"] for s in task["statements"]}
            assert "qualifier" in a and "backing" not in a
        if task["section"]["heading"] == "Discussion":
            assert task.get("arguments"), "the Discussion is given the argument of its claims"
        said = []
        for s in task["statements"]:
            text = (s.get("approved_text") or s.get("text") or "").strip()
            if not text:
                continue
            if s.get("sources") and "[@" not in text:
                text = text.rstrip(".") + f" [@{s['sources'][0]}]."
            said.append({"text": text, "statements": [s["statement_id"]]})
        while len(said) < 2:
            said.append({"text": _filler(), "statements": []})
        steps = [x["step"] for m in task.get("moves") or [] for x in m["steps"]][:1] or ["step"]
        cut = [said[n : n + 2] for n in range(0, len(said), 2)]
        if len(cut) > 1 and len(cut[-1]) < 2:
            last = cut.pop()
            cut[-1] = cut[-1] + last
        return {"paragraphs": [{"steps": steps, "sentences": p} for p in cut], "left_out": []}

    def _given_back(self, written: dict) -> dict:
        """The writing as it went back: of a section, its first paragraph written out and each
        other one kept by its number; an abstract, whole."""
        first, *others = written.get("paragraphs") or [None]
        if first is None:
            return written
        assert [p["number"] for p in others] == list(range(2, len(others) + 2))
        return {
            "paragraphs": [
                {"steps": first["steps"], "sentences": first["sentences"]},
                *({"keep": p["number"]} for p in others),
            ],
            "left_out": [],
        }

    def _answer(self, task: dict) -> dict:
        return self._given_back(task["written"])

    def _final(self, task: dict) -> dict:
        return self._given_back(task["written"])

    def _mend(self, task: dict) -> dict:
        return self._given_back(task["written"])

    def _stitch(self, task: dict) -> dict:
        return task["written"]

    def _notes_read(self, task: dict) -> dict:
        return {"not_followed": []}

    def _free_abstract(self, task: dict) -> dict:
        from logos_writing.style import split_sentences

        # The abstract is told whom the results are of: the population and whom it left out.
        assert task["population"] and ";" in task["population"], task.get("population")
        return {
            "sentences": split_sentences(self._front({**task, "abstract_moves": None})["abstract"])
        }

    def _readback(self, task: dict) -> dict:
        claims = []
        method = re.search(r"<(results-\d+\.s\d+)>", task["draft"])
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
        # each section is read by its own call
        mine = f"{task['read_section']}-"
        return {"claims": [c for c in claims if c["sentence_id"].startswith(mine)]}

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
                    .replace("analysis gives", "analysis now gives")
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

        # The reviewer's blocking comment falls on the Discussion; where the revision is to
        # interpret the Results, on the Results, so the revision has them to rewrite.
        blocked = "results" if self.script.revision_interprets else "discussion"
        if task["pass"] == "A" and task["block"] == blocked and lines:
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
        if self.script.open_major and task["pass"] == "A" and task["block"] == "results" and lines:
            issues.append(
                {
                    **raised(
                        *lines[0], "major", "Report how well the ranking is calibrated by group."
                    ),
                    "needs": "record",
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
        # A paragraph with no step to name gets its scope said instead, so the patch changes it.
        for p, before in zip(paragraphs, task["paragraphs"], strict=True):
            if (p["paragraph_id"] in named or whole) and p == before and p["sentences"]:
                first = p["sentences"][0]["text"]
                low = first if first[1:2].isupper() else first[:1].lower() + first[1:]
                p["sentences"] = [
                    {**p["sentences"][0], "text": f"Within the evaluated data, {low}"},
                    *p["sentences"][1:],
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
