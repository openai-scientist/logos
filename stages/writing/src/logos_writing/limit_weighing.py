"""Which limitations could change a claim of the paper, weighed before the paper is planned.

A Limitations section that states every limit at the same length tells the reader nothing about
which ones matter (Ioannidis 2007: limitations are rarely acknowledged in proportion). STROBE asks
for the direction and size of each potential bias. So each limitation of the locked claims is
weighed by one criterion: if it holds, could a claim of the paper change (be reversed, removed or
materially weakened), which way would it move the result, and what would resolve it. A reader who
did not weigh them checks every limit weighed as changing no claim; one it does not bear out stays
in the Limitations. The limits that could change a claim, or may, are the Limitations; the rest
are listed in a supplementary table, each with why it changes none, so nothing the record shows
is hidden.

Code keeps some limits in the Limitations whatever the weighing says: the part of the question
the study does not answer, a claim the record withholds, any limit a claim's argument rests on
(its card names it, or a kept statement links from it), and any limit the researcher names in a
comment at the claims lock. The researcher approves
the split; a limit weighed as able to change a claim is never moved to the table.
"""

from __future__ import annotations

import json
import re
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field

#: The supplementary table that lists the limits that change no claim.
ASIDE_TABLE = "Supplementary Table S7"

WEIGH = """\
You weigh the limitations of a study as a methodologist would before its paper is planned. For
each limitation, say whether, if it holds, it could change a claim the paper makes:
- "yes" when it could reverse, remove or materially weaken a claim: name the claims in
  "bears_on";
- "no" when no claim would change: say in "why" what each claim rests on that the limitation
  does not touch, or how small its effect is beside the estimate and its interval, from the
  record;
- "unclear" when the record cannot say.
Give "direction": which way it would move the result if it holds (toward no effect, away from
it, either way, or "unknown"); "size": how large the move could be beside the estimate and its
interval, from the record (a bound the record computes, such as an E-value, cited by its ledger
key; or how the limit compares with the interval), or "unknown" when the record cannot say; and
"remedy": what analysis or data would resolve it. Read the
claims, the ledger and the threat table; never what you know of other studies. A limit is weighed
by what it does to the claims, not by how often such limits are mentioned. "threat": the id of
the threat of "threats" the limitation is a case of (a condition of the data that is how that
threat would act here), or "" when it is a case of none; the threat's mechanism then says which
way it would move the result. "researcher_comments",
when given, are what the researcher said at the claims lock: weigh by their reasons where the
record bears them out. "weigh" names the limitations asked of you; the others are given so you
see what else the study states, and another reader weighs them. A supplementary table prints
"why", "size" and "remedy" as you write them, for readers told of no statement id: name a claim
there by what it states (the comparison, the estimate), and use ids only in "statement" and
"bears_on"."""

SECOND_WEIGH = """\
You check another reader's weighing of a study's limitations against the same record, as a
second methodologist who did not write it. For each limitation weighed as changing no claim, say
whether the record bears that out: "agree" when nothing in the claims or the record shows the
limitation could reverse, remove or materially weaken one; "disagree" when it could, or when the
reason given is not in the record. Say why, from the record, in one or two sentences. Give a
verdict on every one of them, none left out."""


#: How many limitations one reader weighs: each is weighed against the claims and the record, so
#: they are read in parts, at once (23 limits in one answer took 64 to 73 seconds a lock).
LIMITS_A_CALL = 6


class LimitWeight(BaseModel):
    statement: str = Field(description="The limitation's statement id")
    changes: Literal["yes", "no", "unclear"]
    bears_on: list[str] = Field(default_factory=list, description="Claim statement ids")
    direction: str = Field(default="", max_length=300)
    size: str = Field(default="", max_length=300)
    remedy: str = Field(default="", max_length=300)
    why: str = Field(default="", max_length=500)
    threat: str = Field(default="", description="The id of the threat it is a case of, or ''")


class LimitWeighing(BaseModel):
    weights: list[LimitWeight]


class WeighVerdict(BaseModel):
    statement: str
    agree: bool
    why: str = Field(default="", max_length=400)


class SecondWeighing(BaseModel):
    ENTRIES: ClassVar = ("verdicts", "statement")

    verdicts: list[WeighVerdict]


#: Claim types a limitation may bear on.
CLAIMS = ("finding", "conclusion", "implication", "comparison")
#: Limits the Limitations always state: the part of the question the study does not answer, and
#: a claim the record withholds.
ALWAYS = ("LIM-question-scope",)
ALWAYS_PREFIX = ("LIM-claim-",)


def kept_by_code(entries: list[dict[str, Any]], cards: dict[str, Any]) -> set[str]:
    """The limits the Limitations state whatever the weighing: those code always keeps, and those
    a claim's argument rests on (its Toulmin card names it, as data, qualifier or rebuttal, or a
    kept statement links from it)."""
    limits = {e["statement_id"] for e in entries if e["type"] == "limitation"}
    kept = {s for s in limits if s in ALWAYS or s.startswith(ALWAYS_PREFIX)}
    for e in entries:
        if e["type"] != "limitation":
            kept |= limits & set(e.get("links_from") or [])
    for card in cards.values():
        named = card.model_dump_json() if hasattr(card, "model_dump_json") else str(card)
        kept |= {s for s in limits if re.search(rf"(?<![\w-]){re.escape(s)}(?![\w-])", named)}
    return kept


def named_by_researcher(limits: list[str], comments: list[Any]) -> set[str]:
    """The limits a researcher's comment at the claims lock names by id: the researcher keeps
    them in the Limitations, whatever the weighing says."""
    said = json.dumps(list(comments), default=str)
    return {s for s in limits if re.search(rf"(?<![\w-]){re.escape(s)}(?![\w-])", said)}


def weigh_problems(
    out: LimitWeighing, limits: list[str], claims: set[str], threats: set[str] = frozenset()
) -> list[str]:
    """Each limitation weighed once; a "yes" names the claims it bears on; a "no" says why; a
    threat it is a case of is one of the threats given."""
    said = [w.statement for w in out.weights]
    problems = [f"weigh {s}" for s in limits if s not in said]
    problems += [f"{s} is not one of the limitations given" for s in said if s not in limits]
    problems += [f"{s} is weighed twice" for s in dict.fromkeys(said) if said.count(s) > 1]
    for w in out.weights:
        if w.changes == "yes" and not w.bears_on:
            problems.append(f"{w.statement}: name in bears_on the claims it could change")
        unknown = [c for c in w.bears_on if c not in claims]
        if unknown:
            problems.append(f"{w.statement}: {', '.join(unknown)} is no claim of the paper")
        if w.changes == "no" and len(w.why.split()) < 6:
            problems.append(f"{w.statement}: say why no claim would change, from the record")
        if w.threat and w.threat not in threats:
            problems.append(f"{w.statement}: {w.threat} is not one of the threats given")
        # What a limit weighed as changing no claim says of itself is printed in the
        # supplementary table, where a statement's id names nothing a reader was told of.
        if w.changes == "no":
            for name, words in (("why", w.why), ("remedy", w.remedy), ("size", w.size)):
                ids = printed_ids(words, [*limits, *sorted(claims)])
                if ids:
                    problems.append(
                        f"{w.statement}: {name} names {', '.join(ids)} by id, and the "
                        "supplementary table prints it as written: say what that statement "
                        "states (the comparison, the estimate) in words"
                    )
    return problems


def printed_ids(words: str, ids: list[str]) -> list[str]:
    """The statement ids a text names as words of their own ("F1 compares …")."""
    return [s for s in ids if re.search(rf"(?<![\w-]){re.escape(s)}(?![\w-])", words or "")]


def weigh_limits(
    ask,
    ctx,
    entries: list[dict[str, Any]],
    cards: dict[str, Any],
    ledger_lines: list[str],
    threats: list[dict[str, Any]],
    comments: list[Any] = (),
    together=lambda jobs: [job() for job in jobs],
) -> tuple[list[dict[str, Any]], list[str]]:
    """The weighing of each limitation of the locked statements (``entries``, as the lock keeps
    them) and the limits that may go to the supplementary table: those weighed as changing no
    claim, borne out by a second reader, and not kept by code. ``ask``: the stage's structured
    call; ``together``: how the parts are read, at once in a run; ``comments``: the researcher's
    comments at the claims lock, which the weighing reads, and a limit they name stays in the
    Limitations. Empty with fewer than two limitations: there
    is nothing to set beside another."""
    limits = [e for e in entries if e["type"] == "limitation" and e.get("label") != "OUT"]
    if len(limits) < 2:
        return [], []
    claims = [e for e in entries if e["type"] in CLAIMS and e.get("label") != "OUT"]
    ids = [e["statement_id"] for e in limits]
    claim_ids = {e["statement_id"] for e in claims}
    threat_ids = {t["threat"] for t in threats if t.get("threat")}
    task = {
        "kind": "limit_weigh",
        "limitations": [
            {"statement_id": e["statement_id"], "text": e.get("text", "")} for e in limits
        ],
        "claims": [
            {
                "statement_id": e["statement_id"],
                "type": e["type"],
                "text": e.get("approved_text") or e.get("text", ""),
            }
            for e in claims
        ],
        "threats": threats,
        "ledger": ledger_lines,
        **({"researcher_comments": list(comments)} if comments else {}),
    }
    weights: dict[str, LimitWeight] = {}
    verdicts: dict[str, WeighVerdict] = {}

    def read(k: int, mine: list[str]) -> tuple[list[LimitWeight], list[WeighVerdict]]:
        first, _ = ask(
            ctx,
            f"limit-weigh-{k}",
            role="stage",
            system=WEIGH,
            task={**task, "weigh": mine},
            schema=LimitWeighing,
            check=lambda o, final: weigh_problems(o, mine, claim_ids, threat_ids),
        )
        weighed = {w.statement: w for w in first.weights if w.statement in mine}
        minor = [s for s, w in weighed.items() if w.changes == "no"]
        if not minor:
            return list(weighed.values()), []
        second, _ = ask(
            ctx,
            f"limit-weigh-check-{k}",
            role=ctx.settings.verify_model_role,
            system=SECOND_WEIGH,
            task={
                **task,
                "kind": "limit_weigh_check",
                "weighed": [weighed[s].model_dump(mode="json") for s in minor],
            },
            schema=SecondWeighing,
            check=lambda o, final: [
                f"give a verdict on {s}"
                for s in minor
                if s not in {v.statement for v in o.verdicts}
            ],
        )
        return list(weighed.values()), list(second.verdicts)

    parts = [ids[n : n + LIMITS_A_CALL] for n in range(0, len(ids), LIMITS_A_CALL)]
    jobs = [lambda k=k, mine=mine: read(k, mine) for k, mine in enumerate(parts, 1)]
    for got, second_read in together(jobs):
        weights |= {w.statement: w for w in got}
        verdicts |= {v.statement: v for v in second_read}
    kept = kept_by_code(entries, cards) | named_by_researcher(ids, comments)
    rows, aside = [], []
    for s in ids:
        w = weights.get(s)
        v = verdicts.get(s)
        changes = w.changes if w is not None else "unclear"
        if changes == "no" and not (v and v.agree):
            changes = "unclear"
        goes = changes == "no" and s not in kept
        if goes:
            aside.append(s)
        rows.append(
            {
                "statement": s,
                "changes": changes,
                "weighed": w.changes if w is not None else None,
                "bears_on": list(w.bears_on) if w is not None else [],
                "direction": w.direction if w is not None else "",
                "size": w.size if w is not None else "",
                "remedy": w.remedy if w is not None else "",
                "why": (w.why if w is not None else "")
                if changes != "unclear" or v is None
                else v.why,
                "second_reader": "agree" if v and v.agree else "disagree" if v else "none",
                "threat": w.threat if w is not None and w.threat in threat_ids else "",
                "kept_by_code": s in kept,
                "place": "supplement" if goes else "limitations",
            }
        )
    return rows, aside


#: What the Limitations say of that table, in code's words where their writer names it nowhere.
ASIDE_POINTER = (
    f"{ASIDE_TABLE} lists the limitations weighed as changing no claim, each with why it "
    "changes none."
)


def aside_problems(section_id: str, texts: list[str], aside: list[Any]) -> list[str]:
    """The Limitations name the supplementary table that lists the limits that change no claim,
    so a reader knows they were weighed and where they are."""
    if section_id != "limitations" or not aside or any(ASIDE_TABLE in t for t in texts):
        return []
    return [
        f"limitations: name {ASIDE_TABLE} in one sentence of the last paragraph, which lists, "
        "each with why, the limitations weighed as changing no claim"
    ]
