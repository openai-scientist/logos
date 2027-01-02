"""The paper's argument as a plan the researcher reviews (the first workspace of the writing
stage): what the paper may claim and on what grounds, before any word of it is written.

Every item comes from what the run already holds. The record gives the question, the hypotheses
and the evidence; the run infers the claims, their reasons and warrants, and the objections the
debate raised and how they were answered. An inferred item says which parts of the record it
rests on, and stays a proposal until the researcher accepts, rewords or drops it at the lock.
Evidence is never written here: an evidence item is a ledger key, printed by code.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, get_args

from pydantic import BaseModel, Field

from logos_writing.argument import Exchange, Graph, Statement, ToulminCard
from logos_writing.paper import known_part, own_words
from logos_writing.tokens import token_keys

Role = Literal[
    "question",
    "gap",
    "claim",
    "reason",
    "evidence",
    "warrant",
    "objection",
    "response",
    "limitation",
    "contribution",
    "hypothesis",
]

#: The role each kind of statement plays in the argument. A note is a reason only where a card
#: rests a claim on it; background, objectives and assumptions frame the paper but argue nothing.
ROLE_OF: dict[str, Role] = {
    "question": "question",
    "gap": "gap",
    "hypothesis": "hypothesis",
    "finding": "reason",
    # A prior study's result set beside a finding: support from outside the study.
    "comparison": "reason",
    "conclusion": "claim",
    "implication": "contribution",
    "limitation": "limitation",
}
#: Debate outcomes that put an objection in the plan: a challenge answered, one conceded, and one
#: left open (which the plan then shows without a response). A question the record closed
#: without a challenge raised none.
ANSWERED = ("answered", "conceded", "undecided")


class PlanItem(BaseModel):
    item_id: str  # the plan's own id ("claim:C1"), never an id of the record
    role: Role
    text: str
    rests_on: list[str] = Field(default_factory=list)  # record ids, ledger keys, statement ids
    origin: Literal["record", "inferred"]
    status: Literal["proposed", "accepted", "edited", "dropped"] = "proposed"
    decided_by: str | None = None


class PlanRelation(BaseModel):
    kind: Literal[
        "motivates",
        "answered_by",
        "supports",
        "licenses",
        "challenges",
        "addressed_by",
        "qualified_by",
    ]
    source: str
    target: str
    status: Literal["proposed", "accepted", "dropped"] = "proposed"


class RuleResult(BaseModel):
    rule: str  # a short name; the plan documents map it to the product's rule codes
    kind: Literal["H", "M"]
    passed: bool
    detail: str = ""


class ArgumentPlan(BaseModel):
    plan_id: str
    version: int  # one more each time the plan is built again after the lock sends it back
    erp_snapshot: str  # the record's id, version and checksum, as the run received it
    central: str | None  # the item of the paper's main claim
    items: list[PlanItem]
    relations: list[PlanRelation]
    report: list[RuleResult] = Field(default_factory=list)
    #: The researcher's decisions that could not be applied, each with its reason.
    refused: list[str] = Field(default_factory=list)

    def item(self, item_id: str) -> PlanItem | None:
        return next((i for i in self.items if i.item_id == item_id), None)


def id_of(role: str, ref: str) -> str:
    return f"{role}:{ref}"


def build_plan(
    plan_id: str,
    version: int,
    erp_snapshot: str,
    statements: dict[str, Statement],
    cards: list[ToulminCard],
    exchanges: list[Exchange],
    graph: Graph,
    message: str | None,
    ledger: set[str],
    known: set[str],
    cards_reached: bool,
    readable: set[str] = frozenset(),
    held_gaps: dict[str, str] | None = None,
) -> ArgumentPlan:
    """The plan from the locked statements, the Toulmin cards, the debate and the graph.
    ``ledger``: the keys of the evidence ledger. ``known``: every id of the record an item may
    rest on. ``cards_reached``: whether literature cards reached the run (without them no gap is
    stated, so none is asked for). ``held_gaps``: the gaps held back, each with why."""
    items: list[PlanItem] = []
    relations: list[PlanRelation] = []
    of_statement: dict[str, str] = {}
    data = {d for card in cards for d in card.data}
    for s in statements.values():
        role = ROLE_OF.get(s.type) or (
            "reason" if s.type == "note" and s.statement_id in data else None
        )
        if role is None:
            continue
        item_id = id_of(role, s.statement_id)
        of_statement[s.statement_id] = item_id
        record = s.origin == "record" or s.type in ("question", "hypothesis")
        items.append(
            PlanItem(
                item_id=item_id,
                role=role,
                text=s.approved_text or s.text,
                rests_on=[*s.keys, *s.links_from, *s.sources] or [s.statement_id],
                origin="record" if record else "inferred",
            )
        )
    evidence: set[str] = set()
    for card in cards:
        claim = of_statement.get(card.claim_id)
        if claim is None:
            continue
        warrant = id_of("warrant", card.claim_id)
        items.append(
            PlanItem(
                item_id=warrant,
                role="warrant",
                text=card.warrant,
                rests_on=[card.claim_id, *card.backing],
                origin="inferred",
            )
        )
        relations.append(PlanRelation(kind="licenses", source=warrant, target=claim))
        for d in card.data:
            if d in of_statement and d != card.claim_id:
                relations.append(
                    PlanRelation(kind="supports", source=of_statement[d], target=claim)
                )
            elif d in ledger and not d.endswith((".ci", ".lo", ".hi")):
                if d not in evidence:
                    evidence.add(d)
                    items.append(
                        PlanItem(
                            item_id=id_of("evidence", d),
                            role="evidence",
                            text=f"{{{{{d}}}}}",
                            rests_on=[d],
                            origin="record",
                        )
                    )
                relations.append(
                    PlanRelation(kind="supports", source=id_of("evidence", d), target=claim)
                )
    for x in exchanges:
        claim = of_statement.get(x.claim_id)
        if claim is None or x.outcome not in ANSWERED:
            continue
        objection = id_of("objection", x.exchange_id)
        items.append(
            PlanItem(
                item_id=objection,
                role="objection",
                text=x.challenge or x.question,
                rests_on=list(x.challenge_grounds) or [x.claim_id],
                origin="inferred",
            )
        )
        relations.append(PlanRelation(kind="challenges", source=objection, target=claim))
        # A concession answers by narrowing the claim: its words are the response.
        answer = x.qualifier if x.outcome == "conceded" else (x.reply or x.ruling)
        if answer:
            response = id_of("response", x.exchange_id)
            items.append(
                PlanItem(
                    item_id=response,
                    role="response",
                    text=answer,
                    rests_on=list(x.reply_grounds) or [x.exchange_id],
                    origin="inferred",
                )
            )
            relations.append(PlanRelation(kind="addressed_by", source=objection, target=response))
            if x.outcome == "conceded":
                relations.append(PlanRelation(kind="qualified_by", source=claim, target=response))
    question = next((of_statement[s] for s in statements if statements[s].type == "question"), None)
    for s in statements.values():
        if s.type == "gap" and question:
            relations.append(
                PlanRelation(kind="motivates", source=of_statement[s.statement_id], target=question)
            )
    central = of_statement.get(message) if message else None
    if question and central:
        relations.append(PlanRelation(kind="answered_by", source=question, target=central))
    plan = ArgumentPlan(
        plan_id=plan_id,
        version=version,
        erp_snapshot=erp_snapshot,
        central=central,
        items=items,
        relations=relations,
    )
    plan.report = plan_report(
        plan, graph, cards_reached, known | {x.exchange_id for x in exchanges}, readable, held_gaps
    )
    return plan


class Decision(BaseModel):
    """The researcher's decision on one part of the plan: keep it, reword it or drop it."""

    drop: bool = False
    text: str = ""
    negation: str = ""  # a reworded conclusion or implication, turned into its opposite
    #: With a bank snapshot: the claim's bank claim type and the modifiers that apply to it, as
    #: the researcher decides them where the record does not (logos spec 11, WB-402 ``person``).
    claim_type: str = ""
    modifiers: dict[str, bool] = Field(default_factory=dict)

    def bank_only(self) -> bool:
        """It decides only the bank reading: the part itself is neither kept nor changed by it."""
        return (
            bool(self.claim_type or self.modifiers)
            and not self.drop
            and not self.text.strip()
            and not self.negation.strip()
        )


def drop_item(plan: ArgumentPlan, item_id: str) -> list[str]:
    """Drop a part and every relation it is in, with the parts that exist only for it: a claim's
    warrant and the objections to it, and an objection's responses. Returns the parts dropped."""
    live = [r for r in plan.relations if r.status != "dropped"]
    gone = [item_id]
    gone += [r.source for r in live if r.target == item_id and r.kind in ("licenses", "challenges")]
    gone += [r.target for r in live if r.source in gone and r.kind == "addressed_by"]
    for i in plan.items:
        if i.item_id in gone:
            i.status = "dropped"
    for r in plan.relations:
        if r.source in gone or r.target in gone:
            r.status = "dropped"
    return gone


def apply_decisions(
    plan: ArgumentPlan,
    decisions: dict[str, Decision],
    check: Callable[[PlanItem, Decision], list[str]],
    by: str,
) -> list[str]:
    """Apply the researcher's decisions to the plan and return the parts dropped. What the record
    states and the evidence are never reworded or dropped here: they change only in the record.
    A rewording is taken only when ``check`` finds nothing wrong with it; otherwise it is refused
    with the reason, and the part keeps its words."""
    dropped: list[str] = []
    for item_id, d in decisions.items():
        item = plan.item(item_id)
        if item is None:
            plan.refused.append(f"{item_id}: no such part in this plan")
            continue
        if (d.drop or d.text.strip()) and (item.origin == "record" or item.role == "evidence"):
            plan.refused.append(
                f"{item_id}: the record states it; it changes only in the record, on the "
                "experiment side"
            )
            continue
        if d.drop:
            gone = drop_item(plan, item_id)
            for i in plan.items:
                if i.item_id in gone:
                    i.decided_by = by
            dropped += gone
            continue
        elif d.text.strip():
            problems = check(item, d)
            if problems:
                plan.refused += problems
                continue
            item.text, item.status = d.text.strip(), "edited"
        else:
            item.status = "accepted"
        item.decided_by = by
    return dropped


def as_decided(exchanges: list[Exchange], plan: ArgumentPlan) -> list[Exchange]:
    """The debate as the researcher left it at the lock: an objection they dropped is gone, and
    an answer they reworded is the paper's answer, resting on the values it prints. Before, only
    a dropped objection reached the paper: a reworded answer was taken by the plan, shown as
    edited, and never written (I16 run 6)."""
    items = {i.item_id: i for i in plan.items}
    out = []
    for x in exchanges:
        objection = items.get(id_of("objection", x.exchange_id))
        if objection is not None and objection.status == "dropped":
            continue
        answer = items.get(id_of("response", x.exchange_id))
        if answer is None or answer.status != "edited" or not answer.text.strip():
            out.append(x)
            continue
        said = answer.text.strip()
        rests = list(dict.fromkeys(k for k, _ in token_keys(said))) or list(x.reply_grounds)
        update = {"reply": said, "reply_grounds": rests, "by": "researcher", "reworded": True}
        # a concession answers by what it grants; any other answer is not narrowed by the words
        # of the one it replaces
        if x.outcome == "conceded":
            update["qualifier"] = said
        else:
            update |= {"ruling": said, "qualifier": ""}
        out.append(x.model_copy(update=update))
    return out


def plan_report(
    plan: ArgumentPlan,
    graph: Graph,
    cards_reached: bool,
    known: set[str],
    readable: set[str] = frozenset(),
    held_gaps: dict[str, str] | None = None,
) -> list[RuleResult]:
    """The checks of the plan, each by rule: what a researcher must see pass before the lock.
    ``held_gaps``: the gaps held back, each with why. A gap held back after its repairs is a
    known risk, not a broken plan: the authors state what prior studies leave open, as when no
    literature reached the run."""
    live = [i for i in plan.items if i.status != "dropped"]
    rel = [r for r in plan.relations if r.status != "dropped"]
    by_role = {role: [i for i in live if i.role == role] for role in get_args(Role)}
    claims = [i.item_id for i in by_role["claim"]]

    def into(target: str, kind: str) -> list[str]:
        return [r.source for r in rel if r.target == target and r.kind == kind]

    out = [
        RuleResult(
            rule="roles-present",
            kind="H",
            passed=bool(by_role["question"]) and plan.central is not None,
            detail="a question and the paper's main claim"
            if by_role["question"] and plan.central
            else "missing: "
            + ", ".join(
                x
                for x, ok in (("question", by_role["question"]), ("main claim", plan.central))
                if not ok
            ),
        )
    ]
    bare = [c for c in claims if not into(c, "supports")]
    out.append(
        RuleResult(
            rule="claim-evidence",
            kind="H",
            passed=not bare,
            detail=f"no reason or evidence supports {bare}" if bare else "",
        )
    )
    unlicensed = [c for c in claims if not into(c, "licenses")]
    out.append(
        RuleResult(
            rule="warrant-links",
            kind="H",
            passed=not unlicensed,
            detail=f"no warrant licenses {unlicensed}" if unlicensed else "",
        )
    )
    # An evidence-to-claim relation is accepted only when the graph has the inference (a
    # "related" link is not an inference).
    inferred = {e.target for e in graph.edges if e.source.startswith("RA:")}
    loose = [
        r.target for r in rel if r.kind == "supports" and r.target.split(":", 1)[1] not in inferred
    ]
    out.append(
        RuleResult(
            rule="reason-claim",
            kind="H",
            passed=not loose,
            detail=f"support without an inference in the graph: {sorted(set(loose))}"
            if loose
            else "",
        )
    )
    if cards_reached:
        unmotivated = not any(r.kind == "motivates" for r in rel)
        if unmotivated and held_gaps:
            why = "; ".join(f"{k}: {v}" for k, v in held_gaps.items())
            out.append(
                RuleResult(
                    rule="gap-question",
                    kind="M",
                    passed=False,
                    detail=f"the gap is held back ({why}): the authors state what prior studies "
                    "leave open",
                )
            )
        else:
            out.append(
                RuleResult(
                    rule="gap-question",
                    kind="H",
                    passed=not unmotivated,
                    detail="no gap motivates the question" if unmotivated else "",
                )
            )
        # A gap that cites a study the run can read says what it found before what it leaves
        # open (The Craft of Research, 16.2-16.3).
        silent = [
            i.item_id
            for i in by_role["gap"]
            if set(i.rests_on) & readable and len(own_words(known_part(i.text))) < 3
        ]
        out.append(
            RuleResult(
                rule="gap-known",
                kind="H",
                passed=not silent,
                detail=f"{silent} say what is not known without what the cited studies found"
                if silent
                else "",
            )
        )
    else:
        out.append(
            RuleResult(
                rule="gap-question",
                kind="M",
                passed=True,
                detail="no literature cards: the authors state what prior studies leave open",
            )
        )
    unanswered = [
        i.item_id
        for i in by_role["objection"]
        if not any(r.kind == "addressed_by" and r.source == i.item_id for r in rel)
    ]
    out.append(
        RuleResult(
            rule="objection-response",
            kind="M",
            passed=not unanswered,
            detail=f"objections with no response: {unanswered}" if unanswered else "",
        )
    )
    ungrounded = [i.item_id for i in live if i.origin == "inferred" and not i.rests_on]
    unknown = sorted({x for i in live for x in i.rests_on if x not in known})
    out.append(
        RuleResult(
            rule="source-intact",
            kind="H",
            passed=not ungrounded and not unknown,
            detail="; ".join(
                d
                for d in (
                    f"inferred items resting on nothing: {ungrounded}" if ungrounded else "",
                    f"items resting on ids outside the record: {unknown}" if unknown else "",
                )
                if d
            ),
        )
    )
    return out


def change_requests(plan: ArgumentPlan) -> list[dict[str, str]]:
    """A claim that nothing in the record supports: writing never makes the evidence up, so the
    experiment that made the record is asked for it, as for values that contradict each other."""
    live = [r for r in plan.relations if r.status != "dropped"]
    return [
        {
            "kind": "research_change_request",
            "id": i.item_id,
            "why": f"{i.item_id} rests on no evidence in the record; the experiment must supply "
            "it, or the claim is dropped",
            "severity": "critical",
            "needs": "record",
            "owner": "experiment",
        }
        for i in plan.items
        if i.role == "claim"
        and i.status != "dropped"
        and not any(r.target == i.item_id and r.kind == "supports" for r in live)
    ]
