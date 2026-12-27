"""The argument the paper makes, before a word of it is written.

* **Statements** (the fourth axis): every scientific statement of the study with its type and
  epistemic status. Code seeds the ones the package fixes (question, objective, hypotheses,
  findings and their verdicts, exploratory notes, assumptions, limitations); a model adds the gap,
  the background, the conclusion and the implications, and words them all.
* **Debate**: each claim is argued under its argument scheme. Every critical question of the
  scheme is an exchange: what the record answers, code answers; the rest a critic challenges, the
  proponent answers and a judge rules.
* **Toulmin cards**: each argued claim in six parts, each part tied to the rulings it came from.
* **AIF graph** and **ASPIC+ labels**: statements as I-nodes, inferences (RA), conflicts (CA) and
  preferences (PA); a claim is IN, OUT or UNDEC under grounded semantics, computed by code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

StatementType = Literal[
    "gap",
    "question",
    "objective",
    "background",
    "hypothesis",
    "assumption",
    "finding",
    "note",
    "conclusion",
    "implication",
    "limitation",
    # This study's finding set beside the same measure's result in a prior study, with its source.
    "comparison",
    # What the story adds for the Discussion to argue with: an objection a reader would raise
    # with the paper's answer, and a warrant the paper states. Never in the graph.
    "acknowledgment",
    "warrant",
]
Status = Literal[
    "established",
    "approved",
    "tested",
    "deferred",
    "assumed",
    "supported",
    "inconclusive",
    "contradicted",
    "exploratory",
    "bounded",
    "proposed",
    "blocked",
]
#: Statements that are argued: the paper asserts them, so each must survive the debate.
CLAIM_TYPES = ("gap", "finding", "conclusion", "implication", "comparison")
#: Statements outside the argument graph: they frame it, they are not true or false.
CONTEXT_TYPES = ("question", "objective")


class Statement(BaseModel):
    statement_id: str
    type: StatementType
    status: Status
    text: str = ""
    keys: list[str] = Field(default_factory=list)  # ledger keys the statement rests on
    sources: list[str] = Field(default_factory=list)  # citation keys
    #: The sentences of those sources it rests on, by span id ("smith2020#abstract.3").
    spans: list[str] = Field(default_factory=list)
    #: What a reader who never wrote it found each of those sentences to say of it, by span id:
    #: supported, partial, unsupported, contradicted or already_known (a gap's question answered).
    span_checks: dict[str, str] = Field(default_factory=dict)
    #: For a gap: the hypothesis stage's gaps it is worded from, by id ("G2").
    from_gaps: list[str] = Field(default_factory=list)
    links_from: list[str] = Field(default_factory=list)  # the lifecycle: what it follows from
    hypothesis_id: str | None = None
    analysis_ids: list[str] = Field(default_factory=list)
    obligations: list[str] = Field(default_factory=list)
    #: "library": a standard statement of the model's use, worded by code, approved with the
    #: claims.
    origin: Literal["record", "model", "library"] = "record"
    blocked_reason: str | None = None
    #: The claim as the paper states it, at its strength and with its qualifier, for the
    #: researcher to approve. It is wording, never evidence: a sentence rests on ``text``.
    approved_text: str = ""
    approved_by: Literal["record", "researcher", "agent"] | None = None
    #: The claim turned into its opposite, shown beside it at the lock (8.2.2); never printed.
    negation: str = ""


# ---------- schemes and their critical questions ----------
#: The four critics, and the researcher, who may raise objections of their own in a guided run.
Critic = Literal["method", "statistics", "scope", "sources", "researcher"]


@dataclass(frozen=True)
class CriticalQuestion:
    cq_id: str
    text: str
    critic: Critic


#: Each critical question as the doubt a reader holds who asks it: the view the paper
#: acknowledges before it answers (The Craft of Research, 10.5.1: "It is easy to think that
#: <the view>, but <the answer>"). A question is not a view, and turned around by a writer it
#: can come out as its opposite ("… that the analysis was fixed before the outcomes …").
DOUBTS: dict[str, str] = {
    "search": "the search for prior work missed studies that answer the question",
    "counter": "a prior study already answers the question",
    "measure": "the conditions were not measured the same way",
    # Units may depend on one another through a group they share or through time; the record's
    # violated assumption says which, so the doubt names neither.
    "independence": "the comparison is unreliable because its units are not independent of one "
    "another",
    "alternative": "leakage, confounding or a deviation explains the result",
    "prespecified": "the analysis was chosen after the outcome data were seen",
    "definition": "the outcome or the key term means something else than this study takes it to "
    "mean",
    "power": "the test could not have found a difference of the size that matters",
    "framing": "no clear difference means that there is no effect",
    "representative": "the sample is unlike the population the claim speaks of",
    "subgroups": "parts of the sample behave differently from the whole",
    "size": "the sample is too small for the claim",
    "follows": "the action does not follow from the conclusion",
    "risks": "the action could cause harm or side effects",
    "alternatives": "a simpler action would serve the same use",
    "warrant_reasonable": "the claim does not follow whenever the reason holds",
    "warrant_limited": "the warrant has exceptions that take in the reason or the claim",
    "warrant_competing": "a stronger warrant leads to another claim",
    "warrant_field": "readers of the field would ask for more than this kind of warrant",
    "warrant_covers": "the reason and the claim are not cases of the warrant's condition and "
    "consequence",
    "same_measure": "the two results rest on different measures, or on one measure taken "
    "differently",
    "same_population": "the two studies speak of different populations",
    "same_setting": "the two results were reached in settings too unlike to set side by side",
}


SCHEMES: dict[str, tuple[str, list[CriticalQuestion]]] = {
    "ignorance": (
        "Argument from ignorance",
        [
            CriticalQuestion("search", "How far did the search for prior work go?", "sources"),
            CriticalQuestion("counter", "Does a source already answer the question?", "sources"),
        ],
    ),
    "evidence": (
        "Evidence to hypothesis",
        [
            CriticalQuestion("measure", "Was every condition measured the same way?", "method"),
            CriticalQuestion(
                "independence",
                "Are the units independent, or does the interval account for their groups?",
                "statistics",
            ),
            CriticalQuestion(
                "alternative",
                "Could leakage, confounding or a deviation explain the result?",
                "method",
            ),
            CriticalQuestion(
                "prespecified",
                "Was the analysis fixed before the outcome data were seen?",
                "statistics",
            ),
            CriticalQuestion(
                "definition",
                "Would a reader define the outcome or the key term as this study does?",
                "scope",
            ),
        ],
    ),
    "negative": (
        "Inconclusive result",
        [
            CriticalQuestion(
                "power",
                "Could the test have found a difference of the size that matters?",
                "statistics",
            ),
            CriticalQuestion(
                "framing",
                "Is it reported as no clear difference with its interval, never as no effect?",
                "scope",
            ),
            CriticalQuestion(
                "definition",
                "Would a reader define the outcome or the key term as this study does?",
                "scope",
            ),
        ],
    ),
    "generalisation": (
        "Sample to population",
        [
            CriticalQuestion(
                "representative", "Is the sample like the population the claim speaks of?", "scope"
            ),
            CriticalQuestion(
                "subgroups", "Do parts of the sample behave differently?", "statistics"
            ),
            CriticalQuestion("size", "Is the sample large enough for the claim?", "statistics"),
            CriticalQuestion(
                "definition",
                "Would a reader define the outcome or the key term as this study does?",
                "scope",
            ),
        ],
    ),
    # A result of this study set beside a prior study's result on the same measure: the two agree
    # or differ only when they measure the same thing on like people in a like setting (The Craft
    # of Research, 6.3).
    "comparison": (
        "Comparison with a prior study",
        [
            CriticalQuestion(
                "same_measure",
                "Do the two results rest on the same measure, taken the same way?",
                "method",
            ),
            CriticalQuestion(
                "same_population", "Do the two studies speak of the same population?", "scope"
            ),
            CriticalQuestion(
                "same_setting",
                "Were the two results reached in a like setting: the data, the split and the "
                "operating point?",
                "sources",
            ),
        ],
    ),
    "practical": (
        "Practical reasoning",
        [
            CriticalQuestion("follows", "Does the action follow from the conclusion?", "scope"),
            CriticalQuestion("risks", "What harm or side effect could the action have?", "scope"),
            CriticalQuestion(
                "alternatives", "Is there a simpler action with the same use?", "method"
            ),
        ],
    ),
}


#: The five tests of a warrant (Booth et al., The Craft of Research, 11.4), asked of every claim
#: that reaches past the record: no source states its warrant when it is argued, so the warrant is
#: the study's own and a reader may not grant it.
WARRANT_QUESTIONS = [
    CriticalQuestion(
        "warrant_reasonable",
        "Would a reader accept that the claim follows whenever the reason holds?",
        "scope",
    ),
    CriticalQuestion(
        "warrant_limited",
        "Is the warrant limited enough, and do its exceptions leave the reason and the claim out?",
        "scope",
    ),
    CriticalQuestion(
        "warrant_competing", "Is there a stronger warrant that leads elsewhere?", "method"
    ),
    CriticalQuestion(
        "warrant_field",
        "Would readers of the field accept this kind of warrant, or ask for more?",
        "sources",
    ),
    CriticalQuestion(
        "warrant_covers",
        "Are the reason and the claim really cases of the warrant's general condition and "
        "consequence?",
        "statistics",
    ),
]
#: Claims whose warrant reaches past what the record states.
WARRANTED = ("conclusion", "implication")


def rested_on(statements, roots) -> tuple[set[str], set[str]]:
    """The ledger keys and analysis ids a claim rests on, down the argument: its own, and those
    of every statement it is drawn from (a conclusion said in words prints no value of its own;
    the findings it is drawn from do)."""
    keys: set[str] = set()
    analyses: set[str] = set()
    seen: set[str] = set()
    todo = list(roots)
    while todo:
        sid = todo.pop()
        st = statements.get(sid)
        if sid in seen or st is None:
            continue
        seen.add(sid)
        keys |= set(getattr(st, "keys", None) or [])
        analyses |= set(getattr(st, "analysis_ids", None) or [])
        todo += list(getattr(st, "links_from", None) or [])
    return keys, analyses


def questions_of(s: Statement) -> list[CriticalQuestion]:
    """The critical questions a claim is argued under: those of its scheme, and the tests of its
    warrant when the claim reaches past the record."""
    return SCHEMES[scheme_of(s)][1] + (WARRANT_QUESTIONS if s.type in WARRANTED else [])


def scheme_of(s: Statement) -> str:
    if s.type == "gap":
        return "ignorance"
    if s.type == "finding":
        return "negative" if s.status == "inconclusive" else "evidence"
    if s.type == "conclusion":
        return "generalisation"
    if s.type == "comparison":
        return "comparison"
    return "practical"


Outcome = Literal["answered", "conceded", "upheld", "struck", "closed_from_record", "undecided"]
#: Outcomes after which the claim stands as stated or qualified.
STANDS = ("answered", "conceded", "closed_from_record", "struck")


class Exchange(BaseModel):
    exchange_id: str  # <claim>.<cq>
    claim_id: str
    cq_id: str
    critic: Critic
    question: str
    challenge: str = ""
    challenge_grounds: list[str] = Field(default_factory=list)
    reply: str = ""
    reply_grounds: list[str] = Field(default_factory=list)
    outcome: Outcome = "undecided"
    ruling: str = ""  # the judge's reason, or the record's answer
    qualifier: str = ""  # what a concession adds to the claim
    by: Literal["record", "judge", "researcher"] = "judge"
    rounds: int = 0
    reworded: bool = False  # the researcher gave its answer in their own words at the lock


# ---------- Toulmin ----------
#: What backs a warrant: the protocol locked before the first run, a check of the record that
#: the analysis met, a verified source of a method the record names, or a verified source.
BackingKind = Literal["lock", "check", "method", "source"]


class Concession(BaseModel):
    """A limit the debate added to a claim, said once: the exchange whose words it keeps, and the
    exchanges whose qualifiers said nothing it does not."""

    exchange_id: str
    qualifier: str
    merged: list[str] = Field(default_factory=list)


class ToulminCard(BaseModel):
    claim_id: str
    claim: str
    data: list[str]  # ledger keys and statement ids
    warrant: str
    warrant_source: str | None = None  # a source key that states the warrant
    reconstructed: bool = True  # no source states the warrant: drawn dashed, never quoted
    #: The researcher holds the reconstructed warrant as the study's own assumption (or reworded
    #: it). It still has no source: the paper states it as the study's assumption, never a fact.
    endorsed: bool = False
    backing: list[str] = Field(default_factory=list)  # source keys, check ids, "lock"
    #: What each backing is: the lock, a met check, a method's verified source, or a source.
    backing_kinds: dict[str, BackingKind] = Field(default_factory=dict)
    #: The card's own qualifier, then each concession the debate added that says something new.
    qualifier: str
    #: The limit the claim's own sentence carries, the one readers would think of (8.3.1); the
    #: other concessions are acknowledged where the paper discusses them.
    main_qualifier: str = ""
    #: The concessions, apart from the claim's own scope: those that say the same limit are one.
    concessions: list[Concession] = Field(default_factory=list)
    rebuttals: list[str] = Field(default_factory=list)
    from_exchanges: list[str] = Field(default_factory=list)


# ---------- AIF graph ----------
class Node(BaseModel):
    node_id: str
    kind: Literal["I", "RA", "CA", "PA"]
    text: str = ""
    scheme: str | None = None
    extensions: dict = Field(default_factory=dict)  # ASW's science, outside the AIF core


class Edge(BaseModel):
    source: str
    target: str


class Graph(BaseModel):
    nodes: list[Node]
    edges: list[Edge]
    context: list[str]  # statement ids kept outside the graph
    removed: list[dict] = Field(default_factory=list)  # nodes dropped by the soundness check

    def node(self, node_id: str) -> Node | None:
        return next((n for n in self.nodes if n.node_id == node_id), None)

    def into(self, node_id: str) -> list[str]:
        return [e.source for e in self.edges if e.target == node_id]

    def out_of(self, node_id: str) -> list[str]:
        return [e.target for e in self.edges if e.source == node_id]


def build_graph(
    statements: list[Statement], cards: list[ToulminCard], exchanges: list[Exchange]
) -> Graph:
    """Statements become I-nodes, ledger values data I-nodes; each card an inference (RA) from
    its data; each upheld challenge an undercut (CA) of that inference; an inconclusive or
    contradicting finding a rebuttal (CA) of its hypothesis, preferred (PA) as the evidence."""
    by_id = {s.statement_id: s for s in statements}
    nodes: list[Node] = []
    edges: list[Edge] = []
    context = [s.statement_id for s in statements if s.type in CONTEXT_TYPES]
    removed: list[dict] = []
    live = {
        s.statement_id: s
        for s in statements
        if s.type not in CONTEXT_TYPES and s.status != "blocked"
    }
    for s in statements:
        if s.status == "blocked":
            removed.append({"node_id": s.statement_id, "reason": s.blocked_reason or "blocked"})
    for s in live.values():
        nodes.append(
            Node(
                node_id=s.statement_id,
                kind="I",
                text=s.text,
                extensions={
                    "asw": {
                        "propType": s.type,
                        "status": s.status,
                        "sources": s.sources,
                        "keys": s.keys,
                    }
                },
            )
        )
    data_ids: set[str] = set()
    for card in cards:
        if card.claim_id not in live:
            continue
        premises = []
        # A gap, a background statement and a comparison rest on the sources that show them.
        claim = live[card.claim_id]
        extra = (
            [f"S:{k}" for k in claim.sources]
            if claim.type in ("gap", "background", "comparison")
            else []
        )
        for d in [x for x in [*card.data, *extra] if x != card.claim_id]:
            if d in live:
                premises.append(d)
            elif d not in by_id:  # a ledger value or a source: a datum of the record
                nid = d if d.startswith("S:") else f"D:{d}"
                if nid not in data_ids:
                    data_ids.add(nid)
                    nodes.append(
                        Node(
                            node_id=nid, kind="I", text=d, extensions={"asw": {"propType": "datum"}}
                        )
                    )
                premises.append(nid)
        if not premises:
            removed.append(
                {"node_id": f"RA:{card.claim_id}", "reason": "an inference with no premise"}
            )
            continue
        ra = f"RA:{card.claim_id}"
        nodes.append(
            Node(
                node_id=ra,
                kind="RA",
                scheme=scheme_of(live[card.claim_id]),
                text=card.warrant,
                extensions={"asw": {"reconstructed": card.reconstructed}},
            )
        )
        edges += [Edge(source=p, target=ra) for p in premises]
        edges.append(Edge(source=ra, target=card.claim_id))
    for x in exchanges:
        if x.outcome != "upheld" or x.claim_id not in live:
            continue
        challenge = f"X:{x.exchange_id}"
        nodes.append(
            Node(
                node_id=challenge,
                kind="I",
                text=x.challenge,
                extensions={"asw": {"propType": "challenge", "critic": x.critic}},
            )
        )
        ca = f"CA:{x.exchange_id}"
        target = (
            f"RA:{x.claim_id}"
            if any(n.node_id == f"RA:{x.claim_id}" for n in nodes)
            else x.claim_id
        )
        nodes.append(Node(node_id=ca, kind="CA", text="undercut"))
        edges += [Edge(source=challenge, target=ca), Edge(source=ca, target=target)]
    for s in live.values():
        if s.type != "finding" or not s.hypothesis_id or s.hypothesis_id not in live:
            continue
        if s.status == "supported":
            ra = f"RA:{s.statement_id}>{s.hypothesis_id}"
            nodes.append(
                Node(node_id=ra, kind="RA", scheme="evidence", text="evidence to hypothesis")
            )
            edges += [
                Edge(source=s.statement_id, target=ra),
                Edge(source=ra, target=s.hypothesis_id),
            ]
        else:
            ca = f"CA:{s.statement_id}>{s.hypothesis_id}"
            pa = f"PA:{s.statement_id}>{s.hypothesis_id}"
            nodes += [
                Node(node_id=ca, kind="CA", text="rebut"),
                Node(node_id=pa, kind="PA", text="the evidence is preferred to the hypothesis"),
            ]
            edges += [
                Edge(source=s.statement_id, target=ca),
                Edge(source=ca, target=s.hypothesis_id),
                Edge(source=s.statement_id, target=pa),
                Edge(source=pa, target=s.hypothesis_id),
            ]
    # Soundness: a claim never rests on what rests on it. A premise its own claim leads to (a
    # finding drawn from the hypothesis it tests) is dropped from the claim's inference.
    for card in cards:
        ra = f"RA:{card.claim_id}"
        premises = [e.source for e in edges if e.target == ra and not e.source.startswith("CA:")]
        for premise in premises:
            if _reaches(card.claim_id, premise, edges):
                edges = [e for e in edges if (e.source, e.target) != (premise, ra)]
                removed.append(
                    {
                        "node_id": f"{premise}>{ra}",
                        "reason": f"a premise that rests on {card.claim_id} itself",
                    }
                )
        left = [e for e in edges if e.target == ra and not e.source.startswith("CA:")]
        if premises and not left:
            nodes = [n for n in nodes if n.node_id != ra]
            edges = [e for e in edges if ra not in (e.source, e.target)]
            removed.append({"node_id": ra, "reason": "an inference with no premise"})
    # Soundness: a claim that needs support and has no inference is dropped with its dependants.
    supported = {e.target for e in edges if e.source.startswith("RA:")}
    for s in list(live.values()):
        if s.type in ("conclusion", "implication") and s.statement_id not in supported:
            removed.append({"node_id": s.statement_id, "reason": "a claim with no inference"})
            nodes = [n for n in nodes if n.node_id != s.statement_id]
            edges = [e for e in edges if s.statement_id not in (e.source, e.target)]
    return Graph(nodes=nodes, edges=edges, context=context, removed=removed)


def _reaches(start: str, goal: str, edges: list[Edge]) -> bool:
    """Whether a path of edges leads from ``start`` to ``goal``."""
    todo, seen = [start], {start}
    while todo:
        node = todo.pop()
        for e in edges:
            if e.source == node and e.target not in seen:
                if e.target == goal:
                    return True
                seen.add(e.target)
                todo.append(e.target)
    return False


Label = Literal["IN", "OUT", "UNDEC"]


def grounded_labels(graph: Graph) -> dict[str, Label]:
    """Grounded labelling of the I-nodes. A datum is IN. A claim needs an inference whose
    premises are all IN and that no IN undercut defeats; it is OUT when an IN attack defeats it
    (a preference for it voids the attack) or all its inferences fail."""
    kinds = {n.node_id: n.kind for n in graph.nodes}
    i_nodes = [n for n in graph.nodes if n.kind == "I"]
    label: dict[str, Label] = {n.node_id: "UNDEC" for n in i_nodes}
    needs_support = {
        n.node_id for n in i_nodes if (n.extensions.get("asw", {}).get("propType") in CLAIM_TYPES)
    }

    def attackers(target: str) -> list[str]:
        out = []
        for ca in graph.into(target):
            if kinds.get(ca) != "CA":
                continue
            for src in graph.into(ca):
                preferred = f"PA:{target}>{src}" in kinds  # target preferred: attack fails
                if not preferred:
                    out.append(src)
        return out

    def ra_state(ra: str) -> Label:
        premises = graph.into(ra)
        undercuts = attackers(ra)
        if any(label.get(u) == "IN" for u in undercuts) or any(
            label.get(p) == "OUT" for p in premises
        ):
            return "OUT"
        if all(label.get(p) == "IN" for p in premises) and all(
            label.get(u) == "OUT" for u in undercuts
        ):
            return "IN"
        return "UNDEC"

    changed = True
    while changed:
        changed = False
        for n in i_nodes:
            nid = n.node_id
            if label[nid] != "UNDEC":
                continue
            if nid.startswith(("D:", "S:")):
                new: Label = "IN"
            else:
                attacks = attackers(nid)
                ras = [r for r in graph.into(nid) if kinds.get(r) == "RA"]
                states = [ra_state(r) for r in ras]
                defeated = any(label.get(a) == "IN" for a in attacks)
                unsupported = nid in needs_support and ras and all(s == "OUT" for s in states)
                if defeated or unsupported:
                    new = "OUT"
                elif all(label.get(a) == "OUT" for a in attacks) and (
                    nid not in needs_support or any(s == "IN" for s in states)
                ):
                    new = "IN"
                else:
                    continue
            label[nid] = new
            changed = True
    return label


def allowed_strength(s: Statement, ceiling: str) -> str:
    """How strongly a claim may be worded: findings up to the ceiling; conclusions and
    implications one step below it, since they reach past the data."""
    order = ["none", "suggest", "indicate", "show"]
    if s.type in ("conclusion", "implication"):
        return order[max(0, min(order.index(ceiling), order.index("indicate")) - 1)]
    return ceiling
