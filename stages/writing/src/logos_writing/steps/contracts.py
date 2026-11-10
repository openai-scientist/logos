"""S10 Paragraph & Sentence Contracts: each paragraph gets its job, its moves and a plan for each
sentence (its role, the statements it carries, its values and its citations). Writers cannot go
beyond it. A paragraph that needs a fact the record lacks is still written, without it, and the
fact goes on the authors' list to complete.

The study record itself is evidence: Data and Methods describe it without statements. A summary
section (the Conclusion) restates claims the other sections carry."""

from __future__ import annotations

from typing import Any

from logos_engine import RunContext, StepResult

from logos_writing import checkpoints, craft
from logos_writing.argument_plan import ArgumentPlan
from logos_writing.blueprint import skeleton, skeleton_problems, slots_of
from logos_writing.checkpoints import Option, Row, Scorecard, rows_from, run_checkpoint
from logos_writing.desk import editor_comments, kept_plan
from logos_writing.feedback import Feedback
from logos_writing.paper import (
    OutlineSection,
    ParagraphContract,
    SectionContracts,
    contract_problems,
    printable,
)
from logos_writing.prompts import CONTRACTS, SYNTHESIS
from logos_writing.steps.common import (
    ARGUMENT_PLAN,
    BLUEPRINT,
    JOURNAL_CONTRACT,
    MANUSCRIPT_TREE,
    MANUSCRIPT_TREE_DRAFT,
    SECTION_CONTRACTS,
    STORY_PLAN,
    ask,
    brief,
    case_of,
    erp_snapshot,
    frame_of,
    glossary,
    ledger_lines,
    show_draft,
    sources_brief,
    stage_event,
    statements_brief,
)
from logos_writing.steps.outline import exhibits
from logos_writing.story import StoryPlan, story_brief
from logos_writing.synthesis import (
    SYNTHESIS_PLAN,
    SynthesisPlan,
    attributes_of_study,
    plan_problems,
)
from logos_writing.synthesis import (
    brief as synthesis_brief,
)
from logos_writing.tokens import render_value
from logos_writing.tree import (
    BUILDS_TO_POINT,
    GROUP_SLOTS,
    ManuscriptTree,
    build_tree,
    idle_problems,
    says_term,
)
from logos_writing.verbalize import CODE_SECTIONS


def risk(paragraph, frame) -> int:
    """How much a paragraph can go wrong: claims, qualifiers, deviations and new citations."""
    score = 0
    for sid in paragraph.statements:
        st = frame.statements.get(sid)
        if st is None:
            continue
        score += {"finding": 2, "conclusion": 3, "implication": 3, "limitation": 1}.get(st.type, 0)
        score += 1 if st.status in ("inconclusive", "contradicted") else 0
    return score + len(paragraph.cites)


RESTATED = ("finding", "conclusion", "implication")


def recalls(plan: OutlineSection, sections: list[dict], frame) -> list[str]:
    """The claims a summary section may restate: those the other sections carry."""
    if "summary" not in plan.moves:
        return []
    elsewhere = [x for s in sections if s["section_id"] != plan.section_id for x in s["statements"]]
    return [
        x
        for x in dict.fromkeys(elsewhere)
        if x in frame.statements and frame.statements[x].type in RESTATED
    ]


def story_recalls(section_id: str, frame) -> list[str]:
    """What the story asks a section to restate from elsewhere: the Introduction ends on the
    main point; the Conclusion states it, its significance and the research left open."""
    story = frame.story
    if story is None:
        return []
    if section_id == "introduction":
        wanted = [story.message] if story.response == "point" else []
    elif section_id == "conclusion":
        wanted = [story.message, story.significance, *story.further, *story.although]
    else:
        wanted = []
    return [x for x in wanted if x and x in frame.statements]


#: Other ways to plan the Discussion (the order of reasons, a warrant-first
#: paragraph, where acknowledgments go), each one strategy.
DISCUSSION_STRATEGIES = (
    (
        "a warrant-first paragraph",
        "Plan the paragraph on the main claim warrant first: the principle that links the "
        "reason to the claim, then the reason with its evidence, ending on the claim (The Craft "
        "of Research, 12.1.4).",
    ),
    (
        "each objection in its own paragraph",
        "Give each objection the debate conceded a paragraph of its own: the objection as the "
        "critic put it, the response from the record, then the claim restated with its limit "
        "(The Craft of Research, 10.4).",
    ),
)
#: Rule families of the planner's checks, by words their messages use.
SHAPE_WORDS = ("its point", "asks its question", "Discussion ends", "open with the sentence")


def _authors(problem: str) -> bool:
    """A problem that waits on a fact the record lacks: the paragraph is still written, and the
    authors complete the fact."""
    return "authors must complete" in problem or "facts the record lacks" in problem


def _family(problem: str) -> str:
    if "does nothing for the argument" in problem:
        return "argument-role"  # scored from the tree itself, as P4's own row
    if "slot " in problem:
        return "slot-coverage"
    if any(w in problem for w in SHAPE_WORDS):
        return "shape-position"
    return "paragraph-anchors"


class Planner:
    """Plans the paragraphs of each section the model writes, from the outline and the story."""

    def __init__(self, ctx: RunContext, frame, feedback: Feedback | None = None):
        self.ctx, self.frame, self.feedback = ctx, frame, feedback
        self.outline = ctx.read_json("outline", BLUEPRINT)
        self.sections = ctx.read_json("outline", SECTION_CONTRACTS)["sections"]
        self.contract = ctx.read_json("journal", JOURNAL_CONTRACT)
        self.study = brief(frame.evidence, case_of(ctx))
        self.story = story_brief(
            StoryPlan.model_validate(ctx.read_json("outline", STORY_PLAN)), frame.statements
        )
        self.skeletons = {}
        self.done: list[str] = []  # the sections planned so far, in the order planned

    def section(
        self, sec: dict, *, call: str, note: str | None = None, strategy: str = ""
    ) -> tuple[list[dict], list[str]]:
        ctx, frame = self.ctx, self.frame
        plan = OutlineSection.model_validate(sec)
        restated = recalls(plan, self.sections, frame) + story_recalls(plan.section_id, frame)
        skeleton_of = skeleton(plan, frame)
        self.skeletons[plan.section_id] = skeleton_of
        prints = printable(plan.section_id, plan.statements, sec["obligations"], frame)
        mine = {k: v for k, v in frame.statements.items() if k in plan.statements or k in restated}
        result, left = ask(
            ctx,
            call,
            role="stage",
            system=CONTRACTS,
            task={
                "kind": "contracts",
                "section": {
                    **sec,
                    "spec": next(
                        s
                        for s in self.contract["rules"]["sections"]
                        if s["section_id"] == plan.section_id
                    ),
                },
                "storyline": self.outline["storyline"],
                "story": self.story,
                "contributions": self.outline["contributions"],
                "study": self.study,
                "statements": statements_brief(mine),
                "recalls": restated,
                "obligations": [frame.obligations[o].as_json() for o in sec["obligations"]],
                "exhibits": [e for e in exhibits(frame) if e["key"] in plan.exhibits],
                "ledger": ledger_lines(frame.evidence),
                "sources": sources_brief(frame.sources),
                "sentence_rules": self.contract["sentence_rules"],
                "skeleton": skeleton_of.as_json(),
                **({"prints_only": sorted(prints)} if prints is not None else {}),
                **(
                    {"synthesis": synthesis_brief(frame.synthesis, frame.atoms, frame.card_keys)}
                    if frame.synthesis and plan.section_id == "discussion"
                    else {}
                ),
                **({"strategy": strategy} if strategy else {}),
                **({"researcher_comments": [note]} if note else {}),
                **({"editor_comments": edited} if (edited := self.editor(plan.section_id)) else {}),
            },
            schema=SectionContracts,
            check=lambda c, final, plan=plan, sec=sec, restated=restated, sk=skeleton_of: (
                self.problems(c, plan, sec, restated, sk)
            ),
        )
        slot = slots_of(result, skeleton_of)
        planned = [
            {
                "section_id": plan.section_id,
                **p.model_dump(mode="json"),
                "slot": slot.get(p.paragraph_id),
                "risk": risk(p, frame),
            }
            for p in result.paragraphs
        ]
        return planned, [f"{plan.section_id}: {p}" for p in left]

    def recheck(self, section_id: str, paragraphs: list[dict]) -> tuple[list[dict], list[str]]:
        """A section's paragraphs as the researcher edited them, held to the rules the writer's
        plan is held to: each takes the slot it now fills, and what breaks a rule is said."""
        sec = next(s for s in self.sections if s["section_id"] == section_id)
        plan = OutlineSection.model_validate(sec)
        restated = recalls(plan, self.sections, self.frame) + story_recalls(section_id, self.frame)
        sk = self.skeletons.get(section_id) or skeleton(plan, self.frame)
        c = SectionContracts.model_validate(
            {"paragraphs": [ParagraphContract.model_validate(p).model_dump() for p in paragraphs]}
        )
        slot = slots_of(c, sk)
        problems = self.problems(c, plan, sec, restated, sk)
        planned = [
            {
                "section_id": section_id,
                **p.model_dump(mode="json"),
                "slot": slot.get(p.paragraph_id),
                "risk": risk(p, self.frame),
            }
            for p in c.paragraphs
        ]
        return planned, [f"{section_id}: {p}" for p in problems]

    def problems(self, c, plan, sec: dict, restated: list[str], sk) -> list[str]:
        """What a section's paragraphs break, as the checkpoint will score them: the planner is
        told every hard rule P4 holds the plan to, so it can fix them first."""
        frame = self.frame
        slots = slots_of(c, sk)
        types = {k: v.type for k, v in frame.statements.items()}
        return (
            contract_problems(c, plan, frame, sec["obligations"], restated, slots)
            + skeleton_problems(c, sk)
            + idle_problems(plan.section_id, c.paragraphs, slots, sk, types)
        )

    def editor(self, section_id: str) -> list[str]:
        return editor_comments(self.feedback, self.ctx, section_id) if self.feedback else []

    def all(self, note: str | None = None) -> tuple[list[dict], list[str]]:
        out, gaps = [], []
        self.done = []
        for sec in self.sections:
            self.ctx.checkpoint()
            if sec["section_id"] in CODE_SECTIONS:
                continue  # code writes these from the package: there is nothing to plan
            kept = kept_plan(self.feedback, self.ctx, sec["section_id"]) if self.feedback else None
            if kept is not None and note is None:
                # The editor sent the plan back for other sections: this one stands as it was,
                # held to the rules again.
                self.skeletons[sec["section_id"]] = skeleton(
                    OutlineSection.model_validate(sec), self.frame
                )
                planned, left = self.recheck(sec["section_id"], kept)
                out += planned
                gaps += left
                self.done.append(sec["section_id"])
                self.show(out)
                continue
            suffix = "" if note is None else "-note"
            planned, left = self.section(
                sec, call=f"contracts-{sec['section_id']}{suffix}", note=note
            )
            out += planned
            gaps += left
            self.done.append(sec["section_id"])
            self.show(out)
        return out, gaps

    def show(self, out: list[dict], options: dict[str, Any] | None = None) -> None:
        """The sections planned so far, uploaded as soon as each one is, so a viewer sees it
        while the others are planned. Not checked yet; nothing reads it back."""
        show_draft(
            self.ctx,
            MANUSCRIPT_TREE_DRAFT,
            {
                "sections": sections_of(self.tree(out), self.done),
                "planned": list(self.done),
                "options": options or {},
                "checked": False,
            },
        )

    def card_inputs(self) -> tuple[dict[str, str], list[str], list[str], bool, int]:
        """What the paragraphs' scorecard reads beside the tree: each statement's words, the
        glossary, the key terms, whether the reader works in the study's own field, and the most
        sentences of context such a reader is given."""
        frame = self.frame
        return (
            {k: v.approved_text or v.text for k, v in frame.statements.items()},
            frame.terms,
            frame.key_terms,
            not self.story.get("reader", {}).get("field"),
            self.ctx.settings.peer_context_sentences,
        )

    def tree(self, out: list[dict]) -> ManuscriptTree:
        frame = self.frame
        return build_tree(
            erp_snapshot(self.ctx),
            ArgumentPlan.model_validate(self.ctx.read_json("evaluate", ARGUMENT_PLAN)).version,
            self.ctx.attempt,
            self.sections,
            {sid: [p for p in out if p["section_id"] == sid] for sid in self.skeletons},
            self.skeletons,
            CODE_SECTIONS,
            {k: v.approved_text or v.text for k, v in frame.statements.items()},
            frame.key_terms,
            list(glossary(frame.evidence.pkg)["define"]),
            {k: v.type for k, v in frame.statements.items()},
            long_paragraph=self.ctx.settings.long_paragraph_sentences,
        )


def sections_of(tree: ManuscriptTree, section_ids: list[str]) -> list[dict]:
    return [s.model_dump(mode="json") for s in tree.sections if s.template in section_ids]


def edit_paragraphs(
    out: list[dict], params: dict[str, Any], held: dict[str, Any]
) -> tuple[list[dict], set[str], list[str]]:
    """The planned paragraphs with the researcher's edits applied, in order: first the
    paragraphs taken from another option (``choice``: paragraph id -> option id), then each
    edit (remove, move, add, bind, unbind). Only the plan changes, never the record or the
    profile. Returns the paragraphs, the sections they touch and the edits that could not be
    applied, with why."""
    out = [dict(p) for p in out]
    touched: set[str] = set()
    refused: list[str] = []

    def find(pid: str | None) -> dict | None:
        return next((p for p in out if p["paragraph_id"] == pid), None)

    for pid, oid in (params.get("choice") or {}).items():
        other = held.get(oid)
        mine, theirs = (
            find(pid),
            next((p for p in (other[0] if other else []) if p["paragraph_id"] == pid), None),
        )
        if mine is None or theirs is None:
            refused.append(f"choice {pid} from {oid}: no such paragraph in that option")
            continue
        out[out.index(mine)] = dict(theirs)
        touched.add(mine["section_id"])
    for e in params.get("edits") or []:
        op, target = e.get("op"), find(e.get("paragraph"))
        after = find(e.get("after"))
        if op == "add":
            if after is None:
                refused.append(f"add: no paragraph {e.get('after')} to add after")
                continue
            new = {
                "section_id": after["section_id"],
                "paragraph_id": f"{after['section_id']}-new",
                "job": e.get("job") or "Added by the researcher.",
                "moves": list(e.get("moves") or after["moves"][:1]),
                "sentences": [
                    {
                        "role": "topic",
                        "statements": list(e.get("statements") or []),
                        "keys": list(e.get("keys") or []),
                        "cites": [],
                    }
                ],
                "obligations": [],
                "needs": [],
                "status": "ok",
            }
            out.insert(out.index(after) + 1, new)
            touched.add(after["section_id"])
            continue
        if target is None:
            refused.append(f"{op}: no paragraph {e.get('paragraph')}")
            continue
        touched.add(target["section_id"])
        if op == "remove":
            out.remove(target)
        elif op == "move":
            if e.get("after") is not None and (
                after is None or after["section_id"] != target["section_id"]
            ):
                refused.append(f"move {target['paragraph_id']}: only within its section")
                continue
            out.remove(target)
            at = (
                out.index(after) + 1
                if after is not None
                else next(i for i, p in enumerate(out) if p["section_id"] == target["section_id"])
            )
            out.insert(at, target)
        elif op in ("bind", "unbind"):
            ids = set(e.get("statements") or []) | set(e.get("keys") or [])
            sentences = [dict(x) for x in target["sentences"]]
            if op == "bind":
                sentences.append(
                    {
                        "role": "evidence" if e.get("keys") else "topic",
                        "statements": list(e.get("statements") or []),
                        "keys": list(e.get("keys") or []),
                        "cites": [],
                    }
                )
            else:
                for x in sentences:
                    x["statements"] = [y for y in x["statements"] if y not in ids]
                    x["keys"] = [y for y in x["keys"] if y not in ids]
                sentences = [
                    x
                    for x in sentences
                    if x["statements"] or x["keys"] or x["role"] == "placeholder"
                ] or sentences[:1]
            target["sentences"] = sentences
        else:
            refused.append(f"{op}: not an edit of the paragraphs")
    # Each section's paragraphs are numbered again in their new order.
    count: dict[str, int] = {}
    for p in out:
        count[p["section_id"]] = count.get(p["section_id"], 0) + 1
        p["paragraph_id"] = f"{p['section_id']}-{count[p['section_id']]}"
    return out, touched, refused


def edit_sentences(
    tree: ManuscriptTree, params: dict[str, Any]
) -> tuple[ManuscriptTree, list[str]]:
    """The tree with word policies set aside or held again for single sentences, as the
    researcher asked. A hard policy is never set aside."""
    out = tree.model_copy(deep=True)
    out.version = tree.version + 1
    kinds = {pol["name"]: pol["kind"] for pol in out.policies}
    nodes = {x.uid: x for _, p in out.paragraphs() for x in p.sentences}
    refused = []
    for e in params.get("edits") or []:
        node, policy = nodes.get(e.get("sentence")), e.get("policy")
        if node is None or policy not in kinds:
            refused.append(f"{e.get('op')}: no sentence {e.get('sentence')} or policy {policy}")
        elif e.get("op") == "detach" and kinds[policy] == "H":
            refused.append(f"detach {policy} from {node.uid}: a hard policy is never set aside")
        elif e.get("op") == "detach":
            node.detached = sorted(set(node.detached) | {policy})
        elif e.get("op") == "attach":
            node.detached = [x for x in node.detached if x != policy]
        else:
            refused.append(f"{e.get('op')}: not an edit of the sentences")
    return out, refused


def paragraphs_card(
    tree: ManuscriptTree,
    gaps: list[str],
    texts: dict[str, str] | None = None,
    terms: list[str] = (),
    key_terms: list[str] = (),
    peers: bool = False,
    peer_context: int = 2,
) -> Scorecard:
    """P4: every slot of the skeleton is planned, each point stands where its shape lets it,
    each paragraph carries only its section's statements, does something for the argument and
    is one arc with a key term; each group of a hypothesis's paragraphs has a term of its own;
    the Introduction opens at the reader's pace. ``texts``: each statement's words; ``terms``:
    the glossary; ``peers``: the reader works in the field whose methods the study uses."""
    rows = []
    idle = [
        f"{p.paragraph_id}: does nothing for the argument; cut it, or give it a statement to carry"
        for _, p in tree.paragraphs()
        if p.argument_role is None
    ]
    rows += rows_from(idle, "argument-role", "H", "The Craft of Research, 13.4, item 4")
    rows += rows_from(
        group_term_problems(tree, texts or {}, terms, key_terms),
        "group-terms",
        "M",
        "The Craft of Research, 13.4, item 6",
    )
    intro = next((s for s in tree.sections if s.template == "introduction"), None)
    context = [p for p in (intro.paragraphs if intro else []) if p.slot == "context"]
    slow = [
        f"{p.paragraph_id}: {len(p.sentences)} sentences of context for readers of the field; "
        "open quickly"
        for p in context
        if peers and len(p.sentences) > peer_context
    ]
    rows += rows_from(slow, "opening-pace", "M", "The Craft of Research, 16.5")
    for family, book in (
        ("slot-coverage", ""),
        ("shape-position", "Schimel, Writing Science, 11.1-11.2"),
        ("paragraph-anchors", ""),
    ):
        mine = [g for g in gaps if _family(g) == family and not _authors(g)]
        rows += rows_from(mine, family, "H", book)
    homes: dict[str, list[str]] = {}
    for section, p in tree.paragraphs():
        for x in dict.fromkeys(s for n in p.sentences for s in n.statements):
            # A warrant-first paragraph closes on the claim it licenses, said where it is argued.
            if p.pattern in BUILDS_TO_POINT and x == p.point:
                continue
            homes.setdefault(f"{section.template}:{x}", []).append(p.paragraph_id)
    split = [
        f"{pids[0]}: {key.split(':', 1)[1]} is carried by {', '.join(pids)}"
        for key, pids in homes.items()
        if len(pids) > 1
    ]
    rows += rows_from(split, "arcs", "M", "Schimel, Writing Science, 10.1")
    termless = [
        f"{p.paragraph_id}: no key term planned"
        for _, p in tree.paragraphs()
        if p.state == "planned" and not any(x.terms for x in p.sentences)
    ]
    rows += rows_from(termless, "key-terms", "M", "The Craft of Research, 13.4, item 1")
    rows += rows_from([g for g in gaps if _authors(g)], "author-facts", "M")
    return Scorecard(checkpoint="P4", rows=rows)


def group_term_problems(
    tree: ManuscriptTree,
    texts: dict[str, str],
    terms: list[str],
    key_terms: list[str],
    written: dict[str, str] | None = None,
) -> list[str]:
    """Each hypothesis's paragraphs in the Results and the Discussion have a term of their own,
    beyond the paper's key terms; two groups with the same own terms may repeat each other
    (The Craft of Research, 13.4, item 6, asks it of each section). A group's own terms are the
    glossary terms it uses and the words that set its hypothesis apart (``group_term``), which the
    plan gives the writer. ``written``: each paragraph's text as written, to check the paper
    instead of its plan, where the group's words must be used."""
    out = []
    for s in tree.sections:
        prefix = GROUP_SLOTS.get(s.template)
        if prefix is None:
            continue
        own: dict[str, frozenset[str]] = {}
        for p in s.paragraphs:
            if not (p.slot or "").startswith(prefix):
                continue
            if written is not None:
                if p.paragraph_id not in written:
                    continue
                said = written[p.paragraph_id]
            else:
                said = " ".join(texts.get(x, "") for n in p.sentences for x in n.statements)
            mine = {
                t
                for t in terms
                if not any(craft.same_term(t, k) for k in key_terms) and craft.has_term(said, t)
            }
            if p.group_term and (written is None or says_term(said, p.group_term)):
                mine.add(p.group_term)
            own[p.paragraph_id] = frozenset(mine)
        for pid, mine in own.items():
            if not mine:
                out.append(f"{pid}: no term of its own beyond the key terms")
        seen: dict[frozenset[str], str] = {}
        for pid, mine in own.items():
            if mine and mine in seen:
                out.append(f"{pid}: the same terms as {seen[mine]}; the two may repeat each other")
            seen.setdefault(mine, pid)
    return out


def sentences_card(tree: ManuscriptTree, define: list[str]) -> Scorecard:
    """P5: each term to define has one place where it is defined, no hard word policy is set
    aside, every sentence carries only what its paragraph may, and paragraphs pick up the one
    before."""
    places = {t: 0 for t in define}
    for _, p in tree.paragraphs():
        for x in p.sentences:
            for u in x.terms:
                if u.placement == "define":
                    places[u.term] = places.get(u.term, 0) + 1
    twice = [f"{t}: defined in {n} places" for t, n in places.items() if n > 1]
    rows = rows_from(twice, "term-allocation", "H", "Schimel, Writing Science, 15.1.1")
    hard = {pol["name"] for pol in tree.policies if pol["kind"] == "H"}
    off = [
        f"{p.paragraph_id}: sets aside {', '.join(sorted(hard & set(x.detached)))}"
        for _, p in tree.paragraphs()
        for x in p.sentences
        if hard & set(x.detached)
    ]
    rows += rows_from(off, "policy-hard", "H")
    loose = [
        f"{p.paragraph_id}: a sentence carries {x.statements + x.keys} outside the paragraph"
        for _, p in tree.paragraphs()
        for x in p.sentences
        if set(x.statements + x.keys) - set(p.data)
    ]
    rows += rows_from(loose, "grounded", "H")
    # How many paragraphs are planned to pick up the one before: a share to read, not a rule to
    # pass, since the book gives no share and a paragraph whose predecessor names no term has
    # none to pick up. The written paragraphs are checked against the plan.
    later = [p for s in tree.sections for p in s.paragraphs[1:]]
    linked = sum(bool(p.link_in) for p in later)
    rows.append(
        Row(
            rule="link-in",
            kind="M",
            passed=True,
            measure=round(linked / len(later), 2) if later else None,
            book_ref="Schimel, Writing Science, 13.1",
            note=f"{linked} of {len(later)} paragraphs are planned to open on a term the one "
            "before ended its argument on; the others have no such term to pick up",
        )
    )
    return Scorecard(checkpoint="P5", rows=rows)


def plan_synthesis(ctx: RunContext, frame) -> tuple[SynthesisPlan | None, list[str]]:
    """With literature cards, one structured call plans how the Discussion compares the
    findings with the cards' studies; code checks each comparison, and one it rejects is left
    out, so the writer is held only to comparisons that hold. None without cards, without a
    quoted atom, or when the setting turns the plan off."""
    keys = frame.card_keys
    atoms = [a for a in frame.atoms if a.quoted and a.card_id in keys]
    if not (frame.cards and atoms and ctx.settings.synthesis_plan):
        return None, []
    spec = frame.evidence.pkg.protocol.specification
    planned = [h for h in spec.hypotheses if h.status == "planned"]
    ids = {h.hypothesis_id for h in planned}
    task = {
        "kind": "synthesis",
        "atoms": [a.as_json() for a in atoms],
        "this_study": attributes_of_study(frame.evidence.pkg),
        "hypotheses": [
            {
                "hypothesis_id": h.hypothesis_id,
                "statement": h.statement,
                **(
                    {"verdict": render_value(frame.ledger[v], None)}
                    if (v := f"{h.hypothesis_id}.verdict") in frame.ledger
                    else {}
                ),
                "findings": [
                    s.approved_text or s.text
                    for s in frame.statements.values()
                    if s.type == "finding" and s.hypothesis_id == h.hypothesis_id
                ],
            }
            for h in planned
        ],
    }
    result, left = ask(
        ctx,
        "synthesis",
        role="stage",
        system=SYNTHESIS,
        task=task,
        schema=SynthesisPlan,
        check=lambda plan, final: plan_problems(plan, atoms, keys, ids),
    )
    kept: list = []
    for c in result.comparisons:
        if not plan_problems(SynthesisPlan(comparisons=[*kept, c]), atoms, keys, ids):
            kept.append(c)
    return SynthesisPlan(comparisons=kept), [f"synthesis: {p}" for p in left]


def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    frame = frame_of(ctx)
    synthesis, synthesis_gaps = plan_synthesis(ctx, frame)
    frame.synthesis = synthesis
    planner = Planner(ctx, frame, feedback)
    define = list(glossary(frame.evidence.pkg)["define"])

    def paragraph_options(note: str | None):
        out, gaps = planner.all(note)
        tree = planner.tree(out)
        options = [
            (
                Option(
                    option_id="built",
                    label="The paragraphs as planned",
                    strategy="as planned" if note is None else "with your note",
                    scorecard=paragraphs_card(tree, gaps, *planner.card_inputs()),
                ),
                (out, gaps, tree),
            )
        ]
        discussion = next((s for s in planner.sections if s["section_id"] == "discussion"), None)
        shown: dict[str, Any] = {}
        for n, (name, steer) in enumerate(DISCUSSION_STRATEGIES if discussion else ()):
            planned, left = planner.section(
                discussion, call=f"contracts-discussion-option-{n + 1}", strategy=steer
            )
            alt_out = [p for p in out if p["section_id"] != "discussion"] + planned
            alt_out.sort(
                key=lambda p: [s["section_id"] for s in planner.sections].index(p["section_id"])
            )
            alt_gaps = [g for g in gaps if not g.startswith("discussion:")] + left
            alt_tree = planner.tree(alt_out)
            before = [p["paragraph_id"] for p in out if p["section_id"] == "discussion"]
            shown[chr(ord("A") + n)] = {
                "label": f"A Discussion with {name}",
                "sections": sections_of(alt_tree, ["discussion"]),
            }
            planner.show(out, shown)
            options.append(
                (
                    Option(
                        option_id=chr(ord("A") + n),
                        label=f"A Discussion with {name}",
                        strategy=name,
                        scorecard=paragraphs_card(alt_tree, alt_gaps, *planner.card_inputs()),
                        changed=[p["paragraph_id"] for p in planned],
                        kept=len(before) / max(len(before), len(planned)) if planned else 0.0,
                    ),
                    (alt_out, alt_gaps, alt_tree),
                )
            )
        return options, {
            MANUSCRIPT_TREE: ("writing.manuscript_tree/v1", tree.model_dump(mode="json"))
        }

    def paragraph_edit(held: dict[str, Any], params: dict[str, Any]):
        base_out, base_gaps, base_tree = held.get(params.get("option", "built")) or held["built"]
        edited, touched, refused = edit_paragraphs(base_out, params, held)
        gaps = list(base_gaps)
        for sid in sorted(touched):
            planned, left = planner.recheck(sid, [p for p in edited if p["section_id"] == sid])
            edited = [p for p in edited if p["section_id"] != sid] + planned
            gaps = [g for g in gaps if not g.startswith(f"{sid}:")] + left
        order = [s["section_id"] for s in planner.sections]
        edited.sort(key=lambda p: order.index(p["section_id"]))
        tree = planner.tree(edited)
        tree.version = base_tree.version + 1
        card = paragraphs_card(tree, gaps, *planner.card_inputs())
        card.rows += rows_from(refused, "edit-refused", "M")
        option = Option(
            option_id="edited",
            label="The paragraphs with your edits",
            strategy="your edits",
            scorecard=card,
            changed=sorted(touched),
        )
        return (
            option,
            (edited, gaps, tree),
            {MANUSCRIPT_TREE: ("writing.manuscript_tree/v1", tree.model_dump(mode="json"))},
        )

    (out, gaps, tree), p4 = run_checkpoint(
        ctx,
        feedback,
        "P4",
        "Do these paragraphs, each with its pattern, shape, point and data, make each section?",
        paragraph_options,
        edit=paragraph_edit,
    )

    def sentence_options(note: str | None):
        suggestions = {pol["name"] for pol in tree.policies if pol["kind"] == "G"}
        relaxed = tree.model_copy(deep=True)
        for _, p in relaxed.paragraphs():
            for x in p.sentences:
                x.detached = sorted(set(x.detached) | suggestions)
        built = Option(
            option_id="built",
            label="Hold every sentence to every word policy",
            strategy="as planned",
            scorecard=sentences_card(tree, define),
        )
        loose = Option(
            option_id="A",
            label="Set the suggestions (short words for long ones) aside for the whole paper",
            strategy="suggestions set aside",
            scorecard=sentences_card(relaxed, define),
            changed=sorted(suggestions),
        )
        return [(built, tree), (loose, relaxed)], {
            MANUSCRIPT_TREE: ("writing.manuscript_tree/v1", tree.model_dump(mode="json"))
        }

    def sentence_edit(held: dict[str, Any], params: dict[str, Any]):
        base = held.get(params.get("option", "built")) or held["built"]
        edited, refused = edit_sentences(base, params)
        card = sentences_card(edited, define)
        card.rows += rows_from(refused, "edit-refused", "M")
        option = Option(
            option_id="edited",
            label="The sentences with your edits",
            strategy="your edits",
            scorecard=card,
        )
        return (
            option,
            edited,
            {MANUSCRIPT_TREE: ("writing.manuscript_tree/v1", edited.model_dump(mode="json"))},
        )

    tree, p5 = run_checkpoint(
        ctx,
        feedback,
        "P5",
        "Is each sentence's job, the place of each term and the word policies right?",
        sentence_options,
        rounds=0,
        edit=sentence_edit,
    )
    if p5.note:
        # The note reaches the writers of the draft; the plan itself stands as it was shown.
        feedback.save(ctx, "sentence_notes", [p5.note])
    # A fact the record lacks never blocks a paragraph: it is written without it, and the fact
    # goes on the authors' list to complete.
    needing = [p for p in out if p["needs"]]
    gaps += synthesis_gaps
    gaps += [
        f"paragraph {p['paragraph_id']}: the authors must complete {', '.join(p['needs'])}"
        for p in needing
    ]
    stage_event(
        ctx,
        "contracts_ready",
        {
            "paragraphs": len(out),
            "blocked": 0,
            "needing_authors": len(needing),
            "high_risk": sum(p["risk"] >= 6 for p in out),
        },
        summary=f"{len(out)} paragraph contracts; {len(needing)} with facts for the authors",
    )
    if ctx.settings.stop_after == "contracts":
        # The run ends on the outline: the tree is what it publishes.
        state = checkpoints.load_state(ctx, feedback)
        nodes = tree.paragraphs()
        stage_event(
            ctx,
            "outline_published",
            {
                "sections": len(tree.sections),
                "paragraphs": len(nodes),
                "sentences": sum(len(p.sentences) for _, p in nodes),
                "checkpoints": {k: v.get("status") for k, v in sorted(state.items())},
            },
            summary=f"Outline of {len(tree.sections)} sections and {len(nodes)} paragraphs",
        )
    return StepResult(
        outputs={
            MANUSCRIPT_TREE: tree.model_dump(mode="json"),
            **({SYNTHESIS_PLAN: synthesis.model_dump(mode="json")} if synthesis else {}),
            **checkpoints.outputs(ctx, feedback, [p4, p5]),
        },
        gaps=gaps,
    )
