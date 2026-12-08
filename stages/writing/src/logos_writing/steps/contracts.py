"""S10 Paragraph & Sentence Contracts: each paragraph gets its job, its moves and a plan for each
sentence (its role, the statements it carries, its values and its citations). Writers cannot go
beyond it. A paragraph that needs a fact the record lacks is still written, without it, and the
fact goes on the authors' list to complete.

The study record itself is evidence: Data and Methods describe it without statements. A summary
section (the Conclusion) restates claims the other sections carry."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any, Literal

from logos_engine import AskOption, RunContext, StepResult
from logos_engine.context import OptionFact
from pydantic import BaseModel, Field

from logos_writing import checkpoints, craft, patterns, scaffold
from logos_writing.argument_plan import ArgumentPlan
from logos_writing.bank.mapping import step_choice_problems
from logos_writing.blueprint import skeleton, skeleton_problems, slots_of
from logos_writing.cards import theories
from logos_writing.checkpoints import Option, Row, Scorecard, rows_from, run_checkpoint
from logos_writing.desk import editor_comments, kept_plan
from logos_writing.feedback import Feedback
from logos_writing.limit_weighing import ASIDE_TABLE
from logos_writing.paper import (
    OutlineSection,
    ParagraphContract,
    SectionContracts,
    StepChoice,
    contract_problems,
    crowded_cite_problems,
    main_point_places,
    obligation_brief,
    printable,
    reading_little,
    reviewed_keys,
    shared_spans,
    shared_values,
    source_spans,
    uncrowded,
)
from logos_writing.parallel import in_order
from logos_writing.prompts import CONTRACTS, OUTLINE_READ, PLAN_WORDS, SYNTHESIS
from logos_writing.steps import bank_writing
from logos_writing.steps.common import (
    ARGUMENT_PLAN,
    BLUEPRINT,
    DECISIONS,
    JOURNAL_CONTRACT,
    MANUSCRIPT_TREE,
    MANUSCRIPT_TREE_DRAFT,
    SECTION_CONTRACTS,
    STORY_PLAN,
    ask,
    brief,
    cards_of,
    case_of,
    erp_snapshot,
    frame_of,
    glossary,
    ledger_lines,
    out_of_time,
    reading_lines,
    research_decision,
    show_draft,
    side_by_side,
    sources_brief,
    stage_event,
    statements_brief,
)
from logos_writing.steps.outline import exhibits
from logos_writing.story import StoryPlan, story_brief
from logos_writing.synthesis import (
    SYNTHESIS_PLAN,
    SynthesisPlan,
    annotate,
    attributes_of_study,
    locked_comparisons,
    mixed_stance_plan_problems,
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
    contracts_in,
    idle_problems,
    pattern_of,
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


def recalls(
    plan: OutlineSection, sections: list[dict], frame, carried: Iterable[str] = ()
) -> list[str]:
    """What a section may say again of what another carries: a summary section the claims the
    other sections carry; the Limitations the claims their limits bear on, since a paragraph
    ends on what of its claim stands (The Craft of Research, 10.3.2); the Discussion the
    robustness checks of the findings it argues from, said in words. ``carried``: the statements
    the section's skeleton gives it besides the outline's (the findings a claim is drawn from)."""
    if plan.section_id == "limitations":
        # And the claims its granted objections bear on: their closing says what of each stands.
        granted = [
            frame.statements[x].links_from[0]
            for x in plan.statements
            if getattr(frame.statements.get(x), "type", "") == "acknowledgment"
            and frame.statements[x].links_from
        ]
        claims = [x for x, s in frame.statements.items() if s.type == "conclusion"]
        return list(
            dict.fromkeys(
                x
                for x in [*claims, *granted]
                if getattr(frame.statements.get(x), "type", "") in RESTATED
            )
        )
    if plan.section_id == "discussion":
        # A claim argued from its findings may say how each held under its robustness check, in
        # words: the check is the record's, reported in the Results.
        analyses = {
            a
            for x in [*plan.statements, *carried]
            if getattr(frame.statements.get(x), "type", "") == "finding"
            for a in frame.statements[x].analysis_ids
        }
        return [
            x
            for x, s in frame.statements.items()
            if s.type == "note" and x.startswith("R-") and set(s.analysis_ids) & analyses
        ]
    if "summary" not in plan.moves:
        return []
    elsewhere = [x for s in sections if s["section_id"] != plan.section_id for x in s["statements"]]
    # A summing-up section restates the findings and the conclusions; the implication is said
    # once, in the Discussion with its conditions.
    return [
        x
        for x in dict.fromkeys(elsewhere)
        if x in frame.statements and frame.statements[x].type in RESTATED[:2]
    ]


def sections_named(note: str, section_ids: list[str]) -> set[str]:
    """The sections a researcher's note names: by one of their paragraphs ("results-3") or by
    their own name as a word ("the Related work")."""
    text = note.lower()
    out = set()
    for sid in section_ids:
        by_id = re.escape(sid) + r"(?:-\d+)?"
        by_name = re.escape(sid.replace("_", " "))
        if re.search(rf"\b(?:{by_id}|{by_name})\b", text):
            out.add(sid)
    return out


def dropped_by_mend(before: list[dict], after: list, told: list[str]) -> list[str]:
    """What a plan sent back to be changed no longer carries though nothing it was told names
    it: a statement, or a figure or table, of the plan as it was. A mend changes what it was
    told to and keeps the rest; a plan made anew in its place loses what was right."""
    said = " ".join(told)
    was: set[str] = set()
    for p in before:
        for s in p.get("sentences", []):
            was |= set(s.get("statements", []))
            was |= {k for k in s.get("keys", []) if k.startswith(("fig:", "tab:"))}
    now = {x for p in after for x in [*p.statements, *p.keys]}
    return [
        f"the plan no longer carries {x}, which it carried and nothing you were told names: "
        "keep it where it was, and change only what you were told to"
        for x in sorted(was - now)
        if x not in said
    ]


def story_recalls(section_id: str, frame) -> list[str]:
    """What the story asks a section to restate from elsewhere: the Introduction ends on the
    main point; the Discussion's answer may recall the question it answers; the Conclusion
    states the main point, the research left open, and ends on what the study learned for the
    question it asked. The implication is the Discussion's, said once with the conditions of its
    use: the Conclusion never says it again."""
    story = frame.story
    if story is None:
        return []
    asked = [x for x, s in frame.statements.items() if s.type == "question"]
    if section_id == "introduction":
        wanted = [story.message] if story.response == "point" else []
    elif section_id == "discussion":
        # The Discussion opens by answering the question the Introduction asked: its answer may
        # recall that question.
        wanted = asked
    elif section_id == "conclusion":
        wanted = [story.message, *asked, *story.further, *story.although]
    else:
        wanted = []
    return [
        x
        for x in dict.fromkeys(wanted)
        if x and x in frame.statements and frame.statements[x].type != "implication"
    ]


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
#: The words of the problem of a sentence planned to cite more than one bracket prints: the
#: plan's score counts it (an issue for the reviewers, not a hard rule).
CROWDED = "the journal prints at most"
#: Rule families of the planner's checks, by words their messages use.
SHAPE_WORDS = ("its point", "asks its question", "Discussion ends", "open with the sentence")


def _authors(problem: str) -> bool:
    """A problem that waits on a fact the record lacks: the paragraph is still written, and the
    authors complete the fact."""
    return "authors must complete" in problem or "facts the record lacks" in problem


def _family(problem: str) -> str:
    if CROWDED in problem:
        return "cites-per-sentence"
    if "says a hypothesis once" in problem:
        return "hypothesis-once"
    if "has nothing to say" in problem:
        return "sentence-content"
    if (
        "its pattern " in problem
        or "one sentence does not develop" in problem
        or "sentences do not develop" in problem
    ):
        return "pattern-slots"
    if "does nothing for the argument" in problem:
        return "argument-role"  # scored from the tree itself, as P4's own row
    if "slot " in problem:
        return "slot-coverage"
    if any(w in problem for w in SHAPE_WORDS):
        return "shape-position"
    return "paragraph-anchors"


#: How many times the planner fixes a section's plan that still breaks a hard rule, as the
#: section writers fix a writing.
FIX_ROUNDS = 2
#: How many times the whole plan is read and mended before a sentence is written.
OUTLINE_ROUNDS = 2
OUTLINE_READ_JSON = "OutlineRead.json"
#: Each section's choice of the venue's steps that are not obligatory, with its reason.
STEP_PLAN = "StepPlan.json"


class ParagraphWords(BaseModel):
    paragraph_id: str
    job: str = Field(description="What the paragraph does, in one sentence")
    adds: str = Field(
        description="What the reader knows after this paragraph that the paper has not yet "
        "said, in one sentence"
    )


class SectionWords(BaseModel):
    """What each paragraph of a plan code built is for, and the section's choice of the venue's
    steps."""

    paragraphs: list[ParagraphWords] = Field(min_length=1)
    steps: list[StepChoice] = Field(
        default_factory=list,
        description="With venue_steps: one choice for each step that is not obligatory",
    )


class OutlineFinding(BaseModel):
    paragraph_id: str
    fault: Literal["same_as_another", "only_repeats_results", "no_point_of_its_own"]
    other: str | None = Field(default=None, description="The paragraph it says the same as")
    why: str = Field(min_length=1, description="What the paragraph must say to earn its place")


class OutlineRead(BaseModel):
    findings: list[OutlineFinding] = Field(default_factory=list)


def told_outline(f: OutlineFinding) -> str:
    """A finding on the plan as the planner is told it."""
    same = f" as {f.other}" if f.other else ""
    return f"paragraph {f.paragraph_id} ({f.fault}{same}): {f.why}"


def outline_reading(out: list[dict], frame) -> list[dict]:
    """The plan as its reader sees it: each paragraph's sentences with what they carry, and the
    values it prints that an earlier paragraph prints already."""
    printed: dict[str, str] = {}
    paragraphs = []
    for p in out:
        keys = [
            k
            for s in p["sentences"]
            for k in s.get("keys", [])
            if not k.startswith(("fig:", "tab:"))
        ]
        again = sorted({f"{k} (printed by {printed[k]})" for k in keys if k in printed})
        paragraphs.append(
            {
                "paragraph_id": p["paragraph_id"],
                "job": p["job"],
                "adds": p.get("adds", ""),
                "sentences": [
                    {
                        "role": s.get("function") or s.get("role"),
                        "says": [
                            frame.statements[x].approved_text or frame.statements[x].text
                            for x in s["statements"]
                            if x in frame.statements
                        ],
                        "prints": s.get("keys", []),
                        "cites": s.get("cites", []),
                    }
                    for s in p["sentences"]
                ],
                **({"prints_again": again} if again else {}),
            }
        )
        for k in keys:
            printed.setdefault(k, p["paragraph_id"])
    return paragraphs


def _as_planned(paragraphs: list[dict]) -> list[dict]:
    """Paragraphs as the planner wrote them, without what code added beside them."""
    return [
        {k: v for k, v in p.items() if k not in ("section_id", "slot", "risk")} for p in paragraphs
    ]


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
        #: Each section's choice of the venue's steps that are not obligatory, with its reason.
        self.step_choices: dict[str, list[dict[str, Any]]] = {}
        #: The scientific decisions of the plan, as a stage records them.
        self.decisions: list[dict[str, Any]] = []
        self._limit_order: list[str] | None = None
        self._alternatives: list[dict[str, Any]] | None = None
        self.done: list[str] = []  # the sections planned so far, in the order planned
        self.outline_read: list[dict] = []  # what the reader of the whole plan found

    def section(
        self,
        sec: dict,
        *,
        call: str,
        note: str | None = None,
        strategy: str = "",
        revise: tuple[list[dict], list[str]] | None = None,
    ) -> tuple[list[dict], list[str]]:
        ctx, frame = self.ctx, self.frame
        plan = OutlineSection.model_validate(sec)
        skeleton_of = skeleton(plan, frame)
        self.skeletons[plan.section_id] = skeleton_of
        restated = recalls(
            plan, self.sections, frame, [x for s in skeleton_of.slots for x in s.statements]
        ) + story_recalls(plan.section_id, frame)
        prints = printable(
            plan.section_id, plan.statements, sec["obligations"], frame, reading_little(frame)
        )
        slotted = {x for s in skeleton_of.slots for x in s.statements}
        mine = {
            k: v
            for k, v in frame.statements.items()
            if k in plan.statements or k in restated or k in slotted
        }
        venue = (
            bank_writing.venue_steps_brief(ctx, plan.section_id, plan.moves)
            if ctx.settings.plan_by_moves
            else None
        )
        order = self.limit_order(plan.statements) if plan.section_id == "limitations" else []
        weigh = (
            self.alternatives()
            if plan.section_id == "discussion" and ctx.settings.discussion_alternatives
            else []
        )
        held = (
            theories(frame.atoms, cards_of(ctx))
            if plan.section_id == "discussion" and frame.atoms and ctx.settings.discussion_theories
            else []
        )
        restated = [*restated, *(a["statement"] for a in weigh if a["statement"] not in restated)]
        task = {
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
            "obligations": [
                obligation_brief(frame.obligations[o], frame) for o in sec["obligations"]
            ],
            "exhibits": [e for e in exhibits(frame) if e["key"] in plan.exhibits],
            "ledger": ledger_lines(frame.evidence, prints),
            "sources": sources_brief(frame.sources, frame.atoms),
            # The prior studies the paper read: a gap is open among these, and cites them all.
            **({"reviewed": reviewed_keys(frame)} if frame.cards else {}),
            "cites_per_sentence": frame.profile.cites_per_bracket,
            "source_sentences": source_spans(frame.sources),
            "sentence_rules": self.contract["sentence_rules"],
            **(
                {"bank_plan": bank_plan}
                if ctx.settings.plan_by_moves
                and (bank_plan := bank_writing.plan_brief(ctx, plan.section_id, plan.moves))
                else {}
            ),
            "skeleton": skeleton_of.as_json(),
            # Statements of the section that rest on one source sentence: only one of them is
            # planned as evidence, which the planner is told before it plans.
            **({"shared_sources": shared} if (shared := shared_spans(mine)) else {}),
            **({"shared_values": values} if (values := shared_values(mine)) else {}),
            # Where the main point may be carried is a count code checks: the planner is given
            # it, not left to find it by a plan sent back.
            **(
                {"main_point": places}
                if (places := main_point_places(plan.section_id, frame))
                else {}
            ),
            "patterns": {
                x.name: {
                    "pattern": (pat := pattern_of(plan.section_id, x.name, x.moves, x.pattern)),
                    **patterns.brief(plan.section_id, pat),
                }
                for x in skeleton_of.slots
            },
            **({"prints_only": sorted(prints)} if prints is not None else {}),
            **(
                {
                    "synthesis": synthesis_brief(
                        frame.synthesis, frame.atoms, frame.card_keys, frame.statements
                    )
                }
                if frame.synthesis and plan.section_id == "discussion"
                else {}
            ),
            **({"venue_steps": venue} if venue else {}),
            **({"limit_order": order} if order else {}),
            **(
                {"limit_weights": weights}
                if plan.section_id == "limitations" and (weights := limit_weights(ctx))
                else {}
            ),
            **(
                {
                    "aside_table": {
                        "table": ASIDE_TABLE,
                        "limits": [e["statement_id"] for e in frame.aside],
                    }
                }
                if plan.section_id == "limitations" and frame.aside
                else {}
            ),
            **({"weigh": weigh} if weigh else {}),
            **({"theories": held} if held else {}),
            **({"strategy": strategy} if strategy else {}),
            **({"researcher_comments": [note]} if note else {}),
            **({"editor_comments": edited} if (edited := self.editor(plan.section_id)) else {}),
            **(
                {"revise": {"paragraphs": _as_planned(revise[0])}, "problems": revise[1]}
                if revise
                else {}
            ),
        }

        def check(c, final, plan=plan, sec=sec, restated=restated, sk=skeleton_of):
            return (
                self.problems(c, plan, sec, restated, sk)
                + (dropped_by_mend(revise[0], c.paragraphs, revise[1]) if revise else [])
                + (step_choice_problems(venue, c.steps) if venue else [])
                + [
                    f"paragraph {p.paragraph_id}: say in adds what the reader knows after it that "
                    "the paper has not yet said"
                    for p in c.paragraphs
                    if not p.adds.strip()
                ]
            )

        # What code can place it places: where the skeleton and the record give the section a
        # plan that breaks no rule, the planner says only what each paragraph is for. A note, a
        # plan to revise, another way to plan it or the editor's comments are the model's.
        built = None
        if (
            ctx.settings.plan_from_record
            and note is None
            and revise is None
            and not strategy
            and not self.editor(plan.section_id)
        ):
            built, why = self.from_record(plan, sec, restated, skeleton_of, prints)
            stage_event(
                ctx,
                "plan_source",
                {"section": plan.section_id, "by": "code" if built else "model", "why": why},
                summary=f"{plan.section_id}: planned by code"
                if built
                else f"{plan.section_id}: planned by the model ({why})",
            )
        if built is not None:
            result, left = self.worded(built, task, call, check)
        else:
            result, left = ask(
                ctx,
                call,
                role="stage",
                system=CONTRACTS + (bank_writing.BANK_PLAN if "bank_plan" in task else ""),
                task=task,
                schema=SectionContracts,
                check=check,
            )
        # A plan that still breaks a hard rule goes back to the planner with what it breaks, as a
        # section's writing goes back to its writers: it keeps the plan and fixes only that.
        for n in range(1, FIX_ROUNDS + 1):
            hard = [g for g in left if not _authors(g)]
            if not hard or out_of_time(ctx):
                break
            fixed, still = ask(
                ctx,
                f"{call}-fix-{n}",
                role="stage",
                system=CONTRACTS + (bank_writing.BANK_PLAN if "bank_plan" in task else ""),
                task={**task, "revise": result.model_dump(mode="json"), "problems": hard},
                schema=SectionContracts,
                check=check,
            )
            if len([g for g in still if not _authors(g)]) <= len(hard):
                result, left = fixed, still
        # A sentence planned to cite more than one bracket prints keeps the sources its point
        # rests on most; those the section cited before it are cited where they were.
        crowded = [g for g in left if CROWDED in g]
        if crowded:
            result = result.model_copy(
                update={
                    "paragraphs": uncrowded(
                        result.paragraphs, frame.profile.cites_per_bracket, frame
                    )
                }
            )
            left = [g for g in left if CROWDED not in g] + [
                f"paragraph {p}"
                for p in crowded_cite_problems(
                    [
                        (f"{x.paragraph_id}.s{n}", s.cites)
                        for x in result.paragraphs
                        for n, s in enumerate(x.sentences, start=1)
                    ],
                    frame.profile.cites_per_bracket,
                )
            ]
        slot = slots_of(result, skeleton_of)
        if venue:
            self.step_choices[plan.section_id] = [c.model_dump(mode="json") for c in result.steps]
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

    def from_record(
        self, plan: OutlineSection, sec: dict, restated: list[str], sk, prints: set[str] | None
    ) -> tuple[list[dict] | None, str]:
        """The section's paragraphs as code plans them from its skeleton and the record, when
        that plan breaks no rule a plan is held to. None, with why, when code has no plan for
        the section or its plan breaks a rule: the model plans it."""
        frame = self.frame
        made = scaffold.Scaffold(frame, plan, sk, sec["obligations"], prints, restated)
        built = made.paragraphs()
        if built is None:
            return None, made.why or "no part of the section is code's to plan"
        held = SectionContracts.model_validate(
            {"paragraphs": [{**p, "job": "-", "adds": "-"} for p in built]}
        )
        most = frame.profile.cites_per_bracket
        held = held.model_copy(update={"paragraphs": uncrowded(held.paragraphs, most, frame)})
        broken = [g for g in self.problems(held, plan, sec, restated, sk) if not _authors(g)]
        if broken:
            return None, f"code's plan breaks {len(broken)} rule(s): {broken[0][:200]}"
        return [
            p.model_dump(mode="json", exclude={"job", "adds", "single_sentence"})
            for p in held.paragraphs
        ], ""

    def worded(
        self, built: list[dict], task: dict, call: str, check: Callable[[Any, bool], list[str]]
    ) -> tuple[SectionContracts, list[str]]:
        """The plan code built, with what each paragraph is for in the planner's words, and the
        section's choice of the venue's steps: the model is asked for those alone, and the plan
        with them is held to every rule of a plan."""
        ids = [p["paragraph_id"] for p in built]
        slot = slots_of(
            SectionContracts.model_validate(
                {"paragraphs": [{**p, "job": "-", "adds": "-"} for p in built]}
            ),
            self.skeletons[task["section"]["section_id"]],
        )

        def with_words(w: SectionWords) -> SectionContracts:
            said = {x.paragraph_id: x for x in w.paragraphs}
            return SectionContracts.model_validate(
                {
                    "paragraphs": [
                        {
                            **p,
                            "job": said[p["paragraph_id"]].job if p["paragraph_id"] in said else "",
                            "adds": said[p["paragraph_id"]].adds
                            if p["paragraph_id"] in said
                            else "",
                        }
                        for p in built
                    ],
                    "steps": [c.model_dump() for c in w.steps],
                }
            )

        def held(w: SectionWords, final: bool) -> list[str]:
            if [x.paragraph_id for x in w.paragraphs] != ids:
                return [f"say job and adds for exactly these paragraphs, in this order: {ids}"]
            # What the plan leaves to the authors is in the plan code built: the planner's words
            # cannot fill it, so it is recorded with the answer and never sent back for it.
            return [
                f"paragraph {x.paragraph_id}: say in job what the paragraph does"
                for x in w.paragraphs
                if not x.job.strip()
            ] + [g for g in check(with_words(w), final) if final or not _authors(g)]

        words, left = ask(
            self.ctx,
            call,
            role="stage",
            system=PLAN_WORDS + (bank_writing.VENUE_STEPS if "venue_steps" in task else ""),
            task={
                "kind": "plan_words",
                **{
                    k: task[k]
                    for k in (
                        "section",
                        "storyline",
                        "story",
                        "contributions",
                        "statements",
                        "obligations",
                        "venue_steps",
                    )
                    if k in task
                },
                "paragraphs": [
                    {
                        "paragraph_id": p["paragraph_id"],
                        "slot": slot.get(p["paragraph_id"]),
                        "moves": p["moves"],
                        "sentences": [
                            {k: v for k, v in x.items() if k != "spans" and (v or k == "role")}
                            for x in p["sentences"]
                        ],
                    }
                    for p in built
                ],
            },
            schema=SectionWords,
            check=held,
        )
        contracts = with_words(words)
        return contracts, left or check(contracts, True)

    def recheck(self, section_id: str, paragraphs: list[dict]) -> tuple[list[dict], list[str]]:
        """A section's paragraphs as the researcher edited them, held to the rules the writer's
        plan is held to: each takes the slot it now fills, and what breaks a rule is said."""
        sec = next(s for s in self.sections if s["section_id"] == section_id)
        plan = OutlineSection.model_validate(sec)
        sk = self.skeletons.get(section_id) or skeleton(plan, self.frame)
        restated = recalls(
            plan, self.sections, self.frame, [x for s in sk.slots for x in s.statements]
        ) + story_recalls(section_id, self.frame)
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

    def written_free(self, section_id: str) -> bool:
        """The section is written free: its writer divides its own paragraphs (the Results are
        planned in every mode, and code writes the record's sections)."""
        return (
            self.ctx.settings.section_writing == "free"
            and section_id != "results"
            and section_id not in CODE_SECTIONS
        )

    def problems(self, c, plan, sec: dict, restated: list[str], sk) -> list[str]:
        """What a section's paragraphs break, as the checkpoint will score them: the planner is
        told every hard rule P4 holds the plan to, so it can fix them first."""
        frame = self.frame
        slots = slots_of(c, sk)
        if self.written_free(plan.section_id):
            # Its writer divides the paragraphs and places the citations: the plan holds what the
            # section must carry, and the written text is held to the rest by the writer's checks.
            return contract_problems(
                c,
                plan,
                frame,
                sec["obligations"],
                [*restated, *(x for s in sk.slots for x in s.statements)],
                slots,
                {m for s in sk.slots for m in s.moves} if sk.slots else None,
                placement=False,
            )
        types = {k: v.type for k, v in frame.statements.items()}
        declared = {x.name: x.pattern for x in sk.slots} if sk else {}
        pattern = {
            p.paragraph_id: pattern_of(
                plan.section_id,
                slots.get(p.paragraph_id),
                p.moves,
                declared.get(slots.get(p.paragraph_id)),
            )
            for p in c.paragraphs
        }
        # The main point is said once, by the last paragraph of the pattern that states it.
        last = {pat: pid for pid, pat in pattern.items()}
        told = frame.story is not None and frame.story.message is not None
        shaped = [
            x
            for p in c.paragraphs
            for x in patterns.paragraph_problems(
                plan.section_id,
                p.paragraph_id,
                pattern[p.paragraph_id],
                [x.role for x in p.sentences],
                p.single_sentence,
                point=told and last[pattern[p.paragraph_id]] == p.paragraph_id,
                least=self.least(plan.section_id, slots.get(p.paragraph_id)),
            )
        ]
        bare = [
            x
            for p in c.paragraphs
            for x in patterns.bare_problems(
                p.paragraph_id,
                [(x.role, x.statements, x.keys, x.cites) for x in p.sentences],
            )
        ]
        twice = [
            x
            for p in c.paragraphs
            for x in patterns.claimed_twice_problems(
                p.paragraph_id,
                [(x.role, x.statements) for x in p.sentences],
                {k for k, t in types.items() if t in ("conclusion", "implication")},
            )
        ]
        hypothesis_of = {k: v.hypothesis_id for k, v in frame.statements.items() if v.hypothesis_id}
        once = [
            x
            for p in c.paragraphs
            for x in patterns.hypothesis_twice_problems(
                p.paragraph_id, [x.statements for x in p.sentences], hypothesis_of
            )
        ]
        again = [
            x
            for p in c.paragraphs
            for x in patterns.restated_problems(
                p.paragraph_id,
                # A source sentence not used yet is new evidence, as a source not cited yet is.
                [(x.role, x.statements, x.keys, [*x.cites, *x.spans]) for x in p.sentences],
                # An unsettled hypothesis's finding is stated, then read for what it means.
                {**types, **{x: "interpreted" for s in sk.slots for x in s.interpreted}},
                # The Conclusion ends on its main point, said again for the question it asked.
                closes_on=(
                    frame.story.message
                    if plan.section_id == "conclusion" and frame.story is not None
                    else None
                ),
                # The sentence that bounds a comparison cites its source again; code writes
                # how far that study is like this one, which no sentence before it says.
                written={
                    n
                    for n, x in enumerate(p.sentences, start=1)
                    if frame.bounds_comparison(x, p.paragraph_id)
                },
            )
        ]
        comparisons = {k for k, t in types.items() if t == "comparison"}
        compared = [
            x
            for p in c.paragraphs
            for x in patterns.compared_twice_problems(
                p.paragraph_id, [(x.statements, x.cites) for x in p.sentences], comparisons
            )
        ]
        pkg = frame.evidence.pkg
        components = {x.comparison_id for x in pkg.results.comparisons if x.role == "component"}
        deferred = {j.hypothesis_id for j in frame.evidence.judgements if j.verdict == "deferred"}
        reprinted = [
            x
            for p in c.paragraphs
            for x in patterns.discussed_values_problems(
                plan.section_id,
                p.paragraph_id,
                [x.keys for x in p.sentences],
                components,
                deferred,
            )
        ]
        checks = {
            f"LIM-{x.check_id}": x.assumption.strip().lower()
            for x in pkg.results.checks
            if x.status == "violated"
        }
        alike = [
            x
            for p in c.paragraphs
            for x in patterns.one_assumption_problems(
                p.paragraph_id, [x.statements for x in p.sentences], checks
            )
        ]
        alike += [
            x
            for p in c.paragraphs
            for x in patterns.deferred_again_problems(
                p.paragraph_id, [x.statements for x in p.sentences], frame.deferred_limits
            )
        ]
        alike += [
            x
            for p in c.paragraphs
            for x in patterns.same_objection_problems(
                p.paragraph_id, [x.statements for x in p.sentences]
            )
        ]
        cited = {k for p in c.paragraphs for x in p.sentences for k in x.cites}
        bounded = [
            x
            for p in c.paragraphs
            if plan.section_id == "discussion"
            for x in patterns.bounds_plan_problems(
                p.paragraph_id,
                [(x.role, x.statements, x.cites) for x in p.sentences],
                {k for k in cited if frame.bounds_of([k])},
            )
        ]
        mixed = [
            x
            for p in c.paragraphs
            if plan.section_id == "discussion"
            for x in mixed_stance_plan_problems(
                p.paragraph_id, [x.statements for x in p.sentences], frame.synthesis
            )
        ]
        return (
            bounded
            + mixed
            + contract_problems(
                c,
                plan,
                frame,
                sec["obligations"],
                # The statements the skeleton places in the section are its own too.
                [*restated, *(x for s in sk.slots for x in s.statements)],
                slots,
                {m for s in sk.slots for m in s.moves} if sk.slots else None,
            )
            + skeleton_problems(c, sk)
            + idle_problems(plan.section_id, c.paragraphs, slots, sk, types)
            + shaped
            + bare
            + twice
            + once
            + again
            + compared
            + reprinted
            + alike
            + [
                x
                for p in c.paragraphs
                if slots.get(p.paragraph_id) == "literature"
                for x in patterns.patchwork_problems(
                    f"paragraph {p.paragraph_id}", [x.cites for x in p.sentences]
                )
            ]
            # The writer cites as planned, so a crowded bracket is mended in the plan.
            + [
                f"paragraph {x}"
                for x in crowded_cite_problems(
                    [
                        (f"{p.paragraph_id}.s{n}", s.cites)
                        for p in c.paragraphs
                        for n, s in enumerate(p.sentences, start=1)
                    ],
                    frame.profile.cites_per_bracket,
                )
            ]
        )

    def least(self, section_id: str, slot: str | None) -> int:
        """The fewest sentences a paragraph is planned with: three for a body paragraph; the
        context of an Introduction for readers of the study's own field takes no more than they
        need to be told (The Craft of Research, 16.5); a slot the record gives fewer, which no
        slot next to it could take, what the record gives, never less than two (its shortfall
        is recorded on the checkpoint, never filled with words)."""
        low = patterns.SENTENCES[0]
        held = next(
            (s for s in getattr(self.skeletons.get(section_id), "slots", []) if s.name == slot),
            None,
        )
        if held is not None and held.short is not None:
            low = max(2, min(low, held.short))
        peers = not self.story.get("reader", {}).get("field")
        if slot == "context" and peers:
            return max(2, min(low, self.ctx.settings.peer_context_sentences))
        return low

    def short(self) -> dict[tuple[str, str], int]:
        """The slots the record gives fewer sentences than a body paragraph is planned with, by
        section and slot, with what it gives."""
        return {
            (sid, s.name): s.short
            for sid, sk in self.skeletons.items()
            for s in sk.slots
            if s.short is not None
        }

    def editor(self, section_id: str) -> list[str]:
        return editor_comments(self.feedback, self.ctx, section_id) if self.feedback else []

    def all(
        self, note: str | None = None, before: list[dict] | None = None
    ) -> tuple[list[dict], list[str]]:
        """Every section's paragraphs. With the researcher's ``note`` on the plan they saw
        (``before``), the plan is changed, not made anew: a section the note names is planned
        again from its paragraphs as they were, told the note, and the sections it does not
        name stand as they were, held to the rules again. A note that names no section is told
        to each, each planned again from its own paragraphs."""
        out, gaps = [], []
        self.done = []
        self.ctx.checkpoint()
        suffix = "" if note is None else "-note"
        named = (
            sections_named(note, [s["section_id"] for s in self.sections])
            if note is not None and before
            else set()
        )

        def plan(sec: dict) -> Callable[[], tuple[list[dict], list[str]]]:
            sid = sec["section_id"]
            kept = kept_plan(self.feedback, self.ctx, sid) if self.feedback else None
            was = [p for p in before or [] if p["section_id"] == sid] if note is not None else []
            if (kept is not None and note is None) or (was and named and sid not in named):
                # The editor sent the plan back for other sections, or the researcher's note
                # names other sections: this one stands as it was, held to the rules again.
                stands = kept if note is None else was

                def again() -> tuple[list[dict], list[str]]:
                    self.skeletons[sid] = skeleton(OutlineSection.model_validate(sec), self.frame)
                    return self.recheck(sid, stands)

                return again
            return lambda: self.section(
                sec,
                call=f"contracts-{sid}{suffix}",
                note=note,
                revise=(was, [note]) if was else None,
            )

        # Each section is planned from the outline, the story and the record, never from the
        # plan of another, so the sections are planned at once.
        todo = [sec for sec in self.sections if sec["section_id"] not in CODE_SECTIONS]
        for sec, (planned, left) in zip(
            todo, in_order(self.ctx, [plan(sec) for sec in todo]), strict=True
        ):
            out += planned
            gaps += left
            self.done.append(sec["section_id"])
            self.show(out)
        if note is None:
            out, gaps = self.read_outline(out, gaps)
        return out, gaps

    def alternatives(self) -> list[dict[str, Any]]:
        """The threats the record shows apply and no analysis checks, which the Discussion weighs
        as other explanations of its findings beside the record's reading (or which stay among
        the limitations only, as the researcher chooses in a guided run). Asked once."""
        if self._alternatives is not None:
            return self._alternatives
        from logos_writing.steps.axis import THREAT_TABLE
        from logos_writing.threat_reading import bearing, stated_in, strongest

        hypotheses = [
            s.hypothesis_id
            for s in self.frame.statements.values()
            if getattr(s, "type", None) == "finding" and getattr(s, "hypothesis_id", None)
        ]
        table = (
            self.ctx.read_json("axis", THREAT_TABLE).get("threats") or []
            if self.ctx.exists("axis", THREAT_TABLE)
            else []
        )
        found = [
            {
                "statement": sid,
                "threat_id": t["threat"],
                "threat": t["name"],
                "mechanism": t["mechanism"],
                "direction": t.get("direction", ""),
                "checked_in_part": t.get("checks", []),
                "bears_on": t.get("bears_on", []),
                # The finding's other explanation to meet first: the gravest threat on it.
                "strongest_for": [
                    h
                    for h in hypotheses
                    if (top := strongest(table, h)) is not None and top["threat"] == t["threat"]
                ],
            }
            for t in bearing(table, set(hypotheses))
            if (sid := stated_in(t)) in self.frame.statements
        ]
        self._alternatives = []
        if not found:
            return self._alternatives
        names = ", ".join(a["threat"] for a in found)
        explain_facts = [
            OptionFact(
                name="threats that apply and no check tests fully",
                value=len(found),
                ref=", ".join(t["threat_id"] for t in found),
            ),
            OptionFact(
                name="of them tested in part by a check of the record",
                value=sum(bool(t["checked_in_part"]) for t in found),
                ref="axis/ThreatTable.json",
            ),
        ]
        decided = research_decision(
            self.ctx,
            "D-explain",
            "The record shows threats no analysis checks. How should the Discussion explain the "
            "findings?",
            [
                AskOption(
                    id="weigh",
                    label=f"Weigh {names} as other explanations of the findings, beside the "
                    "reading the record gives",
                    description="The Discussion sets each threat beside the record's reading of "
                    "the finding it bears on, with which way it would move the result",
                    source_refs=[t["threat_id"] for t in found],
                    facts=explain_facts,
                ),
                AskOption(
                    id="limits_only",
                    label=f"State {names} among the limitations only",
                    description="The Discussion explains the findings by the record's reading "
                    "alone; the threats are stated only in the Limitations",
                    source_refs=[t["threat_id"] for t in found],
                    facts=explain_facts,
                ),
            ],
            "weigh",
            "a finding another mechanism could produce is explained only when that mechanism is "
            "weighed against it",
        )
        self.decisions.append(decided)
        if decided["answer"] == "weigh":
            self._alternatives = found
        return self._alternatives

    def limit_order(self, statements: list[str]) -> list[str]:
        """The order the Limitations take their limits in: by how gravely each bears on the
        claims, as code reads the record (a threat that applies and nothing checks first, then
        one a check tests only in part; then a claim the producer withholds; then the part of
        the question the study does not answer; then the rest as planned). Asked once, of the
        researcher in a guided run; empty when the plan's own order stands."""
        if self._limit_order is not None:
            return self._limit_order
        from logos_writing.steps.axis import THREAT_TABLE
        from logos_writing.threat_reading import stated_in
        from logos_writing.threat_reading import unchecked as open_threats

        table = (
            self.ctx.read_json("axis", THREAT_TABLE).get("threats") or []
            if self.ctx.exists("axis", THREAT_TABLE)
            else []
        )
        # A limitation that states several threats is as grave as the least checked of them.
        grave: dict[str, str] = {}
        for t in open_threats(table):
            sid = stated_in(t)
            grave[sid] = "none" if "none" in (grave.get(sid), t["coverage"]) else t["coverage"]

        def rank(sid: str) -> int:
            if grave.get(sid) == "none":
                return 0
            if grave.get(sid) == "partial":
                return 1
            if sid.startswith("LIM-claim-"):
                return 2
            if sid == "LIM-question-scope":
                return 3
            return 4

        limits = [x for x in statements if x.startswith("LIM-")]
        ranked = sorted(limits, key=lambda x: (rank(x), limits.index(x)))
        self._limit_order = []
        if len(limits) < 2 or ranked == limits:
            return self._limit_order
        order_facts = [
            OptionFact(
                name="limits no check of the record tests",
                value=sum(rank(x) == 0 for x in limits),
                ref=", ".join(x for x in limits if rank(x) == 0),
            ),
            OptionFact(
                name="limits tested only in part",
                value=sum(rank(x) == 1 for x in limits),
                ref=", ".join(x for x in limits if rank(x) == 1),
            ),
            OptionFact(name="limits in all", value=len(limits)),
        ]
        decided = research_decision(
            self.ctx,
            "D-limits",
            "In what order should the Limitations take their limits?",
            [
                AskOption(
                    id="by_threat",
                    label="The gravest first: " + ", ".join(ranked),
                    description="First the threats no check of the record tests, then those "
                    "tested only in part, then the claims the record withholds, then the part of "
                    "the question the study does not answer, then the rest",
                    source_refs=ranked,
                    facts=order_facts,
                ),
                AskOption(
                    id="as_planned",
                    label="As the plan has them: " + ", ".join(limits),
                    description="The order the outline gave them",
                    source_refs=limits,
                    facts=order_facts,
                ),
            ],
            "by_threat",
            "a limit that bears on the main claim and that no analysis checks is what a reader "
            "must meet first",
        )
        self.decisions.append(decided)
        if decided["answer"] == "by_threat":
            self._limit_order = ranked
        return self._limit_order

    def mend(
        self, out: list[dict], gaps: list[str], failing: list[dict[str, Any]]
    ) -> tuple[list[dict], list[str]] | None:
        """The plan built again where its hard rules fail (``failing``, the scorecard's rows):
        each section a failing rule names is planned again from its paragraphs, told what fails,
        and the rest stands as it was. A section is taken again only if that breaks no more
        rules. None when a failing rule names no section of the plan."""
        ids = [s["section_id"] for s in self.sections]
        by_section: dict[str, list[str]] = {}
        for r in failing:
            where = str(r.get("locator") or "")
            sid = where if where in ids else where.split("-", 1)[0]
            if sid not in ids or sid in CODE_SECTIONS:
                return None
            told = f"{r.get('rule')}: {r.get('note')}" if r.get("note") else str(r.get("rule"))
            by_section.setdefault(sid, []).append(told)
        self.ctx.checkpoint()

        def again(sid: str, told: list[str]) -> Callable[[], tuple[list[dict], list[str]]]:
            sec = next(s for s in self.sections if s["section_id"] == sid)
            before = [p for p in out if p["section_id"] == sid]
            return lambda: self.section(
                sec, call=f"contracts-{sid}-mend", revise=(before, list(dict.fromkeys(told)))
            )

        # Each section is mended from its own paragraphs and what fails in them: at once.
        mended = side_by_side(self.ctx, [again(sid, told) for sid, told in by_section.items()])
        for sid, (planned, left) in zip(by_section, mended, strict=True):
            had = [g for g in gaps if g.startswith(f"{sid}: ") and not _authors(g)]
            if len([g for g in left if not _authors(g)]) > len(had):
                continue
            out = [*[p for p in out if p["section_id"] != sid], *planned]
            out.sort(key=lambda p: ids.index(p["section_id"]))
            gaps = [*[g for g in gaps if not g.startswith(f"{sid}: ")], *left]
        self.show(out)
        return out, gaps

    def read_outline(self, out: list[dict], gaps: list[str]) -> tuple[list[dict], list[str]]:
        """The whole plan read before a sentence is written: a paragraph that adds nothing is
        cheapest to mend here. A section is planned again only if that breaks no more rules."""
        self.outline_read = []
        earlier: list[dict] = []
        for n in range(1, OUTLINE_ROUNDS + 1):
            if n > 1 and out_of_time(self.ctx):
                break  # the plan was read once; it is not read again past the stage's time
            self.ctx.checkpoint()
            ids = {p["paragraph_id"] for p in out}

            def known(r, final, ids=ids) -> list[str]:
                bad = sorted(
                    {x for f in r.findings for x in (f.paragraph_id, f.other) if x and x not in ids}
                )
                return [f"no such paragraph: {bad}"] if bad else []

            read, _ = ask(
                self.ctx,
                f"outline-read-{n}",
                role=self.ctx.settings.verify_model_role,
                system=OUTLINE_READ,
                task={
                    "kind": "outline_read",
                    "story": self.story,
                    "paragraphs": outline_reading(out, self.frame),
                    **({"earlier_findings": earlier} if earlier else {}),
                },
                schema=OutlineRead,
                check=known,
            )
            sections_of_paragraph = {p["paragraph_id"]: p["section_id"] for p in out}
            # A section written free is divided by its writer: what the reader of the plan finds
            # of its paragraphs is the writer's to answer when it writes.
            found = [
                f
                for f in read.findings
                if f.paragraph_id in ids
                and not self.written_free(sections_of_paragraph[f.paragraph_id])
            ]
            if not found:
                break
            by_section: dict[str, list] = {}
            sections = {p["paragraph_id"]: p["section_id"] for p in out}
            for f in found:
                by_section.setdefault(sections[f.paragraph_id], []).append(f)
            changed = []
            for sid, mine in by_section.items():
                sec = next(s for s in self.sections if s["section_id"] == sid)
                before = [p for p in out if p["section_id"] == sid]
                had = [g for g in gaps if g.startswith(f"{sid}: ") and not _authors(g)]
                planned, left = self.section(
                    sec,
                    call=f"contracts-{sid}-read-{n}",
                    revise=(before, [told_outline(f) for f in mine]),
                )
                now = [g for g in left if not _authors(g)]
                if len(now) > len(had):
                    continue
                out = [*[p for p in out if p["section_id"] != sid], *planned]
                out.sort(
                    key=lambda p: [s["section_id"] for s in self.sections].index(p["section_id"])
                )
                gaps = [*[g for g in gaps if not g.startswith(f"{sid}: ")], *left]
                changed.append(sid)
            self.outline_read.append(
                {"findings": [f.model_dump() for f in found], "planned_again": changed}
            )
            earlier = [f.model_dump() for f in found if sections[f.paragraph_id] in changed]
            if not changed:
                break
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

    def card_inputs(self) -> tuple[dict[str, str], list[str], list[str], bool, int, int]:
        """What the paragraphs' scorecard reads beside the tree: each statement's words, the
        glossary, the key terms, whether the reader works in the study's own field, the most
        sentences of context such a reader is given, and the most sources one bracket prints."""
        frame = self.frame
        return (
            {k: v.approved_text or v.text for k, v in frame.statements.items()},
            frame.terms,
            frame.key_terms,
            not self.story.get("reader", {}).get("field"),
            self.ctx.settings.peer_context_sentences,
            frame.profile.cites_per_bracket,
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
            statement_spans={k: v.spans for k, v in frame.statements.items()},
            core=frame.core_of,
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
    cites_per_bracket: int = 4,
    short: dict[tuple[str, str], int] | None = None,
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
    planned = [
        (f"{p.paragraph_id}.s{n}", x.cites)
        for _, p in tree.paragraphs()
        for n, x in enumerate(p.sentences, start=1)
    ]
    rows += rows_from(crowded_cite_problems(planned, cites_per_bracket), "cites-per-sentence", "M")
    for family, book in (
        ("slot-coverage", ""),
        ("shape-position", "Schimel, Writing Science, 11.1-11.2"),
        ("paragraph-anchors", ""),
        ("pattern-slots", "The Craft of Research, 13.5"),
        ("sentence-content", ""),
        ("hypothesis-once", ""),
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
    counts = {
        p.paragraph_id: len(p.sentences) for _, p in tree.paragraphs() if p.state == "planned"
    }
    rows += rows_from(
        patterns.outside_target(counts), "paragraph-length", "M", "The Craft of Research, 13.5"
    )
    # What the record gives too little for a body paragraph is recorded, not filled with words.
    rows += rows_from(
        [
            f"{p.paragraph_id}: the record gives it {n} sentences of its own, fewer than the three "
            "a body paragraph develops its point in, and no paragraph next to it could take it"
            for section, p in tree.paragraphs()
            if (n := (short or {}).get((section.template, p.slot or ""))) is not None
        ],
        "short-by-record",
        "M",
        "The Craft of Research, 13.5",
    )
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


def indirect_studies(pkg, keys: dict[str, str]) -> list[dict[str, str]]:
    """The cards of the plan that the record calls indirect studies: each with how far it may be
    compared, or "level not recorded" when no stage recorded it, which is never comparable."""
    foundation = pkg.scientific_foundation
    return [
        {"card_id": s.card_id, "comparable_as": s.comparable_as or "level not recorded"}
        for cell in (foundation.pair_evidence if foundation else [])
        for s in cell.related_studies
        if s.card_id in keys
    ]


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
    # Only the comparisons the argument locked set a prior result beside this study's.
    locked = locked_comparisons(frame.statements, keys)

    def classed(plan: SynthesisPlan) -> SynthesisPlan:
        # Code, not the model, records whether two results share a measure and a data set.
        return annotate(plan, frame.atoms, frame.evidence.pkg, frame.bank_metrics)

    task = {
        "kind": "synthesis",
        "atoms": [a.as_json() for a in atoms],
        "this_study": attributes_of_study(frame.evidence.pkg),
        "locked_comparisons": [
            {
                "statement_id": sid,
                "card_id": card,
                "hypothesis_id": h,
                "text": frame.statements[sid].approved_text or frame.statements[sid].text,
            }
            for (card, h), sid in locked.items()
        ],
        "indirect_studies": indirect_studies(frame.evidence.pkg, keys),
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
        check=lambda plan, final: plan_problems(classed(plan), atoms, keys, ids, locked),
    )
    kept: list = []
    for c in classed(result).comparisons:
        c = c.model_copy(update={"statement_id": locked.get((c.card_id, c.hypothesis_id), "")})
        if not plan_problems(SynthesisPlan(comparisons=[*kept, c]), atoms, keys, ids, locked):
            kept.append(c)
    return SynthesisPlan(comparisons=kept), [f"synthesis: {p}" for p in left]


def limit_weights(ctx: RunContext) -> list[dict[str, Any]]:
    """How each limitation the Limitations discuss was weighed at the lock: the claims it could
    change, which way, how much, and what would resolve it."""
    from logos_writing.steps.evaluate import LIMIT_PLAN

    if not ctx.exists("evaluate", LIMIT_PLAN):
        return []
    plan = ctx.read_json("evaluate", LIMIT_PLAN)
    keep = ("statement", "changes", "bears_on", "direction", "size", "remedy", "threat")
    return [
        {k: w.get(k) for k in keep if w.get(k) not in (None, "", [])}
        for w in plan.get("weights") or []
        if w.get("place") != "supplement"
    ]


def stance_decision(ctx: RunContext, synthesis):
    """How the paper stands against the prior studies it can compare with: as the plan reads
    each one (agreeing, differing, extending), or setting each beside this study as another
    perspective, its direction said and no stance taken. The plan is the recommended way; the
    researcher chooses in a guided run."""
    from logos_writing.comparability import COMPARED

    if synthesis is None:
        return synthesis, None
    compared = [c for c in synthesis.comparisons if c.comparability in COMPARED]
    if not compared:
        return synthesis, None
    way = {"same": "the same direction", "opposite": "the opposite direction"}
    planned = "; ".join(
        f"{c.card_id} on {c.hypothesis_id}: {c.relation.replace('_', ' ')}, "
        f"{way.get(c.direction, 'direction not reported')}"
        for c in compared
    )
    refs = list(
        dict.fromkeys(
            x for c in compared for x in (c.card_id, c.hypothesis_id, c.statement_id) if x
        )
    )
    stance_facts = [
        OptionFact(
            name="prior studies compared on a comparable measure",
            value=len(compared),
            ref="contracts/SynthesisPlan.json",
        ),
        OptionFact(
            name="of them on the same measure, comparable in size",
            value=sum(c.comparability == "size" for c in compared),
        ),
        OptionFact(
            name="of them in the same direction as this study",
            value=sum(c.direction == "same" for c in compared),
        ),
    ]
    decided = research_decision(
        ctx,
        "D-stance",
        "How should the paper stand against the prior studies it can compare with?",
        [
            AskOption(
                id="as_planned",
                label=f"As the plan reads them: {planned}",
                description="Each prior study is said to agree with, differ from or extend this "
                "one, as far as the comparability class of its measure allows",
                source_refs=refs,
                facts=stance_facts,
            ),
            AskOption(
                id="beside",
                label="Set each beside this study as another perspective: what it measured and "
                "found, with no claim that they agree or differ",
                description="No stance is taken: the Discussion sets each study's measure and "
                "finding beside this one",
                source_refs=refs,
                facts=stance_facts,
            ),
        ],
        "as_planned",
        "each comparison is on a measure code classed as comparable from the bank's metrics",
    )
    if decided["answer"] == "beside":
        ids = {id(c) for c in compared}
        synthesis = synthesis.model_copy(
            update={
                "comparisons": [
                    c.model_copy(update={"relation": "perspective", "warrant": "none"})
                    if id(c) in ids
                    else c
                    for c in synthesis.comparisons
                ]
            }
        )
    return synthesis, decided


#: The decisions of the plan in the order their sections come: the stance first.
DECISION_ORDER = ("D-stance", "D-explain", "D-limits")


def _decision_order(d: dict[str, Any]) -> int:
    stop = d.get("stop")
    return DECISION_ORDER.index(stop) if stop in DECISION_ORDER else len(DECISION_ORDER)


def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    frame = frame_of(ctx)
    synthesis, synthesis_gaps = plan_synthesis(ctx, frame)
    synthesis, stance = stance_decision(ctx, synthesis)
    frame.synthesis = synthesis
    planner = Planner(ctx, frame, feedback)
    if stance is not None:
        planner.decisions.append(stance)
    define = list(glossary(frame.evidence.pkg)["define"])

    def with_bank(card: Scorecard, tree: ManuscriptTree) -> Scorecard:
        """With a Writing Bank snapshot, the bank's convergence checks on these paragraphs (logos
        spec 11, WB-606 to WB-608)."""
        planned = [ParagraphContract.model_validate(p) for p in contracts_in(tree)]
        card.rows += bank_writing.plan_rows(ctx, planned)
        return card

    built_last: dict[str, tuple[list[dict], list[str]]] = {}

    def paragraph_options(note: str | None, mended: tuple[list[dict], list[str]] | None = None):
        before = built_last["plan"][0] if note is not None and "plan" in built_last else None
        out, gaps = mended if mended is not None else planner.all(note, before)
        built_last["plan"] = (out, gaps)
        tree = planner.tree(out)
        options = [
            (
                Option(
                    option_id="built",
                    label="The paragraphs as planned",
                    strategy=(
                        "its failing rules mended"
                        if mended is not None
                        else "as planned"
                        if note is None
                        else "with your note"
                    ),
                    scorecard=with_bank(
                        paragraphs_card(tree, gaps, *planner.card_inputs(), short=planner.short()),
                        tree,
                    ),
                ),
                (out, gaps, tree),
            )
        ]
        discussion = next((s for s in planner.sections if s["section_id"] == "discussion"), None)
        shown: dict[str, Any] = {}
        # The other Discussions were shown with the plan being mended and none was taken: a
        # mend builds again only what its failing rules name.
        # A Discussion written free is not planned other ways: its writer divides it.
        others = (
            DISCUSSION_STRATEGIES
            if discussion and mended is None and not planner.written_free("discussion")
            else ()
        )
        # Each other Discussion is planned from the same outline and record: at once.
        ways = side_by_side(
            ctx,
            [
                lambda n=n, steer=steer: planner.section(
                    discussion, call=f"contracts-discussion-option-{n + 1}", strategy=steer
                )
                for n, (_, steer) in enumerate(others)
            ],
        )
        for n, ((name, _), (planned, left)) in enumerate(zip(others, ways, strict=True)):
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
                        scorecard=with_bank(
                            paragraphs_card(
                                alt_tree, alt_gaps, *planner.card_inputs(), short=planner.short()
                            ),
                            alt_tree,
                        ),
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
        card = with_bank(
            paragraphs_card(tree, gaps, *planner.card_inputs(), short=planner.short()), tree
        )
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

    def paragraph_mend(failing: list[dict[str, Any]]):
        plan = built_last.get("plan")
        mended = planner.mend(*plan, failing) if plan is not None else None
        return paragraph_options(None, mended) if mended is not None else None

    (out, gaps, tree), p4 = run_checkpoint(
        ctx,
        feedback,
        "P4",
        "Do these paragraphs, each with its pattern, shape, point and data, make each section?",
        paragraph_options,
        edit=paragraph_edit,
        mend=paragraph_mend,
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
    # The bank's techniques of the steps the plan took, read against the plan and the record:
    # a section's writer is given only those that apply, each with its ground.
    from logos_writing.technique_reading import TECHNIQUE_TABLE, read_techniques

    techniques = read_techniques(
        ask,
        ctx,
        bank_writing.technique_items(ctx, out, planner.step_choices),
        [{k: p.get(k) for k in ("paragraph_id", "section_id", "job", "moves")} for p in out],
        brief(frame.evidence, case_of(ctx)),
        frame.evidence.ledger,
        reading_lines(frame.evidence),
    )
    return StepResult(
        outputs={
            MANUSCRIPT_TREE: tree.model_dump(mode="json"),
            TECHNIQUE_TABLE: {"techniques": techniques},
            OUTLINE_READ_JSON: {"rounds": planner.outline_read},
            STEP_PLAN: {"sections": planner.step_choices},
            # The sections are planned at once, so their decisions are kept in the order of the
            # sections that take them, the same on every run.
            DECISIONS: {"decisions": sorted(planner.decisions, key=_decision_order)},
            **({SYNTHESIS_PLAN: synthesis.model_dump(mode="json")} if synthesis else {}),
            **checkpoints.outputs(ctx, feedback, [p4, p5]),
        },
        gaps=gaps,
    )
