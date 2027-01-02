"""S09 IMRaD Outline & Section Blueprint: lay out the storyline, place every frozen statement in
its section as the contract says, and give each section its moves, figures and tables. Code checks
that the question, the method and the results line up."""

from __future__ import annotations

from collections.abc import Iterable

from logos_engine import RunContext, StepError, StepResult

from logos_writing import checkpoints
from logos_writing.argument import Graph
from logos_writing.argument_plan import ArgumentPlan, as_decided
from logos_writing.checkpoints import Option, Scorecard, rows_from, run_checkpoint
from logos_writing.exhibits import exhibit_of, figure_keys, repeated_figures, tables
from logos_writing.feedback import Feedback
from logos_writing.journal import home
from logos_writing.paper import (
    Outline,
    in_their_homes,
    outline_problems,
    required_sections,
    table_title,
)
from logos_writing.parallel import Ahead, side_by_side
from logos_writing.prompts import OUTLINE, STORY
from logos_writing.steps.common import (
    ARGUMENT_PLAN,
    BLUEPRINT,
    DECISIONS,
    GRAPH,
    JOURNAL_CONTRACT,
    PLACEMENT_MAP,
    RECORD_PROSE,
    SECTION_CONTRACTS,
    STORY_PLAN,
    STORY_PLAN_DRAFT,
    ask,
    brief,
    case_of,
    frame_of,
    show_draft,
    stage_event,
    statements_brief,
)
from logos_writing.steps.debate import exchanges_of
from logos_writing.steps.record import record_prose
from logos_writing.steps.synthesis import SYNTHESIS_DRAFT, as_draft, plan_synthesis
from logos_writing.steps.toulmin import cards_of
from logos_writing.story import (
    ACK,
    EXPLAIN,
    WARRANT,
    StoryChoice,
    StoryPlan,
    argued,
    build_story,
    choice_problems,
    consequence_premises,
    consequence_problems,
    explanations,
    main_point,
    soft_reasons,
    story_brief,
    term_candidates,
    three_step_problems,
)
from logos_writing.structure import width


def exhibits(frame) -> list[dict]:
    """Each figure and table, with the ledger keys of the values it shows: a sentence that
    prints values and points at one prints one of these."""
    pkg = frame.evidence.pkg
    out = [
        {"key": key, "title": exhibit_of(pkg, key).title}
        for key in figure_keys(pkg)
        if key in frame.labels
    ]
    out += [{"key": k, "title": table_title(k, pkg)} for k in tables(frame.evidence)]
    # a figure's own drawing (its curves) has no key a sentence can print
    return [
        {**e, "shows": sorted(k for k in frame.shown.get(e["key"], ()) if k in frame.ledger)}
        for e in out
    ]


def alignment(frame, outline: Outline) -> list[str]:
    """The question asks about the primary measure, the method measures it, the results report
    every finding."""
    spec = frame.evidence.pkg.protocol.specification
    primary = next((m for m in spec.metrics if m.primary), spec.metrics[0]).metric_id
    problems = []
    off = [
        h.hypothesis_id
        for h in spec.hypotheses
        if h.status == "planned" and primary not in h.metric_ids
    ]
    if off:
        problems.append(f"hypotheses {off} are not about the primary measure {primary}")
    off = [
        a.analysis_id
        for a in spec.analyses
        if a.analysis_class == "confirmatory" and a.metric_id != primary
    ]
    if off:
        problems.append(f"confirmatory analyses {off} do not use the primary measure {primary}")
    results = outline.section("results")
    findings = [s for s, st in frame.statements.items() if st.type == "finding"]
    missing = [f for f in findings if not results or f not in results.statements]
    if missing:
        problems.append(f"the results do not report {missing}")
    return problems


def plan_story(
    ctx: RunContext, frame, *, strategy: str = "", note: str | None = None, call: str = "story"
) -> tuple[StoryPlan, list[str]]:
    """The story of the paper from the locked argument; the writer words the consequence, the
    three-step sentence and the key terms, and code checks each. ``strategy``: how this version
    differs from the first; ``note``: the researcher's note on the version they saw."""
    case = case_of(ctx)
    statements = frame.statements
    message = main_point(statements, frame)
    premises = consequence_premises(frame, case)
    candidates = term_candidates(frame, statements, message or "")
    question = next((s.text for s in statements.values() if s.type == "question"), "")
    left: list[str] = []
    try:
        choice, left = ask(
            ctx,
            call,
            role="stage",
            system=STORY,
            task={
                "kind": "story",
                "question": question,
                "main_point": statements[message].text if message else "",
                "premises": premises,
                "candidate_terms": candidates,
                "study": brief(frame.evidence, case),
                **({"strategy": strategy} if strategy else {}),
                **({"researcher_comments": [note]} if note else {}),
            },
            schema=StoryChoice,
            check=lambda c, final: choice_problems(c, premises, candidates, question),
        )
    except StepError as exc:
        choice, left = None, [f"story: {exc}"]
    if choice is not None:
        # What code still rejects on the last try is left out, never written.
        if consequence_problems(choice.consequence_source, choice.consequence_span, premises):
            choice = choice.model_copy(update={"consequence_source": "", "consequence_span": ""})
        choice = choice.model_copy(
            update={"key_terms": [t for t in choice.key_terms if t in candidates][:6]}
        )
    graph = Graph.model_validate(ctx.read_json("graph", GRAPH))
    # An objection the researcher dropped from the argument plan is not answered in the paper,
    # and an answer they reworded is the one it gives.
    plan = ArgumentPlan.model_validate(ctx.read_json("evaluate", ARGUMENT_PLAN))
    exchanges = as_decided(exchanges_of(ctx), plan)
    story = build_story(frame, case, graph, cards_of(ctx), exchanges, choice)
    if (
        choice is not None
        and story.three_step
        and three_step_problems(
            choice,
            question,
            story.problem.consequence.span if story.problem.consequence else None,
        )
    ):
        story.three_step = None
        story.warnings.append("the three-step sentence could not be built from the premises")
    return story, left


OCAR_PLACES = ("opening", "challenge", "action", "resolution")


def story_card(story: StoryPlan, frame, left: list[str]) -> Scorecard:
    """P2: the story's four places hold only the plan's statements, the question comes before
    the objective, and the end comes back to the opening's terms."""
    made_up = [
        f"ocar.{place}: {x} is not a statement of the plan"
        for place in OCAR_PLACES
        for x in getattr(story.ocar, place)
        if x not in frame.statements
    ]
    rows = rows_from(made_up, "ocar-slots", "H", "Schimel, Writing Science, 4.3")
    empty = [
        f"{o.item}: nothing in the plan fills it"
        for o in story.omissions
        if o.item.startswith("ocar.")
    ]
    rows += rows_from(empty, "ocar-filled", "M", "Schimel, Writing Science, 4.3")
    kinds = [frame.statements[x].type for x in story.ocar.challenge if x in frame.statements]
    late = (
        "question" in kinds
        and "objective" in kinds
        and kinds.index("objective") < kinds.index("question")
    )
    rows += rows_from(
        ["ocar.challenge: the objective comes before the question"] if late else [],
        "question-first",
        "H",
        "Schimel, Writing Science, 7.2",
    )

    def said(ids: list[str]) -> list[str]:
        return [frame.statements[x].text for x in ids if x in frame.statements]

    opened = width(said(story.ocar.opening), story.key_terms)
    closed = width(said(story.ocar.resolution), story.key_terms)
    narrow = opened and closed and not set(opened) & set(closed)
    rows += rows_from(
        [f"ocar.resolution: shares no key term with the opening ({', '.join(opened)})"]
        if narrow
        else [],
        "width",
        "M",
        "Schimel, Writing Science, 5.6",
    )
    rows += rows_from(
        [
            f"{x}: a reason with no evidence of the record under it; argue it from the data, or "
            "drop it in the argument plan"
            for x in soft_reasons(story.reasons)
        ],
        "evidence-under-reason",
        "H",
        "The Craft of Research, 9.2",
    )
    rows += rows_from(story.warnings, "story", "M")
    rows += rows_from(left, "story-choice", "M")
    return Scorecard(checkpoint="P2", rows=rows)


def edit_sections(outline: Outline, params: dict) -> tuple[Outline, list[str]]:
    """The sections with the researcher's edits applied: a section moved, removed, or given or
    relieved of statements and exhibits (bind, unbind). Only the plan changes, never the record
    or the profile. Returns the outline and the edits that could not be applied, with why."""
    sections = [s.model_copy(deep=True) for s in outline.sections]
    refused: list[str] = []

    def find(sid: str | None):
        return next((s for s in sections if s.section_id == sid), None)

    for e in params.get("edits") or []:
        op, target = e.get("op"), find(e.get("section"))
        if target is None:
            refused.append(f"{op}: no section {e.get('section')}")
            continue
        ids = list(e.get("statements") or [])
        shown = list(e.get("exhibits") or [])
        if op == "remove":
            sections.remove(target)
        elif op == "move":
            after = find(e.get("after"))
            if e.get("after") is not None and after is None:
                refused.append(f"move {target.section_id}: no section {e.get('after')}")
                continue
            sections.remove(target)
            sections.insert(sections.index(after) + 1 if after else 0, target)
        elif op == "bind":
            target.statements = list(dict.fromkeys([*target.statements, *ids]))
            target.exhibits = list(dict.fromkeys([*target.exhibits, *shown]))
        elif op == "unbind":
            target.statements = [x for x in target.statements if x not in ids]
            target.exhibits = [x for x in target.exhibits if x not in shown]
        else:
            refused.append(f"{op}: not an edit of the sections")
    return outline.model_copy(update={"sections": sections}), refused


def outline_card(outline: Outline, frame, left: list[str], misaligned: list[str]) -> Scorecard:
    """P3: every required section is there once, each holds only statements of the locked plan,
    and the storyline lines up the question, the method and the results."""
    ids = [s.section_id for s in outline.sections]
    missing = [f"{x}: required section missing" for x in required_sections(frame) if x not in ids]
    twice = [f"{x}: planned twice" for x in dict.fromkeys(x for x in ids if ids.count(x) > 1)]
    loose = [
        f"{s.section_id}: {x} is not a statement of the locked plan"
        for s in outline.sections
        for x in s.statements
        if x not in frame.statements
    ]
    rows = rows_from(missing, "sections-required", "H")
    rows += rows_from(twice, "no-duplicate-section", "H")
    rows += rows_from(loose, "anchors-in-plan", "H")
    rows += rows_from(left, "outline-rules", "H")
    rows += rows_from(misaligned, "alignment", "M")
    return Scorecard(checkpoint="P3", rows=rows)


def _kept(a: list[str], b: list[str]) -> float:
    both = set(a) | set(b)
    return len(set(a) & set(b)) / len(both) if both else 1.0


STORY_STRATEGIES = (
    (
        "another consequence",
        "Take the consequence from a premise other than {source}, when another premise says "
        "what someone will do or decide with the answer.",
    ),
    (
        "the question's own terms",
        "Choose the key terms that the main point and the question themselves use.",
    ),
)


def story_label(head: str, story: StoryPlan, frame) -> str:
    """An option of the story in the researcher's terms: the claim it argues, in the record's
    words, and its reasons in the order the paper gives them."""
    from logos_writing.tokens import render

    st = frame.statements.get(story.message)
    said = (st.approved_text or st.text) if st is not None else story.message
    claim = render(said, frame.ledger, {}, lambda keys: "").strip().rstrip(".")
    reasons = ", then ".join(r.statement_id for r in story.reasons) or "none"
    return f"{head}: it argues that {claim[:1].lower()}{claim[1:]}; its reasons: {reasons}"


def story_options(
    ctx: RunContext, frame, note: str | None
) -> tuple[list[tuple[Option, StoryPlan]], dict]:
    """The story as planned, and up to two others, each built by one strategy. Each one goes up
    as a draft as soon as it is planned, the options beside the story they differ from."""
    call = "story" if note is None else "story-note"
    story, left = plan_story(ctx, frame, note=note, call=call)
    options: dict[str, dict] = {}

    def show(through: str) -> None:
        plan = story.model_dump(mode="json")
        draft = {**plan, "options": options, "through": through, "done": False}
        show_draft(ctx, STORY_PLAN_DRAFT, draft)

    show(call)
    out = [
        (
            Option(
                option_id="built",
                label=story_label("The story as planned", story, frame),
                strategy="as planned" if note is None else "with your note",
                scorecard=story_card(story, frame, left),
            ),
            story,
        )
    ]
    source = story.problem.consequence.source if story.problem.consequence else None
    others = [
        (n, name, steer.format(source=source))
        for n, (name, steer) in enumerate(STORY_STRATEGIES, start=1)
        if "{source}" not in steer or source is not None
    ]
    # Each option differs from the story, never from another option: they are planned at once.
    planned = side_by_side(
        ctx,
        [
            lambda n=n, steer=steer: plan_story(
                ctx, frame, strategy=steer, call=f"story-option-{n}"
            )
            for n, _, steer in others
        ],
    )
    for (n, name, _), (alt, alt_left) in zip(others, planned, strict=True):
        same = alt.key_terms == story.key_terms and (
            (alt.problem.consequence.source if alt.problem.consequence else None) == source
        )
        if same:
            show(f"story-option-{n}")
            continue  # the same story by another road is not another option
        changed = [
            *(["key terms"] if alt.key_terms != story.key_terms else []),
            *(
                ["consequence"]
                if (alt.problem.consequence.source if alt.problem.consequence else None) != source
                else []
            ),
        ]
        out.append(
            (
                Option(
                    option_id=chr(ord("A") + len(out) - 1),
                    label=story_label(f"A story with {name}", alt, frame),
                    strategy=name,
                    scorecard=story_card(alt, frame, alt_left),
                    changed=changed,
                    kept=_kept(story.key_terms, alt.key_terms),
                ),
                alt,
            )
        )
        options[out[-1][0].option_id] = {
            "label": out[-1][0].label,
            **alt.model_dump(mode="json"),
        }
        show(f"story-option-{n}")
    return out, {STORY_PLAN: ("writing.story_plan/v1", story.model_dump(mode="json"))}


def argue(outline: Outline, story: StoryPlan, explained: Iterable[str] = ()) -> Outline:
    """The Discussion argues the main point: each reason is the point of a paragraph of its own
    (The Craft of Research, 13.3.1), with the warrants the paper states and the objections it
    answers (10.3); the conceded objections it has no room for go to the Limitations.
    ``explained``: the possible reasons for findings code words from the record, which the
    Discussion gives where it reads those findings."""
    acks = {"discussion": [], "limitations": []}
    for a in story.acknowledgments:
        acks[a.place].append(ACK.format(a.exchange_id))
    adds = {
        "discussion": [
            *(r.statement_id for r in story.reasons),
            *(WARRANT.format(w.claim_id) for w in story.warrants),
            *acks["discussion"],
            *explained,
        ],
        "limitations": acks["limitations"],
    }
    return outline.model_copy(
        update={
            "sections": [
                sec.model_copy(
                    update={
                        "statements": list(
                            dict.fromkeys([*sec.statements, *adds.get(sec.section_id, [])])
                        )
                    }
                )
                for sec in outline.sections
            ]
        }
    )


def without_related_work(outline: Outline) -> Outline:
    """The outline without Related work, for a run with no literature cards, or with none of
    their statements given to it: the section has a paragraph for each theme of the cards, so it
    has none. What it carried goes to the Introduction."""
    gone = outline.section("related_work")
    if gone is None:
        return outline
    return outline.model_copy(
        update={
            "sections": [
                sec.model_copy(
                    update={"statements": list(dict.fromkeys([*sec.statements, *gone.statements]))}
                )
                if sec.section_id == "introduction"
                else sec
                for sec in outline.sections
                if sec is not gone
            ]
        }
    )


def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    """The plan of the paper, with how its Discussion compares prior studies drafted beside it."""
    with Ahead(ctx) as ahead:
        ahead.begin(SYNTHESIS_DRAFT, lambda: as_draft(plan_synthesis(ctx, frame_of(ctx))))
        result = plan_paper(ctx, feedback)
        if draft := ahead.spare(SYNTHESIS_DRAFT):
            result.outputs[SYNTHESIS_DRAFT] = draft
    return result


def plan_paper(ctx: RunContext, feedback: Feedback) -> StepResult:
    frame = frame_of(ctx)
    placement = ctx.read_json("journal", PLACEMENT_MAP)["placement"]
    contract = ctx.read_json("journal", JOURNAL_CONTRACT)
    frozen = [sid for sid in placement if placement[sid]]
    story, p2 = run_checkpoint(
        ctx,
        feedback,
        "P2",
        "Which claim should the paper argue, and in what order should its reasons come?",
        lambda note: story_options(ctx, frame, note),
    )
    story_left = [] if p2.approved else [f"P2 not approved ({p2.option_id} taken by {p2.by})"]
    frame.statements |= argued(story, frame.ledger)
    frame.statements |= explanations(frame.evidence, frame.statements)
    stage_event(
        ctx,
        "story_planned",
        {
            "main_point": story.message,
            "consequence": story.problem.consequence is not None,
            "key_terms": story.key_terms,
            "reasons": len(story.reasons),
            "acknowledgments": len(story.acknowledgments),
            "warrants": len(story.warrants),
            "warnings": story.warnings,
        },
        summary=f"Planned the story around {story.message or 'no main point'}; "
        f"{len(story.reasons)} reasons, {len(story.acknowledgments)} acknowledgments",
    )
    task = {
        "kind": "outline",
        "statements": statements_brief(
            {k: v for k, v in frame.statements.items() if k in placement}
        ),
        "placement": placement,
        "contract": contract,
        "exhibits": exhibits(frame),
        "study": brief(frame.evidence, case_of(ctx)),
        "story": story_brief(story, frame.statements),
        "researcher_comments": [],
    }

    def sections_options(note: str | None):
        if note is not None:
            task["researcher_comments"] = [note] if note else []
        planned, planned_left = ask(
            ctx,
            "outline" if note is None else "outline-note",
            role="stage",
            system=OUTLINE,
            task=task,
            schema=Outline,
            check=lambda o, final: outline_problems(
                in_their_homes(o, frame, frozen), frame, frozen
            ),
        )
        planned = argue(planned, story, [k for k in frame.statements if k.startswith(EXPLAIN[:4])])
        related = next((x for x in planned.sections if x.section_id == "related_work"), None)
        # Related Work reviews the prior studies the cards bear out; with none to carry, it goes.
        if not frame.cards or (related is not None and not related.statements):
            planned = without_related_work(planned)
        misaligned = alignment(frame, planned)
        option = Option(
            option_id="built",
            label="The sections as planned",
            strategy="as planned" if note is None else "with your note",
            scorecard=outline_card(planned, frame, planned_left, misaligned),
        )
        artifacts = {BLUEPRINT: ("writing.blueprint/v1", planned.model_dump(mode="json"))}
        return [(option, (planned, planned_left, misaligned))], artifacts

    def sections_edit(held: dict, params: dict):
        planned, _, _ = held.get(params.get("option", "built")) or held["built"]
        edited, refused = edit_sections(planned, params)
        # The edited outline is held to the rules the writer's outline is held to.
        left = outline_problems(edited, frame, frozen)
        misaligned = alignment(frame, edited)
        card = outline_card(edited, frame, left, misaligned)
        card.rows += rows_from(refused, "edit-refused", "M")
        option = Option(
            option_id="edited",
            label="The sections with your edits",
            strategy="your edits",
            scorecard=card,
        )
        artifacts = {BLUEPRINT: ("writing.blueprint/v1", edited.model_dump(mode="json"))}
        return option, (edited, left, misaligned), artifacts

    (outline, left, misaligned), p3 = run_checkpoint(
        ctx,
        feedback,
        "P3",
        "Do these sections, each with the statements and exhibits it carries, make the paper?",
        sections_options,
        edit=sections_edit,
    )
    decisions = [
        {"stop": d.checkpoint, "answer": d.option_id, "by": d.by, "approved": d.approved}
        for d in (p2, p3)
    ]
    # An obligation no statement carries goes to the section it belongs in, so it is still met.
    carried = {o for s in frame.statements.values() for o in s.obligations}
    placed = {s.section_id for s in outline.sections}
    loose = [o for o in frame.evidence.obligations if o.obligation_id not in carried]
    sections = []
    for sec in outline.sections:
        spec = frame.profile.section(sec.section_id)
        obligations = [
            o
            for sid in sec.statements
            if sid in frame.statements and placement.get(sid) == sec.section_id
            for o in frame.statements[sid].obligations
            if o in frame.obligations
        ]
        obligations += [o.obligation_id for o in loose if home(o.section, placed) == sec.section_id]
        sections.append(
            {
                **sec.model_dump(mode="json"),
                "words": list(spec.words) if spec else None,
                "obligations": list(dict.fromkeys(obligations)),
            }
        )
    stage_event(
        ctx,
        "outline_ready",
        {
            "sections": [s.section_id for s in outline.sections],
            "storyline": outline.storyline,
            "aligned": not misaligned,
        },
        summary=f"Storyline over {len(outline.sections)} sections"
        + ("" if not misaligned else "; " + misaligned[0]),
    )
    # Data and Methods are said as prose here, once the plan of the paper is kept, so every
    # later step reads the paper with the sentences it will print.
    prose, prose_gaps = record_prose(ctx, frame)
    return StepResult(
        outputs={
            BLUEPRINT: outline.model_dump(mode="json"),
            STORY_PLAN: story.model_dump(mode="json"),
            SECTION_CONTRACTS: {"sections": sections},
            DECISIONS: {"decisions": decisions},
            RECORD_PROSE: prose,
            **checkpoints.outputs(ctx, feedback, [p2, p3]),
        },
        gaps=[f"outline: {p}" for p in left + misaligned]
        + [f"story: {p}" for p in story_left]
        + prose_gaps
        + [
            f"outline: {k} is left out of the paper: a table shows each of its values, and each "
            "datum is shown once"
            for k in repeated_figures(frame.evidence)
        ],
    )
