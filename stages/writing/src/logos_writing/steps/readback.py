"""S12 Reverse AIF Verification: read the draft back against the frozen graph.

The Reverse Verifier (the review model) reads the draft without its plan and lists the claims
each sentence makes, matched to the frozen statements. Code compares: a claim no frozen statement
says, a claim worded more strongly or widely than allowed, a missing caveat, a citation outside the
paragraph's contract. Slips are rewritten from the paragraph's contract; a widened claim changes
what the paper says, so the researcher decides it."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

from logos_engine import AskOption, RunContext, StepResult
from pydantic import BaseModel, Field

from logos_writing.edits import broken_form
from logos_writing.exhibits import tables
from logos_writing.paper import (
    DraftParagraph,
    Frame,
    Paper,
    ParagraphContract,
    free_paragraph,
    paper_said_once_problems,
    paragraph_problems,
    unify_scales,
    with_core,
    with_placeholder,
)
from logos_writing.parallel import even_parts
from logos_writing.prompts import READBACK, REWRITE
from logos_writing.render import markdown
from logos_writing.steps.common import (
    DECISIONS,
    FROZEN,
    GRAPH_DELTA,
    PAPER_JSON,
    VERIFIED_DRAFT,
    ask,
    brief,
    case_of,
    frame_of,
    latest_paper,
    planned_paragraphs,
    side_by_side,
    sources_brief,
    stage_event,
    statements_brief,
    writing_ledger,
)
from logos_writing.steps.draft import figure_titles, neutralize
from logos_writing.steps.guard import faults_of
from logos_writing.style import ORDER, VERB_OF, strength_of
from logos_writing.verbalize import CODE_SECTIONS


class ReadClaim(BaseModel):
    sentence_id: str
    claim: str = Field(min_length=1)
    strength: Literal["show", "indicate", "suggest", "none"]
    scope: Literal["same", "wider"]
    match: str = Field(
        description="The frozen statement id it states, record when it only reports the study "
        "record, or new"
    )
    caveat_present: bool | None = Field(
        default=None, description="For a matched claim with a qualifier: is the qualifier there?"
    )


class ReadbackOut(BaseModel):
    claims: list[ReadClaim]


def each_match(claim: ReadClaim, frame: Frame) -> list[ReadClaim]:
    """A claim that states several statements, matched to them in one answer ("H1;H2;H3"), once
    for each: the reader told which they are, and is not asked again (COIL run 7: 54 seconds)."""
    ids = [x for x in re.split(r"[\s;,]+", claim.match) if x]
    if claim.match in frame.statements or len(ids) < 2 or set(ids) - set(frame.statements):
        return [claim]
    return [claim.model_copy(update={"match": x}) for x in dict.fromkeys(ids)]


class Rewritten(BaseModel):
    paragraph: DraftParagraph


def contracts_of(ctx: RunContext) -> dict[str, ParagraphContract]:
    return {p["paragraph_id"]: ParagraphContract.model_validate(p) for p in planned_paragraphs(ctx)}


def annotated(paper: Paper, frame: Frame) -> str:
    """The draft as a reader sees it, each sentence with its id, without the plan."""
    from logos_writing.tokens import render

    lines = [f"# {render(paper.title, frame.ledger, {}, lambda k: '')}", ""]
    for sec in paper.sections:
        lines += [f"## {sec.heading}", ""]
        for p in sec.paragraphs:
            for i, s in enumerate(p.sentences, start=1):
                labels = {k: k for k in frame.labels}
                text = render(
                    s.text, frame.ledger, labels, lambda keys: "(" + "; ".join(keys) + ")"
                )
                lines.append(f"<{p.paragraph_id}.s{i}> {text}")
            lines.append("")
    return "\n".join(lines)


def rewrite(
    ctx: RunContext,
    para: DraftParagraph,
    contract: ParagraphContract | None,
    problems: list[str],
    frame: Frame,
    name: str,
    extra: dict | None = None,
    paper: Paper | None = None,
    guard: Callable[[DraftParagraph], str | None] | None = None,
) -> tuple[DraftParagraph, list[str]]:
    """The paragraph rewritten from its contract to resolve ``problems``. ``paper``: the paper the
    paragraph stands in, so that a rewrite never prints again a result another sentence states.
    ``guard``: why the caller would not take a rewrite (a rule of its section or of the paper it
    breaks), told to the writer while it can still write again, never only after."""
    if free_paragraph(para.paragraph_id) and paper is not None:
        # A paragraph written free has no contract and is never rewritten from one: its own
        # editor says it again on what was found, judged as it was written (spec 15, 5.6).
        from logos_writing.free import revise_paragraph

        return revise_paragraph(ctx, frame, paper, para, problems, name, guard=guard)
    once = set(paper_said_once_problems(paper, frame)) if paper is not None else set()

    def check(out: Rewritten, final: bool) -> list[str]:
        # The paragraph is checked as it would enter the paper, code's sentences placed again:
        # checked as the writer gave it, a code sentence the writer moved was put in a second
        # time after the check, and the Conclusion said what it left open twice.
        written = as_code_wrote(out.paragraph, para, contract, frame)
        issues = paragraph_problems(written, contract, frame)
        if out.paragraph.paragraph_id != para.paragraph_id:
            issues.append(f"keep the paragraph id {para.paragraph_id}")
        if paper is not None:
            placed = paper.replace_paragraph(written)
            issues += [x for x in paper_said_once_problems(placed, frame) if x not in once]
        if guard is not None and not issues and (why := guard(written)):
            issues.append(why)
        return issues

    carried = set(contract.statements) if contract else set()
    out, left = ask(
        ctx,
        name,
        role="stage",
        system=REWRITE,
        task={
            "kind": "rewrite",
            "paragraph": para.model_dump(mode="json"),
            "contract": contract.model_dump(mode="json") if contract else None,
            "problems": problems,
            "statements": statements_brief(
                {k: v for k, v in frame.statements.items() if k in carried}
            ),
            "wording": {k: VERB_OF[v] for k, v in frame.strength.items() if k in carried},
            "ledger": writing_ledger(frame),
            "study": brief(frame.evidence, case_of(ctx)),
            "sources": sources_brief(
                [s for s in frame.sources if contract and s.key in contract.cites]
            ),
            **(extra or {}),
        },
        schema=Rewritten,
        check=check,
    )
    fixed = as_code_wrote(out.paragraph, para, contract, frame)
    return fixed, left


def as_code_wrote(
    written: DraftParagraph,
    before: DraftParagraph,
    contract: ParagraphContract | None,
    frame: Frame,
) -> DraftParagraph:
    """A rewritten paragraph with code's sentences code's again: one the writer gave back word
    for word keeps its origin, and each sentence the contract has code write is code's, as the
    draft placed it. Taken as the writer's, code's sentence on the questions left open was read
    as said twice and rewritten with one hypothesis's reason given for all three."""
    by_code = {s.text: s for s in before.sentences if s.origin == "code"}

    def kept(s):
        text = neutralize(s.text, frame)
        own = by_code.get(text)
        if own is not None:
            return s.model_copy(update={"text": text, "origin": "code", "check": own.check})
        return s.model_copy(update={"text": text, "origin": "model"})

    return with_placeholder(
        with_core(
            written.model_copy(
                update={
                    "paragraph_id": before.paragraph_id,
                    "sentences": [kept(s) for s in written.sentences],
                }
            ),
            contract,
            frame,
        ),
        frame,
    )


def derived_only(said, frame) -> bool:
    """The sentence reports, without a claim verb, only values the record holds or code computed
    from results its statements carry: each value mark is one of those results (or a part of
    one) or a ledger value whose inputs are."""
    from logos_writing.tokens import token_keys

    if strength_of(said.text) != "none":
        return False
    carried = {
        k.split(".", 1)[0]
        for x in said.statements
        for k in getattr(frame.statements.get(x), "keys", [])
    }
    values = [k for k, _ in token_keys(said.text) if not k.endswith(".verdict")]
    values = [k for k in values if not k.startswith(("tab:", "fig:"))]

    def from_carried(key: str) -> bool:
        if key.split(".", 1)[0] in carried:
            return True
        entry = frame.ledger.get(key)
        return (
            bool(entry and entry.inputs)
            and all(
                i.split(".", 1)[0] in carried or i.split(".", 1)[0] not in frame.ledger
                for i in entry.inputs
            )
            and any(i.split(".", 1)[0] in carried for i in entry.inputs)
        )

    return bool(carried) and bool(values) and all(from_carried(k) for k in values)


#: The body as the drafting step read it back, for this step to find: what each sentence said
#: then, the claims found in it, and what the reading left open.
READ_AHEAD = "ReadAhead.json"


def said_in(paper: Paper) -> dict[str, str]:
    """Each sentence of the body by its id, whatever scale a value of it is printed at (the paper
    settles one scale per value once its abstract stands: ``unify_scales``)."""
    from logos_writing.tokens import TOKEN

    return {
        sid: TOKEN.sub(lambda m: f"{{{{{m.group(1)}}}}}", s.text) for sid, s in paper.sentences()
    }


def qualifiers_of(ctx: RunContext, frame: Frame) -> dict[str, str]:
    """The limit a claim's own sentence carries (the card's main qualifier), as the claim was
    approved with it; the other concessions are acknowledged where the paper discusses them."""
    return {
        c["claim_id"]: c.get("main_qualifier") or c["qualifier"]
        for c in ctx.read_json("evaluate", FROZEN)["cards"]
        if c["claim_id"] in frame.statements
    }


#: How many sentences one reading of the claims takes, about: a longer section is read in parts,
#: all at once. A reading takes as long as its answer, and COIL's Results took 48 seconds in one
#: while every other section was read in half of that.
READ_TOGETHER = 10


def parts_of(paragraphs: list[tuple[str, set[str]]]) -> list[list[tuple[str, set[str]]]]:
    """The paragraphs of a section, each with its sentences' ids, in as many parts as their
    sentences ask for, each about as long as the others."""
    sentences = sum(len(ids) for _, ids in paragraphs)
    count = min(len(paragraphs), -(-sentences // READ_TOGETHER))
    if count <= 1:
        return [paragraphs]
    return even_parts(paragraphs, -(-len(paragraphs) // count), lambda p: len(p[1]))


def read_claims(
    ctx: RunContext, frame: Frame, paper: Paper, call: str = "readback", ahead: dict | None = None
) -> tuple[list[ReadClaim], list[str]]:
    """The claims each section makes, matched to the frozen statements, and what the reading
    left open. ``ahead``: an earlier reading of the same body, which holds for every section
    that still says what it said then."""
    shared = {
        "kind": "readback",
        "draft": annotated(paper, frame),
        "frozen": statements_brief(frame.statements),
        "qualifiers": qualifiers_of(ctx, frame),
    }
    held = (ahead or {}).get("said") or {}
    said = said_in(paper)

    def part(section_id: str, n: int, only: list[tuple[str, set[str]]]):
        """One reading: the section whole, or (``n``) one part of its paragraphs."""
        ids = {x for _, mine in only for x in mine}

        def check(out: ReadbackOut, final: bool) -> list[str]:
            out.claims = [x for c in out.claims for x in each_match(c, frame)]
            problems = []
            bad = sorted({c.sentence_id for c in out.claims} - ids)
            if bad:
                problems.append(f"not sentences of {section_id}: {bad}")
            bad = sorted({c.match for c in out.claims} - set(frame.statements) - {"new", "record"})
            if bad:
                problems.append(f"match a frozen statement id, record or new, not {bad}")
            return problems

        return lambda: ask(
            ctx,
            f"{call}-{section_id}" + (f"-{n}" if n else ""),
            role="review",
            system=READBACK,
            task={
                **shared,
                "read_section": section_id,
                **({"read_paragraphs": [pid for pid, _ in only]} if n else {}),
            },
            schema=ReadbackOut,
            check=check,
        )

    # A claim is matched sentence by sentence against the locked statements, so each section is
    # read by its own call with the whole draft before it, all at once: one call over the whole
    # paper took up to five minutes (I16). A section code wrote whole holds no claim to match.
    parts = [
        (
            sec.section_id,
            [
                (
                    p.paragraph_id,
                    {f"{p.paragraph_id}.s{n}" for n in range(1, len(p.sentences) + 1)},
                )
                for p in sec.paragraphs
            ],
        )
        for sec in paper.sections
        if any(not frame.trusted(s) for p in sec.paragraphs for s in p.sentences)
    ]
    every = {sid: {x for _, ids in paragraphs for x in ids} for sid, paragraphs in parts}
    claims: list[ReadClaim] = []
    left: list[str] = []
    stands = {
        sid
        for sid, ids in every.items()
        if held
        and {x: held.get(x) for x in ids} == {x: said.get(x) for x in ids}
        and not any(x.rsplit("-", 1)[0] == sid and x not in ids for x in held)
    }
    if stands:
        ids_of = {x for sid in stands for x in every[sid]}
        claims += [
            c
            for raw in ahead["claims"]
            if (c := ReadClaim.model_validate(raw)).sentence_id in ids_of
        ]
        parts = [x for x in parts if x[0] not in stands]
        left += [x for x in ahead.get("left") or [] if x.split(":", 1)[0] in stands]
    readings = [
        (sid, n if len(pieces) > 1 else 0, only)
        for sid, paragraphs in parts
        for pieces in [parts_of(paragraphs)]
        for n, only in enumerate(pieces, start=1)
    ]
    for (sid, _, only), (read, problems) in zip(
        readings, side_by_side(ctx, [part(*x) for x in readings]), strict=True
    ):
        ids = {x for _, mine in only for x in mine}
        claims += [c for c in read.claims if c.sentence_id in ids]
        left += [f"{sid}: {x}" for x in problems]
    place = {sid: n for n, (sid, _) in enumerate(paper.sentences())}
    return sorted(claims, key=lambda c: place.get(c.sentence_id, len(place))), left


def read_back(
    ctx: RunContext, frame, paper, call: str = "readback", ahead: dict | None = None
) -> tuple[dict[str, list[dict]], dict[str, list[str]], list[dict], list[str]]:
    """The paper read back against the frozen claims: each claim a sentence makes, matched to a
    locked statement, the record or nothing, with whether it is wider or stronger than the
    locked claim and whether the sentence that first states a claim in a section keeps its
    qualifier. Returns the delta, what to fix by paragraph, the widened claims and the gaps."""
    qualifiers = qualifiers_of(ctx, frame)
    order = [sid for sid, _ in paper.sentences()]
    claims, left = read_claims(ctx, frame, paper, call, ahead)
    gaps = [f"readback: {p}" for p in left]
    sentences = dict(paper.sentences())
    delta: dict[str, list[dict]] = {
        k: [] for k in ("matched", "record", "widened", "new", "missing_caveat", "slips")
    }
    to_fix: dict[str, list[str]] = {}
    widened: list[dict] = []
    # A limit is said once in a section (The Craft of Research, 8.3.2): with the first sentence
    # there that states the claim; a later one names the claim without it.
    first: dict[tuple[str, str], str] = {}
    for c in sorted(
        claims,
        key=lambda c: order.index(c.sentence_id) if c.sentence_id in order else len(order),
    ):
        if c.match in frame.statements:
            first.setdefault((c.sentence_id.split("-", 1)[0], c.match), c.sentence_id)
    for c in claims:
        if c.sentence_id not in sentences:
            continue
        pid = c.sentence_id.rsplit(".s", 1)[0]
        said = sentences[c.sentence_id]
        if frame.trusted(said):
            delta["record"].append(c.model_dump())  # code wrote it from the package
            continue
        # A report of the record claims nothing: a claim verb in it makes it a new claim.
        if c.match == "record" and strength_of(sentences[c.sentence_id].text) == "none":
            delta["record"].append(c.model_dump())
            continue
        # A value code computed from a result the sentence's statement carries (the gain as
        # dropouts found at the test set's size) is the record's, not a claim to lock (v142).
        if c.match in ("new", "record") and derived_only(said, frame):
            delta["record"].append(c.model_dump())
            continue
        if c.match in ("new", "record"):
            delta["new"].append(c.model_dump())
            to_fix.setdefault(pid, []).append(
                f"{c.sentence_id} claims “{c.claim}”, which no locked claim says: remove "
                "it or restate it as the statements the contract gives"
            )
            continue
        delta["matched"].append(c.model_dump())
        allowed = frame.strength.get(c.match)
        stronger = (
            allowed is not None
            and ORDER[strength_of(sentences[c.sentence_id].text)] > ORDER[allowed]
        )
        if c.scope == "wider" or stronger:
            widened.append({**c.model_dump(), "allowed": VERB_OF[allowed or "none"]})
        opens = first.get((c.sentence_id.split("-", 1)[0], c.match)) == c.sentence_id
        if c.caveat_present is False and qualifiers.get(c.match) and opens:
            delta["missing_caveat"].append(c.model_dump())
            to_fix.setdefault(pid, []).append(
                f"{c.sentence_id} states {c.match} without its qualifier: {qualifiers[c.match]}"
            )
    return delta, to_fix, widened, gaps


def run(ctx: RunContext) -> StepResult:
    frame = frame_of(ctx)
    paper = latest_paper(ctx, "draft")
    contracts = contracts_of(ctx)
    ahead = ctx.read_json("draft", READ_AHEAD) if ctx.exists("draft", READ_AHEAD) else None
    delta, to_fix, widened, gaps = read_back(ctx, frame, paper, ahead=ahead)
    for sec in paper.sections:
        if sec.section_id in CODE_SECTIONS:
            continue  # written by code from the package; no contract slip to fix
        for p in sec.paragraphs:
            if free_paragraph(p.paragraph_id):
                continue  # written free: held to the paper's checks, not to a contract
            slips = [
                x
                for x in paragraph_problems(p, contracts.get(p.paragraph_id), frame)
                if not any(x.startswith(w["sentence_id"] + ":") for w in widened)
            ]
            if slips:
                delta["slips"] += [{"paragraph_id": p.paragraph_id, "problem": x} for x in slips]
                to_fix.setdefault(p.paragraph_id, []).extend(slips)
    decisions = []
    kept = []
    for n, w in enumerate(widened):
        pid = w["sentence_id"].rsplit(".s", 1)[0]
        delta["widened"].append(w)
        if n < 3:
            answer = ctx.ask(
                f"{w['sentence_id']} says more than {w['match']}. Which wording?",
                [
                    AskOption(
                        id="narrow",
                        label=f"Narrow it to the locked claim, at most “{w['allowed']}”",
                    ),
                    AskOption(
                        id="keep", label="Keep it, and send it to the reviewers as an open issue"
                    ),
                ],
                "narrow",
                f"It reads “{w['claim']}”; this changes what the paper claims, so the "
                "verifier cannot settle it alone.",
            )
            choice, by = answer.option_id, answer.by
        else:
            choice = ctx.assume(
                f"Narrow {w['sentence_id']}?",
                ["narrow", "keep"],
                "narrow",
                "only three questions per stage",
            )
            by = "agent"
        decisions.append({"stop": "K12", "sentence": w["sentence_id"], "answer": choice, "by": by})
        if choice == "narrow":
            to_fix.setdefault(pid, []).append(
                f"{w['sentence_id']} words {w['match']} beyond the locked claim: at most "
                f"“{w['allowed']}”, and no wider than the statement"
            )
        else:
            kept.append(w)
    fixed = []
    faults = faults_of(ctx, frame)
    # The paragraphs are rewritten at once against the drafted paper, then each is taken in turn
    # against the paper as it stands by then.
    base = paper
    items = [
        (pid, problems, para)
        for pid, problems in to_fix.items()
        if (para := base.paragraph(pid)) is not None
    ]
    written_all = side_by_side(
        ctx,
        [
            (
                lambda pid=pid, problems=problems, para=para: rewrite(
                    ctx, para, contracts.get(pid), problems, frame, f"readback-{pid}", paper=base
                )
            )
            for pid, problems, para in items
        ],
    )
    for (pid, problems, _), (new, left) in zip(items, written_all, strict=True):
        ctx.checkpoint()
        # A rewrite that breaks the paper's form is not taken: the paragraph stays as drafted,
        # with what the read-back found listed.
        why = broken_form(faults(paper), paper.replace_paragraph(new), faults)
        if why is None:
            paper = paper.replace_paragraph(new)
        fixed.append({"paragraph_id": pid, "problems": problems, "left": left, "undone": why})
        gaps += [f"{pid}: {p}" for p in ([*problems, why] if why else left)]
    paper = unify_scales(paper, frame)
    md = markdown(
        paper,
        frame.ledger,
        frame.sources,
        tables(frame.evidence),
        figure_titles(frame),
        polish=frame.polish,
    )
    stage_event(
        ctx,
        "readback_done",
        {k: len(v) for k, v in delta.items()} | {"rewritten": len(fixed), "kept": len(kept)},
        summary=f"{len(delta['matched'])} claims match; {len(delta['new'])} new, "
        f"{len(delta['widened'])} widened, {len(delta['missing_caveat'])} missing a caveat; "
        f"{len(fixed)} paragraphs rewritten",
    )
    return StepResult(
        outputs={
            GRAPH_DELTA: {**delta, "rewritten": fixed, "kept_widened": kept},
            VERIFIED_DRAFT: md,
            PAPER_JSON: paper.model_dump(mode="json"),
            DECISIONS: {"decisions": decisions},
        },
        gaps=gaps,
    )
