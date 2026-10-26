"""Stage 8 - HYPOTHESIS_GEN: perspectives, debate, final set, independent review and novelty.

``generate`` (step ``hypothesize``, and the revision inside ``critique``) writes the set,
``review`` (step ``critique``) judges it and ``assess_novelty`` (step ``verify``) checks it
against the literature.

The perspectives propose candidates, the debate (``stages/hypothesis_debate.py``) challenges,
answers and reviews them, and the final merge builds the set from the candidates that survived:
each final hypothesis names the candidates it is built from, carries the caveats that still stand
against them, and is marked contested when one of them has a fatal objection standing. Candidates
with a standing fatal objection that the set does not use are kept on record as held back; any
other candidate the set leaves out is on record as not used, with the reason (a duplicate of a
final hypothesis, or over the limit). A hypothesis merged from several candidates says what it
takes from each, and candidates that predict different effects are never merged.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

from logos_hypothesis.literature.novelty import Judge, check_novelty
from logos_hypothesis.llm.models import LLMConfigError, LLMError
from logos_hypothesis.pipeline.contracts import (
    EQUIVALENCE,
    FINDING_CATEGORIES,
    FINDING_DUE,
    FINDING_KINDS,
    FINDING_SEVERITIES,
    MIN_HYPOTHESES,
    PREDICTIONS,
    RESOLUTION_STATUSES,
    REVISION_OUTCOMES,
    Findings,
    check_hypotheses,
    check_novelty_judgements,
    check_novelty_queries,
    hypothesis_reference_sets,
    hypothesis_unsupported_numbers,
    normalise_margin,
    normalise_prediction,
    settle_claim,
    tension_ids,
    written_text,
)
from logos_hypothesis.pipeline.models import StageContext
from logos_hypothesis.science import novelty_probe
from logos_hypothesis.science.base import (
    StageFailure,
    bullet_list,
    case_block,
    compact_json,
    gather_limited,
    request_json,
)
from logos_hypothesis.science.hypothesis_debate import (
    Candidate,
    Debate,
    check_perspective,
    run_debate,
)
from logos_hypothesis.science.synthesis import load_cards
from logos_hypothesis.storage.artifacts import utc_now

logger = logging.getLogger(__name__)

STAGE = 8

#: Marks the invented-number message; the review lists those through ``code_findings`` instead.
_NUMBERS_MARK = "do not appear in the cards, the synthesis or the research constraints"


def normalise_hypotheses(data: dict[str, Any]) -> None:
    """Canonicalise prediction spellings and equivalence margins in place before validation."""
    for hyp in data.get("hypotheses", []) if isinstance(data.get("hypotheses"), list) else []:
        if isinstance(hyp, dict):
            hyp["prediction"] = normalise_prediction(hyp.get("prediction"))
            if "equivalence_margin" in hyp:
                hyp["equivalence_margin"] = normalise_margin(hyp["equivalence_margin"])


def _prediction(h: dict[str, Any]) -> str:
    if h["prediction"] == EQUIVALENCE:
        return f"{h['prediction']} (within ±{h.get('equivalence_margin')})"
    return str(h["prediction"])


def render_hypotheses_markdown(doc: dict[str, Any]) -> str:
    lines = ["# Hypotheses", "", f"**Topic:** {doc['topic']}", ""]
    for h in doc["hypotheses"]:
        lines += [f"## {h['id']}: {h['statement']}", ""]
        rows = (
            ("Gap", h["gap_id"]),
            ("Evidence", ", ".join(h["evidence_refs"])),
            ("Exposure", h.get("exposure")),
            ("Outcome", h["outcome"]),
            ("Estimand", h.get("estimand")),
            ("Method", h.get("method")),
            ("Conditions", h.get("conditions")),
            ("Prediction", _prediction(h)),
            ("Claim type", h.get("claim_type")),
            ("Confounders", ", ".join(h.get("confounders") or [])),
            ("Falsified if", h["falsification_criteria"]),
            ("Rationale", h["rationale"]),
            ("Novelty", h["novelty"]),
            ("Risk", h.get("risk")),
            ("Settles tensions", ", ".join(h.get("tension_ids") or [])),
            ("Built from", ", ".join(h.get("from") or [])),
            ("Merged", h.get("merge_note")),
        )
        lines += [f"- **{k}:** {v}" for k, v in rows if v]
        limits = h["limitations"] if isinstance(h["limitations"], list) else [h["limitations"]]
        lines += ["- **Limitations:**"] + [f"  - {item}" for item in limits]
        if h.get("contested"):
            lines += ["- **Contested:** a fatal objection still stands:"]
            lines += [f"  - {o['from']}: {o['text']}" for o in h["contested"]]
        if h.get("kept_by_reviewer"):
            lines.append(f"- **Kept by the reviewer:** {h['kept_by_reviewer']}")
        lines.append("")
    if doc.get("held_back"):
        lines += ["## Held back", "", "A fatal objection stands against these candidates:", ""]
        for b in doc["held_back"]:
            lines.append(f"- **{b['candidate']}**: {b['hypothesis'].get('statement', '')}")
            lines += [f"  - {o['from']} ({o.get('flaw')}): {o['text']}" for o in b["objections"]]
        lines.append("")
    if doc.get("not_used"):
        lines += ["## Not used", "", "No fatal objection stands against these candidates:", ""]
        for u in doc["not_used"]:
            why = f"same claim as {u['of']}" if u["reason"] == "duplicate" else "over the limit"
            lines.append(f"- **{u['candidate']}** ({why}): {u['hypothesis'].get('statement', '')}")
            lines.append(f"  - {u['text']}")
        lines.append("")
    if doc.get("next_run_directions"):
        lines += [
            "## Directions for a later run",
            "",
            "These need a public dataset outside this run. This run does not test them.",
            "",
        ]
        lines += [
            f"- {d['statement']} (dataset {d['candidate_id']})" for d in doc["next_run_directions"]
        ]
        lines.append("")
    if doc.get("open_tensions"):
        lines += ["## Open tensions", "", "Not settled by any hypothesis: "
                  + ", ".join(doc["open_tensions"]), ""]  # fmt: skip
    if doc.get("disagreements"):
        lines += (
            ["## Unresolved disagreements", ""] + [f"- {d}" for d in doc["disagreements"]] + [""]
        )
    return "\n".join(lines)


def _perspective_markdown(role: str, hypotheses: list[dict[str, Any]]) -> str:
    lines = [f"# Perspective: {role}", ""]
    for i, h in enumerate(hypotheses, 1):
        lines += [f"{i}. {h.get('statement', '')}", ""]
    return "\n".join(lines)


async def _generate_perspectives(
    ctx: StageContext, variables: dict[str, Any], warnings: list[str]
) -> dict[str, list[dict[str, Any]]]:
    roles = ctx.prompts.role_names()

    async def one(role: str) -> tuple[str, list[dict[str, Any]] | None]:
        # A perspective written before a pause or a retried try of this attempt is reused.
        hyps = ctx.artifacts.read_partial(STAGE, ctx.attempt, f"perspective-{role}.json")
        if not isinstance(hyps, list):
            prompt = ctx.prompts.render_role(role, **variables)
            try:
                data, _ = await request_json(
                    ctx, prompt, label=f"perspective {role}", validate=check_perspective
                )
            except StageFailure as exc:
                warnings.append(f"perspective {role} failed: {exc.message}")
                return role, None
            hyps = [h for h in data["hypotheses"] if isinstance(h, dict)]
            ctx.artifacts.write_partial(STAGE, ctx.attempt, f"perspective-{role}.json", hyps)
        if hyps:
            ctx.artifacts.write_json(
                STAGE, f"perspectives/{role}.json", {"role": role, "round": 0, "hypotheses": hyps}
            )
            ctx.artifacts.write_text(
                STAGE, f"perspectives/{role}.md", _perspective_markdown(role, hyps)
            )
            await ctx.progress("perspective", file=f"perspectives/{role}.json", role=role, round=0)
        return role, hyps

    await ctx.progress("perspectives_plan", roles=list(roles))
    results = await gather_limited([lambda r=r: one(r) for r in roles], ctx.settings.concurrency)
    current = {role: hyps for role, hyps in results if hyps}
    if not current:
        raise StageFailure("NO_PERSPECTIVES", "no perspective produced usable hypotheses")
    return current


#: Card fields a hypothesis is checked against: how the paper studied it, what it found, its limits.
EVIDENCE_FIELDS = ("method", "findings", "limitations")
MAX_EVIDENCE_CHARS = 600


def _evidence_view(card: dict[str, Any]) -> dict[str, Any]:
    view: dict[str, Any] = {
        "card_id": card["card_id"], "title": card.get("title"), "year": card.get("year"),
    }  # fmt: skip
    for key in EVIDENCE_FIELDS:
        if card.get(key):
            view[key] = str(card[key])[:MAX_EVIDENCE_CHARS]
    return view


#: Why a candidate with no fatal objection standing is left out of the final set.
NOT_USED_REASONS = ("duplicate", "over_limit", "lead_direction")
#: Run-constraint prefixes that carry the research lead's direction to this stage.
#: Other "Research lead:" lines (a directive, a known risk) are not direction.
LEAD_DIRECTION_PREFIXES = ("Research lead: Handoff:", "Feedback from a later stage: ")


#: The sign of a prediction follows the estimand's subtraction order, so a sign clash may be
#: a wording difference only.
_SIGN_ADVICE = (
    "if the claims are the same and only the subtraction order differs (exposure and "
    "comparator, or which subgroup is subtracted from which), write the hypothesis in the "
    "canonical orientation (exposure minus comparator), list the reversed candidate in "
    "'reoriented' and say in its text that its sign is flipped; if they truly predict opposite "
    "effects, keep them separate"
)
_FLIP = {"< 0": "> 0", "> 0": "< 0"}


def _reoriented(entry: dict[str, Any]) -> set[str]:
    raw = entry.get("reoriented")
    return {x for x in raw if isinstance(x, str)} if isinstance(raw, list) else set()


def _oriented(candidate: Candidate, flipped: bool) -> Any:
    """A candidate's predicted sign, flipped when the merge declares its subtraction reversed."""
    sign = normalise_prediction(candidate.hypothesis.get("prediction"))
    return _FLIP.get(sign, sign) if flipped else sign


def _merge_problems(
    tag: str, h: dict[str, Any], sources: list[str], candidates: dict[str, Candidate]
) -> list[str]:
    """A merge joins candidates that predict the same effect and says what each contributes."""
    if len(set(sources)) < 2:
        return []
    problems = []
    flipped = _reoriented(h)
    if stray := sorted(flipped - set(sources)):
        problems.append(f"{tag}: reoriented {stray} must be candidates listed in from")
    signs = {_oriented(candidates[x], x in flipped) for x in sources}
    # Candidates are checked lightly; compare only predictions written in a canonical form.
    if len(signs) > 1 and signs <= set(PREDICTIONS):
        problems.append(
            f"{tag}: merges candidates that predict different effects ({sorted(map(str, signs))});"
            f" {_SIGN_ADVICE}"
        )
    # Negligible-effect candidates also claim a size: "within ± margin".
    margins = {
        normalise_margin(candidates[x].hypothesis.get("equivalence_margin"))
        for x in sources
        if normalise_prediction(candidates[x].hypothesis.get("prediction")) == EQUIVALENCE
    }
    if len(margins) > 1:
        problems.append(
            f"{tag}: merges negligible-effect candidates with different equivalence margins "
            f"({sorted(map(str, margins))}); keep the one whose margin the cards support and "
            "list the other in not_used as its duplicate, naming both margins in text"
        )
    if not (isinstance(h.get("merge_note"), str) and h["merge_note"].strip()):
        problems.append(f"{tag}: built from {sorted(set(sources))}; say in merge_note what it "
                        "takes from each")  # fmt: skip
    return problems


def _predicts(h: dict[str, Any]) -> Any:
    return normalise_prediction(h.get("prediction"))


def _not_used_problems(
    data: dict[str, Any],
    items: list,
    unused: set[str],
    maximum: int,
    candidates: dict[str, Candidate],
    lead_directed: bool = False,
) -> list[str]:
    """Every candidate without a fatal objection that the set leaves out says why."""
    raw = data.get("not_used") or []
    if not isinstance(raw, list):
        return ["not_used must be a list"]
    final = {str(h.get("id")): h for h in items if isinstance(h, dict)}
    problems, seen = [], set()
    for i, entry in enumerate(raw):
        c = entry.get("candidate") if isinstance(entry, dict) else None
        tag = f"not_used[{i}]"
        if c not in unused:
            problems.append(f"{tag}: candidate {c!r} is used by the set or is held back by a "
                            f"fatal objection; list only {sorted(unused)}")  # fmt: skip
            continue
        seen.add(c)
        reason = entry.get("reason")
        if reason not in NOT_USED_REASONS:
            problems.append(f"{tag}: reason must be one of {list(NOT_USED_REASONS)}")
        elif reason == "duplicate" and str(entry.get("of")) not in final:
            problems.append(f"{tag}: a duplicate names in 'of' the final hypothesis that already "
                            "makes its claim")  # fmt: skip
        elif reason == "duplicate" and _oriented(
            candidates[c], c in _reoriented(entry) or entry.get("reoriented") is True
        ) != _predicts(final[str(entry["of"])]):
            # Two negligible-effect claims that differ only in margin are one study: a duplicate.
            problems.append(
                f"{tag}: {c} predicts {_predicts(candidates[c].hypothesis)} but {entry['of']} "
                f"predicts {_predicts(final[str(entry['of'])])}; {_SIGN_ADVICE}; if they are "
                "separate claims, use it, or give over_limit when the set is full"
            )
        elif reason == "over_limit" and len(items) < maximum:
            problems.append(f"{tag}: the set has {len(items)} of at most {maximum} hypotheses; "
                            f"there is room for {c}")  # fmt: skip
        elif reason == "lead_direction" and not lead_directed:
            problems.append(f"{tag}: this run has no research-lead direction (no "
                            f"'Research lead: Handoff:' or 'Feedback from a later stage:' "
                            f"constraint, no review comments); "
                            f"use {c} or give duplicate or over_limit")  # fmt: skip
        if not _text(entry.get("text")):
            problems.append(f"{tag}: say why in text")
    missing = sorted(unused - seen)
    if missing:
        problems.append(f"candidates {missing} are not used; build hypotheses from them or list "
                        "them in not_used with the reason")  # fmt: skip
    return problems


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def check_merge(
    data: Any,
    candidates: dict[str, Candidate],
    minimum: int,
    maximum: int,
    lead_directed: bool = False,
) -> Findings:
    """The final set's size, its sources, the rule that a candidate with a fatal objection
    standing is used only when the set cannot be filled from cleared ones, merges that keep
    each source's claim, and a reason for every cleared candidate left out.

    Only ``from`` naming known candidates is hard (traceability). The rest is soft: on the last
    attempt it is accepted and recorded, and it never ends the run."""
    f = Findings()
    items = data.get("hypotheses") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return f  # check_hypotheses reports the missing list
    low = max(MIN_HYPOTHESES, min(minimum, len(candidates)))
    f.require(bool(items), "write at least one hypothesis")
    f.expect(
        low <= len(items) <= maximum or not items,
        f"write between {low} and {maximum} hypotheses (every candidate that survived, merged "
        f"where two say the same thing); got {len(items)}",
    )
    clean, contested, used = 0, [], set()
    for i, h in enumerate(items):
        if not isinstance(h, dict):
            continue
        tag = f"hypothesis {h.get('id') or i}"
        sources = h.get("from")
        if not (isinstance(sources, list) and sources and all(isinstance(x, str) for x in sources)):
            f.error(f"{tag}: from must list the candidate ids it is built from")
            continue
        unknown = sorted(set(sources) - set(candidates))
        if unknown:
            f.error(f"{tag}: from {unknown} are not candidates (allowed: {sorted(candidates)})")
            continue
        used |= set(sources)
        for problem in _merge_problems(tag, h, sources, candidates):
            f.soft_error(problem)
        if any(candidates[x].fatal for x in sources):
            contested.append(str(h.get("id") or i))
        else:
            clean += 1
    if contested and clean >= minimum:
        f.soft_error(
            f"hypotheses {contested} build on candidates whose fatal objection stands, while "
            f"{clean} are built from cleared ones; leave them out"
        )
    if not f.errors:
        unused = {c.id for c in candidates.values() if not c.fatal and c.id not in used}
        for problem in _not_used_problems(data, items, unused, maximum, candidates, lead_directed):
            f.soft_error(problem)
    return f


def _valid_chosen_values(value: Any) -> list[dict[str, Any]]:
    """The well-formed ``{field, value, why}`` entries of ``chosen_values``; others are dropped."""
    if not isinstance(value, list):
        return []
    return [
        c
        for c in value
        if isinstance(c, dict)
        and _text(c.get("field"))
        and _text(str(c.get("value", "")))
        and len(str(c.get("why") or "").split()) >= 4
    ]


def _annotate(hypotheses: list[dict[str, Any]], candidates: dict[str, Candidate]) -> None:
    """Carry what still stands against each hypothesis's sources onto it: fatal objections make
    it contested, caveats become limitations."""
    for h in hypotheses:
        sources = [candidates[x] for x in h["from"]]
        h["contested"] = [o.summary() for c in sources for o in c.fatal]
        h["caveats"] = [o.summary() for c in sources for o in c.caveats]
        limits = h.get("limitations")
        limits = list(limits) if isinstance(limits, list) else [limits] if limits else []
        limits += [
            f"Debate caveat from the {c['from']} perspective: {c['text']}" for c in h["caveats"]
        ]
        h["limitations"] = limits


def _held_back(hypotheses: list[dict[str, Any]], candidates: dict[str, Candidate]) -> list[dict]:
    """Candidates with a fatal objection standing that the set does not use."""
    used = {x for h in hypotheses for x in h["from"]}
    return [
        {
            "candidate": c.id,
            "role": c.role,
            "number": c.number,
            "hypothesis": c.hypothesis,
            "objections": [o.summary() for o in c.fatal],
        }
        for c in candidates.values()
        if c.fatal and c.id not in used
    ]


def drop_redundant_not_used(data: Any, candidates: dict[str, Candidate]) -> None:
    """Drop not_used entries for candidates the set uses or a fatal objection holds back: code
    already records both, so a repair round for them is wasted (live: 9 of 23 rejected merges)."""
    items = data.get("hypotheses") if isinstance(data, dict) else None
    raw = data.get("not_used") if isinstance(data, dict) else None
    if not (isinstance(items, list) and isinstance(raw, list)):
        return
    used = {
        x
        for h in items
        if isinstance(h, dict) and isinstance(h.get("from"), list)
        for x in h["from"]
        if isinstance(x, str)
    }
    accounted = used | {c.id for c in candidates.values() if c.fatal}
    # A malformed entry (e.g. a list of ids) stays for check_merge to report.
    data["not_used"] = [
        e
        for e in raw
        if not (
            isinstance(e, dict)
            and isinstance(e.get("candidate"), str)
            and e["candidate"] in accounted
        )
    ]


def _not_used(data: dict[str, Any], candidates: dict[str, Candidate]) -> list[dict[str, Any]]:
    """Candidates with no fatal objection standing that the set leaves out, with the reason.
    An entry the last attempt left invalid (a warning by then) is dropped."""
    ids = {str(h.get("id")) for h in data["hypotheses"]}
    out = []
    for entry in data.get("not_used") or []:
        if not (
            isinstance(entry, dict)
            and entry.get("candidate") in candidates
            and entry.get("reason") in NOT_USED_REASONS
            and (entry["reason"] != "duplicate" or str(entry.get("of")) in ids)
        ):
            continue
        c = candidates[entry["candidate"]]
        out.append(
            {
                "candidate": c.id, "role": c.role, "number": c.number, "hypothesis": c.hypothesis,
                "reason": entry["reason"],
                "of": str(entry["of"]) if entry["reason"] == "duplicate" else None,
                "text": _text(entry.get("text")),
                "caveats": [o.summary() for o in c.caveats],
            }
        )  # fmt: skip
    return out


async def _novelty_queries(
    ctx: StageContext, hypotheses: list[dict[str, Any]]
) -> tuple[list[str], list[str]]:
    """One keyword query per hypothesis, in the set's order, and the problems met writing them.

    The novelty check is advisory: when no valid queries come back the search is skipped and the
    report says why, rather than the stage failing after the debate.
    """
    ids = {str(h["id"]) for h in hypotheses}
    views = [
        {k: h.get(k) for k in ("id", "statement", "exposure", "outcome", "conditions")}
        for h in hypotheses
    ]
    prompt = ctx.prompts.render(
        "novelty_queries", topic=ctx.topic, hypotheses_json=compact_json(views)
    )
    try:
        data, _ = await request_json(
            ctx, prompt, label="novelty_queries",
            validate=lambda d: check_novelty_queries(d, ids),
        )  # fmt: skip
    except StageFailure as exc:
        return [], [f"no search: the search queries could not be written ({exc.message})"]
    by_id = {str(r["hypothesis_id"]): " ".join(str(r["query"]).split()) for r in data["queries"]}
    return [by_id[str(h["id"])] for h in hypotheses], []


#: Characters of each abstract the novelty judge reads.
MAX_JUDGED_ABSTRACT_CHARS = 1500


def _novelty_judge(ctx: StageContext, problems: list[str]) -> Judge:
    """The model reads the papers closest to each hypothesis and says whether one tests it.

    When no valid judgement comes back the report says so (``problems``) instead of the stage
    failing after the debate: the novelty check is advisory.
    """

    async def judge(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]] | None:
        papers = {str(i["hypothesis"]["id"]): {p["paper_id"] for p in i["papers"]} for i in items}
        views = [
            {
                **{k: i["hypothesis"].get(k)
                   for k in ("id", "statement", "exposure", "outcome", "conditions", "prediction")},
                "papers": [
                    {**p, "abstract": p["abstract"][:MAX_JUDGED_ABSTRACT_CHARS]}
                    for p in i["papers"]
                ],
            }
            for i in items
        ]  # fmt: skip
        prompt = ctx.prompts.render(
            "novelty_judge", topic=ctx.topic, items_json=compact_json(views)
        )
        try:
            data, _ = await request_json(
                ctx, prompt, label="novelty_judge",
                validate=lambda d: check_novelty_judgements(d, papers),
            )  # fmt: skip
        except StageFailure as exc:
            problems.append(f"no judgement: the papers could not be judged ({exc.message})")
            return None
        return {str(r["hypothesis_id"]): r for r in data["judgements"]}

    return judge


async def generate(ctx: StageContext) -> list[str]:
    """Perspectives, debate and the final set: writes ``hypotheses.json`` and ``.md``."""
    synthesis = ctx.artifacts.read_json(7, "synthesis.json")
    cards = load_cards(ctx)
    valid_gaps, valid_refs = hypothesis_reference_sets(synthesis, cards)
    valid_tensions = tension_ids(synthesis)
    settings = ctx.settings
    warnings: list[str] = []

    synthesis_view = {
        "overview": synthesis.get("overview"),
        "clusters": synthesis["clusters"],
        # Only tensions with an id can be settled by a hypothesis (older syntheses have none).
        "tensions": [
            t for t in synthesis.get("tensions") or [] if isinstance(t, dict) and t.get("id")
        ],
        "gaps": synthesis["gaps"],
        "prioritized_opportunities": synthesis.get("prioritized_opportunities", []),
        # What each citable card reports: without it a hypothesis cannot be checked against the
        # evidence it cites (already shown, or contradicted).
        "cards": [_evidence_view(c) for c in cards],
    }
    dataset_vars = ctx.prompts.dataset_variables(ctx.dataset.block if ctx.dataset else None)
    variables: dict[str, Any] = {
        "topic": ctx.topic,
        "case_block": case_block(ctx),
        "constraints": bullet_list(ctx.constraints),
        "feedback": ctx.feedback,
        "synthesis_json": compact_json(synthesis_view),
        "valid_refs": ", ".join(sorted(valid_refs)),
        "valid_gaps": ", ".join(sorted(valid_gaps)),
        **dataset_vars,
    }

    positions = await _generate_perspectives(ctx, variables, warnings)
    debate: Debate = await run_debate(ctx, positions, variables, valid_refs, warnings)
    candidates = debate.candidates()
    if not candidates:
        raise StageFailure("NO_PERSPECTIVES", "every hypothesis of the debate was withdrawn")

    prompt = ctx.prompts.render(
        "hypothesis_gen",
        topic=ctx.topic,
        case_block=variables["case_block"],
        constraints=variables["constraints"],
        feedback=ctx.feedback,
        valid_refs=variables["valid_refs"],
        valid_gaps=variables["valid_gaps"],
        synthesis_json=variables["synthesis_json"],
        perspectives="\n\n".join(c.block() for c in candidates.values()),
        judge_assessment=debate.assessment,
        min_hypotheses=str(settings.min_hypotheses),
        max_hypotheses=str(settings.max_hypotheses),
        **ctx.prompts.with_suggestions(
            dataset_vars, ctx.dataset.suggestions_block if ctx.dataset else ""
        ),
    )

    owed = (
        re.findall(r"^- finding (\S+) at ", ctx.feedback, re.MULTILINE) if ctx.review_phase else []
    )

    lead_directed = bool(owed) or any(
        c.startswith(LEAD_DIRECTION_PREFIXES) for c in ctx.constraints
    )

    prior = _prior_statements(ctx)
    named = _named_ids(ctx, prior)
    # A finding may name a hypothesis the set no longer has (the set was written again).
    gone = (
        [
            fid
            for fid, hid in re.findall(
                r"^- finding (\S+) at item:([^/\s]+)", ctx.feedback, re.MULTILINE
            )
            if hid not in prior
        ]
        if prior
        else []
    )

    # What a number in a hypothesis may rest on: the synthesis, the cards, the researcher's own
    # words (the case block of the prompt included) and the allowed ids (an id such as card-p-12
    # is not a claim).
    number_source = " ".join([
        written_text(synthesis), written_text(cards), ctx.topic, " ".join(ctx.constraints),
        case_block(ctx), ctx.feedback, " ".join(sorted(valid_refs | valid_gaps | valid_tensions)),
    ])  # fmt: skip

    def validate(data: dict[str, Any]) -> Findings:
        normalise_hypotheses(data)
        drop_redundant_not_used(data, candidates)
        f = check_hypotheses(data, valid_gaps, valid_refs, valid_tensions, ctx.dataset)
        # An invented number is repaired in the repair rounds; if the last attempt still has one,
        # it passes as a warning and the review raises a blocking finding (no crashed run).
        # That finding is the record, so the number is not listed again as "left unresolved".
        items = data.get("hypotheses") if isinstance(data, dict) else None
        for hid, bad in (
            hypothesis_unsupported_numbers(items, number_source) if isinstance(items, list) else {}
        ).items():
            f.soft_error(
                f"hypothesis {hid}: {bad['numbers']} in {bad['field']} {_NUMBERS_MARK}; remove "
                "them, or declare a number you chose yourself in chosen_values with field, "
                "value and why"
            )
        f.extend(
            check_merge(
                data,
                candidates,
                settings.min_hypotheses,
                settings.max_hypotheses,
                lead_directed,
            )
        )
        if owed:
            f.extend(_check_revision_responses(data, owed, gone))
        if prior:
            f.extend(_check_ids_bound(data, prior, named))
        return f

    await ctx.progress("merge", perspectives=sorted(debate.positions))
    data, soft = await request_json(ctx, prompt, label="hypothesis_gen", validate=validate)
    hypotheses = data["hypotheses"]
    for h in hypotheses:
        # A soft rule may have been accepted on the last attempt: make the fields safe to use.
        for key in ("outcome", "rationale", "novelty"):
            if not isinstance(h.get(key), str):
                h[key] = ""
        if not isinstance(h.get("gap_id"), str):
            h["gap_id"] = ""  # an unknown gap_id stays as written; the review records it
        limits = h.get("limitations")
        h["limitations"] = (
            limits if isinstance(limits, list) else [limits] if isinstance(limits, str) else []
        )
        if "chosen_values" in h:
            h["chosen_values"] = _valid_chosen_values(h["chosen_values"])
        settle_claim(h)
        h["tension_ids"] = [t for t in h.get("tension_ids") or [] if t in valid_tensions]
        h.pop("reoriented", None)  # a check aid; merge_note says which sign was flipped
        if len(set(h["from"])) < 2:
            h.pop("merge_note", None)  # only a hypothesis merged from several candidates has one
        if h["prediction"] != EQUIVALENCE:
            h.pop("equivalence_margin", None)
    _annotate(hypotheses, candidates)
    unsupported = hypothesis_unsupported_numbers(hypotheses, number_source)
    ctx.artifacts.write_json(STAGE, "unsupported_numbers.json", unsupported)
    # Soft problems the last attempt left; the review turns each into a finding.
    ctx.artifacts.write_json(STAGE, "unresolved.json", [m for m in soft if _NUMBERS_MARK not in m])
    settled = {t for h in hypotheses for t in h["tension_ids"]}
    doc = {
        "schema_version": 1,
        "topic": ctx.topic,
        "hypotheses": hypotheses,
        # Candidates left out with a fatal objection standing; a reviewer may keep one.
        "held_back": _held_back(hypotheses, candidates),
        # Candidates with no fatal objection that the set leaves out, with the reason; a
        # reviewer may keep one too.
        "not_used": _not_used(data, candidates),
        # Tensions of the synthesis that no hypothesis of the set settles.
        "open_tensions": sorted(valid_tensions - settled),
        "disagreements": [str(d) for d in data.get("disagreements") or []],
        "perspectives": sorted(debate.positions),
        "debate_rounds": ctx.settings.debate_rounds,
        "generated_at": utc_now(),
    }
    contested = [h["id"] for h in hypotheses if h["contested"]]
    if contested:
        warnings.append(
            f"hypotheses {', '.join(contested)} are contested: a fatal objection to what they "
            "are built from still stands"
        )
    suggestions = ctx.dataset.suggestions if ctx.dataset else {}
    directions = [
        {
            "statement": d["statement"].strip(),
            "candidate_id": d["candidate_id"],
            # The lock keeps a direction only while this very dataset is still suggested.
            "source_url": suggestions[str(d["candidate_id"])].source_url,
        }
        for d in data.get("next_run_directions") or []
    ]
    if directions:  # a run without suggested datasets keeps its set as before
        doc["next_run_directions"] = directions
    ctx.artifacts.write_json(STAGE, "hypotheses.json", doc)
    ctx.artifacts.write_text(STAGE, "hypotheses.md", render_hypotheses_markdown(doc))
    if owed:
        ctx.artifacts.write_json(
            STAGE, "revision_responses.json", {"items": data["revision_responses"]}
        )
    return [*warnings, *soft]


async def assess_novelty(ctx: StageContext) -> list[str]:
    """Compare the set in ``hypotheses.json`` with the literature; writes ``novelty_report.json``.

    The check is advisory and skipped when the ``novelty_check`` setting is off.
    """
    if not ctx.settings.novelty_check:
        return []
    warnings: list[str] = []
    doc = ctx.artifacts.read_json(STAGE, "hypotheses.json")
    await ctx.progress("novelty", hypotheses=len(doc["hypotheses"]))
    queries_doc = ctx.artifacts.read_json(3, "queries.json")
    seen = ctx.artifacts.read_jsonl(4, "candidates.jsonl")
    searches, query_problems = await _novelty_queries(ctx, doc["hypotheses"])
    judge_problems: list[str] = []
    year_min = int(queries_doc.get("year_min") or 0)
    judge = _novelty_judge(ctx, judge_problems)
    probes: dict[str, Any] = {}
    if ctx.settings.novelty_probe:
        judge = novelty_probe.probing_judge(
            ctx, judge, known_rows=seen, year_min=year_min, record=probes
        )
    report = await check_novelty(
        ctx.topic,
        doc["hypotheses"],
        queries=searches,
        literature=ctx.literature,
        judge=judge,
        papers_already_seen=seen,
        year_min=year_min,
    )
    report["search_errors"] = [*query_problems, *report["search_errors"]]
    report["judge_errors"] = judge_problems
    if ctx.settings.novelty_probe:
        report["probe"] = probes  # what each agent did, by hypothesis id
    ctx.artifacts.write_json(STAGE, "novelty_report.json", report)
    blocking = [f for f in code_findings(doc, {}, report) if f["category"] == "evidence"]
    if blocking and ctx.artifacts.exists(STAGE, "review.json"):
        # The novelty check runs after the review: a paper that already tests a hypothesis
        # becomes a blocking finding of that review, so the set does not pass as clean.
        review_doc = ctx.artifacts.read_json(STAGE, "review.json")
        review_doc["findings"] = [*review_doc.get("findings", []), *blocking]
        review_doc["passed"] = False
        ctx.artifacts.write_json(STAGE, "review.json", review_doc)
    elif blocking:
        warnings.append(
            "novelty: a paper found may already test "
            f"{', '.join(f['hypothesis_id'] for f in blocking)} (see novelty_report.json)"
        )
    if judge_problems:
        warnings.append(f"novelty was not judged: {judge_problems[0]}")
    elif report["search_coverage"] == "insufficient":
        warnings.append("novelty assessment had insufficient search coverage")
    if report["search_coverage"] == "run_corpus_only":
        errors = len(report["search_errors"])
        why = (
            f"{errors} search errors, listed in novelty_report.json"
            if errors
            else "the search returned nothing"
        )
        warnings.append(
            "the novelty search found no new papers, so the hypotheses were compared only "
            f"with the run's own papers ({why})"
        )
    return warnings


#: Said in the feedback of every attempt that revises a previous set (``revision_feedback``); the
#: previous set is then bound to its ids.
_KEEP_MARK = "same id, same statement"


def _prior_statements(ctx: StageContext) -> dict[str, str]:
    """Id -> statement of the set this attempt revises; empty when it revises none."""
    if _KEEP_MARK not in ctx.feedback:
        return {}
    # A revision run seeds the accepted set as attempt 0, so no attempt guard: a missing file is {}.
    doc = ctx.artifacts.read_archived_json(ctx.attempt - 1, STAGE, "hypotheses.json")
    items = doc.get("hypotheses") if isinstance(doc, dict) else None
    if not isinstance(items, list):
        return {}
    return {
        str(h["id"]): _plain(h.get("statement")) for h in items if isinstance(h, dict) and "id" in h
    }


def _plain(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().removesuffix(".").strip()


def _named_ids(ctx: StageContext, prior: dict[str, str]) -> set[str]:
    """Prior ids the research lead's lines of this attempt name as a whole token. Every
    "Research lead:" line counts (directive, handoff, known risk)."""
    lines = [
        c
        for c in ctx.constraints
        if c.startswith("Research lead: ") or c.startswith(LEAD_DIRECTION_PREFIXES)
    ] + ctx.feedback.splitlines()
    # The "Previous hypotheses: ..." list lists every id; it names none.
    text = "\n".join(re.sub(r"Previous hypotheses.*", "", line) for line in lines)
    return {i for i in prior if re.search(rf"\b{re.escape(i)}\b", text)}


def _check_ids_bound(data: dict[str, Any], prior: dict[str, str], named: set[str]) -> Findings:
    """A revision keeps each previous id bound to its claim (the Platform selects by id)."""
    f = Findings()
    new = {
        str(h["id"]): _plain(h.get("statement"))
        for h in data.get("hypotheses") or []
        if isinstance(h, dict) and "id" in h
    }
    for pid, statement in prior.items():
        if pid not in new:
            f.error(f"hypothesis {pid} is missing: a revision keeps every previous id")
        elif pid not in named and new[pid] != statement:
            f.error(
                f"hypothesis {pid} has a different statement: a hypothesis the research lead's "
                f"lines do not name keeps its id and its exact statement ({statement!r}); give a "
                "new hypothesis an id that no previous hypothesis used"
            )
    return f


def _check_revision_responses(
    data: dict[str, Any], owed: list[str], gone: Sequence[str] = ()
) -> Findings:
    """Every owed finding is answered. A finding on a hypothesis the previous set lacks (``gone``)
    cannot be fixed: it is answered ``not_fixed``."""
    f = Findings()
    items = data.get("revision_responses")
    if not f.require(isinstance(items, list), "the answer needs a 'revision_responses' list"):
        return f
    answered: set[str] = set()
    for item in items:
        if not isinstance(item, dict) or item.get("outcome") not in REVISION_OUTCOMES:
            f.error(f"each revision response needs an outcome from {list(REVISION_OUTCOMES)}")
            continue
        note = item.get("note")
        if item["outcome"] != "fixed" and not (isinstance(note, str) and note.strip()):
            f.error(f"revision response for {item.get('finding_id')} needs a note: say why")
        answered.add(str(item.get("finding_id")))
        if str(item.get("finding_id")) in gone and item["outcome"] != "not_fixed":
            f.error(
                f"finding {item.get('finding_id')} names a hypothesis the previous set does not "
                'have: answer it "not_fixed" with a note that says so'
            )
    missing = [i for i in owed if i not in answered]
    f.require(not missing, f"revision_responses does not answer findings: {', '.join(missing)}")
    return f


#: Prefixes the code puts on findings it downgrades, so the researcher and later stages see why.
LATER_PREFIX = "[for experiment design] "
LATER_CATEGORIES = ("reproducibility", "statistics", "other")
#: Fields that cannot wait for experiment design whatever the category or the reviewer's ``due``:
#: the evidence, the falsification rule and the novelty claim belong to the hypothesis itself.
NEVER_LATER_FIELDS = ("falsification_criteria", "evidence_refs", "novelty", "rationale")
#: Prefixes of the blocking findings the code adds (the reviewer cannot demote or drop them).
NUMBERS_PREFIX = "[numbers not in the evidence] "
NOVELTY_PREFIX = "[novelty: a paper already tests this] "


def may_wait(finding: dict[str, Any]) -> bool:
    """Only protocol details wait for experiment design (``due="later"``): never a finding about
    the evidence, the falsification rule or novelty, and never a ``needs_evidence`` one."""
    return (
        finding["kind"] != "needs_evidence"
        and finding["category"] in LATER_CATEGORIES
        and finding["field"] not in NEVER_LATER_FIELDS
    )


def unresolved_findings(doc: dict[str, Any], problems: list[str]) -> list[dict[str, Any]]:
    """One major finding per soft problem the generator left: on the hypothesis the message
    names, else on the whole set (``hypothesis_id`` None)."""
    ids = {str(h["id"]) for h in doc["hypotheses"]}
    out: list[dict[str, Any]] = []
    for problem in problems:
        named = re.match(r"hypothesis (\S+?):", problem)
        hid = named.group(1) if named and named.group(1) in ids else None
        out.append({
            "hypothesis_id": hid, "field": "statement" if hid else "hypotheses",
            "severity": "major", "category": "other", "kind": "fix",
            "issue": f"The generator left this unresolved: {problem}", "suggestion": None,
        })  # fmt: skip
    return out


def code_findings(
    doc: dict[str, Any], numbers: dict[str, Any], novelty: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Blocking findings from checks the code owns: invented numbers that survived the repair
    rounds, and a literature paper that already tests the hypothesis (verdict "tested")."""
    ids = {str(h["id"]) for h in doc["hypotheses"]}
    out: list[dict[str, Any]] = []
    for hid, bad in numbers.items():
        if hid in ids:
            out.append({
                "hypothesis_id": hid, "field": bad["field"], "severity": "blocking",
                "category": "evidence", "kind": "fix",
                "issue": f"{NUMBERS_PREFIX}{', '.join(bad['numbers'])} appear in no card, in "
                "the synthesis or in the research constraints, and are not declared in "
                "chosen_values.",
                "suggestion": "Remove the numbers, or declare a design choice in chosen_values.",
            })  # fmt: skip
    for row in (novelty or {}).get("per_hypothesis", []):
        if row.get("verdict") == "tested" and str(row["hypothesis_id"]) in ids:
            papers = ", ".join(row.get("paper_ids") or []) or "a paper of the search"
            out.append({
                "hypothesis_id": str(row["hypothesis_id"]), "field": "novelty",
                "severity": "blocking", "category": "evidence", "kind": "fix",
                "issue": f"{NOVELTY_PREFIX}{papers}: {row.get('reason', '')}".strip(),
                "suggestion": "Change the claim to what the paper does not test, or drop it.",
            })  # fmt: skip
    return out


UNCHANGED_PREFIX = "[unchanged] "
#: Hypothesis fields whose change counts as a revision (derived fields such as caveats do not).
CONTENT_FIELDS = (
    "statement", "gap_id", "evidence_refs", "exposure", "outcome", "estimand", "method",
    "conditions", "prediction", "equivalence_margin", "falsification_criteria", "rationale",
    "novelty", "risk", "tension_ids", "claim_type", "confounders",
)  # fmt: skip
FINDING_FIELDS = ("hypothesis_id", "field", "severity", "category", "kind", "issue", "suggestion")


def changed_hypotheses(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> set[str]:
    """Ids of the hypotheses of ``after`` that are new or differ in content from ``before``."""
    old = {str(h["id"]): h for h in before}
    return {
        str(h["id"])
        for h in after
        if str(h["id"]) not in old
        or any(h.get(k) != old[str(h["id"])].get(k) for k in CONTENT_FIELDS)
    }


def _previous_round(
    ctx: StageContext, hypotheses: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], set[str]] | None:
    """The previous round's findings (with their wire ids) and the hypotheses the revision
    changed; ``None`` in the first round."""
    if ctx.attempt < 2:
        return None
    archived = ctx.artifacts.read_archived_json(ctx.attempt - 1, STAGE, "hypotheses.json")
    if not isinstance(archived, dict):
        return None
    review = ctx.artifacts.read_archived_json(ctx.attempt - 1, STAGE, "review.json")
    return _round_view(review, ctx.attempt - 1, archived.get("hypotheses"), hypotheses)


def _round_view(
    review: Any,
    default_round: int,
    before: Any,
    hypotheses: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], set[str]] | None:
    if not isinstance(before, list):
        return None
    # A review that failed judged nothing: no hypothesis counts as reviewed, none as unchanged.
    if not isinstance(review, dict) or review.get("error"):
        return None
    round_ = review.get("round", default_round)
    findings = [
        {"id": f"F{round_}-{n}", **{k: f.get(k) for k in FINDING_FIELDS}}
        for n, f in enumerate(review.get("findings") or [], 1)
    ]
    return findings, changed_hypotheses(before, hypotheses)


def _check_review(
    data: Any, ids: set[str], owed: dict[str, dict[str, Any]] | None = None
) -> Findings:
    """``owed`` holds the blocking findings of the previous round, each needing a resolution."""
    f = Findings()
    items = data.get("findings") if isinstance(data, dict) else None
    if not f.require(isinstance(items, list), "the answer needs a 'findings' list"):
        return f
    for n, item in enumerate(items, 1):
        if not isinstance(item, dict):
            f.error(f"finding {n} is not an object")
            continue
        f.require(str(item.get("hypothesis_id")) in ids, f"finding {n}: unknown hypothesis_id")
        f.require(_text(item.get("field")), f"finding {n}: 'field' is missing")
        f.require(_text(item.get("issue")), f"finding {n}: 'issue' is missing")
        f.require(item.get("severity") in FINDING_SEVERITIES, f"finding {n}: bad severity")
        f.require(item.get("category") in FINDING_CATEGORIES, f"finding {n}: bad category")
        f.require(item.get("kind") in FINDING_KINDS, f"finding {n}: bad kind")
        f.require(
            item.get("due", "now") in FINDING_DUE,
            f"finding {n}: 'due' must be one of {list(FINDING_DUE)}",
        )
    if owed:
        f.extend(_check_resolutions(data, owed, ids))
    return f


def _check_resolutions(
    data: dict[str, Any], owed: dict[str, dict[str, Any]], ids: set[str]
) -> Findings:
    f = Findings()
    items = data.get("resolutions")
    if not f.require(isinstance(items, list), "the answer needs a 'resolutions' list"):
        return f
    answered: set[str] = set()
    for item in items:
        fid = str(item.get("finding_id")) if isinstance(item, dict) else ""
        if fid not in owed:
            f.error(f"resolution for {fid!r}: not a blocking finding of the previous round")
        elif fid in answered:
            f.error(f"resolution for {fid}: answered twice; give one status")
        elif item.get("status") not in RESOLUTION_STATUSES:
            f.error(f"resolution for {fid}: status must be one of {list(RESOLUTION_STATUSES)}")
        elif not _text(item.get("reason")):
            f.error(f"resolution for {fid}: 'reason' is missing")
        elif item["status"] == "maintained" and str(owed[fid]["hypothesis_id"]) not in ids:
            f.error(f"resolution for {fid}: its hypothesis is no longer in the set; it is resolved")
        else:
            answered.add(fid)
    missing = [i for i in owed if i not in answered]
    f.require(not missing, f"resolutions do not answer the findings: {', '.join(missing)}")
    return f


def _earlier_findings(
    resolutions: list[dict[str, Any]], owed: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """A previous blocking finding the reviewer maintains stays blocking in this round."""
    return [
        {
            **{k: owed[r["finding_id"]][k] for k in FINDING_FIELDS},
            "severity": "blocking",
            "issue": f"[maintains {r['finding_id']}] {_text(r['reason'])}",
        }
        for r in resolutions
        if r["status"] == "maintained"
    ]


def _keep_unchanged(finding: dict[str, Any], unchanged: set[str]) -> None:
    """A new blocking finding on a hypothesis the revision did not change is only major."""
    if finding["severity"] == "blocking" and finding["hypothesis_id"] in unchanged:
        finding["severity"] = "major"
        finding["issue"] = UNCHANGED_PREFIX + str(finding["issue"])


def revision_feedback(
    findings: list[dict[str, Any]], previous: list[dict[str, Any]], note: str = ""
) -> str:
    """The feedback ``generate`` gets to revise a set: what each finding asks for, and the set.

    ``findings`` hold ``finding_id``, ``locator``, ``issue`` and ``suggestion`` (the independent
    review's blocking findings, or the researcher's). Every previous id stays in the set.
    """
    lines = ["Reviewer feedback on the previous attempt (address it in this attempt):"]
    if note.strip():
        lines.append(f"- {note.strip()}")
    for f in findings:
        lines.append(
            f"- finding {f['finding_id']} at {f['locator']}: {f['issue']}"
            + (f" Suggestion: {f['suggestion']}" if f.get("suggestion") else "")
        )
    if findings:
        lines.append(
            'For every finding above add an entry to "revision_responses": '
            '[{"finding_id": "...", "outcome": "fixed|rebutted|not_fixed", "note": "..."}].'
        )
    statements = "; ".join(f"{h['id']}: {h['statement']}" for h in previous)
    if not findings:
        lines.append(f"- Previous hypotheses: {statements}")
    else:
        lines.append(
            "- Keep every hypothesis that no finding above concerns unchanged (same id, "
            "same statement). Every previous id stays in the set, also one a finding "
            "concerns: revise it in place, never drop it or merge it into another, and "
            "change only what its findings require (keep its predicted direction unless "
            f"a finding is about the direction). Previous hypotheses: {statements}"
        )
    return "\n".join(lines)


async def review(ctx: StageContext) -> dict[str, Any]:
    """One call of the review model on the final set; writes ``review.json`` and returns it.

    After a revision (a Platform comment) the review converges: the previous round's blocking
    findings are answered with a resolution, and a new blocking finding on a hypothesis the
    revision did not change is only major. A finding due later (protocol details that
    experiment design fixes) is minor.

    When the reviewer cannot give a valid answer, ``review.json`` records the error and the
    researcher decides (the gate opens with the error); nothing is invented in its place.
    """
    if ctx.reviewer is None:
        raise StageFailure("REVIEWER_NOT_CONFIGURED", "the review phase needs a review model")
    if ctx.on_phase is not None:
        await ctx.on_phase("reviewing")
    doc = ctx.artifacts.read_json(STAGE, "hypotheses.json")
    ids = {str(h["id"]) for h in doc["hypotheses"]}
    previous = _previous_round(ctx, doc["hypotheses"])
    owed = {f["id"]: f for f in previous[0] if f["severity"] == "blocking"} if previous else {}
    unchanged = ids - previous[1] if previous else set()
    novelty = (
        ctx.artifacts.read_json(STAGE, "novelty_report.json")
        if ctx.artifacts.exists(STAGE, "novelty_report.json")
        else None
    )
    view = {k: doc.get(k) for k in (
        "hypotheses", "held_back", "not_used", "open_tensions", "disagreements"
    )}  # fmt: skip
    previous_view = (
        {
            "findings": previous[0],
            "changed_hypotheses": sorted(previous[1]),
            "unchanged_hypotheses": sorted(unchanged),
        }
        if previous
        else None
    )
    prompt = ctx.prompts.render(
        "hypothesis_review",
        topic=ctx.topic,
        constraints=bullet_list(ctx.constraints),
        goal_json=compact_json(ctx.artifacts.read_json(1, "goal.json")),
        hypotheses_json=compact_json(view),
        novelty_json=compact_json(novelty) if novelty else "none",
        cards_json=compact_json([_evidence_view(c) for c in load_cards(ctx)]),
        categories=", ".join(FINDING_CATEGORIES),
        previous_json=compact_json(previous_view) if previous_view else "none",
        dataset_block=ctx.prompts.dataset_variables(ctx.dataset.block if ctx.dataset else None)[
            "dataset_block"
        ],
    )
    result: dict[str, Any] = {
        "round": ctx.attempt,
        "reviewer_model": ctx.reviewer_model,
        "findings": [],
    }
    try:
        data, _ = await request_json(
            ctx, prompt, label="hypothesis review", llm=ctx.reviewer,
            validate=lambda d: _check_review(d, ids, owed),
        )  # fmt: skip
        for item in data["findings"]:
            finding = {k: item.get(k) for k in FINDING_FIELDS}
            # A card that does not back a claim is major at most: a hypothesis may stand as a
            # conjecture (code findings of this category keep their severity).
            if finding["category"] == "evidence" and finding["severity"] == "blocking":
                finding["severity"] = "major"
            # Only protocol details wait for experiment design; missing evidence and design
            # flaws (leakage, baseline, control) cannot.
            if item.get("due", "now") == "later" and may_wait(finding):
                finding["severity"] = "minor"
                finding["issue"] = LATER_PREFIX + str(finding["issue"])
            _keep_unchanged(finding, unchanged)
            result["findings"].append(finding)
        if owed:
            result["resolutions"] = [
                {k: r[k] for k in ("finding_id", "status", "reason")} for r in data["resolutions"]
            ]
            result["findings"] += _earlier_findings(result["resolutions"], owed)
    except StageFailure as exc:
        if exc.code != "LLM_OUTPUT_INVALID":
            raise
        result["error"] = exc.message
    except LLMError as exc:
        # A provider outage (503, timeout, rate limit) after the client's retries leaves the
        # review incomplete, not the run failed. A config error still raises.
        if isinstance(exc, LLMConfigError):
            raise
        result["error"] = f"review model unavailable: {exc}"
    # Hard rules owned by code: an invented number or an already-tested claim blocks the set.
    result["findings"] += code_findings(
        doc,
        ctx.artifacts.read_json(STAGE, "unsupported_numbers.json")
        if ctx.artifacts.exists(STAGE, "unsupported_numbers.json")
        else {},
        novelty,
    )
    # A soft problem the generator left is visible to the researcher (never blocking).
    if ctx.artifacts.exists(STAGE, "unresolved.json"):
        result["findings"] += unresolved_findings(
            doc, ctx.artifacts.read_json(STAGE, "unresolved.json")
        )
    # Hard rule: a hypothesis whose fatal objection still stands is never passed unremarked.
    blocked = {f["hypothesis_id"] for f in result["findings"] if f["severity"] == "blocking"}
    for h in doc["hypotheses"]:
        if h.get("contested") and str(h["id"]) not in blocked:
            standing = "; ".join(f"{o['from']}: {o['text']}" for o in h["contested"])
            finding = {
                "hypothesis_id": str(h["id"]), "field": "statement", "severity": "blocking",
                "category": "evidence", "kind": "needs_evidence", "issue": standing,
                "suggestion": None,
            }  # fmt: skip
            result["findings"].append(finding)
    result["passed"] = "error" not in result and not any(
        f["severity"] == "blocking" for f in result["findings"]
    )
    ctx.artifacts.write_json(STAGE, "review.json", result)
    return result
