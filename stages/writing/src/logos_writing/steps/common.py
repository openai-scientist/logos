"""What every step reads, and the one way a step asks a model for a structured answer.

The file names are the artifacts the researcher sees for each stage; the internal files carry
the state between steps.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from logos_contract import PLATFORM_EXPERIMENT_RESULT, ResearchCase
from logos_contract.artifacts import ExperimentResultPackage, check_result_package
from logos_contract.artifacts.hypothesis import (
    HYPOTHESIS_EVIDENCE,
    HYPOTHESIS_HYPOTHESES,
    EvidenceArtifact,
    EvidenceCard,
    HypothesesArtifact,
)
from logos_engine import Finish, RunContext, StepError, Trace, run_call, run_call_blocking
from pydantic import BaseModel, ValidationError

from logos_writing import craft
from logos_writing.argument import Statement
from logos_writing.cards import card_atoms
from logos_writing.desk import preprocessing_of, tuning_of
from logos_writing.evidence import Evidence, build_evidence, rationales_of
from logos_writing.exhibits import figure_keys, repeated_figures, shown, tables
from logos_writing.frame import Ceiling
from logos_writing.journal import PROFILES, JournalProfile
from logos_writing.paper import SEX_GENDER, Frame, Paper, StoryNeeds, typed_numbers
from logos_writing.sources import Source, data_sources, verified
from logos_writing.story import ACK, WARRANT, StoryPlan, argued
from logos_writing.style import MINOR, running
from logos_writing.synthesis import SYNTHESIS_PLAN, SynthesisPlan
from logos_writing.tokens import render_value
from logos_writing.verbalize import code_sections

# ---------- artifacts the researcher reads, by stage ----------
INTAKE_CHECKS = "IntakeChecks.json"  # S00
INTAKE_ISSUES = "IntakeIssues.json"
DATA_REPORT = "DataReport.json"  # S01
CLAIM_CEILING = "ClaimCeiling.json"
LINK_CHAIN = "LinkChain.json"
EVIDENCE_LEDGER = "EvidenceLedger.json"  # S02
READINESS = "ReadinessReport.md"
STATEMENTS = "StatementRegistry.json"  # S03
LIFECYCLE = "LifecycleLinks.json"
DEBATE = "DebateRecord.json"  # S04
#: Everything said in the debate so far, uploaded after each call; not the record yet.
DEBATE_DRAFT = "DebateRecordDraft.json"
RULINGS = "Rulings.json"
TOULMIN = "ToulminCards.json"  # S05
GRAPH = "ArgumentGraph.json"  # S06
GRAPH_EVIDENCE = "GraphEvidenceMap.json"
LABELS = "EvaluationLabels.json"  # S07
FROZEN = "FrozenGraph_v1.json"
CLAIMS_VIEW = "ClaimsToLock.md"
ARGUMENT_PLAN = "ArgumentPlan.json"
JOURNAL_CONTRACT = "JournalWritingContract.json"  # S08
PLACEMENT_MAP = "PlacementMap.json"
BLUEPRINT = "ManuscriptBlueprint.json"  # S09
SECTION_CONTRACTS = "SectionContracts.json"
STORY_PLAN = "StoryPlan.json"
#: The story and its options planned so far, uploaded after each call; not checked yet.
STORY_PLAN_DRAFT = "StoryPlanDraft.json"
MANUSCRIPT_TREE = "ManuscriptTree.json"  # S10
#: The sections planned so far, uploaded as each one is planned; not checked yet.
MANUSCRIPT_TREE_DRAFT = "ManuscriptTreeDraft.json"
DRAFT_1 = "Draft_1.md"  # S11
PROVENANCE = "SentenceProvenance.json"
GRAPH_DELTA = "GraphDelta.json"  # S12
VERIFIED_DRAFT = "VerifiedDraft.md"
FIT_REPORT = "JournalFitReport.json"  # S13
ADAPTED_DRAFT = "AdaptedDraft.md"
REVIEWER_REPORTS = "ReviewerReports.json"  # S14
ISSUES = "IssueBacklog.json"
DRAFT_2 = "Draft_2.md"  # S15
CHANGE_LOG = "ChangeLog.json"
PACKAGE_ZIP = "SubmissionPackage.zip"  # S16
APPROVALS = "ApprovalLedger.json"
DISCLOSURE = "DisclosureDraft.md"
PAPER = "paper.md"
PDF = "paper.pdf"
VERIFICATION = "verification.json"
OPEN_ISSUES = "OpenIssues.md"
#: The line a paper carries until the final checks have run on it.
UNCHECKED = "Draft — not checked: the run stopped before its final checks"
VERIFIER = "VerifierReport.json"
SHEET = "VerificationSheet.json"

# ---------- state between steps ----------
SOURCES = "sources.json"
EVIDENCE = "evidence.json"
DECISIONS = "decisions.json"
PAPER_JSON = "paper.json"
WORDING = "wording.json"

#: The stage each step is, as the researcher knows it.
STAGE_OF = {
    "intake": "S00",
    "data_report": "S01",
    "evidence": "S02",
    "axis": "S03",
    "debate": "S04",
    "toulmin": "S05",
    "graph": "S06",
    "evaluate": "S07",
    "journal": "S08",
    "outline": "S09",
    "contracts": "S10",
    "draft_results": "S11",
    "draft_discussion": "S11",
    "draft_limitations": "S11",
    "draft_introduction": "S11",
    "draft_related_work": "S11",
    "draft_conclusion": "S11",
    "draft": "S11",
    "readback": "S12",
    "journal_fit": "S13",
    "review": "S14",
    "revision": "S15",
    "signoff": "S16",
    "export": "S16",
}


def zip_files(files: dict[str, bytes]) -> bytes:
    """The files as one zip, the same bytes for the same files."""
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):
            z.writestr(
                zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0)),
                files[name],
                zipfile.ZIP_DEFLATED,
            )
    return bundle.getvalue()


def stage_event(ctx: RunContext, name: str, payload: dict[str, Any], summary: str) -> None:
    """An activity of the current stage; every payload names its stage."""
    ctx.emit(
        f"writing.{name}", {"stage": STAGE_OF.get(ctx.step_key, ""), **payload}, summary=summary
    )


def show_draft(ctx: RunContext, name: str, body: dict[str, Any]) -> None:
    """A draft of what the step is building, uploaded at once so a viewer follows the step while
    it runs. Never the primary output, and nothing reads it back."""
    ctx.write(name, body)
    with contextlib.suppress(RuntimeError):  # a run driven without a Platform keeps the file
        ctx.deliver_blocking(name)


def case_of(ctx: RunContext) -> ResearchCase:
    try:
        return ResearchCase.from_params(ctx.params)
    except ValueError as exc:
        raise StepError("VALIDATION_ERROR", str(exc)) from None


def package_of(ctx: RunContext) -> ExperimentResultPackage:
    """The experiment result package of the run. A missing, malformed or broken one ends the run:
    no paper could be traced to it."""
    found = ctx.input(PLATFORM_EXPERIMENT_RESULT)
    if found is None:
        raise StepError(
            "INPUT_MISSING", f"the run has no {PLATFORM_EXPERIMENT_RESULT} input to write from"
        )
    try:
        pkg = ExperimentResultPackage.model_validate_json(Path(found.path).read_bytes())
    except ValidationError as exc:
        first = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:5]
        )
        raise StepError(
            "VALIDATION_ERROR", f"the experiment result package is malformed: {first}"
        ) from None
    problems = check_result_package(pkg)
    if problems:
        raise StepError(
            "VALIDATION_ERROR",
            "the experiment result package is broken: " + "; ".join(problems[:8]),
        )
    if pkg.status == "blocked":
        raise StepError("VALIDATION_ERROR", "the experiment result package is blocked")
    return pkg


def erp_snapshot(ctx: RunContext) -> str:
    """The record as the run received it: its id, version and the checksum of its bytes."""
    pkg = package_of(ctx)
    found = ctx.input(PLATFORM_EXPERIMENT_RESULT)
    digest = hashlib.sha256(Path(found.path).read_bytes()).hexdigest()
    return f"{pkg.erp_id} v{pkg.version} sha256:{digest}"


def tree_of(ctx: RunContext):
    """The manuscript tree, once the paragraphs are planned."""
    from logos_writing.tree import ManuscriptTree

    if not ctx.exists("contracts", MANUSCRIPT_TREE):
        return None
    return ManuscriptTree.model_validate(ctx.read_json("contracts", MANUSCRIPT_TREE))


def planned_paragraphs(ctx: RunContext) -> list[dict]:
    """Each planned paragraph's contract, from the manuscript tree, in the paper's order."""
    from logos_writing.tree import ManuscriptTree, contracts_in

    return contracts_in(ManuscriptTree.model_validate(ctx.read_json("contracts", MANUSCRIPT_TREE)))


def skeletons_of(ctx: RunContext, frame: Frame) -> list:
    """The frame code built for each planned section, from the outline's contracts."""
    from logos_writing.blueprint import skeleton
    from logos_writing.paper import OutlineSection

    return [
        skeleton(OutlineSection.model_validate(sec), frame)
        for sec in ctx.read_json("outline", SECTION_CONTRACTS)["sections"]
    ]


def title_case(heading: str) -> str:
    words = heading.split()
    return " ".join(
        w if n and w.lower() in MINOR else w[:1].upper() + w[1:] for n, w in enumerate(words)
    )


def profile_of(ctx: RunContext) -> JournalProfile:
    """The journal profile, its headings in the case the journal or the settings ask for."""
    profile = PROFILES[ctx.settings.journal_profile]
    case = profile.heading_case or ctx.settings.heading_case
    if case != "title":
        return profile
    return profile.model_copy(
        update={
            "sections": [
                s.model_copy(update={"heading": title_case(s.heading)}) for s in profile.sections
            ]
        }
    )


def all_sources(ctx: RunContext) -> list[Source]:
    return [Source.model_validate(s) for s in ctx.read_json("intake", SOURCES)["sources"]]


def evidence_of(ctx: RunContext) -> Evidence:
    """The evidence, less the analyses the researcher chose to leave out of the paper."""
    evidence = build_evidence(package_of(ctx))
    evidence.rationales = rationales_of(hypotheses) if (hypotheses := hypotheses_of(ctx)) else {}
    if ctx.exists("data_report", DECISIONS):
        dropped = set(ctx.read_json("data_report", DECISIONS).get("left_out_analyses", []))
        evidence.obligations = [
            o for o in evidence.obligations if o.obligation_id.removeprefix("added-") not in dropped
        ]
    return evidence


def hypotheses_of(ctx: RunContext) -> HypothesesArtifact | None:
    """The hypothesis stage's hypotheses, when the run has them: optional, since a paper can be
    written from the experiment result alone."""
    found = ctx.input(HYPOTHESIS_HYPOTHESES)
    if found is None:
        return None
    try:
        return HypothesesArtifact.model_validate_json(Path(found.path).read_bytes())
    except ValidationError:
        return None


def cards_of(ctx: RunContext) -> list[EvidenceCard]:
    """The literature cards of the hypothesis stage, when the run has them: optional, since a
    paper can be written from the experiment result alone (its literature then left to the
    authors)."""
    found = ctx.input(HYPOTHESIS_EVIDENCE)
    if found is None:
        return []
    try:
        return EvidenceArtifact.model_validate_json(Path(found.path).read_bytes()).cards
    except ValidationError:
        return []


def ceiling_of(ctx: RunContext) -> Ceiling:
    return Ceiling.model_validate(ctx.read_json("data_report", CLAIM_CEILING)["ceiling"])


def core_texts(evidence: Evidence, sources: list[Source], profile: JournalProfile) -> set[str]:
    return {
        s.text
        for section in code_sections(evidence, sources, headings(profile)).values()
        for p in section.paragraphs
        for s in p.sentences
    }


def headings(profile: JournalProfile) -> dict[str, str]:
    return {s.section_id: s.heading for s in profile.sections}


def frame_of(ctx: RunContext, *, frozen: bool = True) -> Frame:
    """What every check needs. ``frozen``: with the statements and strengths of the frozen
    graph, and the wording the researcher chose once the draft has it."""
    evidence = evidence_of(ctx)
    found = verified(all_sources(ctx))
    # The paper cites the sources of its data and the papers of the literature cards whose
    # atoms the source's own words bear out; every other verified source is a candidate for the
    # authors, never cited.
    cited = data_sources([d.citation for d in evidence.pkg.provenance.data], found)
    atoms = card_atoms(cards_of(ctx), found)
    for s in found:
        quotes = list(dict.fromkeys(a.quote for a in atoms if a.key == s.key and a.quoted))
        if not (s.card_id and quotes):
            continue
        quoted = s.model_copy(update={"quotes": quotes})
        cited = [quoted if c.key == s.key else c for c in cited]
        if quoted not in cited:
            cited.append(quoted)
    frame = Frame(
        evidence=evidence,
        profile=profile_of(ctx),
        sources=cited,
        candidates=[s for s in found if s.key not in {c.key for c in cited}],
        labels=(set(figure_keys(evidence.pkg)) - set(repeated_figures(evidence)))
        | set(tables(evidence)),
        allowed=typed_numbers(evidence),
        abbreviations=glossary(evidence.pkg)["abbreviations"],
        shown=shown(evidence),
        core=core_texts(evidence, cited, profile_of(ctx)),
        spelling=ctx.settings.spelling,
        language=ctx.language,
        limits=craft.Limits.of(ctx.settings),
        numbers=profile_of(ctx).numbers or ctx.settings.numbers,
        interval_label=profile_of(ctx).interval_label or ctx.settings.interval_label,
        terms=[running(t) for t in glossary(evidence.pkg)["terms"].values()],
        cards=any(s.card_id for s in cited),
        atoms=[a for a in atoms if any(a.key == s.key for s in cited)],
    )
    # The prior studies the paper read are a list code knows: "among the five studies reviewed".
    studies = len({s.key for s in cited if s.card_id})
    if studies:
        frame.allowed.lists.setdefault("studies", set()).add(studies)
        frame.allowed.lists.setdefault("study", set()).add(studies)
    frame.core |= {t for sid in ("introduction", "discussion") if (t := frame.placeholder(sid))}
    record = evidence.pkg.model_dump_json()
    used = [w for w, pattern in SEX_GENDER.items() if pattern.search(record)]
    frame.sex_term = used[0] if len(used) == 1 else None
    frame.class_labels = {
        c for d in evidence.pkg.provenance.data for c in (d.classes or {}) if c[:1].isupper()
    }
    case = case_of(ctx)
    frame.brief = " ".join(
        x for x in (case.intent.text, case.problem.text if case.problem else "", case.context) if x
    )
    if ctx.exists("data_report", CLAIM_CEILING):
        ceiling = ceiling_of(ctx)
        frame.causes = ceiling.causes == "allowed"
        frame.significant = ceiling.significant != "never"
    if ctx.exists("contracts", SYNTHESIS_PLAN):
        frame.synthesis = SynthesisPlan.model_validate(ctx.read_json("contracts", SYNTHESIS_PLAN))
    if frozen and ctx.exists("evaluate", FROZEN):
        data = ctx.read_json("evaluate", FROZEN)
        frame.statements = {
            s["statement_id"]: Statement.model_validate(s) for s in data["statements"]
        }
        frame.strength = dict(data["strength"])
        if ctx.exists("draft", WORDING):
            frame.strength.update(ctx.read_json("draft", WORDING)["strength"])
        if ctx.exists("outline", STORY_PLAN):
            plan = ctx.read_json("outline", STORY_PLAN)
            consequence = plan["problem"].get("consequence") or {}
            frame.key_terms = list(plan.get("key_terms", []))
            frame.story = StoryNeeds(
                message=plan["message"] or None,
                condition=plan["problem"].get("condition"),
                consequence=consequence.get("span", ""),
                significance=plan.get("significance"),
                further=[x for x in plan.get("further_research", []) if x in frame.statements],
                although=list(
                    dict.fromkeys(
                        x
                        for c in plan.get("claim_candidates", [])
                        for x in (c["although"], c["because"])
                    )
                ),
                known=plan.get("reader", {}).get("knows_problem") == "recognized",
                response=plan["problem"].get("response", "point"),
            )
            story = StoryPlan.model_validate(plan)
            frame.statements |= argued(story, frame.ledger)
            frame.ack_levels = {ACK.format(a.exchange_id): a.level for a in story.acknowledgments}
            frame.assumed = {WARRANT.format(w.claim_id) for w in story.warrants if w.reconstructed}
    elif ctx.exists("axis", STATEMENTS):
        frame.statements = {
            s["statement_id"]: Statement.model_validate(s)
            for s in ctx.read_json("axis", STATEMENTS)["statements"]
        }
    return frame


#: Capitalised words that keep their capital inside a sentence: they name a person.
#: Names that start with a person's name, which keeps its capital inside a sentence.
def conflicts_of(ctx: RunContext) -> list[str]:
    """Where a rule gave way to another, or a request to a rule: the journal's habits that its
    rules overrode, and the researcher's decisions on the argument that would have made a claim
    say more than its evidence."""
    out = []
    if ctx.exists("journal", JOURNAL_CONTRACT):
        for c in ctx.read_json("journal", JOURNAL_CONTRACT).get("conflicts", []):
            out.append(f"{c['rule']}: the journal's habit {c['habit']!r} gave way to its rule")
    if ctx.exists("evaluate", ARGUMENT_PLAN):
        for r in ctx.read_json("evaluate", ARGUMENT_PLAN).get("refused", []):
            out.append(f"researcher's decision not applied, correctness wins: {r}")
    return out


def glossary(pkg: ExperimentResultPackage) -> dict[str, Any]:
    """One name per thing: the treatments, metrics and units of the protocol as the paper names
    them, with the abbreviations it may introduce."""
    spec = pkg.protocol.specification
    return {
        "abbreviations": {t.treatment_id: running(t.name) for t in spec.treatments},
        "terms": {
            **{t.treatment_id: running(t.name) for t in spec.treatments},
            **{m.metric_id: m.name for m in spec.metrics},
            **{u.unit_id: u.name.lower() for u in spec.units},
        },
        # The study's own measure, which a reader meets first in this paper: defined where it is
        # first used, from the definition the record gives.
        "define": {m.name: m.definition for m in spec.metrics if m.primary},
    }


def latest_paper(ctx: RunContext, *steps: str) -> Paper:
    """The paper as the latest of these steps left it."""
    for step in steps:
        if ctx.exists(step, PAPER_JSON):
            return Paper.model_validate(ctx.read_json(step, PAPER_JSON))
    raise StepError("STATE_MISSING", f"no paper from {', '.join(steps)}")


def decisions_of(ctx: RunContext, step: str) -> list[dict]:
    return ctx.read_json(step, DECISIONS)["decisions"] if ctx.exists(step, DECISIONS) else []


# ---------- model calls ----------
#: Calls of one structured answer: a call that ends with no answer is asked once more.
ATTEMPTS = 2


@dataclass
class Best:
    """The answer with the fewest problems a model gave so far, for when it gives no last one."""

    output: Any = None
    problems: list[str] = field(default_factory=list)

    def offer(self, output: Any, problems: list[str]) -> None:
        if self.output is None or len(problems) < len(self.problems):
            self.output, self.problems = output, list(problems)


def _judge[M: BaseModel](
    check: Callable[[M, bool], list[str]], left: list[str], best: Best | None = None
):
    def judge(output: M, trace: Trace) -> list[str]:
        problems = check(output, trace.final)
        if best is not None:
            best.offer(output, problems)
        if trace.final:
            left[:] = problems
            return []
        return problems

    return judge


def ask[M: BaseModel](
    ctx: RunContext,
    name: str,
    *,
    role: str,
    system: str,
    task: dict[str, Any],
    schema: type[M],
    check: Callable[[M, bool], list[str]],
) -> tuple[M, list[str]]:
    """One structured answer. A rejected answer goes back to the model with its problems; on the
    last try the answer is kept with what it still breaks, which the caller records. A call that
    ends with no answer at all is asked once more, afresh; when that one ends with none either,
    the best answer the model gave is kept with what it still breaks, like a last try."""
    best = Best()
    progress(ctx, name, "started", system)
    for attempt in range(ATTEMPTS):
        left: list[str] = []
        result = run_call_blocking(
            ctx,
            name if attempt == 0 else f"{name}-again",
            role=role,
            system=system,
            task=task,
            finish=Finish(schema, _judge(check, left, best)),
            repairs=ctx.settings.repairs,
            max_tokens=ctx.settings.call_max_tokens,
        )
        if result.error is not None or result.output is not None:
            break
    answer = _settle(name, result, left, best)
    progress(ctx, name, "done", system)
    return answer


async def ask_async[M: BaseModel](
    ctx: RunContext,
    name: str,
    *,
    role: str,
    system: str,
    task: dict[str, Any],
    schema: type[M],
    check: Callable[[M, bool], list[str]],
) -> tuple[M, list[str]]:
    """``ask`` for async steps, so independent writers run side by side."""
    best = Best()
    progress(ctx, name, "started", system)
    for attempt in range(ATTEMPTS):
        left: list[str] = []
        result = await run_call(
            ctx,
            name if attempt == 0 else f"{name}-again",
            role=role,
            system=system,
            task=task,
            finish=Finish(schema, _judge(check, left, best)),
            repairs=ctx.settings.repairs,
            max_tokens=ctx.settings.call_max_tokens,
        )
        if result.error is not None or result.output is not None:
            break
    answer = _settle(name, result, left, best)
    progress(ctx, name, "done", system)
    return answer


#: The label a person reads for a model call, by the pattern of its name; any other call is
#: read from its name ("lay-summary": "Lay summary").
CALL_LABELS: list[tuple[str, Callable[[re.Match[str]], str]]] = [
    (r"data-report", lambda m: "Data report"),
    (r"statements-0", lambda m: "Statements"),
    (r"statements-(\d+)", lambda m: f"Statements, round {int(m[1]) + 1}"),
    (r"critic-(\w+)", lambda m: f"{m[1].capitalize()} critique"),
    (r"reply-(\d+)", lambda m: f"Replies to the critics, round {m[1]}"),
    (r"judge-(\d+)", lambda m: f"Rulings, round {m[1]}"),
    (r"toulmin", lambda m: "Toulmin cards"),
    (r"approve", lambda m: "Claim wording to approve"),
    (r"outline-note", lambda m: "Outline, rebuilt from the note"),
    (r"story-option-(\d+)", lambda m: f"Story, option {m[1]}"),
    (r"synthesis", lambda m: "Comparison plan with prior studies"),
    (r"desk-(\d+)", lambda m: f"Editor's decision, round {m[1]}"),
    (r"contracts-(\w+)", lambda m: f"Paragraph plan: {_section(m[1])}"),
    (r"contracts-(\w+)-option-(\d+)", lambda m: f"Paragraph plan: {_section(m[1])}, option {m[2]}"),
]

#: The persona a prompt gives the model ("You are the Judge of a debate …"): the agent a person
#: sees doing the call. A prompt that gives none has no agent.
PERSONA = re.compile(
    r"You are (?:the |a |one of \w+ independent )([A-Za-z][\w ]*?)s?(?= of | in |[.,])"
)


def _section(section_id: str) -> str:
    return section_id.replace("_", " ").capitalize()


def call_label(name: str) -> str:
    """The label a person reads for the model call ``name``."""
    for pattern, label in CALL_LABELS:
        m = re.fullmatch(pattern, name)
        if m:
            return label(m)
    plain = re.sub(r"-(\d+)$", r" \1", name).replace("-", " ")
    return plain[:1].upper() + plain[1:]


def agent_of(system: str) -> str | None:
    """The agent a prompt makes of the model, in the prompt's own words; None without one."""
    m = PERSONA.search(system)
    return m[1][:1].upper() + m[1][1:] if m else None


def progress(ctx: RunContext, name: str, state: str, system: str) -> None:
    """One model call of the step started or done, so a viewer sees the step move while it
    runs: the call's name ("critic-statistics"), a label a person reads ("Statistics
    critique") and the agent its prompt makes of the model ("Statistics critic"), or None."""
    label = call_label(name)
    stage_event(
        ctx,
        "step_progress",
        {"task": name, "label": label, "agent": agent_of(system), "state": state},
        summary=f"{label}: {state}",
    )


def _settle(name: str, result: Any, left: list[str], best: Best) -> tuple[Any, list[str]]:
    if result.error is not None:
        raise result.error
    if result.output is None and best.output is not None:
        # A run ends on its best output: an answer the model stopped improving is kept with what
        # it still breaks, which the caller records, as on a last try.
        return best.output, best.problems
    if result.output is None:
        raise StepError(
            "MODEL_OUTPUT_INVALID", f"{name}: the model gave no usable answer ({result.reason})"
        )
    if best.output is not None and len(best.problems) < len(left):
        # A last answer that breaks more than an earlier one (it dropped what that one had) gives
        # way to it: a run ends on its best output.
        return best.output, best.problems
    return result.output, left


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


# ---------- what a model is told ----------
def brief(evidence: Evidence, case: ResearchCase) -> dict[str, Any]:
    """The study as every writing call knows it: the case, the protocol, the design, the verdicts
    and what the package says went wrong. No result number is typed here: results reach the model
    only through the ledger."""
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    return {
        "case": {
            "intent": case.intent.text,
            "problem": case.problem.text if case.problem else "",
            "context": case.context,
            "constraints": case.constraints,
        },
        "protocol": {
            "title": spec.title,
            "question": spec.question,
            "objective": spec.objective,
            "population": spec.population,
            "claim_kind": spec.claim_kind,
            "units": [u.model_dump(mode="json") for u in spec.units],
            "inputs": [g.model_dump(mode="json") for g in spec.inputs],
            "treatments": [t.model_dump(mode="json") for t in spec.treatments],
            "metrics": [m.model_dump(mode="json") for m in spec.metrics],
            "hypotheses": [h.model_dump(mode="json") for h in spec.hypotheses],
            "analyses": [a.model_dump(mode="json", exclude={"decision"}) for a in pkg.analyses()],
            "decision_rule": spec.decision_rule,
            "exclusion_rule": spec.exclusion_rule,
            # How the hyperparameters were chosen and on which data each learned step was fitted.
            "tuning": _jsonable(tuning_of(pkg)),
            "preprocessing": _jsonable(preprocessing_of(pkg)),
            "prior_knowledge": spec.prior_knowledge,
            "locked_at": pkg.protocol.lock.frozen_at.isoformat() if pkg.protocol.lock else None,
            "first_run_at": pkg.execution.started_at.isoformat(),
        },
        "design": {
            "randomization": pkg.design.randomization.method,
            "split_method": next((s.method for s in pkg.design.randomization.splits), ""),
            "seeds": pkg.design.randomization.seeds,
        },
        "data": [
            d.model_dump(mode="json", exclude={"facts", "classes"}) for d in pkg.provenance.data
        ],
        "software": {
            "code": [c.model_dump(mode="json") for c in pkg.provenance.code],
            "environments": [e.model_dump(mode="json") for e in pkg.provenance.environments],
        },
        # The checksums that pin what ran: the paper states that they exist and where they are
        # listed; it never says the package lacks them.
        "checksums": {
            "data": {d.data_id: d.sha256 for d in pkg.provenance.data},
            "code": {c.entrypoint: c.sha256 for c in pkg.provenance.code},
            "lockfiles": {e.lockfile: e.lockfile_sha256 for e in pkg.provenance.environments},
            "protocol": pkg.protocol.lock.ees_sha256 if pkg.protocol.lock else None,
            "matrix": pkg.protocol.lock.matrix_sha256 if pkg.protocol.lock else None,
        },
        "deviations": [
            d.model_dump(mode="json", exclude={"check"}) for d in pkg.protocol.deviations
        ],
        "checks": [c.model_dump(mode="json") for c in pkg.results.checks],
        "flags": [f.model_dump(mode="json") for f in pkg.results.flags],
        "assurance": pkg.quality.assurance.model_dump(mode="json"),
        "verdicts": [j.as_json() for j in evidence.judgements],
        # A design choice is explained only from these, or from the objective.
        "rationale": list(evidence.rationales.values()),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def ledger_lines(evidence: Evidence) -> list[str]:
    """The ledger as a model reads it: key, printed value, what it is, and whether it comes from
    an exploratory analysis, which the paper marks as such."""
    from logos_writing.paper import exploratory_keys

    marked = exploratory_keys(evidence)
    return [
        f"{k} = {render_value(e, None)} ({e.label}{'; exploratory' if k in marked else ''})"
        for k, e in evidence.ledger.items()
    ]


def sources_brief(sources: list[Source]) -> list[dict[str, Any]]:
    return [
        {
            "key": s.key,
            "title": s.title,
            "authors": s.authors[:3] + (["et al."] if len(s.authors) > 3 else []),
            "year": s.year,
            "venue": s.venue,
            "note": s.note,
            "abstract": s.abstract[:700],
            # A card's paper is cited only for what these sentences of its own state.
            **({"states": s.quotes} if s.quotes else {}),
            # The run has none of its words: it is only listed among the studies of its topic.
            **({"unreadable": True} if s.unreadable else {}),
        }
        for s in sources
    ]


def statements_brief(statements: dict[str, Statement]) -> list[dict[str, Any]]:
    # The negation is shown to the researcher at the lock only; it is never written.
    return [
        s.model_dump(mode="json", exclude={"origin", "negation", "approved_by"})
        for s in statements.values()
    ]
