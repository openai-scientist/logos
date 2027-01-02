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
from collections.abc import Callable, Iterable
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
    EvidenceGap,
    HypothesesArtifact,
)
from logos_contract.artifacts.locked_plans import PLATFORM_LOCKED_PLANS, LockedPlans
from logos_contract.artifacts.writing_bank import PLATFORM_WRITING_BANK_FRAME, WritingBankFrame
from logos_engine import Finish, RunContext, StepError, Trace, run_call, run_call_blocking
from pydantic import BaseModel, ValidationError

from logos_writing import craft
from logos_writing.argument import Statement, ToulminCard
from logos_writing.bank.profile import profile_from_frame
from logos_writing.cards import card_atoms, compared_sources, comparison_rows, summary_rows
from logos_writing.clock import minutes_worked, out_of_time  # noqa: F401 - as above
from logos_writing.conventions import Choices, apply, resolved
from logos_writing.desk import preprocessing_of, tuning_of
from logos_writing.evidence import Evidence, Obligation, build_evidence, rationales_of
from logos_writing.exhibits import figure_keys, repeated_figures, shown, tables
from logos_writing.frame import Ceiling
from logos_writing.in_english import IN_ENGLISH, as_english
from logos_writing.journal import PROFILES, JournalProfile, with_review_in_introduction
from logos_writing.paper import (
    SEX_GENDER,
    Frame,
    Paper,
    ResearchGap,
    StoryNeeds,
    WrittenSection,
    source_spans,
    typed_numbers,
)
from logos_writing.parallel import side_by_side  # noqa: F401 - the steps take it from here
from logos_writing.record_prose import as_paragraph
from logos_writing.sources import Source, data_sources, short_authors, verified
from logos_writing.story import (
    ACK,
    WARRANT,
    StoryPlan,
    argued,
    code_answers,
    explanations,
)
from logos_writing.studies import several
from logos_writing.style import MINOR, running
from logos_writing.synthesis import SYNTHESIS_PLAN, SynthesisPlan
from logos_writing.tokens import printed, token_keys, verdict_word
from logos_writing.verbalize import ABBREVIATION, code_sections, method_references, works_of

# ---------- artifacts the researcher reads, by stage ----------
INTAKE_CHECKS = "IntakeChecks.json"  # S00
INTAKE_ISSUES = "IntakeIssues.json"
DATA_REPORT = "DataReport.json"  # S01
CLAIM_CEILING = "ClaimCeiling.json"
LINK_CHAIN = "LinkChain.json"
EVIDENCE_LEDGER = "EvidenceLedger.json"  # S02
EXHIBITS = "Exhibits.json"  # S02: the tables and figures as a reader of the draft sees them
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
#: Where the submission package holds the plan files as the lock left them.
PLANS = "plans"
WRITING_FRAME = "WritingFrame.json"  # the writing frame, before the argument
JOIN_REPORT = "JoinReport.json"  # S08: the frame meets the argument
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
#: Data and Methods in prose, each paragraph with the fixed sentences it was written from.
RECORD_PROSE = "record_prose.json"

#: The stage each step is, as the researcher knows it.
STAGE_OF = {
    "intake": "S00",
    "review_intake": "S00",
    # The writing frame is built beside the argument, before its first step.
    "frame": "S00A",
    "data_report": "S01",
    "evidence": "S02",
    "review_record": "S02",
    "axis": "S03",
    "review_statements": "S03",
    "debate": "S04",
    "toulmin": "S05",
    "review_argument": "S05",
    "graph": "S06",
    "evaluate": "S07",
    "journal": "S08",
    "outline": "S09",
    "contracts": "S10",
    # Each section is a stage of its own, in the order the sections are written.
    "draft_results": "S11",
    "draft_discussion": "S12",
    "draft_limitations": "S13",
    "draft_introduction": "S14",
    "draft_related_work": "S15",
    "draft_conclusion": "S16",
    "draft": "S17",
    "readback": "S18",
    "journal_fit": "S19",
    "review": "S20",
    "revision": "S21",
    "signoff": "S22",
    "export": "S22",
}


def unchecked(ctx: RunContext) -> str:
    """The line a paper opens with before the final checks have run: that it is unchecked, naming
    each critical issue the record holds, which the stage that owns it must resolve first."""
    issues = (
        ctx.read_json("intake", INTAKE_ISSUES)["issues"]
        if ctx.exists("intake", INTAKE_ISSUES)
        else []
    )
    critical = [i for i in issues if i.get("severity") == "critical"]
    if not critical:
        return UNCHECKED
    n = len(critical)
    return f"{UNCHECKED}. {n} critical issue{'s' if n != 1 else ''}: " + "; ".join(
        i["why"] for i in critical
    )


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


def research_decision(
    ctx: RunContext,
    stage: str,
    question: str,
    options: list[Any],
    recommended: str,
    why: str,
    *,
    researchers_own: bool = False,
) -> dict[str, Any]:
    """A scientific decision of a stage of the paper, as the researcher would make it: asked in
    a guided run (``stage_reviews``); in a light or an auto run the recommended way is taken by
    the assistant with its reason, and both are recorded. ``researchers_own``: a decision only
    the researcher may take (sending the study back), asked in a light run too. Each way offered
    says what it rests on (bank entries, record ids: ``source_refs``) and what follows from it
    (``description``). The record names the stage, the question, every way offered with what it
    rests on and what follows, the way taken, by whom, and why."""
    from logos_contract import InteractionMode

    from logos_writing import reopen

    asked = ctx.mode != InteractionMode.auto and (ctx.settings.stage_reviews or researchers_own)
    chosen, by, note = recommended, "agent", ""
    again = reopen.chosen(ctx, stage)
    if again is not None and again["answer"] in {o.id for o in options}:
        # The researcher opened the decision again at a later gate and chose this way.
        chosen, by, note = again["answer"], "researcher", again["why"]
    elif asked:
        answer = ctx.ask(question, options, recommended, why, counted=False)
        chosen, by, note = answer.option_id, answer.by, answer.text or ""
    return {
        "stop": stage,
        "question": question,
        "options": [
            {
                "id": o.id,
                "label": o.label,
                **({"consequence": o.description} if getattr(o, "description", "") else {}),
                **({"rests_on": list(o.source_refs)} if getattr(o, "source_refs", None) else {}),
                **(
                    {"facts": [f.model_dump(mode="json") for f in o.facts]}
                    if getattr(o, "facts", None)
                    else {}
                ),
            }
            for o in options
        ],
        "recommended": recommended,
        "answer": chosen,
        "by": by,
        "why": note or why,
        "research": True,
        **({"reopened": True} if again is not None and chosen == again["answer"] else {}),
    }


def design_standards(bank: Any, pkg: Any) -> list[str]:
    """The reporting standards the Writing Bank ties to the study's design (the one chosen at the
    frame, else the one the plan chose), by the name a checklist goes by."""
    if bank is None:
        return []
    from logos_writing.bank.threats import record_design

    designs = {d["id"]: d for d in bank.collections.get("designs") or [] if d.get("id")}
    names = {s["id"]: s.get("name") or s["id"] for s in bank.collections.get("standards") or []}
    chosen = [c.design for c in (bank.designs or {}).values()] or [record_design(pkg)]
    return list(
        dict.fromkeys(
            names.get(sid, sid)
            for d in chosen
            if d in designs
            for sid in designs[d].get("standards") or []
        )
    )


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


def _in_english[M: BaseModel](ctx: RunContext, model: M) -> M:
    """``model`` with the words of the study that were put into English at intake."""
    if not ctx.exists("intake", IN_ENGLISH):
        return model
    return worded(model, ctx.read_json("intake", IN_ENGLISH)["texts"])


def worded[M: BaseModel](model: M, texts: list[dict[str, str]]) -> M:
    if not texts:
        return model
    words = {t["original"]: t["english"] for t in texts}
    return type(model).model_validate(as_english(model.model_dump(mode="json"), words))


def case_of(ctx: RunContext) -> ResearchCase:
    try:
        case = ResearchCase.from_params(ctx.params)
    except ValueError as exc:
        raise StepError("VALIDATION_ERROR", str(exc)) from None
    return _in_english(ctx, case)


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
    return _in_english(ctx, pkg)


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


def chosen(ctx: RunContext) -> Choices:
    """What the researcher chose for the writing frame: at the join when they changed it there,
    else when the frame was shown; nothing before it was."""
    for step, name in (("journal", JOIN_REPORT), ("frame", WRITING_FRAME)):
        if ctx.exists(step, name):
            return Choices.model_validate(ctx.read_json(step, name).get("chosen", {}))
    return Choices()


def choice_values(ctx: RunContext) -> dict[str, str]:
    """Each choice of the frame as the paper takes it: the journal's rule, else the researcher's
    choice, else the profile's default or the setting."""
    return resolved(base_profile(ctx), chosen(ctx), ctx.settings)


def profile_of(ctx: RunContext) -> JournalProfile:
    """The journal profile, told in the structure chosen for it, its headings in the case the
    journal or the researcher asks for."""
    values = choice_values(ctx)
    profile = apply(base_profile(ctx), values)
    case = values["heading_case"]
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
    from logos_writing.question_reading import QUESTION_TABLE
    from logos_writing.rows_reading import LEFT_OUT_ROWS

    question = (
        ctx.read_json("data_report", QUESTION_TABLE)
        if ctx.exists("data_report", QUESTION_TABLE)
        else None
    )
    evidence = build_evidence(package_of(ctx), question)
    if ctx.exists("data_report", LEFT_OUT_ROWS):
        evidence.left_out_rows = ctx.read_json("data_report", LEFT_OUT_ROWS)
    evidence.rationales = rationales_of(hypotheses) if (hypotheses := hypotheses_of(ctx)) else {}
    if ctx.exists("data_report", DECISIONS):
        dropped = set(ctx.read_json("data_report", DECISIONS).get("left_out_analyses", []))
        results = evidence.pkg.results
        gone = {
            r_id
            for r_id, analysis in [
                *((d.descriptive_id, d.analysis_id) for d in results.descriptives),
                *((c.comparison_id, c.analysis_id) for c in results.comparisons),
            ]
            if analysis in dropped
        }

        def left(o: Obligation) -> bool:
            """Its analysis is out, or, of the analyses a study is told by, every one is."""
            keys = {k for group in o.requires for k in group}
            return o.obligation_id.removeprefix("added-") in dropped or (
                o.kind == "added_analysis" and bool(keys) and keys <= gone
            )

        evidence.obligations = [o for o in evidence.obligations if not left(o)]
    return evidence


def hypotheses_of(ctx: RunContext) -> HypothesesArtifact | None:
    """The hypothesis stage's hypotheses, when the run has them: optional, since a paper can be
    written from the experiment result alone."""
    found = ctx.input(HYPOTHESIS_HYPOTHESES)
    if found is None:
        return None
    try:
        hypotheses = HypothesesArtifact.model_validate_json(Path(found.path).read_bytes())
    except ValidationError:
        return None
    return _in_english(ctx, hypotheses)


_FRAMES: dict[tuple[str, int, int], WritingBankFrame] = {}


def bank_frame_of(ctx: RunContext) -> WritingBankFrame | None:
    """The Writing Bank snapshot the run was given (logos spec 11, WB-202), or None for a run
    without one, which follows the generic profile. A snapshot that is there but broken ends the
    run: writing it against the generic profile would not be the frame the researcher chose."""
    found = ctx.input(PLATFORM_WRITING_BANK_FRAME)
    if found is None:
        return None
    path = Path(found.path)
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _FRAMES:
        try:
            _FRAMES.clear()
            _FRAMES[key] = WritingBankFrame.model_validate_json(path.read_bytes())
        except ValidationError as exc:
            first = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:3]
            )
            raise StepError(
                "VALIDATION_ERROR", f"the Writing Bank snapshot is not usable: {first}"
            ) from None
    return _FRAMES[key]


def locked_plans_of(ctx: RunContext) -> dict[str, bytes]:
    """The plan files the study or studies locked, by their place in the submission package, each
    byte for byte, with the list of their digests; none for a run that was given none. A file
    that is not the one its digest is of is no locked plan and is left out."""
    found = ctx.input(PLATFORM_LOCKED_PLANS)
    if found is None:
        return {}
    files, sums = {}, []
    for plan in LockedPlans.model_validate_json(Path(found.path).read_bytes()).plans:
        if not plan.intact():
            continue
        words = re.findall(r"[a-z0-9]+", f"{plan.study} {plan.hypothesis}".lower())
        name = f"{'-'.join(words)}.json"
        files[f"{PLANS}/{name}"] = plan.body.encode("utf-8")
        sums.append(f"{plan.sha256}  {name}\n")
    return {**files, f"{PLANS}/SHA256SUMS": "".join(sums).encode()} if files else {}


def base_profile(ctx: RunContext) -> JournalProfile:
    """The profile the paper follows before the researcher's choices: the one built from the
    run's bank snapshot, else the profile the settings name."""
    frame = bank_frame_of(ctx)
    profile = (
        profile_from_frame(frame) if frame is not None else PROFILES[ctx.settings.journal_profile]
    )
    if (
        ctx.settings.review_in_introduction == "joint"
        and ctx.input(PLATFORM_EXPERIMENT_RESULT) is not None
        and several(package_of(ctx))
    ):
        return with_review_in_introduction(profile)
    return profile


def literature_of(ctx: RunContext) -> EvidenceArtifact | None:
    found = ctx.input(HYPOTHESIS_EVIDENCE)
    if found is None:
        return None
    try:
        evidence = EvidenceArtifact.model_validate_json(Path(found.path).read_bytes())
    except ValidationError:
        return None
    evidence = _in_english(ctx, evidence)
    try:
        pkg = package_of(ctx)
    except StepError:
        return evidence
    held = {h.hypothesis_id for h in pkg.protocol.specification.hypotheses}
    return evidence_for(evidence, held, indirect_card_ids(pkg, held))


def indirect_card_ids(pkg: ExperimentResultPackage, held: set[str]) -> set[str]:
    """The cards of the indirect studies the record places beside a held hypothesis's pair: they
    measure a neighbouring construct, and the paper may cite them as such."""
    foundation = pkg.scientific_foundation
    return {
        s.card_id
        for cell in (foundation.pair_evidence if foundation else [])
        if not cell.hypothesis_ids or set(cell.hypothesis_ids) & held
        for s in cell.related_studies
    }


def evidence_for(
    evidence: EvidenceArtifact, held: set[str], indirect: set[str] = frozenset()
) -> EvidenceArtifact:
    """The literature the paper of ``held`` (the hypotheses of the result package) writes from:
    the gaps of those hypotheses and the gaps that name none; the cards a held hypothesis or a
    kept gap cites, and the cards whose findings the hypothesis stage extracted; the findings of
    the cards kept. A card the search kept that none of these reads is no source of this paper,
    and every card read is a prompt of every step and a lookup of intake. With no held
    hypothesis the literature is taken whole."""
    if not held:
        return evidence
    gaps = [g for g in evidence.gaps if not g.hypothesis_ids or set(g.hypothesis_ids) & held]
    read = {
        *indirect,
        *(c.card_id for c in evidence.cards if set(c.hypothesis_ids) & held),
        *(cid for g in gaps for cid in g.card_ids),
        *(f.card_id for f in evidence.findings),
    }
    return evidence.model_copy(
        update={
            "cards": [c for c in evidence.cards if c.card_id in read],
            "gaps": gaps,
            "findings": [f for f in evidence.findings if f.card_id in read],
        }
    )


def cards_of(ctx: RunContext) -> list[EvidenceCard]:
    """The literature cards of the hypothesis stage, when the run has them: optional, since a
    paper can be written from the experiment result alone (its literature then left to the
    authors)."""
    evidence = literature_of(ctx)
    return evidence.cards if evidence else []


def prior_rows(ctx: RunContext, frame: Any) -> list[list[str]]:
    """The prior studies set beside this one in the supplementary material: the studies whose
    reported results the literature review recorded (every card's, when it recorded none), each
    in its source's own words."""
    evidence = literature_of(ctx)
    return comparison_rows(
        frame.atoms,
        frame.sources,
        frame.evidence.pkg,
        evidence.cards if evidence else [],
        {f.card_id for f in evidence.findings} if evidence else None,
    )


def prior_summary(ctx: RunContext, frame: Any) -> list[list[str]]:
    """The prior studies at a glance (``cards.summary_rows``): each result the literature review
    recorded, in its words. Empty when the run has no literature."""
    evidence = literature_of(ctx)
    if evidence is None or not evidence.findings:
        return []
    return summary_rows(evidence.findings, frame.sources, frame.evidence.pkg)


def prior_keys(ctx: RunContext, frame: Any) -> list[str]:
    """The sources the supplementary comparison names (``prior_rows``): a study named there is
    listed in the references whether or not the text cites it."""
    evidence = literature_of(ctx)
    reported = {f.card_id for f in evidence.findings} if evidence else None
    return [s.key for s, _ in compared_sources(frame.atoms, frame.sources, reported)]


def research_gaps_of(ctx: RunContext) -> list[EvidenceGap]:
    """The research gaps the hypothesis stage found before the study, each with the cards that
    show it: the paper's gap is worded from these when the run has them."""
    evidence = literature_of(ctx)
    return evidence.gaps if evidence else []


def ceiling_of(ctx: RunContext) -> Ceiling:
    return Ceiling.model_validate(ctx.read_json("data_report", CLAIM_CEILING)["ceiling"])


def record_sections(
    ctx: RunContext, evidence: Evidence, sources: list[Source], profile: JournalProfile
) -> dict[str, WrittenSection]:
    """Data and Methods as the paper prints them: code's sentences, with each paragraph in the
    prose the outline kept for it. A prose paragraph stands only while code still writes the
    sentences it was written from: when the record or its sources change, code's sentences
    stand again until the outline writes the prose anew."""
    written = code_sections(evidence, sources, headings(profile))
    if not ctx.exists("outline", RECORD_PROSE):
        return written
    kept = ctx.read_json("outline", RECORD_PROSE)["paragraphs"]
    return {
        sid: section.model_copy(
            update={
                "paragraphs": [
                    as_paragraph(p, mine["sentences"])
                    if (mine := kept.get(p.paragraph_id))
                    and mine.get("sentences")
                    and mine["facts"] == [s.text for s in p.sentences]
                    else p
                    for p in section.paragraphs
                ]
            }
        )
        for sid, section in written.items()
    }


def record_facts(
    ctx: RunContext, evidence: Evidence, sources: list[Source], profile: JournalProfile
) -> dict[str, str]:
    """The sentences code writes, by paragraph, for each paragraph the paper prints in prose."""
    fixed = code_sections(evidence, sources, headings(profile))
    printed = record_sections(ctx, evidence, sources, profile)
    return {
        p.paragraph_id: p.text
        for sid, section in fixed.items()
        for p, shown in zip(section.paragraphs, printed[sid].paragraphs, strict=True)
        if p.text != shown.text
    }


def core_texts(
    ctx: RunContext, evidence: Evidence, sources: list[Source], profile: JournalProfile
) -> set[str]:
    return {
        s.text
        for section in record_sections(ctx, evidence, sources, profile).values()
        for p in section.paragraphs
        for s in p.sentences
    }


def headings(profile: JournalProfile) -> dict[str, str]:
    return {s.section_id: s.heading for s in profile.sections}


#: How each limitation of the locked claims was weighed, the threat it is a case of, and where
#: the paper states it.
LIMIT_PLAN = "LimitPlan.json"


def limit_validity(ctx: RunContext, bank: WritingBankFrame | None) -> dict[str, str]:
    """The kind of validity each weighed limitation bears on: the type the bank gives the threat
    the weighing read the limit as a case of. Empty for a run with no bank or no weighing."""
    if bank is None or not ctx.exists("evaluate", LIMIT_PLAN):
        return {}
    kinds = {t["id"]: t["type"] for t in (bank.collections.get("threats") or []) if t.get("type")}
    weights = ctx.read_json("evaluate", LIMIT_PLAN).get("weights") or []
    return {
        w["statement"]: kinds[w["threat"]]
        for w in weights
        if w.get("statement") and w.get("threat") in kinds
    }


def reworded(ctx: RunContext) -> dict[str, str]:
    """The parts the researcher reworded at the claims lock that the plan took (an edited part
    of the argument plan, its check passed), by statement id, in their words; a warrant's words
    go to its card instead."""
    if not ctx.exists("evaluate", ARGUMENT_PLAN):
        return {}
    return reworded_in(ctx.read_json("evaluate", ARGUMENT_PLAN).get("items") or [])


def reworded_in(items: list[dict]) -> dict[str, str]:
    """``reworded``, of the items of a plan."""
    return {
        str(i["item_id"]).split(":", 1)[1]: str(i["text"]).strip()
        for i in items
        if i.get("status") == "edited"
        and i.get("role") != "warrant"
        and ":" in str(i.get("item_id"))
        and str(i.get("text") or "").strip()
    }


def in_researcher_words(ctx: RunContext, statements: dict[str, Statement]) -> dict[str, Statement]:
    """The statements as the steps that argue the claims read them: each one the researcher
    reworded at the lock in their words. The lock sends a reworded claim back to be argued
    again, so its objections and replies answer what the paper will say (I16 run 5: C1, reworded
    at the lock to say how weighting moved the model, kept the debate held on its old words, and
    the replies written for them, "C1 proposes the shift ... not an identified mechanism",
    became the hedges of the Discussion, the Limitations and the Conclusion)."""
    words = reworded(ctx)
    return {
        k: s.model_copy(update={"text": words[k]}) if words.get(k, s.text) != s.text else s
        for k, s in statements.items()
    }


def frame_of(ctx: RunContext, *, frozen: bool = True) -> Frame:
    """What every check needs. ``frozen``: with the statements and strengths of the frozen
    graph, and the wording the researcher chose once the draft has it."""
    evidence = evidence_of(ctx)
    found = verified(all_sources(ctx))
    # The paper cites the sources of its data, the works its models and analyses are taken from,
    # and the papers of the literature cards whose atoms the source's own words bear out; every
    # other verified source is a candidate for the authors, never cited.
    cited = data_sources(
        [
            work
            for named in (
                *(d.citation for d in evidence.pkg.provenance.data),
                *method_references(evidence.pkg),
            )
            if named
            for work in works_of(named)
        ],
        found,
    )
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
        # By its DOI too: one work resolved twice is cited or a candidate, never both.
        candidates=[
            s
            for s in found
            if s.key not in {c.key for c in cited}
            and not (s.doi and s.doi.lower() in {c.doi.lower() for c in cited})
        ],
        labels=(set(figure_keys(evidence.pkg)) - set(repeated_figures(evidence)))
        | set(tables(evidence)),
        allowed=typed_numbers(evidence),
        abbreviations=glossary(evidence.pkg)["abbreviations"],
        shown=shown(evidence),
        core=core_texts(ctx, evidence, cited, profile_of(ctx)),
        record_facts=record_facts(ctx, evidence, cited, profile_of(ctx)),
        spelling=ctx.settings.spelling,
        language="en",
        limits=craft.Limits.of(ctx.settings),
        numbers=choice_values(ctx)["numbers"],
        interval_label=choice_values(ctx)["interval_label"],
        terms=[running(t) for t in glossary(evidence.pkg)["terms"].values()],
        cards=any(s.card_id for s in cited),
        atoms=[a for a in atoms if any(a.key == s.key for s in cited)],
    )
    # The hypothesis stage's gaps, each with the citation keys of the cards that show it that
    # the paper may cite: the paper's gap is worded from them and cites only those.
    keys = frame.card_keys
    frame.research_gaps = [
        ResearchGap(g.gap_id, g.text, [keys[c] for c in g.card_ids if c in keys])
        for g in research_gaps_of(ctx)
    ]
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
    bank = bank_frame_of(ctx)
    frame.bank_metrics = list((bank.collections.get("metrics") if bank else None) or [])
    frame.design_standards = design_standards(bank, frame.evidence.pkg)
    if ctx.exists("contracts", SYNTHESIS_PLAN):
        frame.synthesis = SynthesisPlan.model_validate(ctx.read_json("contracts", SYNTHESIS_PLAN))
        from logos_writing.revision import PLAN_REVISIONS, apply_revisions

        if ctx.exists("draft", PLAN_REVISIONS):
            # Every later reader reads the plan as the reading of the whole paper revised it.
            kept = ctx.read_json("draft", PLAN_REVISIONS).get("revisions") or []
            frame.synthesis = apply_revisions(frame.synthesis, kept)
            frame.plan_revisions = list(kept)
    if frozen and ctx.exists("evaluate", FROZEN):
        data = ctx.read_json("evaluate", FROZEN)
        frame.statements = {
            s["statement_id"]: Statement.model_validate(s) for s in data["statements"]
        }
        frame.strength = dict(data["strength"])
        frame.aside = list(data.get("aside") or [])
        frame.validity = limit_validity(ctx, bank)
        from logos_writing.package.supplement import PRIOR_TITLE, SUMMARY_TITLE
        from logos_writing.steps.signoff import supplement_tables

        frame.prior_tables = [
            t for t in supplement_tables(ctx, frame) if t["holds"] in (SUMMARY_TITLE, PRIOR_TITLE)
        ]
        frame.bounds = {c["claim_id"]: ToulminCard.model_validate(c) for c in data.get("cards", [])}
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
                rests_on={
                    ACK.format(a["exchange_id"]): list(a.get("rests_on") or a.get("grounds") or [])
                    for a in plan.get("acknowledgments", [])
                },
            )
            story = StoryPlan.model_validate(plan)
            frame.statements |= argued(story, frame.ledger)
            frame.statements |= explanations(frame.evidence, frame.statements)
            frame.ack_levels = {ACK.format(a.exchange_id): a.level for a in story.acknowledgments}
            frame.ack_evidenced = {
                ACK.format(a.exchange_id) for a in story.acknowledgments if a.kind == "evidence"
            }
            frame.answers = code_answers(story)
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
        "abbreviations": {
            **{t.treatment_id: running(t.name) for t in spec.treatments},
            # A metric named by an abbreviation: its definition is the long form, as Methods
            # writes it.
            **{
                m.name: running(m.definition)
                for m in spec.metrics
                if ABBREVIATION.fullmatch(m.name)
            },
        },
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


def researcher_decided(ctx: RunContext, section_id: str) -> list[str]:
    """What the researcher decided in their own words at a scientific decision before writing
    (the data report's scope of the question), for every section a model writes and the
    abstract: v143's researcher answered "how well" with the planned estimates, and no section
    was told. ``section_id`` names the section asked for, kept for a later decision that holds
    for some sections only."""
    del section_id
    return [
        f"The researcher decided, on “{d['question']}”: {d['why']}"
        for d in decisions_of(ctx, "data_report")
        if d.get("by") == "researcher"
        and d.get("research")
        and d.get("answer") not in {o.get("id") for o in d.get("options", [])}
        and (d.get("why") or "").strip()
    ]


# ---------- the time the stage may take ----------
def time_gap(ctx: RunContext) -> list[str]:
    """What a step says of the limit once it is passed, for the run's list of what is open."""
    if not out_of_time(ctx):
        return []
    limit = ctx.settings.writing_budget_minutes
    return [
        f"time: the stage worked past its {limit} minutes; from then on what a check found "
        "was recorded and not repaired"
    ]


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


#: Fills in place the parts of an answer that keep the answer that went back (the second
#: argument, itself whole; None for a first answer), and names those it cannot fill.
type Whole[M: BaseModel] = Callable[[M, M | None], list[str]]


#: What a call whose answer lists one entry an item is told of its later answers.
KEPT_RULE = (
    "\n\nWhen an answer of yours comes back with what was found in it, give in “{}” only the "
    "entries you change or add, each whole: code keeps every other one as you gave it."
)


def entries_kept(field: str, key: str | tuple[str, ...]) -> Whole[Any]:
    """``whole`` of an answer that lists one entry an item (a verdict a threat, a wording a
    claim): the entries a later answer does not give stand as the one before it gave them. A
    second reader told of three verdicts it had left out wrote all of them again (COIL run
    52a0fa62: 31 s after 17), and a claim's wording mended for one word came with the other six
    (26 s). ``key``: the field, or the fields together, that name an entry's item."""
    keys = (key,) if isinstance(key, str) else key

    def item(entry: Any) -> tuple[Any, ...]:
        return tuple(getattr(entry, k) for k in keys)

    def whole(answer: Any, before: Any) -> list[str]:
        if before is not None:
            listed = getattr(answer, field)
            given = {item(x) for x in listed}
            listed += [x for x in getattr(before, field) if item(x) not in given]
        return []

    return whole


def _gone_back[M: BaseModel](schema: type[M], whole: Whole[M], answers: Iterable[Any]) -> M | None:
    """The last of a call's rejected answers, as its writer means it: each filled from the one
    before it. Read from the call's own log every time, so a run that stops between two answers
    and goes on later (the provider closed for fifteen minutes) fills the next one the same."""
    before: M | None = None
    for args in answers:
        try:
            answer = args if isinstance(args, schema) else schema.model_validate(args)
            whole(answer, before)
        except ValueError:
            continue  # never an answer: the writer was told, and keeps nothing of it
        before = answer
    return before


def _judge[M: BaseModel](
    check: Callable[[M, bool], list[str]],
    left: list[str],
    best: Best | None = None,
    last: Callable[[], bool] = lambda: False,
    whole: Whole[M] | None = None,
):
    """The check of one answer. ``last``: true once no answer is to go back to the model (the
    stage is past its time): the answer is then checked as a last try is, and kept with what it
    still breaks. ``whole``: fills what the answer keeps of the one before it."""

    def judge(output: M, trace: Trace) -> list[str]:
        final = trace.final or last()
        lost: list[str] = []
        if whole is not None:
            lost = whole(output, _gone_back(type(output), whole, (c.args for c in trace.calls)))
        problems = [*lost, *check(output, final)]
        if best is not None:
            best.offer(output, problems)
        if final:
            left[:] = problems
            return []
        return problems

    return judge


def _no_more(ctx: RunContext, once_more: bool = True) -> Callable[[], bool]:
    """Whether an answer is the last that goes to the model. Past the stage's time an answer
    still goes back with what it breaks, once and never again: the steps that end a run (the
    abstract, the edits, the revisions a reviewer or the researcher asked for) always fall past
    the time, and with no repair at all each kept the one rule its first wording broke.
    ``once_more``: False for a call whose first answer is kept as it is past the time."""
    judged = [0]

    def last() -> bool:
        if not out_of_time(ctx):
            return False
        judged[0] += 1
        return not once_more or judged[0] > 1

    return last


#: How a model step reads the researcher's notes from the reviews of a guided run.
NOTE_RULE = (
    "\n\nThe researcher's notes from the reviews of this run are in `researcher_notes`. Weigh "
    "them where the record allows: a note may say what to look at or how to word a point, never a "
    "fact, number or source the record lacks; a note that asks for one is not followed."
)


def with_notes(ctx: RunContext, system: str, task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The call with the notes handed to this step at the reviews before it, when there are any."""
    from logos_writing.steps.stage_review import researcher_notes

    notes = researcher_notes(ctx, getattr(ctx, "step_key", ""))
    if not notes:
        return system, task
    return system + NOTE_RULE, {**task, "researcher_notes": notes}


def ask[M: BaseModel](
    ctx: RunContext,
    name: str,
    *,
    role: str,
    system: str,
    task: dict[str, Any],
    schema: type[M],
    check: Callable[[M, bool], list[str]],
    once_more: bool = True,
    whole: Whole[M] | None = None,
) -> tuple[M, list[str]]:
    """One structured answer. A rejected answer goes back to the model with its problems; on the
    last try the answer is kept with what it still breaks, which the caller records. A call that
    ends with no answer at all is asked once more, afresh; when that one ends with none either,
    the best answer the model gave is kept with what it still breaks, like a last try.
    Past the stage's time an answer goes back once and no more (``_no_more``). ``whole``: for a
    schema whose answer may keep parts of the one that went back; one that lists an entry an item
    says so itself (``ENTRIES``, ``entries_kept``)."""
    system, task = with_notes(ctx, system, task)
    if whole is None and (entries := getattr(schema, "ENTRIES", None)) is not None:
        whole = entries_kept(*entries)
        system += KEPT_RULE.format(entries[0])
    best = Best()
    last = _no_more(ctx, once_more)
    progress(ctx, name, "started", system)
    for attempt in range(ATTEMPTS):
        left: list[str] = []
        result = run_call_blocking(
            ctx,
            name if attempt == 0 else f"{name}-again",
            role=role,
            system=system,
            task=task,
            # Past the stage's time an answer goes back once (``_no_more``). The tries stay, so
            # a reply that submits no answer (the answer typed as text, a call the schema
            # refuses) can still be followed by one.
            finish=Finish(schema, _judge(check, left, best, last, whole)),
            repairs=ctx.settings.repairs,
            max_tokens=ctx.settings.call_max_tokens,
        )
        # A replay: what the check rejected live.
        for n, (output, problems) in enumerate(result.rejected, start=1):
            if whole is not None:
                output = _gone_back(schema, whole, (o for o, _ in result.rejected[:n]))
            best.offer(output, problems)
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
    system, task = with_notes(ctx, system, task)
    best = Best()
    last = _no_more(ctx)
    progress(ctx, name, "started", system)
    for attempt in range(ATTEMPTS):
        left: list[str] = []
        result = await run_call(
            ctx,
            name if attempt == 0 else f"{name}-again",
            role=role,
            system=system,
            task=task,
            finish=Finish(schema, _judge(check, left, best, last)),
            repairs=ctx.settings.repairs,
            max_tokens=ctx.settings.call_max_tokens,
        )
        for output, problems in result.rejected:  # a replay: what the check rejected live
            best.offer(output, problems)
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
    (r"reply-(\d+)-(\S+)", lambda m: f"Replies to the critics of {m[2]}, round {m[1]}"),
    (r"judge-(\d+)-(\S+)", lambda m: f"Rulings on {m[2]}, round {m[1]}"),
    (r"toulmin", lambda m: "Toulmin cards"),
    (r"approve", lambda m: "Claim wording to approve"),
    (r"outline-note", lambda m: "Outline, rebuilt from the note"),
    (r"story-option-(\d+)", lambda m: f"Story, option {m[1]}"),
    (r"synthesis", lambda m: "Comparison plan with prior studies"),
    (r"desk-(\d+)", lambda m: f"Editor's decision, round {m[1]}"),
    (r"contracts-(\w+)", lambda m: f"Paragraph plan: {_section(m[1])}"),
    (r"contracts-(\w+)-option-(\d+)", lambda m: f"Paragraph plan: {_section(m[1])}, option {m[2]}"),
    (r"section-(\w+)", lambda m: f"{_section(m[1])}, as planned"),
    (r"section-(\w+)-note", lambda m: f"{_section(m[1])}, with your note"),
    (r"section-(\w+)-option-(\d+)", lambda m: f"{_section(m[1])}, option {_letter(m[2])}"),
    (r"section-(\w+)-fix-(\d+)", lambda m: f"{_section(m[1])}, fixing its hard rules ({m[2]})"),
    (r"front", lambda m: "Title and abstract"),
    (r"front-note", lambda m: "Title and abstract, with your note"),
    (r"front-option-(\d+)", lambda m: f"Title and abstract, option {_letter(m[1])}"),
    (r"whole-read-(\d+)-(\w+)", lambda m: f"Reading the whole paper ({m[1]}): {_section(m[2])}"),
    (
        r"readback-(?!final)([a-z_]+)(?:-(\d+))?",
        lambda m: f"Reading the claims back: {_section(m[1])}{_part(m[2])}",
    ),
    (
        r"readback-final-([a-z_]+)(?:-(\d+))?",
        lambda m: f"Reading the claims back, signed text: {_section(m[1])}{_part(m[2])}",
    ),
    (
        r"technique-read-check-([a-z_]+)(?:-(\d+))?",
        lambda m: f"Writing techniques, second reader: {_section(m[1])}{_part(m[2])}",
    ),
    (
        r"technique-read-([a-z_]+)(?:-(\d+))?",
        lambda m: f"Writing techniques: {_section(m[1])}{_part(m[2])}",
    ),
    (r"whole-(\d+)-([\w-]+)", lambda m: f"Mending paragraph {m[2]} ({m[1]})"),
    (r"verify-(\w+)-(\d+)-a", lambda m: f"Verifier, batch {m[2]}: does each sentence follow"),
    (r"verify-(\w+)-(\d+)-b", lambda m: f"Verifier, batch {m[2]}: what each sentence claims"),
]

#: The persona a prompt gives the model ("You are the Judge of a debate …"): the agent a person
#: sees doing the call. A prompt that gives none has no agent.
PERSONA = re.compile(
    r"You are (?:the |a |one of \w+ independent )([A-Za-z][\w ]*?)s?(?= of | in |[.,])"
)


def _section(section_id: str) -> str:
    return section_id.replace("_", " ").capitalize()


def _part(n: str | None) -> str:
    """The part of a reading done in parts, or nothing for one done whole."""
    return f", part {n}" if n else ""


def _letter(n: str) -> str:
    """The letter an option of a checkpoint is shown by: 1 is A."""
    return chr(ord("A") + int(n) - 1)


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
#: A text of the study this long is given where it first stands, and by its place elsewhere.
SAID_ONCE = 80


def without_empties(value: Any) -> Any:
    """A record without the fields that hold nothing, at every depth. A list keeps its length: a
    path names an item by its place."""
    if isinstance(value, dict):
        kept = {k: without_empties(v) for k, v in value.items()}
        return {k: v for k, v in kept.items() if v not in (None, "", [], {})}
    if isinstance(value, list):
        return [without_empties(v) for v in value]
    return value


def said_once(value: Any, seen: dict[str, str] | None = None, path: str = "") -> Any:
    """A record with each long text where it first stands, and the path to it wherever the record
    says it again: a verdict's hypothesis, a condition of the evidence that is a flag, one
    checksum of a file listed twice."""
    seen = {} if seen is None else seen
    if isinstance(value, dict):
        return {k: said_once(v, seen, f"{path}.{k}" if path else k) for k, v in value.items()}
    if isinstance(value, list):
        return [said_once(v, seen, f"{path}.{n}") for n, v in enumerate(value)]
    if isinstance(value, str) and len(value) >= SAID_ONCE:
        if value in seen:
            return f"the same as {seen[value]}"
        seen[value] = path
    return value


def checks_brief(checks: list[Any]) -> list[dict[str, Any]]:
    """The checks of the assumptions, one that several analyses share given once with the id each
    gives it: COIL's eight checks stood three times, once for each hypothesis."""
    out: dict[str, dict[str, Any]] = {}
    for c in checks:
        said = c.model_dump(mode="json", exclude={"check_id", "analysis_id"})
        entry = out.setdefault(compact(said), {"check_ids": [], "analysis_ids": [], **said})
        entry["check_ids"].append(c.check_id)
        entry["analysis_ids"].append(c.analysis_id)
    return list(out.values())


def _locked(lock: Any, started: Any) -> dict[str, Any]:
    return {
        "locked_at": lock.frozen_at.isoformat() if lock and lock.dated else None,
        "first_run_at": started.isoformat(),
    }


#: What a paper on several studies may say of them together: nothing its plans did not lock.
OF_SEVERAL = (
    "The letter of an id says which study it is of (H1a is study a's test of H1). Each study was "
    "planned, locked, run and decided apart, on its own data. Say what each study found and how "
    "the findings stand side by side; no analysis pools them, so no sentence gives one estimate, "
    "one verdict or one test for them all. The data sets differ in much more than their share of "
    "positive outcomes (size, field, columns), so what differs between their results is not put "
    "down to that share, or to any other single difference. Name a study by its name, never by "
    "its letter. A skill score was computed after the results were known: it describes and "
    "decides nothing."
)


def studies_brief(pkg: ExperimentResultPackage) -> dict[str, Any]:
    """The studies of a package built from several, as every writing call knows them: what each
    is, which hypotheses they share, and why these are in one paper."""
    choice = pkg.study_choice
    return {
        "read_as": OF_SEVERAL,
        "why_these": choice.model_dump(mode="json") if choice else {},
        "studies": [
            {
                **s.model_dump(
                    mode="json",
                    include={"study_id", "name", "question", "population", "data_id", "split"},
                ),
                **_locked(s.lock, s.started_at),
                "hypotheses": s.hypothesis_ids,
                "tuned": s.tuned,
                "tuning_reason": s.tuning_reason,
                "preprocessing": _jsonable(s.preprocessing),
            }
            for s in pkg.studies
        ],
        "shared_hypotheses": [f.model_dump(mode="json") for f in pkg.families],
    }


def brief(evidence: Evidence, case: ResearchCase) -> dict[str, Any]:
    """The study as every writing call knows it: the case, the protocol, the design, the verdicts
    and what the package says went wrong. No result number is typed here: results reach the model
    only through the ledger. What the record repeats stands once (``said_once``), and a field it
    leaves empty is not listed: the study goes with nearly every call."""
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    study = {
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
            "literature_search": (spec.model_extra or {}).get("literature_search"),
            **({} if pkg.studies else _locked(pkg.protocol.lock, pkg.execution.started_at)),
        },
        **({"several_studies": studies_brief(pkg)} if pkg.studies else {}),
        "design": {
            "randomization": pkg.design.randomization.method,
            "split_method": ""
            if pkg.studies
            else next((s.method for s in pkg.design.randomization.splits), ""),
            "seeds": pkg.design.randomization.seeds,
        },
        "data": [
            d.model_dump(mode="json", exclude={"facts", "classes", "sha256"})
            for d in pkg.provenance.data
        ],
        "software": {
            "code": [c.model_dump(mode="json", exclude={"sha256"}) for c in pkg.provenance.code],
            "environments": [
                e.model_dump(mode="json", exclude={"lockfile_sha256"})
                for e in pkg.provenance.environments
            ],
        },
        # The checksums that pin what ran: the paper states that they exist and where they are
        # listed; it never says the package lacks them.
        "checksums": {
            "data": {d.data_id: _pinned(d.sha256) for d in pkg.provenance.data},
            "code": {c.entrypoint: _pinned(c.sha256) for c in pkg.provenance.code},
            "lockfiles": {
                e.lockfile: _pinned(e.lockfile_sha256) for e in pkg.provenance.environments
            },
            "protocol": _pinned(pkg.protocol.lock.ees_sha256 if pkg.protocol.lock else None),
            "matrix": _pinned(pkg.protocol.lock.matrix_sha256 if pkg.protocol.lock else None),
        },
        "deviations": [
            d.model_dump(mode="json", exclude={"check"}) for d in pkg.protocol.deviations
        ],
        "checks": checks_brief(pkg.results.checks),
        "flags": [f.model_dump(mode="json") for f in pkg.results.flags],
        "assurance": pkg.quality.assurance.model_dump(mode="json"),
        "verdicts": [j.as_json() for j in evidence.judgements],
        # A design choice is explained only from these, or from the objective.
        "rationale": list(evidence.rationales.values()),
    }
    # Code reads the four sides of the case by name, empty or not.
    return {**said_once(without_empties(study)), "case": study["case"]}


def _pinned(checksum: str | None) -> str | None:
    """A checksum as a model reads it: that it exists, by its first characters. No sentence of the
    paper prints one."""
    return f"sha256 {checksum[:12]}…" if checksum else None


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def said_of_hypothesis(key: str, entry: Any) -> str:
    """What a verdict's mark prints beside its hypothesis's label, when that is another word than
    beside the things it compares: told before the writing, not after it (COIL run 8e6e2995:
    "H2 and H3 were {{H2.verdict}}" was taken for another verdict than H1's)."""
    if not key.endswith(".verdict") or verdict_word(entry.value) == str(entry.value):
        return ""
    label = key.removesuffix(".verdict")
    return f"; “{label} was {{{{{key}}}}}” prints “{verdict_word(entry.value)}”"


#: The parts of a result, each a mark of its own beside the result's: its interval, the two ends
#: of it and the count it is taken over.
PARTS = ("ci", "lo", "hi", "n")


def result_of(key: str, ledger: Any) -> str:
    """The result a key is part of ("A1" of "A1.ci" and "A1.n"), or the key itself."""
    base, _, part = key.rpartition(".")
    return base if part in PARTS and base in ledger else key


def _parts_said(k: str, ledger: Any, has: Callable[[str], bool]) -> str:
    """The parts of a result as its line gives them: the interval with its level, an end only
    where it prints otherwise than in the interval, the count the result is taken over."""
    out = []
    if has(f"{k}.ci"):
        shown = printed(ledger, f"{k}.ci")
        level = ledger[f"{k}.ci"].label.removesuffix(f" of {ledger[k].label}")
        out.append(f"{k}.ci = {shown}, {'its ' * level[:1].isdigit()}{level}")
        ends = shown.strip("[]").split(", ")
    else:
        ends = []
    for n, end in enumerate(("lo", "hi")):
        if has(f"{k}.{end}"):
            value = printed(ledger, f"{k}.{end}")
            if value != (ends[n] if n < len(ends) else None):
                out.append(f"{k}.{end} = {value}")
    if has(f"{k}.n"):
        out.append(f"{k}.n = {printed(ledger, f'{k}.n')} it is taken over")
    return "".join(f"; {x}" for x in out)


def results_carried(frame: Frame) -> set[str]:
    """The results the paper's statements carry, by their keys and the marks in their words."""
    return {
        result_of(k, frame.evidence.ledger)
        for st in frame.statements.values()
        for k in (
            *st.keys,
            *(k for t in (st.text, st.approved_text) if t for k, _ in token_keys(t)),
        )
    }


def left_to_supplement(frame: Frame) -> set[str]:
    """The results of what several studies explored that the paper's writers and readers are not
    given: those with no interval that no statement of the paper carries. They stand in the
    supplementary tables, whole. Of the 1,447 results the first joint paper's writers read before
    each section, 996 were exploratory, most of them a cell of a table no sentence was to print,
    and its Results ran to lists of them. Nothing here changes what a check accepts, and the
    steps that settle the claims read every result."""
    from logos_writing.paper import exploratory_keys

    evidence = frame.evidence
    if not several(evidence.pkg):
        return set()
    ledger = evidence.ledger
    kept = {k.removesuffix(".ci") for k in ledger if k.endswith(".ci")} | results_carried(frame)
    return {k for k in exploratory_keys(evidence) if result_of(k, ledger) not in kept}


def writing_ledger(frame: Frame, printable: set[str] | None = None) -> list[str]:
    """The ledger as the steps that write the paper's text, and those that read it, are given it:
    without what is left to the supplement (``left_to_supplement``)."""
    return ledger_lines(frame.evidence, printable, left_to_supplement(frame))


def ledger_lines(
    evidence: Evidence,
    printable: set[str] | None = None,
    without: set[str] | frozenset[str] = frozenset(),
) -> list[str]:
    """The ledger as a model reads it, a line for each result: its key, its printed value, its
    parts (``PARTS``: each a key of its own), what it is, and whether it comes from an exploratory
    analysis, which the paper marks as such. A result's label and notes stand once: said again for
    its interval, for each end of it and for its count, they made the ledger the longest part of
    nearly every prompt (COIL run b3be2513: 405 lines, 50,898 characters).

    ``printable``: the results a section that discusses the results may print (``printable`` of
    the paper). Its writer reads only those values, beside every entry that is not a value (a
    verdict, a claim, a label): a value another section reports is one its rules refuse here.
    ``without``: results no line is given for."""
    from logos_writing.paper import exploratory_keys
    from logos_writing.tokens import VALUE_KINDS

    ledger = evidence.ledger
    marked = exploratory_keys(evidence)
    locked = exploratory_keys(evidence, secondary=True) - marked
    # The rechecks of a planned comparison are planned with it: unmarked, eight of them were
    # called "exploratory sensitivity checks" in one answer (COIL run 31aa998e, the Results).
    rechecks = {
        c.comparison_id for c in evidence.pkg.results.comparisons if c.role == "robustness"
    } - marked
    shown = table_one_shown(evidence)

    def readable(k: str, e) -> bool:
        if printable is None:
            return True
        # An entry of another (the count a share or a mean is taken over) goes with it.
        base = k.rsplit(".", 1)[0]
        of = ledger.get(base) if base != k else None
        if e.kind not in VALUE_KINDS and (of is None or of.kind not in VALUE_KINDS):
            return True
        own = re.sub(r"\.(ci|lo|hi)$", "", k)
        return own in printable or (of is not None and base in printable)

    given = {
        k
        for k, e in ledger.items()
        if k not in without
        and shown(k)
        and readable(k, e)
        and not _restates_group_count(k, e, ledger)
    }
    return [
        f"{k} = {printed(ledger, k)}{_parts_said(k, ledger, given.__contains__)} "
        f"({e.label}{'; exploratory' if k in marked else ''}"
        f"{'; a planned secondary analysis, which decides no hypothesis' if k in locked else ''}"
        f"{'; a recheck the locked plan made' if k.split('.')[0] in rechecks else ''}"
        f"{said_of_hypothesis(k, e)})"
        for k, e in ledger.items()
        # a part of a result this reader is given stands in the result's line
        if k in given and (result_of(k, ledger) == k or result_of(k, ledger) not in given)
    ]


def ledger_line(evidence: Evidence, key: str) -> str:
    """The line of the ledger that gives a key, its own or that of the result it is part of; empty
    for a key the ledger does not hold."""
    if key not in evidence.ledger:
        return ""
    own = {key, result_of(key, evidence.ledger)}
    return next((x for x in ledger_lines(evidence) if x.split(" = ", 1)[0] in own), "")


def reading_lines(evidence: Evidence) -> list[str]:
    """The ledger as a reader that prints no number reads it: every line of ``ledger_lines`` but
    the cells of Table 1, of which it keeps the count of each group. How far a claim, a threat or
    a technique reaches rests on the plan, the checks and the size of each group, not on the
    statistics that describe the rows of each group."""
    return [x for x in ledger_lines(evidence) if beside_table_one(x.split(" = ", 1)[0])]


#: A statistic of Table 1 a sentence never quotes: a count of one bin of a histogram, which only
#: a figure shows.
_TABLE_ONE = "-table-one-"
_BIN = re.compile(r"-bin-\d+(?:\.n)?$")
#: The count of rows of one group of Table 1 ("{entry}-table-one-{group}-n").
_COUNT = re.compile(r"-table-one-[^-]+-n(?:\.n)?$")
#: The group a cell of Table 1 describes: "{entry}-table-one-{group}".
_GROUP = re.compile(r"^(.*-table-one-[^-]+)-")


def _restates_group_count(key: str, entry, ledger) -> bool:
    """Whether a ledger line is the count of records a cell of Table 1 is taken over and that
    count is its group's: the group's own count says it once. The ledger keeps the line, so a
    mark of it still prints."""
    if _TABLE_ONE not in key or not key.endswith(".n") or _COUNT.search(key):
        return False
    group = _GROUP.match(key)
    count = ledger.get(f"{group.group(1)}-n") if group else None
    return count is not None and count.value == entry.value


def beside_table_one(key: str) -> bool:
    """Whether a key is no cell of Table 1, or is one of its group counts: what a reader of the
    evidence of the claims reads of it. The cells describe the rows of each group for the table the
    paper prints; how far a claim's evidence goes rests on the plan, the checks, the deviations and
    the size of each group, and a wide file's table is thousands of cells."""
    return _TABLE_ONE not in key or bool(_COUNT.search(key))


def table_one_shown(evidence: Evidence) -> Callable[[str], bool]:
    """Whether a model reads a ledger key of Table 1. The ledger keeps every one, so code can still
    check and print it; a model reads the group counts and the statistics of the columns the
    analyses use (the inputs they name and the outcome), and no bin of a histogram. A table of
    every column of a wide file is thousands of lines that every prompt of the stage would carry.
    A package that names no column of its inputs shows every column."""
    spec = evidence.pkg.protocol.specification
    outcome = getattr(spec, "outcome", None)
    source = getattr(outcome, "source_columns", None)
    if source is None and isinstance(outcome, dict):
        source = outcome.get("source_columns")
    used = {c for g in spec.inputs if g.used for c in g.column_names} | set(source or [])
    named = any(g.column_names for g in spec.inputs)

    def shown(key: str) -> bool:
        if _TABLE_ONE not in key:
            return True
        if _BIN.search(key):
            return False
        if not named or _COUNT.search(key):
            return True
        return any(f"-{c}-" in key for c in used)

    return shown


def sources_brief(
    sources: list[Source], atoms: list | None = None, *, by_span: bool = False
) -> list[dict[str, Any]]:
    """Each source as a model reads it. ``atoms``: the literature cards' atoms; a source with a
    card then also gives what it found on its question ("found": its finding atoms, in its own
    words), what a sentence reporting the study says (The Craft of Research, 6.3). ``by_span``:
    the call also gives every sentence the sources state with its place (``source_spans``), so
    each source names its own by their span ids, and they are read there once."""
    spans: dict[str, list[str]] = {}
    for x in source_spans(sources) if by_span else ():
        spans.setdefault(x["source"], []).append(x["span_id"])
    found = {
        s.key: [a.quote for a in atoms or [] if a.key == s.key and a.kind == "finding" and a.quote]
        for s in sources
    }
    given = [
        {
            "key": s.key,
            "title": s.title,
            "authors": s.authors[:3] + (["et al."] if len(s.authors) > 3 else []),
            "year": s.year,
            # How a sentence names the work as its subject, as the paper prints it.
            "named": f"{short_authors(s)} ({s.year or 'n.d.'})",
            "venue": s.venue,
            "note": s.note,
            # Without a card, the sentences given by their places are the abstract's own.
            "abstract": "" if by_span and not s.quotes else s.abstract[:700],
            # A card's paper is cited only for what these sentences of its own state.
            **({"states": spans.get(s.key, s.quotes)} if s.quotes else {}),
            **({"abstract_sentences": spans[s.key]} if not s.quotes and s.key in spans else {}),
            **({"found": found[s.key]} if found.get(s.key) else {}),
            # The run has none of its words: it is only listed among the studies of its topic.
            **({"unreadable": True} if s.unreadable else {}),
        }
        for s in sources
    ]
    return without_empties(given)


def statements_brief(statements: dict[str, Statement]) -> list[dict[str, Any]]:
    """The statements as a model reads them; a field a statement does not use is not listed (a
    third of a list of statements was empty fields: COIL run b3be2513)."""
    # The negation is shown to the researcher at the lock only; it is never written.
    return without_empties(
        [
            s.model_dump(mode="json", exclude={"origin", "negation", "approved_by"})
            for s in statements.values()
        ]
    )


def threat_checklist(ctx: RunContext) -> list[str]:
    """The checklist items of the bank's entries the run read: the threats to validity the record
    cannot say apply, those the reader found that the bank lacks, and the techniques the plan and
    the record cannot settle."""
    from logos_writing.steps.axis import THREAT_TABLE
    from logos_writing.technique_reading import TECHNIQUE_TABLE
    from logos_writing.technique_reading import checklist_items as technique_items

    out: list[str] = []
    if ctx.exists("axis", THREAT_TABLE):
        out += list(ctx.read_json("axis", THREAT_TABLE).get("checklist") or [])
    if ctx.exists("contracts", TECHNIQUE_TABLE):
        out += technique_items(ctx.read_json("contracts", TECHNIQUE_TABLE).get("techniques") or [])
    return out


def bank_feedback_of(ctx: RunContext) -> dict[str, list[dict[str, Any]]]:
    """What the run tells the bank's admin: the draft entries read as applying on a checked
    ground, entries whose reasoning did not stand, and threats the bank lacks; the entries to
    review first."""
    from logos_writing.steps.axis import THREAT_TABLE
    from logos_writing.technique_reading import TECHNIQUE_TABLE
    from logos_writing.technique_reading import bank_feedback as technique_feedback

    threats = (
        list(ctx.read_json("axis", THREAT_TABLE).get("bank_feedback") or [])
        if ctx.exists("axis", THREAT_TABLE)
        else []
    )
    techniques = (
        technique_feedback(ctx.read_json("contracts", TECHNIQUE_TABLE).get("techniques") or [])
        if ctx.exists("contracts", TECHNIQUE_TABLE)
        else []
    )
    return {"threats": threats, "techniques": techniques}
