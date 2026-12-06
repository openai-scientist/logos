"""The artifacts the stage publishes, built from the workspace.

The bundle is the primary artifact. It is built even when contract items are open: a run that
ended before the unseal publishes the plan's pins, the dry runs, the receipts and the deviations,
and the run's gaps say what is missing. Every number in a published file is a number of the
workspace."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_analysis.finding import build_findings, live_step
from logos_contract.artifacts.evidence import claim_key
from logos_contract.artifacts.experiment_result import Interpretation
from logos_contract.handoff import (
    ConfirmationTier,
    DatasetSnapshot,
    EvidenceBundle,
    LaneCandidate,
    NextStepKind,
    content_hash,
)
from logos_contract.handoff_decisions import CLAIM, NEXT_STEP, Decision, in_force
from logos_contract.handoff_finding import FindingReview, ResearchFinding
from logos_contract.tree import ResearchTree
from logos_engine import research_ledger
from logos_engine.decisions import DecisionRefused, of_workspace, record_downgrading
from logos_engine.harness import Workspace
from logos_engine.harness.spec import REVIEW

from logos_execution import figure_sets, names, programs, search, shape, table_one, tree
from logos_execution.data import tables
from logos_execution.data.screen import KIND as SCREEN_KIND
from logos_execution.redesign import KIND as REDESIGN_KIND
from logos_execution.report.assessment import unposted_rows, with_layers
from logos_execution.report.bundle import build_bundle as assemble_bundle
from logos_execution.report.claims import with_declared_prior
from logos_execution.report.figures import figure_data
from logos_execution.report.finding_md import finding_markdown
from logos_execution.report.grade import grade
from logos_execution.report.package import replication_package, replicator_report
from logos_execution.report.records import Unconfirmed, evidence_records
from logos_execution.report.references import reference_entries
from logos_execution.report.render import results_md
from logos_execution.report.specifications import specification_entries
from logos_execution.workspace import (
    base_seed,
    limits_of,
    listing,
    lock_of,
    mapping,
    plan_of,
    snapshot_of,
)

BUNDLE_ID = "evidence-bundle"
_FRESH = (ConfirmationTier.reserve.value, ConfirmationTier.replicated.value)
#: The offsets from the base seed of the steps that are not a program or an exploration procedure.
RESERVE_OFFSET, VALIDATION_OFFSET, POST_HOC_OFFSET, REDESIGN_OFFSET = 2000, 3000, 4000, 5000


def seeds_of(ws: Workspace) -> dict[str, Any]:
    """Every seed the run used, for the replication package."""
    base = base_seed(lock_of(ws))
    return {
        "base": base,
        "programs": {
            s.entry_id: base + s.index for s in programs.slots(plan_of(ws), sensitivity=True)
        },
        "exploration": {
            str(e.get("index", i)): e["arguments"]["seed"]
            for i, e in enumerate(listing(ws, "ledger"))
        },
        "candidate_reserve": base + RESERVE_OFFSET,
        "validation": base + VALIDATION_OFFSET,
        "post_hoc": {e["experiment_id"]: e["seed"] for e in listing(ws, "post_hoc") if "seed" in e},
        "redesign": {
            e["experiment_id"]: e["confirmation"]["seed"] for e in listing(ws, "redesigns")
        },
    }


def package_of(ws: Workspace) -> dict[str, Any]:
    """The replication package: what a third party needs to rerun the confirmatory analysis."""
    lock = lock_of(ws)
    files = {source: found["sha256"] for source, found in mapping(ws, "files").items()}
    entries = [
        {"entry_id": entry_id, "result_sha256": receipt["result_sha256"]}
        for entry_id, receipt in programs.receipts(ws).items()
    ]
    package = replication_package(
        plan_of(ws), lock, snapshot_of(ws), files, lock.split_digest, entries, seeds_of(ws)
    )
    tried = search.multiverse(ws)
    if tried:
        # the approaches the search ran, each from a run result, with the code of each so a third
        # party can run it; the committed one's confirm run is computed once
        code = {n["node_id"]: n["code"] for n in search.nodes_of(ws)}
        package["search"] = [
            {
                **row,
                "code": code[row["node_id"]],
                **({"second_code": s} if (s := search.second_code(ws, row["node_id"])) else {}),
            }
            for row in tried
        ]
    return package


def all_results(ws: Workspace) -> dict[str, dict[str, Any]]:
    """The unsealed results and the results of the external validations. A main program amended
    before the unseal is held by its amended result, under its own id."""
    return _results(ws, locked=False)


def locked_results(ws: Workspace) -> dict[str, dict[str, Any]]:
    """``all_results`` with the result of the locked plan for an amended main program, which the
    judging reports as a sensitivity analysis."""
    return _results(ws, locked=True)


def _results(ws: Workspace, *, locked: bool) -> dict[str, dict[str, Any]]:
    found = dict(mapping(ws, "results"))
    for entry_id in [k for k in found if k.endswith(programs.AMENDED)]:
        amended = found.pop(entry_id)
        # an amended result with no estimate never stands in for the locked one
        if not locked and amended.get("estimate") is not None:
            found[amended["experiment_id"]] = amended
    for entry in mapping(ws, "replication").values():
        if entry.get("result"):
            found[entry["result"]["experiment_id"]] = entry["result"]
    return found


def failed_doubts(ws: Workspace, results: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """A result for each data-doubt fork of the plan that has none in ``results``: a gap with the
    reason the workspace holds (the error of its entry, why it was not derived, or that it was not
    posted), so a fork that failed does not vanish from the bundle and the results. It blocks
    nothing."""
    envelope, skipped = mapping(ws, "envelope"), mapping(ws, "skipped").get("envelope")
    found: dict[str, dict[str, Any]] = {}
    for slot in programs.slots(plan_of(ws), sensitivity=True):
        if slot.kind != programs.DATA_DOUBT or slot.entry_id in results:
            continue
        entry = envelope.get(slot.entry_id) or {}
        reason = entry.get("error") or entry.get("not_derived") or skipped or "it was not posted"
        found[slot.entry_id] = programs.failed_twice(slot, str(reason))
    return found


def candidate_result(card: dict[str, Any]) -> dict[str, Any]:
    """The program-result shape of a candidate's confirming test, for its record."""
    test = (card.get("confirmation") or {}).get("test") or {}
    estimate = None
    if test.get("computed"):
        redesigned = card.get("kind") == REDESIGN_KIND
        estimate = {
            "metric": (
                test["metric"]
                if redesigned
                else "association_coefficient"
                if card.get("kind") == SCREEN_KIND
                else "interaction_coefficient"
            ),
            "value": test["estimate"],
            "ci_low": test.get("ci_low"),
            "ci_high": test.get("ci_high"),
            "p_value": test["p_one_sided"],
            "n_used": test["n"],
        }
    return {
        "experiment_id": card["id"],
        "hypothesis_id": card["hypothesis_id"],
        "kind": "candidate",
        "estimate": estimate,
        "not_computed": None if estimate else (test.get("reason") or "not tested"),
        "fallback": None,
        "diagnostics": [],
        "permutation_p": None,
        "outcome_sd": None,
        "n_used": test.get("n") or 0,
    }


def _lane(ws: Workspace, card: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The claim key and the details of a candidate card."""
    plan, most = plan_of(ws), limits_of(ws).explore_max_candidates
    hypothesis = next(h for h in plan.hypotheses if h["id"] == card["hypothesis_id"])
    program = hypothesis["program"]
    direction = ">0" if card["direction"] == "positive" else "<0"
    adjustment = "bonferroni over explore_max_candidates = " + str(most)
    if card.get("kind") == REDESIGN_KIND:
        key = claim_key(program["exposure"], program["outcome"], card["rule_direction"])
        family = card["confirmation"]["test"]["family"]
        adjustment = f"bonferroni over the {family} tests the reserve rows may see"
    elif card.get("kind") == SCREEN_KIND:
        key = claim_key([card["exposure"]], [card["outcome"]], direction)
    else:
        key = claim_key(
            [f"{e}*{card['modifier']}" for e in program["exposure"]], program["outcome"], direction
        )
    details = {
        "experiment_id": card["id"],
        "hypothesis_id": card["hypothesis_id"],
        "result": candidate_result(card),
        "p_adjusted": ((card.get("confirmation") or {}).get("test") or {}).get("p_adjusted"),
        "card": card,
        "adjustment": adjustment,
    }
    return key, details


def _grade_of(card: dict[str, Any], estimate: Any) -> dict[str, Any]:
    name = (
        "not_computed"
        if estimate is None
        else ("supported" if card.get("tier") in _FRESH else "inconclusive")
    )
    # a candidate's test is one computation; no second path checks it
    return grade(name, "computed once", [], True, True)


def cards_of(ws: Workspace) -> list[dict[str, Any]]:
    """Every card tested on the held-back rows: the candidate cards, then the redesigns."""
    return [*mapping(ws, "candidates").get("cards", []), *listing(ws, "redesigns")]


def candidates_of(ws: Workspace) -> tuple[list[LaneCandidate], dict[str, dict[str, Any]]]:
    """The candidates that have a tier, and their grades by candidate id."""
    found: list[LaneCandidate] = []
    grades: dict[str, dict[str, Any]] = {}
    for card in cards_of(ws):
        if card.get("tier") is None:
            continue
        key, details = _lane(ws, card)
        found.append(
            LaneCandidate(
                claim_key=key,
                confirmation_tier=ConfirmationTier(card["tier"]),
                details=details,
            )
        )
        grades[card["id"]] = _grade_of(card, details["result"]["estimate"])
    return found, grades


def unconfirmed_of(ws: Workspace) -> tuple[list[Unconfirmed], dict[str, dict[str, Any]]]:
    """The candidates tested on the reserve rows that earned no tier, and their grades by id. The
    records need them: a failed test is evidence too, and a product that leaves it out is
    inflated."""
    found: list[Unconfirmed] = []
    grades: dict[str, dict[str, Any]] = {}
    for card in cards_of(ws):
        confirmation = card.get("confirmation") or {}
        if card.get("tier") is not None or confirmation.get("part") != names.RESERVE:
            continue
        key, details = _lane(ws, card)
        found.append(Unconfirmed(claim_key=key, details=details))
        grades[card["id"]] = _grade_of(card, details["result"]["estimate"])
    return found, grades


def layered_verdicts(ws: Workspace) -> list[dict[str, Any]]:
    """The verdicts with the run status of each program and the assessment of each claim, as the
    workspace holds them now (see ``report.assessment.with_layers``)."""
    plan, verdicts = plan_of(ws), listing(ws, "verdicts")
    deviations, blind_end = listing(ws, "deviations"), ws.get("blind_end") or []
    layered = with_layers(
        with_declared_prior(plan, of_workspace(ws, plan.decisions)),
        verdicts,
        all_results(ws),
        deviations,
        blind_end,
        mapping(ws, "evalues"),
    )
    return [*layered, *unposted_rows(plan, verdicts, deviations, blind_end, _unposted_reasons(ws))]


def _unposted_reasons(ws: Workspace) -> dict[str, str]:
    """Why a program of the plan has no result: the error of its envelope entry, why it was not
    derived, or that it was not posted."""
    envelope, skipped = mapping(ws, "envelope"), mapping(ws, "skipped").get("envelope")
    replication = mapping(ws, "replication")
    found: dict[str, str] = {}
    for slot in programs.slots(plan_of(ws)):
        entry = envelope.get(slot.entry_id) or {}
        found[slot.entry_id] = str(
            entry.get("error") or entry.get("not_derived") or skipped or "it was not posted"
        )
    for hid, entry in replication.items():
        if entry.get("reason"):
            found[f"{hid}-validation"] = str(entry["reason"])
    return found


def build_bundle(ws: Workspace) -> EvidenceBundle:
    plan, snapshot, lock = plan_of(ws), snapshot_of(ws), lock_of(ws)
    posted, dry_runs = all_results(ws), mapping(ws, "dry_runs")
    results = {**posted, **failed_doubts(ws, posted)}
    found, _ = candidates_of(ws)
    package = package_of(ws)
    post_hoc = [*listing(ws, "rival_tests"), *listing(ws, "post_hoc")]
    verdicts = layered_verdicts(ws)
    bundle = assemble_bundle(
        bundle_id=BUNDLE_ID,
        version=ws.ctx.request.round,
        plan=plan,
        snapshot=snapshot,
        lock=lock,
        verdicts=verdicts,
        results=results,
        grades=mapping(ws, "grades"),
        evalues=mapping(ws, "evalues"),
        dry_runs=dry_runs,
        figures=[
            *figure_data(plan, results, dry_runs, snapshot.split.get("parts")),
            *table_one.figure_entries(ws),
            *figure_sets.figure_entries(ws),
            *shape.figure_entries(ws),
            *specification_entries(plan, results),
            *reference_entries(plan, results, verdicts),
        ],
        package=package,
        replicator=ws.get("replicator") or {**replicator_report(package, {}), "ran": False},
        envelope_log=listing(ws, "envelope_log"),
        deviation_log=listing(ws, "deviations"),
        tried_ledger=listing(ws, "ledger"),
        candidates=found,
        post_hoc=post_hoc,
        claim_acceptances=listing(ws, "claim_acceptances"),
        claim_rejections=listing(ws, "claim_rejections"),
    )
    if (written := ws.get("interpretation")) is not None:
        # the reading the result package carries, checked against the same shape
        reading = Interpretation.model_validate(written).model_dump(mode="json")
        bundle = bundle.model_copy(update={"interpretation": reading})
    if (explored := tree.explored_tree(ws)) is not None:
        # the search of the explore round that chose what this round confirms: the result package
        # and the pages state it beside the confirmation
        bundle = bundle.model_copy(update={"research_tree": ResearchTree.model_validate(explored)})
    if ws.get("blind_end"):
        return bundle.model_copy(
            update={
                "ended_blind": True,
                "next_step": NextStepKind.revise_plan,
                "ledger": research_ledger.entries(ws),
            }
        )
    # the plan's records, with the challenges of this stage's review and their answers once the
    # review attached them (``decisions.attach_review``)
    records = bundle_records(ws, of_workspace(ws, plan.decisions), bundle)
    case = (ws.ctx.params or {}).get("case") or {}
    findings = build_findings(
        with_declared_prior(plan, records).model_dump(mode="json"),
        bundle.model_dump(mode="json"),
        snapshot=snapshot.model_dump(mode="json"),
        lock=lock.model_dump(mode="json"),
        reviews=review_notes(ws.get(REVIEW), plan.open_gaps),
        records=records,
        question=(case.get("problem") or {}).get("text") or None,
        question_by=(case.get("problem") or {}).get("source"),
    )
    verdicts, step = settled_steps(bundle.verdicts, findings, plan.hypotheses)
    records = step_records(ws, records, findings)
    return bundle.model_copy(
        update={
            "decisions": records,
            "findings": findings,
            "verdicts": verdicts,
            "next_step": step,
            "ledger": research_ledger.entries(
                ws,
                case=research_ledger.finding_entries(findings, mapping(ws, "envelope")),
            ),
        }
    )


def settled_steps(
    verdicts: Sequence[Mapping[str, Any]],
    findings: Sequence[ResearchFinding],
    hypotheses: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], NextStepKind | None]:
    """The verdicts with the next step of each main verdict read from its finding (``settles``,
    derived from the finding's dimensions) and every other verdict's mapped to a step an action
    follows (``live_step``), and the bundle's step: the primary hypothesis's. One story: the
    verdict, the bundle and the finding name the same step."""
    by_id = {f.hypothesis_id: f for f in findings}
    mains = {h["program"]["experiment_id"]: h["id"] for h in hypotheses}
    found = []
    for verdict in verdicts:
        entry = {k: v for k, v in verdict.items() if k not in ("next_step", "next_step_note")}
        finding = by_id.get(mains.get(verdict["experiment_id"], ""))
        if finding is not None:
            step = finding.next_step
            note = finding.settles.why if finding.settles else ""
        else:
            step, note = live_step(verdict.get("next_step")), ""
        if step:
            entry["next_step"] = step
        if note:
            entry["next_step_note"] = note
        found.append(entry)
    primary = next(
        (
            v
            for v in found
            if v["experiment_id"] in mains and v.get("gate") == "primary" and v.get("next_step")
        ),
        None,
    )
    return found, NextStepKind(primary["next_step"]) if primary else None


def step_records(
    ws: Workspace, records: list[Decision], findings: Sequence[ResearchFinding]
) -> list[Decision]:
    """``records`` with code's ``NEXT_STEP`` record of each finding that has a step to settle."""
    for finding in findings:
        if finding.settles is not None and finding.next_step:
            records = _write(
                ws,
                records,
                kind=NEXT_STEP,
                subject=finding.hypothesis_id,
                value=finding.next_step,
                reason=f"{finding.settles.subject}: {finding.settles.why}",
                by="code",
                derived=True,
            )
    return records


def bundle_records(
    ws: Workspace, upstream: Sequence[Decision], bundle: EvidenceBundle
) -> list[Decision]:
    """The plan's records, then the stage's own: the claim code read from the locked rule for
    each main hypothesis, then the researcher's acceptance of a claim. A write the record in
    force refuses leaves that record as it is, and the stage review lists why. The next step is
    the finding's (``step_records``)."""
    records = list(upstream)
    writes = []
    for verdict in bundle.verdicts:
        assessment = verdict.get("assessment") or {}
        if not assessment.get("value"):  # only a main program's verdict carries a claim
            continue
        hid = verdict["hypothesis_id"]
        rule = f"the locked rule {assessment.get('rule_id')}: {assessment.get('reason')}"
        writes.append(dict(kind=CLAIM, subject=hid, value=assessment["value"], reason=rule))
    for kind in writes:
        records = _write(ws, records, by="code", derived=True, **kind)
    for accepted in bundle.claim_acceptances:
        if not accepted.accepted:
            continue
        claim = in_force(records, CLAIM, accepted.hypothesis_id)
        records = _write(
            ws,
            records,
            kind=CLAIM,
            subject=accepted.hypothesis_id,
            value=claim.value if claim else None,
            by="researcher" if accepted.by == "user" else "agent",
            reason=accepted.teach_back,
            # their sentence, stored when they accepted, is the answer the record rests on
            **(
                {
                    "answer_ref": f"quote:teach_back:{accepted.hypothesis_id}",
                    "said": accepted.teach_back,
                }
                if accepted.by == "user"
                else {}
            ),
        )
    return records


def _write(ws: Workspace, records: list[Decision], **fields: Any) -> list[Decision]:
    """``records`` with one record. A researcher's no answer of theirs allows is written as the
    agent's with the refusal in its reason; a write the record in force refuses is listed by the
    stage review."""
    try:
        return record_downgrading(records, stage=names.ENGINE_KEY, **fields)[0]
    except DecisionRefused as why:
        ws.note_decided(f"Not recorded: {fields['kind']} of {fields['subject']}: {why}")
        return records


#: What was done about a finding of the stage's review, by how its second reader judged it.
_DONE = {
    "rejected": "code could not confirm it against the bundle, so nothing was changed",
    "open": "kept open as a known risk of the result",
}


def review_notes(review: Any, open_gaps: Sequence[Mapping[str, Any]]) -> list[FindingReview]:
    """What the reviewers raised and what was done about each: the design review's findings the
    plan left open at the lock, then this stage's own review."""
    notes = [
        FindingReview(
            stage="experiment_design",
            finding_id=str(g.get("field") or f"D{i + 1}"),
            severity="major",
            issue=str(g.get("text") or ""),
            outcome="open",
            action="left open at the lock; the plan carries it",
        )
        for i, g in enumerate(open_gaps)
        if g.get("kind") == "review_finding_open"
    ]
    review = review if isinstance(review, Mapping) else {}
    risks = {(r.get("anchor"), r.get("evidence")) for r in review.get("known_risks") or []}
    for i, raw in enumerate(review.get("findings") or []):
        key = (raw.get("anchor"), raw.get("evidence"))
        if raw.get("verification") == "confirmed" and key not in risks:
            continue  # a challenge on the record it names: the finding lists it with its answer
        outcome = "open" if key in risks else "rejected"
        notes.append(
            FindingReview(
                stage=names.ENGINE_KEY,
                finding_id=f"E{i + 1}",
                severity=str(raw.get("severity") or ""),
                issue=str(raw.get("failure_scenario") or raw.get("evidence") or ""),
                outcome=outcome,  # type: ignore[arg-type]
                action=_DONE.get(outcome, "no action is recorded"),
            )
        )
    return notes


def validation_digests(ws: Workspace) -> dict[str, str]:
    """The sha256 of the validation source of each hypothesis that names one."""
    digests = {s.get("id"): s.get("sha256") for s in snapshot_of(ws).sources}
    return {
        hid: digests[entry["source_id"]]
        for hid, entry in (plan_of(ws).external_validation or {}).items()
        if digests.get(entry["source_id"])
    }


def primary_digest(snapshot: DatasetSnapshot) -> str | None:
    """The sha256 of the primary file of the snapshot; None when it names no primary source."""
    try:
        return tables.primary_source(snapshot).get("sha256") or None
    except ValueError:
        return None


def build_records(ws: Workspace) -> dict[str, Any]:
    """``records.json``: the wire records the Platform and the PI read."""
    plan, snapshot, lock = plan_of(ws), snapshot_of(ws), lock_of(ws)
    found, candidate_grades = candidates_of(ws)
    failed, failed_grades = unconfirmed_of(ws)
    built = evidence_records(
        ws.ctx.run_id,
        plan,
        layered_verdicts(ws),
        all_results(ws),
        {**mapping(ws, "grades"), **candidate_grades, **failed_grades},
        lock,
        found,
        content_hash(snapshot),
        validation_digests(ws),
        limits_of(ws).explore_max_candidates + limits_of(ws).redesigns_on_reserve,
        primary_digest(snapshot),
        failed,
    )
    rounded = built.model_copy(
        update={
            "records": [r.model_copy(update={"round": ws.ctx.request.round}) for r in built.records]
        }
    )
    return with_choice(rounded.model_dump(mode="json", by_alias=True), ws)


def with_choice(wire: dict[str, Any], ws: Workspace) -> dict[str, Any]:
    """``records.json`` with the findings the researcher chose to confirm (``chosen_findings``, at
    the top level: the Platform's send-back reads them there) and the stage's request to go back
    to the design stage with them. A choice that was made and holds none is written as an empty
    list, so the Platform reads it as the selection cleared; with no choice made the wire stays as
    it is."""
    choice = mapping(ws, "finding_choice")
    chosen = list(choice.get("chosen") or [])
    if "chosen" in choice and not chosen:
        wire["chosen_findings"] = []
    if chosen:
        wire["next_step"] = {
            "suggestion": "refine",
            "action": "send_back",
            "target_stage_key": "experiment_design",
            "rule": "agent_proposed_findings"
            if choice.get("by") == "agent"
            else "researcher_chose_findings",
            "record_ids": [],
        }
        wire["chosen_findings"] = chosen
    return wire


def build_results_md(ws: Workspace) -> str:
    return results_md(
        build_bundle(ws), plan_of(ws), snapshot_of(ws).split, lock_of(ws), ws.ctx.language
    )


def build_finding_md(ws: Workspace) -> str | None:
    """The finding of each hypothesis as one page a researcher reads (``report.finding_md``)."""
    return finding_markdown(build_bundle(ws).model_dump(mode="json"), ws.ctx.language, plan_of(ws))
