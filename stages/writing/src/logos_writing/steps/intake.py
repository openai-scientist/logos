"""S00 Run Output Intake: check what the experiment run handed over, in eight parts, and check
every reference of the case against the source that publishes it. What the paper cannot use is
named, never filled in."""

from __future__ import annotations

import ipaddress
import re
import socket
import time
from collections.abc import Callable
from typing import Any

import httpx
from logos_contract import Reference
from logos_engine import AskOption, RunContext, StepResult

from logos_writing.evidence import VERDICT_WORDS, build_evidence, source_conflicts
from logos_writing.in_english import IN_ENGLISH, foreign, put_in_english
from logos_writing.sources import (
    Fetch,
    Source,
    assign_keys,
    busy_lookups,
    doi_of,
    http_fetch,
    looked_up_again,
    once_each,
    resolve,
)
from logos_writing.steps.common import (
    EVIDENCE,
    INTAKE_CHECKS,
    INTAKE_ISSUES,
    SOURCES,
    ask,
    bank_frame_of,
    cards_of,
    case_of,
    hypotheses_of,
    literature_of,
    minutes_worked,
    package_of,
    stage_event,
    worded,
)
from logos_writing.studies import study_of
from logos_writing.verbalize import _day as day
from logos_writing.verbalize import _moment as moment
from logos_writing.verbalize import method_references, works_of

FetchFactory = Callable[[RunContext], Fetch]


def _refuse_inside_the_network(request: httpx.Request) -> None:
    """Runs before every request of a lookup, each redirect included: a host that is or resolves to
    an address that is not public is refused. A host that does not resolve is left to the request,
    which then fails as any unreachable service does. A host that cannot be encoded for the
    lookup (a label over 63 characters) is refused too."""
    host = request.url.host
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, request.url.port or 443)}
    except UnicodeError:
        raise httpx.ConnectError(
            f"refused a lookup with an invalid host: {host[:80]}", request=request
        ) from None
    except OSError:
        return
    for address in addresses:
        if not ipaddress.ip_address(address.split("%")[0]).is_global:
            raise httpx.ConnectError(
                f"refused a lookup inside the network: {host}", request=request
            )


def live_fetch(ctx: RunContext) -> Fetch:
    agent = "logos-writing/0.1" + (
        f" (mailto:{ctx.settings.contact_email})" if ctx.settings.contact_email else ""
    )
    client = httpx.Client(
        timeout=ctx.settings.lookup_timeout,
        headers={"User-Agent": agent},
        follow_redirects=True,
        event_hooks={"request": [_refuse_inside_the_network]},
    )
    return http_fetch(client)


def _check(part: str, check_id: str, text: str, ok: bool | None, evidence: str) -> dict[str, Any]:
    """``ok``: True passes, False warns, None marks something the record cannot tell."""
    status = "ok" if ok else ("warn" if ok is False else "unknown")
    return {
        "part": part,
        "check_id": check_id,
        "text": text,
        "status": status,
        "evidence": evidence,
    }


def paper_of(doi: str, found: list[Source]) -> Source | None:
    """The source already found that is the paper of ``doi``: under that DOI, or under the DOI
    its lookup replaced (a preprint or an archived copy looked up, its version of record found).
    A card and a reference of the case that name one paper are one source of the paper."""
    doi = doi.lower()
    if not doi:
        return None
    return next((s for s in found if doi in (s.doi.lower(), s.replaced_from.lower())), None)


def record_works(pkg) -> list[str]:
    """The works the record names for its data and its methods that carry a DOI, each once: a
    reference of the record may name two works, and each is looked up on its own."""
    named = [*(d.citation for d in pkg.provenance.data), *method_references(pkg)]
    works = [w for r in named if r for w in works_of(r) if doi_of(w)]
    return list(dict.fromkeys(works))


def card_citation(card) -> str:
    """What a literature card's paper is looked up by: its DOI, else its title with its link. A
    link alone names nothing to search for."""
    return card.doi or " ".join(x for x in (card.title, card.url) if x)


def split_of_seed(pkg) -> dict[tuple[str | None, Any], set[Any]]:
    """The splits the jobs of one seed ran on, within each study: two studies may use one seed on
    their own rows."""
    out: dict[tuple[str | None, Any], set[Any]] = {}
    for j in pkg.design.jobs:
        if j.seed in pkg.design.randomization.seeds:
            out.setdefault((study_of(j), j.seed), set()).add(j.split_id)
    return out


def package_checks(pkg, evidence, sources: list[Source]) -> list[dict[str, Any]]:
    spec = pkg.protocol.specification
    lock = pkg.protocol.lock
    runs = pkg.execution.runs
    gates = pkg.quality.gates
    included = [a for a in pkg.artifacts if a.included]
    checks = [
        _check(
            "package",
            "status",
            "The package is complete",
            pkg.status == "complete",
            f"{pkg.erp_id} v{pkg.version}, {pkg.status}",
        ),
        _check(
            "package",
            "refs",
            "Every id the package names resolves",
            True,
            "the package passed its own check",
        ),
        _check(
            "package",
            "files",
            "Every file outside the object is verified",
            all(a.checksum_verified for a in included),
            f"{sum(a.checksum_verified for a in included)} of {len(included)} by sha256",
        ),
        _check(
            "package",
            "gates",
            "Every quality gate passed",
            all(g.status in ("passed", "not_applicable", "waived") for g in gates),
            f"{sum(g.status == 'passed' for g in gates)} of {len(gates)} passed; assurance "
            f"{pkg.quality.assurance.achieved}, target {pkg.quality.assurance.target}",
        ),
        _check(
            "protocol",
            "lock",
            "The protocol was locked before the first run",
            bool(lock and lock.dated and lock.frozen_at <= pkg.execution.started_at),
            "; ".join(
                f"{s.name}: locked {moment(s.lock.frozen_at, s.started_at)}, first run "
                f"{moment(s.started_at, s.lock.frozen_at)}"
                if s.lock
                else f"{s.name}: never locked"
                for s in pkg.studies
            )
            if pkg.studies
            else "locked; the record holds no date of the lock"
            if lock and not lock.dated
            else f"locked {moment(lock.frozen_at, pkg.execution.started_at)}, first run "
            f"{moment(pkg.execution.started_at, lock.frozen_at)}"
            if lock
            else f"never locked; first run {day(pkg.execution.started_at)}",
        ),
        _check(
            "protocol",
            "deferred",
            "Every deferred hypothesis keeps its reason",
            True,
            ", ".join(h.hypothesis_id for h in spec.hypotheses if h.status == "deferred")
            or "none deferred",
        ),
        _check(
            "protocol",
            "prior",
            "What the team knew before the lock is stated",
            bool(spec.prior_knowledge),
            f"{len(spec.prior_knowledge)} items",
        ),
        _check(
            "environment",
            "data",
            "The data are named with licence and hash",
            all(d.license and d.sha256 for d in pkg.provenance.data),
            "; ".join(f"{d.data_id} ({d.license})" for d in pkg.provenance.data),
        ),
        _check(
            "environment",
            "pinned",
            "The software environment is pinned",
            all(e.lockfile for e in pkg.provenance.environments),
            "; ".join(
                f"{e.environment_id}: {e.packages} packages" for e in pkg.provenance.environments
            ),
        ),
        _check(
            "runs",
            "bounds",
            "No run value passes the ceiling the package states for its metric",
            not (conflicts := source_conflicts(pkg)),
            "; ".join(c["why"] for c in conflicts) or "every run value within the ceiling",
        ),
        _check(
            "runs",
            "complete",
            "Every planned job has a completed run",
            sum(r.status == "completed" for r in runs) == len(pkg.design.jobs),
            f"{sum(r.status == 'completed' for r in runs)} of {len(pkg.design.jobs)} jobs",
        ),
        _check(
            "runs",
            "same_split",
            "In each seed every treatment saw the same split",
            all(len(splits) == 1 for splits in split_of_seed(pkg).values()),
            f"{len(pkg.design.randomization.splits)} splits",
        ),
        _check(
            "results",
            "intervals",
            "Every confirmatory analysis has an estimate with an interval",
            all(
                any(
                    c.analysis_id == a.analysis_id and c.role == "primary" and c.ci_low is not None
                    for c in pkg.results.comparisons
                )
                for a in spec.analyses
                if a.analysis_class == "confirmatory"
            ),
            ", ".join(a.analysis_id for a in spec.analyses if a.analysis_class == "confirmatory"),
        ),
        _check(
            "results",
            "rule",
            "Each verdict follows a decision rule the package states",
            not evidence.assumed_rules,
            "; ".join(f"{j.hypothesis_id} {VERDICT_WORDS[j.verdict]}" for j in evidence.judgements),
        ),
        _check(
            "results",
            "exploratory",
            "Analyses outside the plan are exploratory",
            True,
            ", ".join(a.analysis_id for a in pkg.analyses() if a.analysis_class == "exploratory")
            or "none",
        ),
    ]
    for d in pkg.protocol.deviations:
        after_lock = bool(lock and d.declared_at >= lock.frozen_at)
        declared = moment(d.declared_at, lock.frozen_at) if lock else day(d.declared_at)
        if not d.check:
            rerun = "no rerun"
        elif d.check.verdicts_unchanged:
            rerun = "the rerun leaves every verdict unchanged"
        else:
            rerun = "the rerun changes a verdict"
        checks.append(
            _check(
                "deviations",
                f"declared-{d.deviation_id}",
                f"{d.deviation_id} is declared, with the planned version rerun as a check",
                after_lock and bool(d.check),
                f"declared {declared}; {rerun}",
            )
        )
    checks.append(
        _check(
            "figures",
            "data",
            "Every figure carries its data",
            all(f.rows for f in pkg.figures),
            f"{len(pkg.figures)} figures",
        )
    )
    quarantined = [s for s in sources if s.status == "quarantined"]
    unresolved = [s for s in sources if s.status == "unresolved"]
    checks.append(
        _check(
            "sources",
            "resolve",
            "Every reference resolves at its source",
            not quarantined and not unresolved,
            f"{sum(s.status == 'verified' for s in sources)} verified, {len(quarantined)} "
            f"quarantined, {len(unresolved)} not checked",
        )
    )
    checks.append(
        _check(
            "sources",
            "cite_only",
            "Sources without a text to quote are cite-only",
            True,
            f"{sum(s.status == 'verified' and not s.abstract for s in sources)} cite-only",
        )
    )
    return checks


#: The stage that made what each kind of issue is about: writing never fixes the record, it
#: says what is wrong and which stage must fix it.
STAGE_OF = {
    "deferred_hypothesis": "hypothesis",
    "unused_input": "experiment_design",
    "withheld_file": "execution",
    "missing_item": "execution",
    "source_data_conflict": "execution",
}


def owner_stage(kind: str) -> str | None:
    """The stage that must resolve an issue of this kind; a source the paper may not quote is
    the hypothesis stage's, whose cards and the case's references the sources come from."""
    if kind in STAGE_OF:
        return STAGE_OF[kind]
    if kind.startswith("source_"):
        return "hypothesis"
    return None


def issues(pkg, sources: list[Source]) -> list[dict[str, Any]]:
    """What the paper cannot use, and why, each with the stage that must resolve it."""
    return [
        {**i, "stage": stage} if (stage := owner_stage(i["kind"])) else i
        for i in _issues(pkg, sources)
    ]


def _issues(pkg, sources: list[Source]) -> list[dict[str, Any]]:
    spec = pkg.protocol.specification
    out = [
        {"kind": "deferred_hypothesis", "id": h.hypothesis_id, "why": h.reason or ""}
        for h in spec.hypotheses
        if h.status == "deferred"
    ]
    out += [
        {"kind": "unused_input", "id": g.group_id, "why": g.note or "not used by any treatment"}
        for g in spec.inputs
        if not g.used
    ]
    out += [
        {"kind": "withheld_file", "id": a.artifact_id, "why": a.withheld_reason or ""}
        for a in pkg.artifacts
        if not a.included
    ]
    out += [
        {"kind": "missing_item", "id": m.item, "why": f"needed by {m.required_by}: {m.action}"}
        for m in pkg.quality.validation.missing_items
    ]
    out += [
        {"kind": "source_" + s.status, "id": s.key, "why": s.reason or s.citation}
        for s in sources
        if s.status != "verified"
    ]
    out += source_conflicts(pkg)
    out += [
        {
            "kind": "cite_only",
            "id": s.key,
            "why": "no abstract or text to quote; cited for its title "
            "and the researcher's note only",
        }
        for s in sources
        if s.status == "verified" and not s.abstract
    ]
    return out


#: How many times the researcher is asked whether to look up again the sources a service that
#: did not answer left unchecked, before the paper goes on without them.
LOOKUP_ASKS = 3


def lookups_settled(
    ctx: RunContext,
    found: list[Source],
    refs: list[Reference],
    look: Callable[[Reference], Source],
    pause: Callable[[float], None],
) -> list[Source]:
    """The sources once the researcher has settled the lookups a service did not answer: a
    source not checked is never cited, so an outage would leave the paper without the studies it
    rests on. The researcher is asked whether to look them up again, up to ``LOOKUP_ASKS``
    times; the paper goes on without them only when they say so, or when every ask failed."""
    for _ in range(LOOKUP_ASKS):
        busy = busy_lookups(found)
        if not busy:
            break
        reasons = "; ".join(dict.fromkeys(found[i].reason for i in busy))
        n, total = len(busy), len(found)
        answer = ctx.ask(
            f"{n} of the {total} sources could not be checked because a lookup service did "
            f"not answer ({reasons}). A source not checked is never cited, so the paper would "
            f"go on without {'it' if n == 1 else 'them'}. Look {'it' if n == 1 else 'them'} up "
            "again?",
            [
                AskOption(id="again", label="Look them up again, after a pause"),
                AskOption(id="without", label="Write the paper without them"),
            ],
            "again",
            "The service did not answer, so the work is not unknown: a lookup later may check it.",
            counted=False,
            held=[str(n), str(total), *re.findall(r"\d+", reasons)],
        )
        if answer.option_id != "again":
            break
        found = looked_up_again(found, refs, look, pause)
    return found


def run(
    ctx: RunContext,
    fetch_factory: FetchFactory = live_fetch,
    pause: Callable[[float], None] = time.sleep,
) -> StepResult:
    minutes_worked(ctx)  # the stage's clock starts with its first step
    case = case_of(ctx)  # a run without a settled case ends here, before any work
    pkg = package_of(ctx)
    hypotheses, literature = hypotheses_of(ctx), literature_of(ctx)
    texts = foreign(
        case.model_dump(mode="json"),
        pkg.model_dump(mode="json"),
        hypotheses.model_dump(mode="json") if hypotheses else None,
        # The gaps are the study's words; a card holds those of the work it was read from.
        [g.model_dump(mode="json") for g in literature.gaps] if literature else None,
    )
    english = put_in_english(ask, ctx, texts)
    case, pkg = worded(case, english), worded(pkg, english)
    evidence = build_evidence(pkg)
    for analysis_id in evidence.assumed_rules:
        ctx.assume(
            f"Which decision rule judges {analysis_id}?",
            ["the interval clears 0 on the side the metric prefers"],
            "the interval clears 0 on the side the metric prefers",
            "the package states no decision rule for this confirmatory analysis",
        )
    fetch = fetch_factory(ctx)
    found: list[Source] = []
    asked: list[Reference] = []
    for ref in case.references:
        ctx.checkpoint()
        found.append(resolve(ref, fetch, ctx.settings.contact_email))
        asked.append(ref)
    # A work the record itself names for its data or its methods, by a DOI, is looked up like a
    # reference of the case: the record is where the paper learns of it, and the paper cites it
    # where it uses the method.
    for work in record_works(pkg):
        ctx.checkpoint()
        if paper_of(doi_of(work) or "", found) is not None:
            continue
        ref = Reference(
            citation=work,
            note="A work the experiment record names for its data or its methods.",
        )
        found.append(resolve(ref, fetch, ctx.settings.contact_email))
        asked.append(ref)
    # The paper of each literature card is looked up like any reference: the card's summary is
    # not the source, so only what the source itself states can be cited.
    for card in cards_of(ctx):
        ctx.checkpoint()
        same = paper_of(card.doi or "", found)
        if same is None:
            ref = Reference(
                citation=card_citation(card),
                note=f"Literature card {card.card_id} of the hypothesis stage: {card.title}",
            )
            source = resolve(ref, fetch, ctx.settings.contact_email)
            same = paper_of(source.doi, found) if source.status == "verified" else None
            if same is None:
                found.append(source.model_copy(update={"card_id": card.card_id}))
                asked.append(ref)
                continue
        found[found.index(same)] = same.model_copy(update={"card_id": card.card_id})
    ctx.checkpoint()

    def look(ref: Reference) -> Source:
        return resolve(ref, fetch, ctx.settings.contact_email)

    found = looked_up_again(found, asked, look, pause)
    found = lookups_settled(ctx, found, asked, look, pause)
    found = assign_keys(once_each(found))
    checks = package_checks(pkg, evidence, found)
    cannot = issues(pkg, found)
    gaps = [
        f"reference not checked: {s.citation} ({s.reason})"
        for s in found
        if s.status == "unresolved"
    ]
    if not case.references:
        gaps.append("the case lists no references, so the paper cites none")
    bank = bank_frame_of(ctx)
    if bank is not None and cards_of(ctx) and not bank.collections.get("metrics"):
        # Without the bank's metric entries code cannot tell whether a prior study's result is on
        # this study's measure, so none is compared; a frame confirmed again takes them.
        gaps.append(
            "the writing frame was taken before the bank's metric entries were, so no prior "
            "study's result is compared with this study's: confirm the frame again to compare them"
        )
    if pkg.status == "partial":
        gaps.append(
            "the experiment result package is partial: "
            + ("; ".join(m.item for m in pkg.quality.validation.missing_items) or "unstated")
        )
    stage_event(
        ctx,
        "package_read",
        {
            "erp_id": pkg.erp_id,
            "version": pkg.version,
            "status": pkg.status,
            "checks": len(checks),
            "warnings": sum(c["status"] != "ok" for c in checks),
            "sources": len(found),
            "verified": sum(s.status == "verified" for s in found),
        },
        summary=f"Read {pkg.erp_id} v{pkg.version}: {len(checks)} checks, "
        f"{sum(s.status == 'verified' for s in found)} of {len(found)} sources verified",
    )
    return StepResult(
        outputs={
            INTAKE_CHECKS: {"erp_id": pkg.erp_id, "version": pkg.version, "checks": checks},
            INTAKE_ISSUES: {"issues": cannot},
            IN_ENGLISH: {"texts": english},
            SOURCES: {"sources": [s.model_dump(mode="json") for s in found]},
            EVIDENCE: {
                "verdicts": [j.as_json() for j in evidence.judgements],
                "obligations": [o.as_json() for o in evidence.obligations],
                "ledger": [e.as_json() for e in evidence.ledger.values()],
            },
        },
        gaps=gaps,
    )
