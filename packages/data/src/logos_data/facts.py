"""The facts a data Workspace hands on about its data, read from its own record.

They travel in its handoff package (``data.handoff``), so a Workspace downstream reads the
package, never the data Workspace's record. When a column was measured and the size that matters
are the study's, not this Workspace's: every Workspace reads them in ``logos_data.statements``.
Facts only, as the data stage recorded them: what they mean for a question is the next stage's to
judge. Every value is plain JSON, so the package can be frozen with a published version and read
back.
"""

from __future__ import annotations

from typing import Any

from logos_data.objects import (
    CleanVersion,
    Column,
    DatasetVersion,
    Feature,
    Finding,
    Look,
    Pattern,
    RaisedQuestion,
    Run,
)
from logos_data.reads import AGENT, confirmed_roles, context_of, roles_of, sealing
from logos_data.reads import current as latest
from logos_data.record import StudyRecord
from logos_data.statements import before_outcome, known_of, timing

#: The version of this section of the package: a reader refuses a version it does not know.
#: 2: one shape for the candidates (``source``), and the seal says whether it came late. Keys
#: added since (``patterns`` with their registry ``status``, ``analyses``, a finding's
#: ``statistics``, the context's ``history`` and ``unknowns``) are read when present.
FACTS_VERSION = 2
#: The statuses of the registry of candidates that set a pattern aside: its question is not
#: handed on, though the pattern and its run stay in ``patterns``.
SET_ASIDE = frozenset({"not_relevant", "duplicate", "rejected"})


def _measured_before(finding: Any, cleans: list[Any]) -> dict[str, Any]:
    """``measured_before``: the steps that changed the finding's columns after it was measured. The
    checks read the table as uploaded, and a live package gave a mean price of 11,711 where the
    rows it handed on had 3,943."""
    if not cleans or cleans[-1].id in finding.based_on:
        return {}
    steps = [{"kind": s.get("kind"), "columns": s.get("columns")} for s in cleans[-1].recipe
             if s.get("kind") == "drop_duplicates"  # fewer rows: every column's numbers move
             or set(s.get("columns") or []) & set(finding.columns)]  # fmt: skip
    return {"measured_before": steps} if steps else {}


def amounts(columns: list[Any], recipe: list[dict[str, Any]]) -> list[str]:
    """The columns that hold an amount once cleaned: numbers, of more than two values (a 0 and a 1
    are two groups). A cast, or codes given their names, settles what the raw column was."""
    held = {c.name: c.storage_type.lower().startswith(("int", "uint", "float")) for c in columns}
    for step in recipe:
        told = step.get("params") or {}
        number: bool | None = None
        if step.get("kind") == "cast":
            number = told.get("to") != "text"
        elif step.get("kind") == "map_values":
            named = any(isinstance(v, str) for v in (told.get("mapping") or {}).values())
            number = False if named else None
        if number is not None:
            held |= {c: number for c in step.get("columns") or [] if c in held}
    two = {c.name for c in columns if c.distinct is not None and c.distinct <= 2}
    return sorted(c for c, number in held.items() if number and c not in two)


def facts(record: StudyRecord) -> dict[str, Any]:
    """The data stage's facts at the latest data version of ``record``: its columns and their
    roles (those a person confirmed apart), the context it settled, every look of its ledger,
    the open questions its patterns and its charts of the outcome raised, its current patterns,
    the analyses it ran on that version with what they computed (``analyses``: the output of
    each Run shown, never rows), which columns were known before the outcome, the distinct values
    it counted, its seal, and its current findings (none rejected) with their statistics."""
    versions = list(record.items(DatasetVersion))
    version = versions[-1].id if versions else None
    cleans = [c for c in record.items(CleanVersion) if c.dataset_version == version]  # type: ignore[attr-defined]
    columns = [c for c in record.items(Column) if version is not None and version in c.based_on]
    context = context_of(record)
    # the seal the package hands on, and whether the outcome was looked at before it
    sealed = sealing(list(record.items()))
    seal = sealed.seal
    # a finding of an earlier version of the table (read again since) is not one of this one
    earlier = {v.id for v in versions[:-1]}
    current = [
        f
        for f in latest(list(record.items(Finding)))
        if f.source != "rejected" and not earlier & set(f.based_on)  # type: ignore[attr-defined]
    ]
    # a check skipped once (no outcome named yet) and run later has the later run's findings
    ran = [f.check for f in current]  # type: ignore[attr-defined]
    current = [
        f
        for i, f in enumerate(current)
        if f.kind != "skipped" or f.check not in ran[i + 1 :]  # type: ignore[attr-defined]
    ]
    patterns = latest(list(record.items(Pattern)))
    analyses = [
        r
        for r in record.items(Run)
        if version in r.based_on and r.output_status == "shown" and r.output  # type: ignore[attr-defined]
    ]
    return {
        "facts_version": FACTS_VERSION,
        "version": version,
        "columns": sorted({c.name for c in columns}),  # type: ignore[attr-defined]
        # the steps applied to the rows handed on: what a code became, before anyone looks for it
        "cleaning": [
            {k: step.get(k) for k in ("kind", "columns", "params")}
            for step in (cleans[-1].recipe if cleans else [])  # type: ignore[attr-defined]
        ],
        "amounts": amounts(columns, cleans[-1].recipe if cleans else []),  # type: ignore[attr-defined]
        "roles": roles_of(record, version) if version else {},
        "confirmed": confirmed_roles(record, version) if version else {},
        "context": None
        if context is None
        else {
            "domain": context.domain,
            "certainty": context.certainty,
            "by_person": not context.by.startswith(AGENT),
            "domain_source": context.domain_source,
            "datasheet": dict(context.datasheet),
            "unknowns": list(context.unknowns),
            "history": context.history,
            "prior_processing": list(context.prior_processing),
            "understanding": list(context.understanding),
        },
        "looks": [look.model_dump(mode="json") for look in record.items(Look)],
        # one shape for both: ``source`` is the pattern or the look that raised the question
        "candidates": [
            *(
                {
                    "text": p.question,
                    "source": p.id,
                    "columns": list(p.columns),
                    "looks": p.looks,
                    "description": p.description,
                    "rows": p.size,
                    "claim": p.claim,
                    # what is left of it once another explanation was tried
                    "challenge": p.challenge,
                    "stands": p.stands,
                    "reads_outcome": p.reads_outcome,
                    "correction": p.correction,
                }  # type: ignore[attr-defined]
                for p in patterns
                # a pattern the registry set aside raises no question downstream
                if p.question and p.status not in SET_ASIDE  # type: ignore[attr-defined]
            ),
            *(
                {"text": q.text, "source": q.look, "columns": list(q.columns), "looks": 1}  # type: ignore[attr-defined]
                for q in {q.text: q for q in record.items(RaisedQuestion)}.values()  # type: ignore[attr-defined]
            ),
        ],
        "patterns": [
            p.model_dump(
                mode="json",
                include={
                    "id",
                    "description",
                    "run",
                    "columns",
                    "size",
                    "question",
                    "reads_outcome",
                    "after_outcome",
                    "runs",
                    "looks",
                    "claim",
                    "correction",
                    "status",
                    "status_reason",
                    "status_evidence",
                    "duplicate_of",
                },
            )  # fmt: skip
            for p in patterns
        ],
        "analyses": [
            {
                "id": r.id,
                "command": r.command,  # type: ignore[attr-defined]
                "reads_outcome": r.reads_outcome,  # type: ignore[attr-defined]
                "output": r.output,  # type: ignore[attr-defined]
            }
            for r in analyses
        ],
        # as it stood at this publication; what stands now is ``statements.known``
        "known_before": {
            c: before
            for c, s in timing(known_of(record)).items()
            if (before := before_outcome(s.value)) is not None
        },
        "features": [
            f.model_dump(
                mode="json",
                include={
                    "id",
                    "name",
                    "kind",
                    "formula",
                    "columns",
                    "reason",
                    "learning",
                    "after_outcome",
                    "looks",
                    "claim",
                    "correction",
                    "state",
                },
            )
            for f in {f.name: f for f in record.items(Feature)}.values()
            if f.state != "rejected"
        ],
        "distinct": {c.name: c.distinct for c in columns if c.distinct is not None},  # type: ignore[attr-defined]
        "seal": None
        if seal is None
        else {
            # how the part set aside was drawn, so the next stage names one test set by its rule
            "id": seal.id,
            "method": seal.method,  # type: ignore[attr-defined]
            "fraction": seal.fraction,  # type: ignore[attr-defined]
            "columns": list(seal.columns),  # type: ignore[attr-defined]
            "strata": seal.strata,  # type: ignore[attr-defined]
            "label": seal.label,  # type: ignore[attr-defined]
            "exploration_rows": seal.exploration_rows,  # type: ignore[attr-defined]
            "rows": seal.rows,  # type: ignore[attr-defined]
            "confirmation_rows": seal.confirmation_rows  # type: ignore[attr-defined]
            if seal.label == "confirmatory"  # type: ignore[attr-defined]
            else 0,
            # looks at the outcome before the seal: the part held out is no longer unseen
            "late": sealed.late,
            "rows_seen": sealed.rows_seen,
        },
        "findings": [
            {
                "id": f.id,
                "kind": f.kind,
                "check": f.check,
                "columns": list(f.columns),  # type: ignore[attr-defined]
                "counts": dict(f.counts),
                "statistics": dict(f.statistics),
                "params": dict(f.params),
                "part": f.part,
                "reads_outcome": f.reads_outcome,
                "status": f.status,
                **_measured_before(f, cleans),
            }  # type: ignore[attr-defined]
            for f in current
        ],  # fmt: skip
    }
