"""The facts a data Workspace hands on about its data, read from its own record.

They travel in its handoff package (``data.handoff``), so a Workspace downstream reads the
package, never the data Workspace's record: the boundary between kinds is the package. Facts
only, as the data stage recorded them: what they mean for a question is the next stage's to judge.
Every value is plain JSON, so the package can be frozen with a published version and read back.
"""

from __future__ import annotations

from typing import Any

from logos_data.objects import (
    Column,
    DatasetVersion,
    Feature,
    Finding,
    Look,
    Pattern,
    RaisedQuestion,
    TimingAnswer,
)
from logos_data.reads import AGENT, confirmed_roles, context_of, roles_of, sealing
from logos_data.record import StudyRecord

#: The version of this section of the package: a reader refuses a version it does not know.
#: 2: one shape for the candidates (``source``), and the seal says whether it came late.
FACTS_VERSION = 2


def facts(record: StudyRecord) -> dict[str, Any]:
    """The data stage's facts at the latest data version of ``record``: its columns and their
    roles (those a person confirmed apart), the context it settled, every look of its ledger,
    the open questions its patterns and its charts of the outcome raised, the timing answers,
    the distinct values it counted, its seal, and its current findings (none rejected)."""
    versions = list(record.items(DatasetVersion))
    version = versions[-1].id if versions else None
    columns = [c for c in record.items(Column) if version is not None and version in c.based_on]
    context = context_of(record)
    # the seal the package hands on, and whether the outcome was looked at before it
    sealed = sealing(list(record.items()))
    seal = sealed.seal
    found = list(record.items(Finding))
    replaced = {b for f in found for b in f.based_on}
    current = [f for f in found if f.id not in replaced and f.source != "rejected"]  # type: ignore[attr-defined]
    return {
        "facts_version": FACTS_VERSION,
        "version": version,
        "columns": sorted({c.name for c in columns}),  # type: ignore[attr-defined]
        "roles": roles_of(record, version) if version else {},
        "confirmed": confirmed_roles(record, version) if version else {},
        "context": None
        if context is None
        else {
            "domain": context.domain,
            "certainty": context.certainty,
            "by_person": not context.by.startswith(AGENT),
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
                    "reads_outcome": p.reads_outcome,
                    "correction": p.correction,
                }  # type: ignore[attr-defined]
                for p in record.items(Pattern)
                if p.question  # type: ignore[attr-defined]
            ),
            *(
                {"text": q.text, "source": q.look, "columns": list(q.columns), "looks": 1}  # type: ignore[attr-defined]
                for q in {q.text: q for q in record.items(RaisedQuestion)}.values()  # type: ignore[attr-defined]
            ),
        ],
        "known_before": {a.column: a.known_before for a in record.items(TimingAnswer)},  # type: ignore[attr-defined]
        "timing": [
            a.model_dump(mode="json", include={"id", "column", "known_before", "reason", "by"})
            for a in {a.column: a for a in record.items(TimingAnswer)}.values()  # type: ignore[attr-defined]
        ],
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
            }  # type: ignore[attr-defined]
            for f in current
        ],  # fmt: skip
    }
