"""The sample results a pipeline that starts from an experiment's results takes when a run asks
for it without them: the student-dropout study, with its research case, the charter settled for
that case, and the literature cards of a real hypothesis-stage run on it. For development only
(``writing_sample_input``): it lets the writing stage be shown without an experiment.

The sample carries its charter: the PI wrote it, and the researcher approved it, once, at the
start of the run that produced the results. A run from the sample starts with its case settled
on that charter, so the charter is not asked for again and the first stage starts at once.

The files are stored as the run's own input artifacts (no stage made them), marked
``origin: sample``, so the run, its stages and the researcher all see where its results came
from."""

import hashlib
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from logos_contract import PLATFORM_EXPERIMENT_RESULT, ArtifactRef, Charter, Intent, Reference
from logos_contract.artifacts import HYPOTHESIS_EVIDENCE
from sqlalchemy import select

from management.research.case import new_case
from management.research.models import RunArtifact

SAMPLE = Path(__file__).parent / "samples" / "dropout"
#: Each file of the sample: its schema, the artifact kind it is stored as, and whether it is the
#: first stage's primary input.
FILES = {
    "experiment_result.json": (PLATFORM_EXPERIMENT_RESULT, "results", True),
    "evidence.json": (HYPOTHESIS_EVIDENCE, "other", False),
}
ORIGIN = "sample"


def sample_case():
    """The sample's research case, as a draft: the run settles it on the sample's charter."""
    raw = json.loads((SAMPLE / "case.json").read_text("utf-8"))
    return new_case(
        intent=Intent(kind=raw["intent"]["kind"], text=raw["intent"]["text"]),
        problem=raw["problem"]["text"],
        context=raw.get("context", ""),
        constraints=raw.get("constraints", []),
        references=[
            Reference(citation=r["citation"], note=r.get("note", ""))
            for r in raw.get("references", [])
        ],
        domains=raw.get("domains", []),
        dataset_version_id=None,
    )


def sample_charter() -> Charter:
    """The charter settled for the sample's case on the run that produced its results."""
    return Charter.model_validate_json((SAMPLE / "charter.json").read_text("utf-8"))


def starts_from_results(caps: Any) -> bool:
    """The engine of a pipeline's first stage takes an experiment's results."""
    return PLATFORM_EXPERIMENT_RESULT in caps.input_schemas


async def attach_sample(db, app_state, run) -> list[RunArtifact]:
    """Store the sample's files as the run's input artifacts, once."""
    found = await sample_artifacts(db, run)
    if found:
        return found
    store = app_state.file_store
    out = []
    for name, (schema, kind, primary) in FILES.items():
        data = (SAMPLE / name).read_bytes()
        key = f"runs/{run.id}/inputs/{uuid4().hex}/{name}"

        async def chunks(data: bytes = data):
            yield data

        stored = await store.put(key, chunks())
        artifact = RunArtifact(
            run_id=run.id,
            stage_run_id=None,
            schema_id=schema,
            version=1,
            is_primary=primary,
            artifact_metadata={"origin": ORIGIN, "sample": "dropout"},
            kind=kind,
            filename=name,
            content_type="application/json",
            storage_key=key,
            size_bytes=stored.size_bytes,
            sha256=stored.sha256 or hashlib.sha256(data).hexdigest(),
        )
        db.add(artifact)
        out.append(artifact)
    await db.flush()
    return out


async def sample_artifacts(db, run) -> list[RunArtifact]:
    """The run's sample input artifacts; none for a run with results of its own."""
    rows = (
        await db.scalars(
            select(RunArtifact)
            .where(RunArtifact.run_id == run.id, RunArtifact.stage_run_id.is_(None))
            .order_by(RunArtifact.created_at)
        )
    ).all()
    return [a for a in rows if (a.artifact_metadata or {}).get("origin") == ORIGIN]


def sample_refs(artifacts: list[RunArtifact], ref_of) -> list[ArtifactRef]:
    """The refs the first stage gets: the results first, as its primary input."""
    return [
        ref_of(a, primary=a.is_primary) for a in sorted(artifacts, key=lambda a: not a.is_primary)
    ]
