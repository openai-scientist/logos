"""Which stage may scan the exploration rows before the results are unsealed.

The scan reads every outcome with every exposure, so it is the one table operation that reads the
outcome with other columns before unseal. It is allowed because its rows are set aside for reading
and no confirmation row is among them. Only a stage that reads those rows to find hypotheses may
ask for it; any other stage asking before unseal is refused, whatever its own ask says. Whether
the run is unsealed is read from the Platform's own unseal records, never from the ask."""

from logos_contract import JobRequest
from sqlalchemy import select

from management.research.jobs.envelope_models import EnvelopeUnseal
from management.research.models import ResearchRun

#: The stages whose primary artifact lists their scans of the exploration rows.
SCANNING_ENGINES = ("hypothesis",)
SCAN_OP = "exposure_scan"


async def refusal(db, engine_key: str, run: ResearchRun, request: JobRequest) -> str | None:
    """Why the job is refused, or None: a table ask of a stage that may not scan, with an
    exposure scan while no lock of the run is unsealed."""
    table = request.table
    if table is None or engine_key in SCANNING_ENGINES:
        return None
    if not any(call.op == SCAN_OP for call in table.calls):
        return None
    unsealed = await db.scalar(
        select(EnvelopeUnseal.id).where(EnvelopeUnseal.research_run_id == run.id).limit(1)
    )
    if unsealed is not None:
        return None
    return (
        f"The {engine_key} stage may not scan the exploration rows before the results are "
        "unsealed. Ask for an exposure scan only after the unseal, or leave it to the "
        "hypothesis stage."
    )
