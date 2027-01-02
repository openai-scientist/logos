"""The threats to the study's validity, read against its record.

The bank ties threats to the design and to the paper's steps; each is read by two readers against
the record. Nothing a later step decides is read for it, so the table is read once beside the data
report, and the statements take it up. A comment of the researcher at the claims lock, or an
analysis left out of the paper, has it read again."""

from __future__ import annotations

from typing import Any

from logos_engine import RunContext

from logos_writing.bank.threats import design_entries, frame_threats, record_design
from logos_writing.evidence import Evidence
from logos_writing.steps.common import (
    DECISIONS,
    ask,
    bank_frame_of,
    brief,
    case_of,
    reading_lines,
)
from logos_writing.threat_reading import read_threats
from logos_writing.threat_signals import study_facts

#: The table the data report leaves for the statements.
THREATS_READ = "threats_read.json"


def record_threats(
    ctx: RunContext, evidence: Evidence, comments: list[Any] | tuple[Any, ...] = ()
) -> dict[str, Any]:
    """The table of the threats, and the reporting standards the readers proposed."""
    bank = bank_frame_of(ctx)
    pkg = evidence.pkg
    standards: list[dict[str, Any]] = []
    table = read_threats(
        ask,
        ctx,
        frame_threats(bank, record_design(pkg), study_facts(pkg)),
        brief(evidence, case_of(ctx)),
        evidence,
        design_entries(bank, record_design(pkg)),
        reading_lines(evidence),
        list(comments),
        standards,
    )
    return {"threats": table, "standards": standards}


def threats_read(ctx: RunContext, evidence: Evidence, comments: list[Any]) -> dict[str, Any]:
    """The table the data report read, when it was read on what the statements read: with no
    comment of the researcher and no analysis left out since. Else the threats, read now."""
    left_out = ctx.read_json("data_report", DECISIONS).get("left_out_analyses")
    if not comments and not left_out and ctx.exists("data_report", THREATS_READ):
        return ctx.read_json("data_report", THREATS_READ)
    return record_threats(ctx, evidence, comments)
