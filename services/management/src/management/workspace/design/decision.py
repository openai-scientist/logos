"""Preview and record decisions made through the Workspace approval gate."""

from dataclasses import replace

from logos_agent import Refused, Result
from logos_design.lifecycle import submit_problems
from logos_design.model import Decisions
from logos_design.problems import DesignError
from logos_design.steps import steps
from pydantic import ValidationError

from management.workspace.design import facts, service


def changed(design, values):
    """Apply a validated partial decision without changing the saved draft."""
    base = design.decisions.model_dump() if design.decisions else {"level": "exploration"}
    try:
        return replace(design, decisions=Decisions.model_validate({**base, **values}))
    except ValidationError as error:
        raise Refused(f"Invalid decision: {error.errors()[0]['msg']}") from error


async def compare(db, workspace, before, after):
    """Read the proposed impact through the same fill and blockers as the design screen."""
    live = await facts.with_current_exposure(db, workspace.project_id, before.data)
    held = await service.sealed_held_by_other(db, workspace.project_id, before)

    def state(design):
        try:
            made = service.filled(replace(design, data=live), held_by=held)
        except DesignError as error:
            raise Refused(error.message) from error
        protocol = made.protocol if made else None
        problems = made.problems if made else []
        blockers = submit_problems(protocol, problems) if protocol else []
        return (
            {(p.code, p.field, p.message) for p in blockers},
            {row["step"]: row["state"] for row in steps(design.status, protocol, problems, False)},
            {
                "power_at_sesoi": protocol.diagnosis.power_at_sesoi
                if protocol and protocol.diagnosis else None,
                "configurations": len(protocol.matrix) if protocol else 0,
                "estimated_seconds": protocol.dry_run.estimate_seconds
                if protocol and protocol.dry_run else None,
            },
        )  # fmt: skip

    old, old_steps, old_numbers = state(before)
    new, new_steps, new_numbers = state(after)
    forbidden = [msg for code, _, msg in new - old if code == "EX-ED-04"]
    if forbidden:
        raise Refused(" ".join(sorted(forbidden)))

    def describe(blockers):
        return [{"code": c, "field": f, "message": m} for c, f, m in sorted(blockers)]

    data = {
        "impact_preview": {
            "blocking_added": describe(new - old),
            "blocking_removed": describe(old - new),
            "steps_changed": [
                {"step": key, "before": old_steps.get(key), "after": status}
                for key, status in new_steps.items() if old_steps.get(key) != status
            ],
            "before": old_numbers,
            "after": new_numbers,
        },
    }  # fmt: skip
    words = [p["message"] for p in describe(old | new)]
    words += [p["field"] for p in describe(old | new)]
    words += [p["code"] for p in describe(old | new)]
    words += [*old_steps, *new_steps, *old_steps.values(), *new_steps.values()]
    return Result(data, words=words)
