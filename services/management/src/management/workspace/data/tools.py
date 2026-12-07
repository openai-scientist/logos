"""The agent's tools in a data Workspace: the operations of the data core with their labels
(``reads_outcome``, ``changes_data``, ``decision``) and a Vietnamese title, so every call shows on
the Workspace's stream and the ones that decide wait for the researcher.

Results are cells and counts (the runtime's disclosure check passes nothing else); the objects a
call made or read go in ``refs``. The seal decides which rows the outcome may be read on: the
checks run after it read the outcome through the core's gate, each read a ``Look``."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from logos_agent import Refused, Result, ToolSpec, tool
from logos_data.findings import CHECKS

from management.workspace import objects
from management.workspace.data import service
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.data.store import Actor, core_id, object_id

STATES = ("checked", "not_applicable", "unchecked")


def data_toolkit(context) -> list[ToolSpec]:
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")
    by = f"agent:{context.role}"
    # a decision runs once a person said yes: that person reviewed it, not the agent
    reviewer = str(context.user_id)

    async def run(work) -> Any:
        try:
            return await jobs_of(context.app_state).run(
                context.app_state, context.workspace_id, work, actor
            )
        except KNOWN as error:
            raise Refused(str(error)) from error

    def ref(kind: str, any_id: str) -> dict[str, Any]:
        return objects.ref(f"data.{kind}", object_id(core_id(any_id), context.workspace_id), 1)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=[*CHECKS, "by_check"],
        title="Đọc các phát hiện của bộ kiểm tra",
    )
    async def data_findings() -> Result:
        """Count the findings of the latest data version by check (those that read no outcome)."""
        found = await run(service.findings)
        shown = [
            f for f in found if f["kind"] not in ("clear", "skipped") and not f["reads_outcome"]
        ]
        tally = Counter(f["check"] for f in shown if f["check"] in CHECKS)
        return Result(
            {"by_check": {check: {"n": n} for check, n in sorted(tally.items())}},
            refs=[ref("finding", f["id"]) for f in shown],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=[*STATES, "by_state"],
        title="Đọc phiếu phủ",
    )
    async def data_coverage() -> Result:
        """Count the kinds of error checked, not applicable and not checked."""
        card = await run(service.coverage)
        tally = Counter(e["state"] for e in card["entries"])
        return Result(
            {"by_state": {s: {"n": tally.get(s, 0)} for s in STATES}},
            refs=[ref("coverage", card["id"])],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["proposed"],
        title="Đề xuất bước {kind} trên {columns}",
    )
    async def data_propose_step(
        kind: str,
        columns: list[str],
        reason: str,
        params_json: str = "{}",
        findings: list[str] | None = None,
    ) -> Result:
        """Propose a cleaning step of the catalogue (params as JSON) answering some findings."""
        try:
            params = json.loads(params_json or "{}")
        except json.JSONDecodeError as error:
            raise Refused("params_json is not JSON") from error
        made = await run(
            lambda r: service.propose(
                r, by, kind=kind, columns=columns, params=params, reason=reason,
                findings=findings or [],
            )
        )  # fmt: skip
        return Result({"proposed": {"n": 1}}, refs=[ref("step", made["id"])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["rows_changed", "cells_changed", "findings_gone", "findings_new", "learns"],
        title="Xem trước tác động của bước {step_id}",
    )
    async def data_preview_step(step_id: str) -> Result:
        """The measured effect of a proposed step on the exploration rows."""
        seen = await run(lambda r: service.preview(r, step_id))
        return Result(
            {
                "rows_changed": {"n": seen["rows_changed"]},
                "cells_changed": {"n": seen["cells_changed"]},
                "findings_gone": {"n": len(seen["findings"]["gone"])},
                "findings_new": {"n": len(seen["findings"]["new"])},
                "learns": {"n": int(seen["locality"].get("local") is False)},
            },
            refs=[ref("step", step_id)],
        )

    @tool(
        reads_outcome=False,
        changes_data="value",
        decision=True,
        words=["approved", "learns"],
        title="Duyệt bước {step_id}",
    )
    async def data_approve_step(step_id: str) -> Result:
        """Approve a proposed step once the researcher agrees: a new clean version."""
        done = await run(lambda r: service.approve(r, step_id, reviewer, None))
        learns = int(done["step"]["locality"].get("local") is False)
        refs = [ref("step", step_id)]
        if done["version"]:
            refs.append(ref("cleanversion", done["version"]["id"]))
        return Result({"approved": {"n": 1}, "learns": {"n": learns}}, refs=refs)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["rejected"],
        title="Từ chối bước {step_id}",
    )
    async def data_reject_step(step_id: str, reason: str) -> Result:
        """Reject a proposed step, with why."""
        await run(lambda r: service.reject(r, step_id, reviewer, reason))
        return Result({"rejected": {"n": 1}}, refs=[ref("step", step_id)])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["branch"],
        title="Tách nhánh {name}",
    )
    async def data_branch(name: str, reason: str, finding: str = "") -> Result:
        """A second recipe when a finding has more than one reasonable answer."""
        made = await run(lambda r: service.branch(r, name, reason, by, finding or None, "main"))
        return Result({"branch": {"n": 1}}, refs=[ref("branch", made["id"])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["sealed", "exploration_rows", "confirmation_rows"],
        title="Niêm phong theo {method}",
    )
    async def data_seal(method: str, fraction: float = 0.2) -> Result:
        """Decide which rows stay aside for confirmation, before any look at the outcome."""
        done = await run(lambda r: service.seal(r, method, fraction, []))
        sealed = done["seal"]
        return Result(
            {
                "sealed": {"n": 1},
                "exploration_rows": {"n": sealed["exploration_rows"]},
                "confirmation_rows": {"n": sealed["confirmation_rows"]},
            },
            refs=[ref("seal", sealed["id"])],
        )

    @tool(
        reads_outcome=True,
        changes_data=False,
        decision=False,
        words=["label_issues"],
        title="Tìm nhãn có thể sai (sau niêm phong)",
    )
    async def data_label_issues() -> Result:
        """Labels confident learning doubts, on the exploration rows: a signal, no row dropped."""
        found = await run(service.label_issues)
        n = int(found["counts"].get("n_issues", 0))
        return Result({"label_issues": {"n": n}}, refs=[ref("finding", found["id"])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["steps_differing", "rows_changed", "cells_changed"],
        title="So sánh phiên bản {a} và {b}",
    )
    async def data_compare(a: str, b: str) -> Result:
        """Which steps differ between two clean versions and how much they change."""
        answer = await run(lambda r: service.compare(r, a, b))
        steps = len(answer["steps"]["a"]) + len(answer["steps"]["b"])
        return Result(
            {
                "steps_differing": {"n": steps},
                "rows_changed": {"n": answer["impact"]["rows_changed"]},
                "cells_changed": {"n": answer["impact"]["cells_changed"]},
            },
            refs=[ref("cleanversion", a), ref("cleanversion", b)],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["clean", "limitations", "conditions_failing"],
        title="Kiểm chứng phiên bản sạch",
    )
    async def data_verify(version: str = "") -> Result:
        """The five conditions of a clean version; the label is in the Study Record."""
        result = await run(lambda r: service.verify(r, version or None))
        failing = sum(1 for c in result["conditions"] if not c["holds"])
        return Result(
            {
                "clean": {"n": int(result["clean"])},
                "limitations": {"n": len(result["limitations"])},
                "conditions_failing": {"n": failing},
            },
            refs=[ref("verification", result["id"])],
        )

    return [
        data_findings,
        data_coverage,
        data_propose_step,
        data_preview_step,
        data_approve_step,
        data_reject_step,
        data_branch,
        data_seal,
        data_label_issues,
        data_compare,
        data_verify,
    ]
