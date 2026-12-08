"""The agent's tools in a data Workspace: the operations of the data core with their labels
(``reads_outcome``, ``changes_data``, ``decision``) and a Vietnamese title, so every call shows on
the Workspace's stream and the ones that decide wait for the researcher.

Results are cells and counts (the runtime's disclosure check passes nothing else); the objects a
call made or read go in ``refs``. The seal decides which rows the outcome may be read on: the
checks run after it read the outcome through the core's gate, each read a ``Look``."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Literal

from logos_agent import Refused, Result, ToolSpec, approved_of, caller_of, tool
from logos_data.decisions import PROVISIONAL_BY
from logos_data.findings import CHECKS
from logos_data.steps import CATALOGUE, catalogue_text

from management.workspace import objects
from management.workspace.data import service
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.data.store import Actor, core_id, object_id

STATES = ("checked", "not_applicable", "unchecked")
SEAL_WAITS = "waiting for the researcher's click; go on with work that does not read the outcome"
#: What a proposal returns of the thing it made, beside its counts.
MADE = ["id", "kind", "columns", "state"]

PROPOSE_STEP = """Propose a cleaning step of the catalogue answering some findings, with why, one
other reasonable step and why not that one. ``params_json``: the step's parameters as a JSON
object. The findings are the evidence: never one that read the outcome. It returns the id of the
step it made: preview, approve or reject it by that id.

The catalogue (kind, when to use it, its parameters):
"""


def made(item: dict[str, Any], kind: str | None = None) -> tuple[dict[str, Any], list[str]]:
    """The id, kind, columns and state of a step or feature a proposal made, and the strings
    they hold (none is a value of a row)."""
    shown = {
        "id": str(item["id"]),
        "kind": str(kind or item.get("kind") or ""),
        "columns": [str(c) for c in item.get("columns") or []],
        "state": str(item.get("state") or "proposed"),
    }
    return shown, [shown["id"], shown["kind"], shown["state"], *shown["columns"]]


def data_toolkit(context) -> list[ToolSpec]:
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")

    def proposer() -> str:
        """Who proposes: ``agent:critic`` for a call of the critic, else the session's role."""
        return f"agent:{caller_of() or context.role}"

    by = f"agent:{context.role}"

    def reviewer() -> str:
        """Who decides a call of a researcher's decision: the researcher when they approved it
        (guided mode), else the agent's provisional choice, theirs to change."""
        return str(context.user_id) if approved_of() else PROVISIONAL_BY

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

    async def propose_step(
        kind: str,
        columns: list[str],
        reason: str,
        alternative: str,
        why_not: str,
        params_json: str = "{}",
        findings: list[str] | None = None,
    ) -> Result:
        try:
            params = json.loads(params_json or "{}")
        except json.JSONDecodeError as error:
            raise Refused("params_json is not JSON") from error
        if not alternative.strip() or not why_not.strip():
            raise Refused("a proposal names one other reasonable step and why not that one")
        why = f"{reason} Phương án khác: {alternative}. Không chọn vì: {why_not}."
        who = proposer()
        step = await run(
            lambda r: service.propose(
                r, who, kind=kind, columns=columns, params=params, reason=why,
                findings=findings or [], outcome_free_evidence=True,
            )
        )  # fmt: skip
        shown, words = made(step)
        return Result({"proposed": {"n": 1}, **shown}, refs=[ref("step", step["id"])], words=words)

    # the kinds and the description come from the catalogue as it is now: one source
    propose_step.__annotations__["kind"] = Literal[tuple(CATALOGUE)]  # type: ignore[valid-type]
    propose_step.__doc__ = PROPOSE_STEP + catalogue_text()
    propose_step.__name__ = "data_propose_step"
    data_propose_step = tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["proposed", *MADE],
        title="Đề xuất bước {kind} trên {columns}",
    )(propose_step)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=[
            "proposed",
            "cells",
            "read",
            "unreadable",
            "unreadable_levels",
            "rare_unreadable",
            *MADE,
        ],  # fmt: skip
        title="Đề xuất cấu trúc {kind} cho {column}",
    )
    async def data_propose_text_structure(
        column: str, kind: str, spec_json: str, evidence: str, reason: str
    ) -> Result:
        """Propose the structure a text column carries (see the Skill structured-text): kind one
        of ordinal, number_with_unit, currency, percent, range, duration, list, boolean_variants,
        date_text, its spec as JSON, and the evidence (the level names, a quote of a document or
        the settled data context). Code checks it on every distinct cell: an order that leaves a
        level out is refused; cells that cannot be read are counted, named when at least min_cell
        rows hold them, and flagged. It becomes a step the researcher approves; the column stays
        and new columns are added beside it."""
        try:
            spec = json.loads(spec_json or "{}")
        except json.JSONDecodeError as error:
            raise Refused("spec_json is not JSON") from error
        if not isinstance(spec, dict):
            raise Refused("spec_json is a JSON object")
        who = proposer()
        step = await run(
            lambda r: service.propose_text_structure(
                r, who, column=column, kind=kind, spec=spec, evidence=evidence, reason=reason
            )
        )
        found = step["check"]
        named = found["unreadable_levels"]
        shown, words = made(step)
        return Result(
            {
                "proposed": {"n": 1},
                **shown,
                "cells": {"n": found["cells"]},
                "read": {"n": found["read"]},
                "unreadable": {"n": found["unreadable"]},
                "unreadable_levels": {level: {"n": n} for level, n in named.items()},
                "rare_unreadable": {"n": found["rare_unreadable"]["cells"]},
            },
            refs=[ref("step", step["id"])],
            words=[*named, *words],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["proposed", "rows", "changed_columns", "learns", *MADE],
        title="Đề xuất bước viết bằng code",
    )
    async def data_propose_code_step(
        code: str,
        reason: str,
        alternative: str,
        why_not: str,
        findings: list[str] | None = None,
    ) -> Result:
        """Propose a cleaning step you write as code: ``def step(df): ... return df``. It runs in
        the sandbox on the clean table without the outcome; ``df``'s index is the row key, keep it
        on the rows you keep. Its class comes from what it changes: ``rows`` when it drops rows,
        else ``value``. Name one other reasonable step and why not that one."""
        if not alternative.strip() or not why_not.strip():
            raise Refused("a proposal names one other reasonable step and why not that one")
        why = f"{reason} Phương án khác: {alternative}. Không chọn vì: {why_not}."
        who = proposer()
        step = await run(
            lambda r: service.propose_code(
                r, who, code=code, reason=why, findings=findings or [],
                outcome_free_evidence=True,
            )
        )  # fmt: skip
        learns = int(step["locality"].get("local") is False)
        shown, words = made(step)
        return Result(
            {"proposed": {"n": 1}, "rows": {"n": int(step["step_class"] == "rows")},
             "changed_columns": {"n": len(step["columns"])}, "learns": {"n": learns}, **shown},
            refs=[ref("step", step["id"])],
            words=words,
        )  # fmt: skip

    async def impact_of(step_id: str) -> dict[str, Any]:
        """The measured effect of a step, as cells: shown with its approval."""
        seen = await run(lambda r: service.preview(r, step_id))
        return {
            "rows_changed": {"n": seen["rows_changed"]},
            "rows_dropped": {"n": seen["rows_dropped"]},
            "cells_changed": {"n": seen["cells_changed"]},
            "findings_gone": {"n": len(seen["findings"]["gone"])},
            "findings_new": {"n": len(seen["findings"]["new"])},
            "learns": {"n": int(seen["locality"].get("local") is False)},
        }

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
        )

    @tool(
        reads_outcome=False,
        changes_data="value",
        decision=False,
        guided=True,
        words=[
            "provisional",
            "approved",
            "learns",
            "rows_changed",
            "rows_dropped",
            "cells_changed",
            "findings_gone",
            "findings_new",
        ],
        title="Duyệt bước {step_id}",
        preview=impact_of,
    )
    async def data_approve_step(step_id: str, reason: str = "") -> Result:
        """Apply a proposed step: the next Working Revision and a new clean version. The step is
        the researcher's decision: unless they approved this call, it is applied provisionally
        and they may take it back. A step proposed after seeing the outcome needs a reason. A
        step that learns from the data never enters the clean version: it is handed on to be
        fitted in each fold."""
        who = reviewer()
        done = await run(lambda r: service.approve(r, step_id, who, reason or None))
        learns = int(done["step"]["locality"].get("local") is False)
        refs = []
        if done["version"]:
            refs.append(ref("cleanversion", done["version"]["id"]))
        return Result(
            {"approved": {"n": 1}, "learns": {"n": learns},
             "provisional": {"n": int(who == PROVISIONAL_BY)}},
            refs=refs,
        )  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        guided=True,
        words=["rejected"],
        title="Từ chối bước {step_id}",
    )
    async def data_reject_step(step_id: str, reason: str) -> Result:
        """Reject a proposed step, with why (provisional unless the researcher approved it)."""
        who = reviewer()
        await run(lambda r: service.reject(r, step_id, who, reason))
        return Result({"rejected": {"n": 1}})

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["proposed", "next", SEAL_WAITS],
        title="Đề xuất niêm phong theo {method}",
    )
    async def data_seal(
        method: str, fraction: float = 0.2, columns: list[str] | None = None
    ) -> Result:
        """Propose which rows stay aside for confirmation, before any look at the outcome. It
        waits for the researcher's click and never stops your turn: go on with work that does
        not read the outcome. ``columns``: the group column(s) for by_group (rows of one unit
        stay together), the time column for by_time, the order column for tail_by_order."""
        if method == "none":
            raise Refused("no seal cannot be undone: propose a method that keeps rows aside")
        from management.workspace.data.agent import propose_seal

        await propose_seal(
            context.app_state, context.workspace_id, context.user_id,
            {"method": method, "fraction": fraction, "columns": list(columns or []), "by": by},
        )  # fmt: skip
        return Result({"proposed": {"n": 1}, "next": SEAL_WAITS})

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
        """The five conditions of a clean version; the label is in the Study Record. The
        independent critique starts after it, as for the researcher's verification."""
        from management.workspace.data import critic

        result = await run(lambda r: service.verify(r, version or None))
        critic.critics_of(context.app_state).start(
            context.app_state, context.workspace_id, context.user_id, only_if_needed=True
        )
        failing = sum(1 for c in result["conditions"] if not c["holds"])
        return Result(
            {
                "clean": {"n": int(result["clean"])},
                "limitations": {"n": len(result["limitations"])},
                "conditions_failing": {"n": failing},
            },
            refs=[ref("verification", result["id"])],
        )

    def attempts(made: dict[str, Any]) -> dict[str, Any]:
        return {"runs": {"n": made["runs"]}, "looks": {"n": made["looks"]}}

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["proposed", "learns", "runs", "looks", *MADE],
        title="Đề xuất đặc trưng {name}",
    )
    async def data_propose_feature(kind: str, name: str, columns: list[str], reason: str) -> Result:
        """Propose a new column of the view layer: ``ratio`` (two columns) or ``frequency`` (one
        column). It never changes a column that exists: that is a cleaning step."""
        if kind == "target_mean":
            raise Refused(
                "a feature learnt from the outcome goes through data_propose_outcome_feature"
            )
        who = proposer()
        feature = await run(
            lambda r: service.propose_feature(
                r, who, kind=kind, name=name, columns=columns, reason=reason
            )
        )
        learns = int(feature["learning"] != "local")
        shown, words = made(feature, kind)
        return Result(
            {"proposed": {"n": 1}, "learns": {"n": learns}, **attempts(feature), **shown},
            refs=[ref("feature", feature["id"])],
            words=words,
        )

    @tool(
        reads_outcome=True,
        changes_data=False,
        decision=False,
        words=["proposed", "rows", "levels", "runs", "looks"],
        title="Đề xuất đặc trưng {name} học từ outcome (sau niêm phong)",
    )
    async def data_propose_outcome_feature(name: str, column: str, reason: str) -> Result:
        """Propose the outcome mean of each level of a column as a new column, learnt on the
        exploration rows only once the seal is decided: one look, always reviewed."""
        made = await run(
            lambda r: service.propose_feature(
                r, by, kind="target_mean", name=name, columns=[column], reason=reason
            )
        )
        return Result(
            {
                "proposed": {"n": 1},
                "rows": {"n": made["locality"]["rows"]},
                "levels": {"n": made["locality"]["levels"]},
                **attempts(made),
            },
            refs=[ref("feature", made["id"])],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        guided=True,
        words=["approved", "learn_in_fold"],
        title="Duyệt đặc trưng {feature_id}",
    )
    async def data_approve_feature(feature_id: str) -> Result:
        """Apply a proposed feature (provisional unless the researcher approved this call)."""
        who = reviewer()
        done = await run(lambda r: service.approve_feature(r, feature_id, who, None))
        fold = int(done["constraint"] is not None)
        return Result(
            {"approved": {"n": 1}, "learn_in_fold": {"n": fold}},
            refs=[ref("feature", feature_id)],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        guided=True,
        words=["rejected"],
        title="Từ chối đặc trưng {feature_id}",
    )
    async def data_reject_feature(feature_id: str, reason: str) -> Result:
        """Reject a proposed feature, with why (provisional unless the researcher approved)."""
        who = reviewer()
        await run(lambda r: service.reject_feature(r, feature_id, who, reason))
        return Result({"rejected": {"n": 1}}, refs=[ref("feature", feature_id)])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["recorded", "runs", "looks"],
        title="Ghi mẫu hình trên {columns}",
    )
    async def data_add_pattern(
        description: str, run_id: str, columns: list[str], size: int, question: str = ""
    ) -> Result:
        """Record a pattern with the run that computed it, and the open question it raises
        (ending with '?'). It is labelled "khám phá, chưa hiệu chỉnh"; write no hypothesis."""
        who = proposer()
        made = await run(
            lambda r: service.add_pattern(
                r, who, description=description, run=run_id, columns=columns, size=size,
                question=question or None,
            )
        )  # fmt: skip
        return Result({"recorded": {"n": 1}, **attempts(made)}, refs=[ref("pattern", made["id"])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["corrected", "m"],
        title="Ghi hiệu chỉnh cho {object_id}",
    )
    async def data_correct(object_id: str, run_id: str) -> Result:
        """Label a pattern or an approved feature "đã hiệu chỉnh" with the run that reports its
        p values (under p_value): the correction is computed here, over at least every test the
        record counts since the seal; a method or m the run prints is information only."""
        made = await run(lambda r: service.correct(r, object_id, run_id))
        kind = "feature" if made["type"] == "Feature" else "pattern"
        return Result(
            {"corrected": {"n": 1}, "m": {"n": made["correction"]["m"]}},
            refs=[ref(kind, object_id)],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["combinations", "universes", "limitations"],
        title="Chạy multiverse làm sạch",
    )
    async def data_multiverse() -> Result:
        """The main numbers under every combination of the branches' recipes (at most 32); a
        number that moves much is a limitation. No outcome is read."""
        made = await run(service.multiverse)
        return Result(
            {
                "combinations": {"n": made["combinations"]},
                "universes": {"n": len(made["universes"])},
                "limitations": {"n": len(made["limitations"])},
            },
            refs=[ref("multiverse", made["id"])],
        )

    return [
        data_findings,
        data_coverage,
        data_propose_step,
        data_propose_code_step,
        data_propose_text_structure,
        data_preview_step,
        data_approve_step,
        data_reject_step,
        data_seal,
        data_label_issues,
        data_compare,
        data_verify,
        data_propose_feature,
        data_propose_outcome_feature,
        data_approve_feature,
        data_reject_feature,
        data_add_pattern,
        data_correct,
        data_multiverse,
    ]
