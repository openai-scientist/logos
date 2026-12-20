"""The agent's tools in a data Workspace: the operations of the data core with their labels
(``reads_outcome``, ``changes_data``, ``decision``) and a title, so every call shows on
the Workspace's stream and the ones that decide wait for the researcher.

Results are cells and counts (the runtime's disclosure check passes nothing else); the objects a
call made or read go in ``refs``. The seal decides which rows the outcome may be read on: the
checks run after it read the outcome through the core's gate, each read a ``Look``."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Literal

from logos_agent import Refused, Result, ToolSpec, caller_of, tool
from logos_dataset.findings import CHECKS
from logos_dataset.seal import NotSealed

from management.workspace import objects
from management.workspace.data import service
from management.workspace.data.applied import cleaning_policy, record_applied
from management.workspace.data.store import data_id
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.exposure import OPEN
from management.workspace.record import Actor, core_id

STATES = ("checked", "not_applicable", "unchecked")
#: what a proposed step changes on the exploration rows, shown with the proposal
EFFECT = ("cells_changed", "cells_to_missing", "rows_dropped")
#: the most findings one read lists by id; the rest are counted (read again after classifying)
FINDINGS_SHOWN = 80
#: the most findings one call of data_treatment_options weighs (its docstring says the number)
OPTIONS_AT_ONCE = 20
#: What a tool built on the exploration rows says when the seal is not decided: what to do next.
NEEDS_SEAL = (
    "this is built on the exploration rows, so decide the seal first (data_seal; method none "
    "keeps every row together). A look at the outcome needs no seal: data_load_outcome, "
    "data_outcome_chart or data_mine_subgroups"
)

#: What recording a pattern about the outcome says to do next, by what is left of it.
UNTESTED = (
    "no other explanation was tried for it: test the one that fits best with your own code and "
    "record it again, or hand it on saying so"
)
AFTER_TEST = {
    "holds": ("hand it on; then the next difference that matters for the question, if one is left"),
    "weaker": (
        "what part is left, and where: if it differs between rows or rests on how the test was "
        "cut, run that test and record the pattern again; else hand it on as it stands"
    ),
    "falls": "look at what accounts for it instead: that is the lead now",
    "cannot_tell": (
        "see whether a narrower comparison in these rows can separate the two; if none can, the "
        "question says what data would"
    ),
}


def data_toolkit(context) -> list[ToolSpec]:
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")
    floor = 0

    def proposer() -> str:
        """Who proposes: ``agent:critic`` for a call of the critic, else the session's role."""
        return f"agent:{caller_of() or context.role}"

    by = f"agent:{context.role}"
    # a decision runs once a person said yes: that person reviewed it, not the agent
    reviewer = str(context.user_id)
    mode = getattr(context, "mode", "together")

    async def researcher_waits(params: dict[str, Any]) -> bool:
        """Whether this approval waits for the researcher (``service.researcher_approves``)."""
        step_id = str((params or {}).get("step_id") or "")
        policy = await cleaning_policy(context.app_state, context.workspace_id)
        return bool(await run(lambda r: service.researcher_approves(r, step_id, mode, policy)))

    async def run(work) -> Any:
        def scoped(record):
            nonlocal floor
            floor = record.floor
            return work(record)

        try:
            return await jobs_of(context.app_state).run(
                context.app_state, context.workspace_id, scoped, actor
            )
        except NotSealed as error:
            raise Refused(f"{error}: {NEEDS_SEAL}") from error
        except KNOWN as error:
            raise Refused(str(error)) from error

    def ref(kind: str, any_id: str) -> dict[str, Any]:
        return objects.ref(f"data.{kind}", data_id(core_id(any_id), context.workspace_id, floor), 1)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=[*CHECKS, "by_check"],
        title="Read the findings of the checks",
    )
    async def data_findings() -> Result:
        """The findings of the latest data version that read no outcome: counted by check, and
        each by its id with its kind (``label``), first column, status (``level``: unknown,
        error, signal, rejected) and rows, the unclassified first; where the data's
        classification lets you see them, each finding's columns, counts, statistics and what
        the documents say of its code (``detail``), so you classify them without reading each
        one. Classify them with data_classify_finding, many in one call; reject a false alarm
        with data_reject_finding."""
        found = await run(service.findings)
        shown = [
            f for f in found if f["kind"] not in ("clear", "skipped") and not f["reads_outcome"]
        ]
        tally = Counter(f["check"] for f in shown if f["check"] in CHECKS)
        listed = sorted(shown, key=lambda f: (f.get("status") != "unknown", f["kind"]))
        each = {
            f["id"]: {
                "n": int((f.get("counts") or {}).get("n_rows") or 0),
                "label": f["kind"],
                "column": (f.get("columns") or [""])[0],
                "level": f.get("status", "unknown"),
            }
            for f in listed[:FINDINGS_SHOWN]
        }
        words = [w for c in each.values() for w in (c["label"], c["column"], c["level"])]
        detail = (
            {
                f["id"]: {k: f[k] for k in ("columns", "counts", "statistics", "documented")
                          if f.get(k)}
                for f in listed[:FINDINGS_SHOWN]
            }
            if context.scope == OPEN
            else None
        )  # fmt: skip
        return Result(
            {
                "by_check": {check: {"n": n} for check, n in sorted(tally.items())},
                "findings": each,
                "listed": {"n": len(each)},
                "total": {"n": len(shown)},
                **({"detail": detail} if detail else {}),
            },
            refs=[ref("finding", f["id"]) for f in shown],
            words=[*each, *words, "findings", "listed", "total"],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=[*STATES, "by_state"],
        title="Read the coverage card",
    )
    async def data_coverage() -> Result:
        """Count the kinds of error checked, not applicable and not checked."""
        card = await run(service.coverage)
        tally = Counter(e["state"] for e in card["entries"])
        return Result(
            {"by_state": {s: {"n": tally.get(s, 0)} for s in STATES}},
            refs=[ref("coverage", card["id"])],
        )

    def effect(made: dict[str, Any]) -> dict[str, Any]:
        """What a proposed step changes on the exploration rows, as cells of a result."""
        return {k: {"n": n} for k, n in made["effect"].items()}

    def code_cells(seen: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """``code_rows`` of a preview as cells, with the names they hold: for each column a step
        empties, the rows with and without the code at each level of the column most tied to
        them, and that tie (Cramér's V)."""
        if context.scope != OPEN:
            return {}, []
        cells: dict[str, Any] = {}
        words = ["code_rows", "by", "cramers_v", "with_code", "without_code", "other_levels"]
        for column, shown in (seen.get("code_rows") or {}).items():
            levels = {
                level: {"n": c["code"] + c["other"], "with_code": c["code"],
                        "without_code": c["other"]}
                for level, c in shown["levels"].items()
            }  # fmt: skip
            if rare := shown.get("other_levels"):
                levels["other_levels"] = {"n": rare["code"] + rare["other"],
                                          "with_code": rare["code"],
                                          "without_code": rare["other"]}  # fmt: skip
            cells[column] = {"by": shown["column"], "cramers_v": shown["cramers_v"],
                             "levels": levels}  # fmt: skip
            words += [column, shown["column"], *shown["levels"]]
        return ({"code_rows": cells} if cells else {}), words

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["proposed", *EFFECT],
        title="Propose step {kind} on {columns}",
    )
    async def data_propose_step(
        kind: str,
        columns: list[str],
        reason: str,
        alternative: str,
        why_not: str,
        params_json: str = "{}",
        findings: list[str] | None = None,
        evidence: list[str] | None = None,
    ) -> Result:
        """Propose a cleaning step of the catalogue answering some findings, with why, one other
        reasonable step and why not that one. Write the reason in one English sentence; retain
        the alternative, why not, uncertainty and all evidence separately. findings: what the
        step answers. evidence: the ids
        of what says the treatment is right (a column meaning quoted from a document, a document
        or its extract, the researcher's answer of fact, a run of your code such as the code_rows
        of a preview); none read the outcome. A step with no evidence rests on an assumption: it
        may still be applied, and the assumption goes to the handoff as a limitation. An approval
        is never evidence.

        kind and params_json: to_missing {"values":[999],"reason":"not_applicable"} (empties the
        code and writes its flag itself; reason not_applicable, no_answer, not_measured, invalid
        or unknown), map_values {"mapping":{"Male":"male"}}, normalize_text {"case":"lower"},
        cast {"to":"int"}, convert_units {"factor":0.001,"above":1000} (above/below: only the
        numbers beyond that bound), clip {"lower":0}, parse_date
        {"formats":["%Y-%m-%d","%d/%m/%Y"]} (dates written several ways, as one day YYYY-MM-DD),
        drop_duplicates {}. The answer holds the step's id and what it changes on the exploration
        rows; a step that changes nothing is refused."""
        try:
            params = json.loads(params_json or "{}")
        except json.JSONDecodeError as error:
            raise Refused("params_json is not JSON") from error
        if not alternative.strip() or not why_not.strip():
            raise Refused("a proposal names one other reasonable step and why not that one")
        why = f"{reason} Alternative: {alternative}. Not chosen because: {why_not}."
        who = proposer()
        made = await run(
            lambda r: service.propose(
                r, who, kind=kind, columns=columns, params=params, reason=why,
                findings=findings or [], outcome_free_evidence=True,
                evidence=evidence or [],
            )
        )  # fmt: skip
        codes, named = {}, []
        if made["effect"].get("cells_to_missing"):  # where the emptied code sits, measured
            codes, named = code_cells(await run(lambda r: service.preview(r, made["id"])))
        return Result(
            {"proposed": {made["id"]: {"n": 1}}, **effect(made), **codes},
            refs=[ref("step", made["id"])],
            words=[made["id"], *named],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["proposed", "cells", "read", "unreadable", "unreadable_levels", "rare_unreadable"],
        title="Propose structure {kind} for {column}",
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
        made = await run(
            lambda r: service.propose_text_structure(
                r, who, column=column, kind=kind, spec=spec, evidence=evidence, reason=reason
            )
        )
        found = made["check"]
        named = found["unreadable_levels"]
        return Result(
            {
                "proposed": {"n": 1},
                "cells": {"n": found["cells"]},
                "read": {"n": found["read"]},
                "unreadable": {"n": found["unreadable"]},
                "unreadable_levels": {level: {"n": n} for level, n in named.items()},
                "rare_unreadable": {"n": found["rare_unreadable"]["cells"]},
            },
            refs=[ref("step", made["id"])],
            words=list(named),
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["proposed", "rows", "columns", "learns", *EFFECT],
        title="Propose a step written as code",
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
        else ``value``. Write the reason in one English sentence; retain uncertainty. Name one
        other reasonable step and why not that one. The answer holds the
        step's id and what it changes on the exploration rows. For a code, a spelling, a type or a
        unit use the catalogue (``data_propose_step``): its steps can be replayed anywhere."""
        if not alternative.strip() or not why_not.strip():
            raise Refused("a proposal names one other reasonable step and why not that one")
        why = f"{reason} Alternative: {alternative}. Not chosen because: {why_not}."
        who = proposer()
        made = await run(
            lambda r: service.propose_code(
                r, who, code=code, reason=why, findings=findings or [],
                outcome_free_evidence=True,
            )
        )  # fmt: skip
        learns = int(made["locality"].get("local") is False)
        return Result(
            {"proposed": {made["id"]: {"n": 1}}, "rows": {"n": int(made["step_class"] == "rows")},
             "columns": {"n": len(made["columns"])}, "learns": {"n": learns}, **effect(made)},
            refs=[ref("step", made["id"])],
            words=[made["id"]],
        )  # fmt: skip

    async def impact_of(step_id: str) -> Result:
        """The measured effect of a step, as cells: shown with its approval."""
        seen = await run(lambda r: service.preview(r, step_id))
        codes, named = code_cells(seen)
        return Result(
            {
                "rows_changed": {"n": seen["rows_changed"]},
                "rows_dropped": {"n": seen["rows_dropped"]},
                "cells_changed": {"n": seen["cells_changed"]},
                "findings_gone": {"n": len(seen["findings"]["gone"])},
                "findings_new": {"n": len(seen["findings"]["new"])},
                "learns": {"n": int(seen["locality"].get("local") is False)},
                **codes,
            },
            words=named,
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["rows_changed", "cells_changed", "findings_gone", "findings_new", "learns"],
        title="Preview the effect of step {step_id}",
    )
    async def data_preview_step(step_id: str) -> Result:
        """The measured effect of a proposed step on the exploration rows. code_rows: for each
        column the step empties, the rows with and without the code at each level of the column
        most tied to which rows hold it; a code said not to apply shows there where it does."""
        seen = await run(lambda r: service.preview(r, step_id))
        codes, named = code_cells(seen)
        return Result(
            {
                "rows_changed": {"n": seen["rows_changed"]},
                "cells_changed": {"n": seen["cells_changed"]},
                "findings_gone": {"n": len(seen["findings"]["gone"])},
                "findings_new": {"n": len(seen["findings"]["new"])},
                "learns": {"n": int(seen["locality"].get("local") is False)},
                **codes,
            },
            words=named,
        )

    @tool(
        reads_outcome=False,
        changes_data="value",
        decision=True,
        words=[
            "approved",
            "learns",
            "rows_changed",
            "rows_dropped",
            "cells_changed",
            "findings_gone",
            "findings_new",
        ],
        title="Approve step {step_id}",
        preview=impact_of,
        waits=researcher_waits,
    )
    async def data_approve_step(step_id: str, reason: str = "") -> Result:
        """Approve a proposed step: the next Working Revision and a new clean version. In guided
        mode the researcher approves every step; otherwise you approve a change of format, or of
        values on the evidence it cites, yourself; a change of values on an assumption, and a
        step that drops or merges rows, touches the outcome or is written as code, waits for the
        researcher. A step proposed after seeing the outcome needs a reason. A step that learns
        from the data never enters the clean version: it is handed on to be fitted in each
        fold."""
        policy = await cleaning_policy(context.app_state, context.workspace_id)
        by_agent = not await run(lambda r: service.researcher_approves(r, step_id, mode, policy))
        done = await run(
            lambda r: service.approve(
                r, step_id, by if by_agent else reviewer, reason or None,
                by_agent=by_agent, mode=mode,
            )
        )  # fmt: skip
        await record_applied(
            context.app_state, context.workspace_id, done.get("applied"),
            actor_kind="agent" if by_agent else "user",
            actor_user_id=context.user_id,
            actor_label=f"{context.role}:{context.model}" if by_agent else None,
        )  # fmt: skip
        learns = int(done["step"]["locality"].get("local") is False)
        refs = []
        if done["version"]:
            refs.append(ref("cleanversion", done["version"]["id"]))
        return Result({"approved": {"n": 1}, "learns": {"n": learns}}, refs=refs)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["rejected"],
        title="Reject step {step_id}",
        waits=lambda _params: mode == "guided",
    )
    async def data_reject_step(step_id: str, reason: str) -> Result:
        """Reject a proposed step, or withdraw an approved one (it can no longer be applied, or
        it does not treat what it names), with why. A step that needs it is rejected first."""
        await run(lambda r: service.reject(r, step_id, reviewer, reason))
        return Result({"rejected": {"n": 1}})

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["kept"],
        title="Keep {finding_id} as it is",
        waits=lambda _params: mode == "guided",
    )
    async def data_keep_as_is(finding_id: str, reason: str) -> Result:
        """Leave what a finding names as it is, once the researcher agrees, with why (a code
        the analysis must read as a code, a rare value that is real). No step is made; the
        columns carry a limitation to the handoff, so the next stage knows what they hold."""
        made = await run(lambda r: service.keep_as_is(r, finding_id, reason, reviewer))
        return Result({"kept": {"n": 1}}, refs=[ref("limitation", made["id"])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["sealed", "exploration_rows", "confirmation_rows"],
        title="Seal by {method}",
        # the agent decides the seal outside guided mode: code checks it all the same (a unit
        # kept whole, the order of time, no look at the outcome before it)
        waits=lambda _params: mode == "guided",
    )
    async def data_seal(
        method: str,
        fraction: float | None = None,
        columns: list[str] | None = None,
        reason: str = "",
    ) -> Result:
        """Decide which rows stay aside for confirmation, before any look at the outcome.
        ``fraction``: the share kept aside; left out, the Workspace's own share. ``columns``: the
        group column(s) for by_group (rows of one unit stay together), the time
        column for by_time, the order column for tail_by_order. Read the sources first: rows in
        time order (a time column, or a document that says the rows are ordered by date) take
        tail_by_order or by_time, since a random seal mixes the periods; rows that repeat a unit
        take by_group. ``reason``: needed for another method when columns change along the file; it
        is carried to the handoff. A seal can be changed while nothing has read the outcome on its
        rows; after the first look it is kept."""
        done = await run(
            lambda r: service.seal_knowing(r, method, fraction, list(columns or []), reason)
        )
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
        title="Find labels that may be wrong (after the seal)",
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
        title="Compare versions {a} and {b}",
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
        words=["clean", "limitations", "conditions_failing", "critique_running"],
        title="Verify the clean version",
    )
    async def data_verify(version: str = "") -> Result:
        """The conditions of a clean version; the label is in the Study Record. It starts the
        independent critique too, by code, as the researcher's verification does (about three
        minutes, on its own model): wait for it with ``data_wait_for_critique``."""
        from management.workspace.data import critic  # it imports this module

        result = await run(lambda r: service.verify(r, version or None))
        failing = sum(1 for c in result["conditions"] if not c["holds"])
        critics = critic.critics_of(context.app_state)
        await critics.start(context.app_state, context.workspace_id, context.user_id,
                            only_if_needed=True)
        running = await critics.task_for(context.app_state, context.workspace_id) is not None
        return Result(
            {
                "clean": {"n": int(result["clean"])},
                "limitations": {"n": len(result["limitations"])},
                "conditions_failing": {"n": failing},
                "critique_running": {"n": int(running)},
            },
            refs=[ref("verification", result["id"])],
        )

    def attempts(made: dict[str, Any]) -> dict[str, Any]:
        return {"runs": {"n": made["runs"]}, "looks": {"n": made["looks"]}}

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["proposed", "learns", "runs", "looks"],
        title="Propose feature {name}",
    )
    async def data_propose_feature(kind: str, name: str, columns: list[str], reason: str) -> Result:
        """Propose a new column of the view layer: ``ratio`` (two columns) or ``frequency`` (one
        column). It never changes a column that exists: that is a cleaning step."""
        if kind == "target_mean":
            raise Refused(
                "a feature learnt from the outcome goes through data_propose_outcome_feature"
            )
        who = proposer()
        made = await run(
            lambda r: service.propose_feature(
                r, who, kind=kind, name=name, columns=columns, reason=reason
            )
        )
        learns = int(made["learning"] != "local")
        return Result(
            {"proposed": {"n": 1}, "learns": {"n": learns}, **attempts(made)},
            refs=[ref("feature", made["id"])],
        )

    @tool(
        reads_outcome=True,
        changes_data=False,
        decision=False,
        words=["proposed", "rows", "levels", "runs", "looks"],
        title="Propose feature {name} learned from the outcome (after the seal)",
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
        decision=True,
        words=["approved", "learn_in_fold"],
        title="Approve feature {feature_id}",
    )
    async def data_approve_feature(feature_id: str) -> Result:
        """Approve a proposed feature once the researcher agrees."""
        done = await run(lambda r: service.approve_feature(r, feature_id, reviewer, None))
        fold = int(done["constraint"] is not None)
        return Result(
            {"approved": {"n": 1}, "learn_in_fold": {"n": fold}},
            refs=[ref("feature", feature_id)],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["rejected"],
        title="Reject feature {feature_id}",
    )
    async def data_reject_feature(feature_id: str, reason: str) -> Result:
        """Reject a proposed feature, with why."""
        await run(lambda r: service.reject_feature(r, feature_id, reviewer, reason))
        return Result({"rejected": {"n": 1}}, refs=[ref("feature", feature_id)])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["recorded", "runs", "looks", "next", UNTESTED, *AFTER_TEST.values()],
        title="Record a pattern on {columns}",
    )
    async def data_add_pattern(
        description: str,
        run_id: str,
        columns: list[str],
        size: int,
        question: str = "",
        challenge: str = "",
        challenge_run_id: str = "",
        stands: Literal["", "holds", "weaker", "falls", "cannot_tell"] = "",
    ) -> Result:
        """Record a pattern with the run that computed it, and the open question it raises
        (ending with '?'). It is labelled "exploratory, not corrected"; write no hypothesis.
        ``columns`` are the ones the pattern is about: the next stage reads them as what carries
        it, so of a model name the columns its run shows adding something, never every column it
        was given; those that add about nothing belong in the description.
        A pattern about the outcome also says how you tried to break it: ``challenge``, the other
        explanation you tested and what came out, for or against (a pattern that falls is a
        result too), and ``challenge_run_id``, the run of your own code that tested it on the
        exploration rows with their outcome (data_load_outcome, then exec_command), and
        ``stands``, what is left of it: holds, weaker (part of it goes once the other explanation
        is taken into account, or it goes in some rows and not in others), falls, or cannot_tell
        (these rows cannot separate the two, such as a group that exists in one period only).
        After a further test, record the same pattern (its run and columns) again. Without
        them it is recorded and handed on as a pattern no other explanation was tried for."""
        who = proposer()
        made = await run(
            lambda r: service.add_pattern(
                r, who, description=description, run=run_id, columns=columns, size=size,
                question=question or None, challenge=challenge or None,
                challenge_run=challenge_run_id or None,
                stands=stands or None,
            )
        )  # fmt: skip
        said = {"recorded": {"n": 1}, **attempts(made)}
        if made["reads_outcome"]:
            said["next"] = AFTER_TEST.get(made["stands"], UNTESTED)
        return Result(said, refs=[ref("pattern", made["id"])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["corrected", "m"],
        title="Record the correction for {object_id}",
    )
    async def data_correct(object_id: str, run_id: str) -> Result:
        """Label a pattern or an approved feature "corrected" with the run that reports its
        p values (a last line in JSON, {"tests": [{"column": ..., "p_value": ...}]}): the
        correction is computed here, over at least every test the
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
        words=["assessed", "status"],
        title="Assess pattern {pattern_id}: {status}",
    )
    async def data_assess_pattern(
        pattern_id: str,
        status: Literal[
            "pending",
            "relevant",
            "not_relevant",
            "unstable",
            "duplicate",
            "rejected",
            "opportunity",
        ],
        reason: str,
        evidence: list[str],
        duplicate_of: str | None = None,
    ) -> Result:
        """Place a pattern in the registry of candidates, with why and the ids of what shows it
        (runs, findings, documents): relevant, not_relevant, unstable (it does not hold when the
        rows are drawn again: a bootstrap run), duplicate (duplicate_of: the pattern it repeats),
        rejected, or opportunity (worth a research question; the question stays a candidate,
        never one by itself). relevant and opportunity need the pattern checked against chance
        first; the reason says what it means in practice, which no p value says. Every pattern
        stays in the record with its run whatever its status."""
        made = await run(
            lambda r: service.assess_pattern(r, pattern_id, status, reason, evidence, duplicate_of)
        )
        return Result(
            {"assessed": {"n": 1}}, refs=[ref("pattern", made["id"])], words=[made["status"]]
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["options", "change", "columns", "step", "keep"],
        title="Compare treatments of {finding_ids}",
    )
    async def data_treatment_options(finding_ids: list[str]) -> Result:
        """The ways to treat each finding of ``finding_ids`` side by side (ask for every finding
        you are about to decide in one call, at most 20), measured on the exploration
        rows before anyone decides: keep it as it is, and the catalogue's standard treatment for
        its kind, each with the rows and cells it changes and the finding's columns after it. Each
        option is named "<finding id>:<option>". Put them to the researcher as the options of one
        question (ask_researcher), with your recommendation and why; then propose the chosen one
        (data_propose_step with the step shown; ``unknown`` as the reason of to_missing stands for
        what the source says the code means: replace it, not_applicable for a thing that never
        happened). A kind with only "keep" needs a step you write
        (data_propose_code_step) or stays as it is."""
        asked = list(dict.fromkeys(finding_ids))
        if not asked or len(asked) > OPTIONS_AT_ONCE:
            raise Refused(f"ask for 1 to {OPTIONS_AT_ONCE} findings at once")
        made = await run(lambda r: service.treatment_options(r, asked))
        out: dict[str, Any] = {"options": {}, "change": {}, "columns": {}}
        words: list[str] = []
        for finding_id, options in made.items():
            for o in options:
                name, change = f"{finding_id}:{o['option']}", o["change"]
                label = json.dumps(o["step"], ensure_ascii=False) if o["step"] else "keep"
                words += [name, label, *o["columns"]]
                out["options"][name] = {"n": change["rows_after"], "label": label}
                out["change"][name] = {
                    "n": change["rows_after"],
                    "count": change["cells_changed"],
                    "missing": change["cells_to_missing"],
                    "statistic": change["rows_dropped"],
                }
                out["columns"][name] = {
                    c: {
                        "n": v["n"],
                        "missing": v["missing"],
                        **(
                            {"mean": v["mean"], "median": v["quantiles_0_25_50_75_100"][2]}
                            if "mean" in v
                            else {"distinct": v.get("distinct")}
                        ),
                    }  # fmt: skip
                    for c, v in o["columns"].items()
                }
        return Result(out, refs=[ref("finding", f) for f in asked], words=words)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["combinations", "universes", "limitations"],
        title="Run the cleaning multiverse",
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
        data_keep_as_is,
        data_seal,
        data_label_issues,
        data_compare,
        data_verify,
        data_propose_feature,
        data_propose_outcome_feature,
        data_approve_feature,
        data_reject_feature,
        data_add_pattern,
        data_assess_pattern,
        data_correct,
        data_multiverse,
        data_treatment_options,
    ]
